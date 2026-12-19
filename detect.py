#!/usr/bin/env python3
"""
detect.py - Deteksi objek real-time pada stream RTSP CCTV menggunakan OpenCV + YOLO.

Contoh pemakaian:
  # Mode deteksi 2-tahap (deteksi person -> crop kepala -> cek masker & helm)
  .venv/bin/python detect.py --cam 14 --mode two-stage

  # Mode deteksi masker & helm langsung (memakai models/ppe_mask_helmet.pt)
  .venv/bin/python detect.py --cam 24

  # Mode deteksi orang (memakai yolo11n.pt)
  .venv/bin/python detect.py --cam 24 --mode person

  # Kamera .14 + simpan snapshot otomatis
  .venv/bin/python detect.py --cam 14 --save-dir snapshots
"""

import argparse
import math
import os
import queue
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import wave
from collections import Counter, deque
from pathlib import Path

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0|analyzeduration;500000|probesize;500000",
)

import cv2
import torch
from ultralytics import YOLO

CAMERA_PRESETS = {
    "14": "rtsp://admin:admin@192.168.30.14:8554/Streaming/Channels/102",
    "24": "rtsp://admin:admin@192.168.30.24/V_ENC_001",
}

DEFAULT_PPE_MODEL = Path(__file__).resolve().parent / "models" / "ppe_mask_helmet.pt"
DEFAULT_HELMET_MODEL = Path(__file__).resolve().parent / "models" / "helmet.pt"
DEFAULT_MASK_MODEL = Path(__file__).resolve().parent / "models" / "face_mask.pt"
# Kelas di models/ppe_mask_helmet.pt: 2=helmet, 3=mask, 6=no_helmet, 7=no_mask
MASK_HELMET_CLASSES = [2, 3, 6, 7]
HELMET_ONLY_CLASSES = [2, 6]


class LatestFrameReader:
    """Baca frame RTSP di thread terpisah agar buffer tidak menumpuk (low latency)."""

    def __init__(self, source: str | int) -> None:
        self.source = source
        self.cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG) if isinstance(source, str) else cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame = None
        self._ok = False
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> "LatestFrameReader":
        if not self.cap.isOpened():
            raise RuntimeError(f"Gagal membuka stream: {self.source}")
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stopped:
            ok, frame = self.cap.read()
            with self._lock:
                self._ok = ok
                if ok:
                    self._frame = frame
            if not ok:
                time.sleep(0.05)

    def read(self):
        with self._lock:
            if not self._ok or self._frame is None:
                return False, None
            return True, self._frame.copy()

    def stop(self) -> None:
        self._stopped = True
        self._thread.join(timeout=1.0)
        self.cap.release()


class BeepPlayer:
    """Putar suara bip atau file MP3/WAV kustom untuk masker dan helm (non-blocking & antre)."""

    def __init__(
        self,
        enabled: bool,
        cooldown: float = 3.0,
        mask_sound: str | None = None,
        helmet_sound: str | None = None,
    ) -> None:
        self.enabled = enabled or bool(mask_sound or helmet_sound)
        self.cooldown = cooldown
        self._last_played: dict[str, float] = {}
        self._sounds: dict[str, Path] = {}
        self._player_cmd = self._detect_player()
        self._queue: queue.Queue[Path] = queue.Queue(maxsize=4)

        if self.enabled and self._player_cmd:
            tmp_dir = Path(tempfile.gettempdir()) / "cctv_beeps"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            if mask_sound and Path(mask_sound).is_file():
                self._sounds["mask"] = Path(mask_sound)
            else:
                self._sounds["mask"] = self._ensure_wav(tmp_dir / "beep_mask.wav", [(880.0, 0.14)])

            if helmet_sound and Path(helmet_sound).is_file():
                self._sounds["helmet"] = Path(helmet_sound)
            else:
                self._sounds["helmet"] = self._ensure_wav(
                    tmp_dir / "beep_helmet.wav",
                    [(1320.0, 0.09), (0.0, 0.06), (1320.0, 0.09)],
                )

            threading.Thread(target=self._worker, daemon=True).start()

    @staticmethod
    def _detect_player() -> list[str] | None:
        if afplay := shutil.which("afplay"):
            return [afplay]
        if ffplay := shutil.which("ffplay"):
            return [ffplay, "-nodisp", "-autoexit", "-loglevel", "quiet"]
        if mpg123 := shutil.which("mpg123"):
            return [mpg123, "-q"]
        return None

    def _worker(self) -> None:
        while True:
            audio_path = self._queue.get()
            try:
                if self._player_cmd:
                    subprocess.run(
                        [*self._player_cmd, str(audio_path)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
            finally:
                self._queue.task_done()

    @staticmethod
    def _ensure_wav(path: Path, segments: list[tuple[float, float]], sample_rate: int = 22050) -> Path:
        if path.is_file():
            return path
        frames = bytearray()
        amp = 14000
        for freq, dur in segments:
            n_samples = int(sample_rate * dur)
            for i in range(n_samples):
                if freq <= 0:
                    val = 0
                else:
                    fade = min(1.0, i / 150.0, (n_samples - 1 - i) / 150.0)
                    val = int(amp * fade * math.sin(2.0 * math.pi * freq * i / sample_rate))
                frames.extend(struct.pack("<h", val))
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(bytes(frames))
        return path

    def play(self, kind: str) -> None:
        if not self.enabled or not self._player_cmd:
            return
        audio = self._sounds.get(kind)
        if not audio:
            return
        now = time.monotonic()
        if (now - self._last_played.get(kind, 0.0)) < self.cooldown:
            return
        self._last_played[kind] = now
        try:
            self._queue.put_nowait(audio)
        except queue.Full:
            pass


def resolve_device(requested: str | None) -> str:
    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


POSITIVE_LABELS = {"helmet", "With Helmet", "mask", "Bermasker"}


def _pick_top_detection(res):
    """Ambil 1 deteksi terbaik; prioritaskan label positif (helmet/mask) jika sama-sama terdeteksi."""
    if res.boxes is None or len(res.boxes) == 0:
        return None
    confs = res.boxes.conf.tolist()
    clss = res.boxes.cls.tolist()
    xyxys = res.boxes.xyxy.tolist()

    pos_indices = [i for i, c in enumerate(clss) if res.names[int(c)] in POSITIVE_LABELS]
    pool = pos_indices if pos_indices else list(range(len(confs)))
    best_idx = max(pool, key=lambda i: confs[i])
    box = [int(v) for v in xyxys[best_idx]]
    label = res.names[int(clss[best_idx])]
    return box, label, confs[best_idx]


def _draw_box_label(annotated, box: list[int], label: str, conf: float) -> None:
    gx1, gy1, gx2, gy2 = box
    is_violation = (
        label == "face"
        or label.startswith("no_")
        or label.startswith("Tidak_")
        or label.startswith("Without ")
    )
    color = (0, 0, 255) if is_violation else (0, 255, 0)
    cv2.rectangle(annotated, (gx1, gy1), (gx2, gy2), color, 2)
    cv2.putText(
        annotated,
        f"{label} {conf:.2f}",
        (gx1, max(16, gy1 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
    )


class LabelSmoother:
    """Stabilkan label antar-frame agar tulisan tidak berkedip."""

    def __init__(self, window: int = 5) -> None:
        self.window = max(1, window)
        self._history: dict[tuple[int, str], deque[str | None]] = {}

    def update(self, slot: int, kind: str, label: str | None) -> str | None:
        if self.window <= 1:
            return label
        key = (slot, kind)
        buf = self._history.setdefault(key, deque(maxlen=self.window))
        buf.append(label)
        valid = [x for x in buf if x is not None]
        if not valid:
            return None
        top_label, top_count = Counter(valid).most_common(1)[0]
        min_hits = (self.window + 1) // 2
        return top_label if top_count >= min_hits else None


def detect_two_stage_boxes(
    frame,
    person_model: YOLO,
    ppe_model: YOLO,
    mask_model: YOLO | None,
    ppe_classes: list[int] | None,
    smoother: LabelSmoother,
    person_conf: float,
    helmet_conf: float,
    mask_conf: float,
    imgsz: int,
    device: str,
) -> tuple[list[tuple[list[int], str, float | None]], Counter[str]]:
    """Tahap 1: deteksi person; Tahap 2: crop area kepala/atas untuk cek masker & helm."""
    h, w = frame.shape[:2]
    counts: Counter[str] = Counter()
    detections: list[tuple[list[int], str, float | None]] = []

    p_results = person_model.predict(
        frame,
        conf=person_conf,
        imgsz=imgsz,
        classes=[0],
        device=device,
        verbose=False,
    )
    boxes = p_results[0].boxes
    if boxes is None or len(boxes) == 0:
        return detections, counts

    sorted_boxes = sorted(boxes.xyxy.tolist(), key=lambda b: (b[0] + b[2]) / 2.0)

    for slot, box in enumerate(sorted_boxes):
        x1, y1, x2, y2 = [int(v) for v in box]
        counts["person"] += 1
        detections.append(([x1, y1, x2, y2], "person", None))

        # Fokus ke area kepala/atas tubuh dengan padding lebih lega agar helm jarak 1m tidak terlalu mepet tepi crop
        pad_x = max(16, int((x2 - x1) * 0.20))
        pad_y = max(16, int((y2 - y1) * 0.15))
        head_ratio = 0.75 if y2 >= h - 15 else 0.50
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y1 + int((y2 - y1) * head_ratio))
        if (cx2 - cx1) < 20 or (cy2 - cy1) < 20:
            continue

        crop = frame[cy1:cy2, cx1:cx2]
        ppe_res = ppe_model.predict(
            crop,
            conf=helmet_conf,
            imgsz=480,
            classes=ppe_classes,
            device=device,
            verbose=False,
        )[0]
        top_ppe = _pick_top_detection(ppe_res)
        # Jika jarak dekat (~1m), helm di crop terlalu besar/out-of-scale; cek juga full frame
        if (not top_ppe or top_ppe[1] not in POSITIVE_LABELS) and (y2 - y1) >= h * 0.60:
            full_ppe_res = ppe_model.predict(
                frame,
                conf=helmet_conf,
                imgsz=imgsz,
                classes=ppe_classes,
                device=device,
                verbose=False,
            )[0]
            full_top = _pick_top_detection(full_ppe_res)
            if full_top and full_top[1] in POSITIVE_LABELS:
                top_ppe = full_top
                offset_ppe = (0, 0)
            else:
                offset_ppe = (cx1, cy1)
        else:
            offset_ppe = (cx1, cy1)

        stable_ppe = smoother.update(slot, "helmet", top_ppe[1] if top_ppe else None)
        if stable_ppe and top_ppe and top_ppe[1] == stable_ppe:
            bx1, by1, bx2, by2 = top_ppe[0]
            ox, oy = offset_ppe
            counts[stable_ppe] += 1
            detections.append(([ox + bx1, oy + by1, ox + bx2, oy + by2], stable_ppe, top_ppe[2]))

        if mask_model is not None:
            mask_res = mask_model.predict(
                crop,
                conf=mask_conf,
                imgsz=320,
                device=device,
                verbose=False,
            )[0]
            top_mask = _pick_top_detection(mask_res)
            stable_mask = smoother.update(slot, "mask", top_mask[1] if top_mask else None)
            if stable_mask and top_mask and top_mask[1] == stable_mask:
                bx1, by1, bx2, by2 = top_mask[0]
                counts[stable_mask] += 1
                detections.append(([cx1 + bx1, cy1 + by1, cx1 + bx2, cy1 + by2], stable_mask, top_mask[2]))

    return detections, counts


def draw_two_stage_overlay(frame, detections: list[tuple[list[int], str, float | None]]):
    annotated = frame.copy()
    for box, label, conf in detections:
        if label == "person" or conf is None:
            x1, y1, x2, y2 = box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 180, 0), 2)
        else:
            _draw_box_label(annotated, box, label, conf)
    return annotated


def run_two_stage(
    frame,
    person_model: YOLO,
    ppe_model: YOLO,
    mask_model: YOLO | None,
    ppe_classes: list[int] | None,
    smoother: LabelSmoother,
    person_conf: float,
    helmet_conf: float,
    mask_conf: float,
    imgsz: int,
    device: str,
) -> tuple:
    detections, counts = detect_two_stage_boxes(
        frame,
        person_model,
        ppe_model,
        mask_model,
        ppe_classes,
        smoother,
        person_conf,
        helmet_conf,
        mask_conf,
        imgsz,
        device,
    )
    annotated = draw_two_stage_overlay(frame, detections)
    total_hits = sum(v for k, v in counts.items() if k != "person")
    return annotated, counts, total_hits


def main() -> int:
    default_mode = "mask-helmet" if DEFAULT_PPE_MODEL.is_file() else "person"

    parser = argparse.ArgumentParser(description="Deteksi YOLO real-time (masker/helm atau orang) dari RTSP CCTV")
    parser.add_argument("--cam", choices=tuple(CAMERA_PRESETS), default="24", help="Preset kamera (default: 24)")
    parser.add_argument("--url", help="URL rtsp:// lengkap atau '0' untuk webcam")
    parser.add_argument(
        "--mode",
        choices=("mask-helmet", "two-stage", "person"),
        default=default_mode,
        help=f"Mode deteksi (default: {default_mode})",
    )
    parser.add_argument("--model", help="Override path model YOLO (.pt / .onnx)")
    parser.add_argument("--conf", type=float, default=0.50, help="Confidence threshold person/umum (default: 0.50)")
    parser.add_argument("--helmet-conf", type=float, default=0.40, help="Confidence threshold helm (default: 0.40)")
    parser.add_argument("--mask-conf", type=float, default=0.50, help="Confidence threshold masker (default: 0.50)")
    parser.add_argument("--smooth", type=int, default=5, help="Jendela stabilisasi label (frame, default: 5)")
    parser.add_argument("--beep", action="store_true", help="Bunyikan suara bip berbeda saat masker/helm terdeteksi")
    parser.add_argument("--mask-sound", help="File audio kustom (.mp3/.wav) saat masker terdeteksi")
    parser.add_argument("--helmet-sound", help="File audio kustom (.mp3/.wav) saat helm terdeteksi")
    parser.add_argument("--beep-cooldown", type=float, default=3.0, help="Jeda minimal antar-suara (detik, default: 3.0)")
    parser.add_argument("--imgsz", type=int, default=640, help="Ukuran input YOLO (default: 640)")
    parser.add_argument("--device", help="Device inference (mps, cpu, cuda). Default: auto")
    parser.add_argument("--all-classes", action="store_true", help="Tampilkan semua kelas yang ada di model")
    parser.add_argument("--save-dir", help="Simpan snapshot saat ada deteksi ke folder ini")
    parser.add_argument("--cooldown", type=float, default=10.0, help="Jeda simpan snapshot (detik, default: 10)")
    args = parser.parse_args()

    if args.url == "0":
        source: str | int = 0
    elif args.url:
        source = args.url
    else:
        source = CAMERA_PRESETS[args.cam]

    if args.model:
        model_path = args.model
    elif args.mode == "two-stage":
        if DEFAULT_HELMET_MODEL.is_file():
            model_path = str(DEFAULT_HELMET_MODEL)
        elif DEFAULT_PPE_MODEL.is_file():
            model_path = str(DEFAULT_PPE_MODEL)
        else:
            raise FileNotFoundError("Model helm/PPE tidak ditemukan di folder models/.")
    elif args.mode == "mask-helmet":
        if not DEFAULT_PPE_MODEL.is_file():
            raise FileNotFoundError(
                f"Model PPE tidak ditemukan di {DEFAULT_PPE_MODEL}. "
                "Jalankan download model atau gunakan --mode person."
            )
        model_path = str(DEFAULT_PPE_MODEL)
    else:
        model_path = "yolo11n.pt"

    mask_model = YOLO(str(DEFAULT_MASK_MODEL)) if (args.mode == "two-stage" and DEFAULT_MASK_MODEL.is_file()) else None

    if args.all_classes:
        classes = None
    elif args.mode == "two-stage" and not args.model:
        if model_path == str(DEFAULT_HELMET_MODEL):
            classes = None
        else:
            classes = HELMET_ONLY_CLASSES if mask_model is not None else MASK_HELMET_CLASSES
    elif args.mode == "mask-helmet" and not args.model:
        classes = MASK_HELMET_CLASSES
    elif args.mode == "person" and not args.model:
        classes = [0]
    else:
        classes = None

    device = resolve_device(args.device)
    print(f"Mode: {args.mode} | Model: {model_path} | Device: {device}")
    model = YOLO(model_path)
    person_model = YOLO("yolo11n.pt") if args.mode == "two-stage" else None
    smoother = LabelSmoother(args.smooth)
    beeper = BeepPlayer(args.beep, args.beep_cooldown, args.mask_sound, args.helmet_sound)

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Menghubungkan ke stream: {source}")
    reader = LatestFrameReader(source).start()

    last_saved = 0.0
    prev_time = time.monotonic()
    window_name = f"AI CCTV ({args.mode}) - tekan 'q' untuk keluar"

    try:
        while True:
            ok, frame = reader.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue

            if args.mode == "two-stage" and person_model is not None:
                annotated, counts, num_boxes = run_two_stage(
                    frame,
                    person_model,
                    model,
                    mask_model,
                    classes,
                    smoother,
                    args.conf,
                    args.helmet_conf,
                    args.mask_conf,
                    args.imgsz,
                    device,
                )
            else:
                results = model.predict(
                    frame,
                    conf=args.conf,
                    imgsz=args.imgsz,
                    classes=classes,
                    device=device,
                    verbose=False,
                )
                result = results[0]
                annotated = result.plot()
                counts = Counter(result.names[int(cls_id)] for cls_id in result.boxes.cls.tolist())
                num_boxes = len(result.boxes)
            now = time.monotonic()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            summary = " | ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
            hud = f"FPS: {fps:.1f}" + (f" | {summary}" if summary else "")
            cv2.putText(
                annotated,
                hud,
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            if counts.get("Bermasker", 0) > 0 or counts.get("mask", 0) > 0:
                beeper.play("mask")
            if counts.get("helmet", 0) > 0 or counts.get("With Helmet", 0) > 0:
                beeper.play("helmet")

            if save_dir and num_boxes > 0 and (time.time() - last_saved) >= args.cooldown:
                ts = time.strftime("%Y%m%d_%H%M%S")
                out_path = save_dir / f"detect_{ts}.jpg"
                cv2.imwrite(str(out_path), annotated)
                last_saved = time.time()
                print(f"Snapshot tersimpan: {out_path} ({summary})")

            cv2.imshow(window_name, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
