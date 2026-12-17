#!/usr/bin/env python3
"""
detect.py - Deteksi objek real-time pada stream RTSP CCTV menggunakan OpenCV + YOLO11.

Contoh pemakaian:
  .venv/bin/python detect.py
  .venv/bin/python detect.py --cam 14
  .venv/bin/python detect.py --url rtsp://admin:admin@192.168.30.24/V_ENC_001
  .venv/bin/python detect.py --model path/to/mask_helmet.pt --all-classes
"""

import argparse
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
import torch
from ultralytics import YOLO

CAMERA_PRESETS = {
    "14": "rtsp://admin:admin@192.168.30.14:8554/Streaming/Channels/102",
    "24": "rtsp://admin:admin@192.168.30.24/V_ENC_001",
}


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


def resolve_device(requested: str | None) -> str:
    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> int:
    parser = argparse.ArgumentParser(description="Deteksi YOLO11 real-time dari RTSP CCTV")
    parser.add_argument("--cam", choices=tuple(CAMERA_PRESETS), default="24", help="Preset kamera (default: 24)")
    parser.add_argument("--url", help="URL rtsp:// lengkap atau '0' untuk webcam")
    parser.add_argument("--model", default="yolo11n.pt", help="Path model YOLO (.pt / .onnx), default: yolo11n.pt")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold (default: 0.4)")
    parser.add_argument("--imgsz", type=int, default=640, help="Ukuran input YOLO (default: 640)")
    parser.add_argument("--device", help="Device inference (mps, cpu, cuda). Default: auto")
    parser.add_argument("--all-classes", action="store_true", help="Deteksi semua kelas model (default: hanya person)")
    parser.add_argument("--save-dir", help="Simpan snapshot saat ada deteksi ke folder ini")
    parser.add_argument("--cooldown", type=float, default=10.0, help="Jeda simpan snapshot (detik, default: 10)")
    args = parser.parse_args()

    if args.url == "0":
        source: str | int = 0
    elif args.url:
        source = args.url
    else:
        source = CAMERA_PRESETS[args.cam]

    device = resolve_device(args.device)
    print(f"Memuat model {args.model} di device '{device}'...")
    model = YOLO(args.model)

    classes = None if args.all_classes else [0]  # 0 = 'person' di COCO
    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Menghubungkan ke stream: {source}")
    reader = LatestFrameReader(source).start()

    last_saved = 0.0
    prev_time = time.monotonic()
    window_name = "AI CCTV - YOLO11 (tekan 'q' untuk keluar)"

    try:
        while True:
            ok, frame = reader.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue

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

            now = time.monotonic()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(
                annotated,
                f"FPS: {fps:.1f}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            if save_dir and len(result.boxes) > 0 and (time.time() - last_saved) >= args.cooldown:
                ts = time.strftime("%Y%m%d_%H%M%S")
                out_path = save_dir / f"detect_{ts}.jpg"
                cv2.imwrite(str(out_path), annotated)
                last_saved = time.time()
                print(f"Snapshot tersimpan: {out_path}")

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
