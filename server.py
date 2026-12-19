#!/usr/bin/env python3
"""
server.py - Web Dashboard VMS Multi-Kamera (gaya Shinobi/ONVIF Manager) + AI Masker & Helm.

Jalankan:
  .venv/bin/python server.py
  lalu buka http://localhost:8090
"""

import argparse
import json
import os
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0|analyzeduration;500000|probesize;500000",
)

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ultralytics import YOLO

import detect
import rtsp_tool

BASE_DIR = Path(__file__).resolve().parent
CAMERAS_FILE = BASE_DIR / "cameras.json"
SNAPSHOTS_DIR = BASE_DIR / "snapshots"
TEMPLATES_DIR = BASE_DIR / "templates"


def _make_placeholder_jpeg(text: str) -> bytes:
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[:] = (24, 26, 32)
    cv2.putText(img, text, (40, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180, 190, 210), 2)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return buf.tobytes() if ok else b""


OFFLINE_JPEG = _make_placeholder_jpeg("Menghubungkan ke kamera...")


class CameraConfig(BaseModel):
    id: str
    name: str
    rtsp_url: str
    enabled: bool = True


class AddCameraRequest(BaseModel):
    name: str
    rtsp_url: str | None = None
    onvif_host: str | None = None
    onvif_port: int = 8000
    user: str = "admin"
    password: str = "admin"


class CameraWorker:
    """Thread pekerja per kamera: baca RTSP, jalankan YOLO 2-tahap, hasilkan MJPEG + event."""

    def __init__(self, cfg: CameraConfig, manager: "VMSManager") -> None:
        self.cfg = cfg
        self.manager = manager
        self.latest_jpeg: bytes = OFFLINE_JPEG
        self.online: bool = False
        self.fps: float = 0.0
        self.counts: dict[str, int] = {}
        self.error: str = ""
        self._stop_event = threading.Event()
        self._smoother = detect.LabelSmoother(manager.smooth_window)
        self._last_snapshot = 0.0
        self._frame_lock = threading.Lock()
        self._latest_raw = None
        self._last_detections: list = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._ai_thread = threading.Thread(target=self._ai_loop, daemon=True)

    def start(self) -> None:
        if self.cfg.enabled:
            self._thread.start()
            self._ai_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._ai_thread.is_alive():
            self._ai_thread.join(timeout=2.0)

    def _ai_loop(self) -> None:
        """Jalankan AI di thread terpisah agar stream MJPEG tidak pernah menunggu infer_lock."""
        while not self._stop_event.is_set():
            with self._frame_lock:
                frame = None if self._latest_raw is None else self._latest_raw.copy()
            if frame is None or not self.online:
                time.sleep(0.05)
                continue

            with self.manager.infer_lock:
                detections, counts = detect.detect_two_stage_boxes(
                    frame,
                    self.manager.person_model,
                    self.manager.helmet_model,
                    self.manager.mask_model,
                    None,
                    self._smoother,
                    self.manager.person_conf,
                    self.manager.helmet_conf,
                    self.manager.mask_conf,
                    self.manager.imgsz,
                    self.manager.device,
                )

            with self._frame_lock:
                self._last_detections = detections
                self.counts = dict(counts)

            if any(k in detect.POSITIVE_LABELS for k in self.counts):
                annotated = detect.draw_two_stage_overlay(frame, detections)
                self._handle_alerts(annotated, self.counts)
            elif self.manager.audio_enabled:
                self._handle_alerts(frame, self.counts)

            time.sleep(max(0.05, self.manager.detect_interval))

    def _run(self) -> None:
        while not self._stop_event.is_set():
            reader = None
            try:
                self.error = ""
                reader = detect.LatestFrameReader(self.cfg.rtsp_url).start()
                prev_time = time.monotonic()
                empty_ticks = 0

                while not self._stop_event.is_set():
                    ok, frame = reader.read()
                    if not ok or frame is None:
                        empty_ticks += 1
                        if empty_ticks > 150:  # ~3 detik tanpa frame
                            self.online = False
                            self.error = "Stream terputus, mencoba sambung ulang..."
                            break
                        time.sleep(0.02)
                        continue

                    empty_ticks = 0
                    self.online = True

                    with self._frame_lock:
                        self._latest_raw = frame
                        detections = list(self._last_detections)
                        counts = dict(self.counts)

                    display = detect.draw_two_stage_overlay(frame, detections)

                    fps_now = time.monotonic()
                    self.fps = round(1.0 / max(fps_now - prev_time, 1e-6), 1)
                    prev_time = fps_now

                    summary = " | ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
                    hud = f"{self.cfg.name} | FPS: {self.fps:.1f}" + (f" | {summary}" if summary else "")
                    cv2.putText(display, hud, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    ok_jpg, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if ok_jpg:
                        self.latest_jpeg = buf.tobytes()

                    time.sleep(0.02)
            except Exception as exc:
                self.online = False
                self.error = str(exc)
                self.latest_jpeg = _make_placeholder_jpeg(f"{self.cfg.name}: Offline")
            finally:
                if reader is not None:
                    reader.stop()

            if not self._stop_event.is_set():
                time.sleep(3.0)

    def _handle_alerts(self, annotated, counts: dict[str, int]) -> None:
        has_mask = counts.get("Bermasker", 0) > 0 or counts.get("mask", 0) > 0
        has_helmet = counts.get("helmet", 0) > 0 or counts.get("With Helmet", 0) > 0
        alerts = {k: v for k, v in counts.items() if k in detect.POSITIVE_LABELS}

        if self.manager.audio_enabled:
            if has_mask:
                self.manager.beeper.play("mask")
            if has_helmet:
                self.manager.beeper.play("helmet")

        if alerts and (time.time() - self._last_snapshot) >= self.manager.snapshot_cooldown:
            self._last_snapshot = time.time()
            ts_file = time.strftime("%Y%m%d_%H%M%S")
            filename = f"{self.cfg.id}_{ts_file}.jpg"
            cv2.imwrite(str(SNAPSHOTS_DIR / filename), annotated)
            self.manager.events.appendleft(
                {
                    "id": uuid.uuid4().hex[:8],
                    "camera_id": self.cfg.id,
                    "camera_name": self.cfg.name,
                    "labels": alerts,
                    "time": time.strftime("%H:%M:%S"),
                    "snapshot_url": f"/snapshots/{filename}",
                }
            )


def _prefer_onnx(model_path: Path | str) -> str:
    """Gunakan .onnx otomatis jika file .onnx tersedia dan onnxruntime terpasang (mis. di Docker)."""
    p = Path(model_path)
    onnx_p = p.with_suffix(".onnx")
    if onnx_p.is_file():
        try:
            import onnxruntime  # noqa: F401
            return str(onnx_p)
        except ImportError:
            pass
    return str(model_path)


class VMSManager:
    def __init__(
        self,
        mask_sound: str | None = None,
        helmet_sound: str | None = None,
        audio_enabled: bool = True,
    ) -> None:
        SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
        self.device = detect.resolve_device(None)
        self.person_conf = app_args.person_conf if app_args else 0.55
        self.helmet_conf = app_args.helmet_conf if app_args else 0.60
        self.mask_conf = app_args.mask_conf if app_args else 0.55
        self.detect_interval = (
            app_args.detect_interval
            if (app_args and app_args.detect_interval is not None)
            else (0.25 if self.device == "cpu" else 0.0)
        )
        self.imgsz = (
            app_args.imgsz
            if (app_args and app_args.imgsz is not None)
            else (480 if self.device == "cpu" else 640)
        )
        self.smooth_window = 5
        self.snapshot_cooldown = 10.0
        self.audio_enabled = audio_enabled

        models_dir = BASE_DIR / "models"
        helmet_11m = models_dir / "helmet_11m.pt"
        helmet_11s = models_dir / "helmet_11s.pt"
        # Di CPU (mini-PC), prioritaskan helmet_11s (12 GFLOPs, jauh lebih akurat membedakan rambut vs helm)
        if self.device == "cpu":
            if helmet_11s.is_file() or (models_dir / "helmet_11s.onnx").is_file():
                helmet_path = helmet_11s
            elif detect.DEFAULT_HELMET_MODEL.is_file():
                helmet_path = detect.DEFAULT_HELMET_MODEL
            else:
                helmet_path = helmet_11m if helmet_11m.is_file() else detect.DEFAULT_PPE_MODEL
        else:
            helmet_path = helmet_11m if helmet_11m.is_file() else (
                helmet_11s if helmet_11s.is_file() else (
                    detect.DEFAULT_HELMET_MODEL if detect.DEFAULT_HELMET_MODEL.is_file() else detect.DEFAULT_PPE_MODEL
                )
            )

        person_candidate = models_dir / "yolo11n.pt" if (models_dir / "yolo11n.pt").is_file() or (models_dir / "yolo11n.onnx").is_file() else BASE_DIR / "yolo11n.pt"
        person_loaded = _prefer_onnx(person_candidate)
        helmet_loaded = _prefer_onnx(helmet_path)
        mask_loaded = _prefer_onnx(detect.DEFAULT_MASK_MODEL) if detect.DEFAULT_MASK_MODEL.is_file() else None
        print(
            f"[VMS] Device: {self.device} | Interval AI: {self.detect_interval}s | imgsz: {self.imgsz}\n"
            f"      person={Path(person_loaded).name}, helmet={Path(helmet_loaded).name}, "
            f"mask={Path(mask_loaded).name if mask_loaded else 'None'}"
        )
        self.person_model = YOLO(person_loaded, task="detect")
        self.helmet_model = YOLO(helmet_loaded, task="detect")
        self.mask_model = YOLO(mask_loaded, task="detect") if mask_loaded else None
        self.infer_lock = threading.Lock()
        self.beeper = detect.BeepPlayer(True, cooldown=3.0, mask_sound=mask_sound, helmet_sound=helmet_sound)
        self.events: deque[dict] = deque(maxlen=40)
        self.workers: dict[str, CameraWorker] = {}
        self._load_cameras()

    def _load_cameras(self) -> None:
        if not CAMERAS_FILE.is_file():
            user = os.environ.get("RTSP_USER", "admin")
            pw = os.environ.get("RTSP_PASSWORD", "admin")
            defaults = [
                {
                    "id": "cam24",
                    "name": "CCTV .24 (TUYA_IPC)",
                    "rtsp_url": f"rtsp://{user}:{pw}@192.168.30.24/V_ENC_001",
                    "enabled": True,
                },
                {
                    "id": "cam14",
                    "name": "CCTV .14",
                    "rtsp_url": f"rtsp://{user}:{pw}@192.168.30.14:8554/Streaming/Channels/102",
                    "enabled": True,
                },
            ]
            CAMERAS_FILE.write_text(json.dumps(defaults, indent=2), encoding="utf-8")

        raw = json.loads(CAMERAS_FILE.read_text(encoding="utf-8"))
        for item in raw:
            cfg = CameraConfig(**item)
            worker = CameraWorker(cfg, self)
            self.workers[cfg.id] = worker
            worker.start()

    def save_cameras(self) -> None:
        data = [w.cfg.model_dump() for w in self.workers.values()]
        CAMERAS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def add_camera(self, cfg: CameraConfig) -> None:
        if cfg.id in self.workers:
            self.workers[cfg.id].stop()
        worker = CameraWorker(cfg, self)
        self.workers[cfg.id] = worker
        self.save_cameras()
        worker.start()

    def toggle_camera(self, cam_id: str) -> bool:
        worker = self.workers.get(cam_id)
        if not worker:
            raise KeyError(cam_id)
        new_cfg = worker.cfg.model_copy(update={"enabled": not worker.cfg.enabled})
        worker.stop()
        new_worker = CameraWorker(new_cfg, self)
        self.workers[cam_id] = new_worker
        self.save_cameras()
        new_worker.start()
        return new_cfg.enabled

    def delete_camera(self, cam_id: str) -> None:
        worker = self.workers.pop(cam_id, None)
        if not worker:
            raise KeyError(cam_id)
        worker.stop()
        self.save_cameras()

    def shutdown(self) -> None:
        for w in self.workers.values():
            w.stop()


vms: VMSManager | None = None
app_args: argparse.Namespace | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global vms
    rtsp_tool.load_local_env()
    vms = VMSManager(
        mask_sound=app_args.mask_sound if app_args else None,
        helmet_sound=app_args.helmet_sound if app_args else None,
        audio_enabled=not (app_args.mute if app_args else False),
    )
    yield
    if vms:
        vms.shutdown()


app = FastAPI(title="AI CCTV VMS", lifespan=lifespan)
SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/snapshots", StaticFiles(directory=str(SNAPSHOTS_DIR)), name="snapshots")


@app.get("/", response_class=HTMLResponse)
def index():
    html_file = TEMPLATES_DIR / "index.html"
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/stream/{cam_id}")
def stream_camera(cam_id: str):
    if not vms or cam_id not in vms.workers:
        raise HTTPException(status_code=404, detail="Kamera tidak ditemukan")

    def generate():
        while True:
            worker = vms.workers.get(cam_id)
            if not worker:
                break
            jpg = worker.latest_jpeg if worker.cfg.enabled else _make_placeholder_jpeg(f"{worker.cfg.name} (Nonaktif)")
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
            time.sleep(0.03)

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/state")
def get_state():
    if not vms:
        return {"cameras": [], "events": [], "audio_enabled": False}
    cams = [
        {
            "id": w.cfg.id,
            "name": w.cfg.name,
            "enabled": w.cfg.enabled,
            "online": w.online,
            "fps": w.fps,
            "counts": w.counts,
            "error": w.error,
        }
        for w in vms.workers.values()
    ]
    return {
        "cameras": cams,
        "events": list(vms.events),
        "audio_enabled": vms.audio_enabled,
        "device": vms.device,
    }


@app.post("/api/audio/toggle")
def toggle_audio():
    if not vms:
        raise HTTPException(status_code=503)
    vms.audio_enabled = not vms.audio_enabled
    return {"audio_enabled": vms.audio_enabled}


@app.post("/api/cameras")
def add_camera(req: AddCameraRequest):
    if not vms:
        raise HTTPException(status_code=503)
    rtsp_url = req.rtsp_url
    if not rtsp_url and req.onvif_host:
        media_url = rtsp_tool.get_onvif_media_url(req.onvif_host, req.onvif_port, req.user, req.password)
        profiles, err = rtsp_tool.get_onvif_profiles(media_url, req.user, req.password)
        if err or not profiles:
            raise HTTPException(status_code=400, detail=f"ONVIF gagal: {err or 'profil kosong'}")
        # Pilih profil terakhir (biasanya SubStream yang ringan) jika ada >1
        token = profiles[-1][0]
        raw_uri, uri_err = rtsp_tool.get_onvif_stream_uri(media_url, token, req.user, req.password)
        if uri_err or not raw_uri:
            raise HTTPException(status_code=400, detail=f"GetStreamUri gagal: {uri_err}")
        rtsp_url = rtsp_tool.inject_rtsp_credentials(raw_uri, req.user, req.password)

    if not rtsp_url:
        raise HTTPException(status_code=400, detail="Isi rtsp_url atau onvif_host")

    cam_id = f"cam_{uuid.uuid4().hex[:6]}"
    vms.add_camera(CameraConfig(id=cam_id, name=req.name, rtsp_url=rtsp_url, enabled=True))
    return {"id": cam_id, "name": req.name}


@app.post("/api/cameras/{cam_id}/toggle")
def toggle_camera(cam_id: str):
    if not vms:
        raise HTTPException(status_code=503)
    try:
        enabled = vms.toggle_camera(cam_id)
        return {"id": cam_id, "enabled": enabled}
    except KeyError:
        raise HTTPException(status_code=404, detail="Kamera tidak ditemukan")


@app.delete("/api/cameras/{cam_id}")
def delete_camera(cam_id: str):
    if not vms:
        raise HTTPException(status_code=503)
    try:
        vms.delete_camera(cam_id)
        return {"deleted": cam_id}
    except KeyError:
        raise HTTPException(status_code=404, detail="Kamera tidak ditemukan")


def main() -> int:
    global app_args
    parser = argparse.ArgumentParser(description="AI CCTV VMS Dashboard")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--mask-sound", help="Path file MP3/WAV saat masker terdeteksi")
    parser.add_argument("--helmet-sound", help="Path file MP3/WAV saat helm terdeteksi")
    parser.add_argument("--mute", action="store_true", help="Mulai dengan suara nonaktif")
    parser.add_argument("--person-conf", type=float, default=0.55, help="Threshold deteksi orang (default: 0.55)")
    parser.add_argument("--helmet-conf", type=float, default=0.60, help="Threshold deteksi helm (default: 0.60)")
    parser.add_argument("--mask-conf", type=float, default=0.55, help="Threshold deteksi masker (default: 0.55)")
    parser.add_argument("--detect-interval", type=float, default=None, help="Jeda antar-deteksi AI per kamera (detik; default 0.25 CPU, 0.0 GPU)")
    parser.add_argument("--imgsz", type=int, default=None, help="Ukuran input YOLO (default: 480 CPU, 640 GPU)")
    app_args = parser.parse_args()

    uvicorn.run(app, host=app_args.host, port=app_args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
