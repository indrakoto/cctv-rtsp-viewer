#!/usr/bin/env python3
"""
export_onnx.py - Ekspor model YOLO (.pt) ke format ONNX (.onnx) agar ringan di mini-PC / Docker.

Contoh pemakaian:
  .venv/bin/python export_onnx.py
"""

from pathlib import Path
from ultralytics import YOLO

MODELS_TO_EXPORT = [
    ("yolo11n.pt", 640),
    ("models/helmet_11s.pt", 480),
    ("models/helmet_11m.pt", 480),
    ("models/helmet.pt", 480),
    ("models/face_mask.pt", 320),
]


def main() -> int:
    root = Path(__file__).resolve().parent
    for rel_path, imgsz in MODELS_TO_EXPORT:
        src = root / rel_path
        if not src.is_file():
            # yolo11n.pt bisa otomatis diunduh ultralytics jika belum ada di root
            if rel_path != "yolo11n.pt":
                print(f"[SKIP] {rel_path} tidak ditemukan.")
                continue
        dst = src.with_suffix(".onnx")
        if dst.is_file():
            print(f"[OK] {dst.name} sudah ada.")
            continue
        print(f"[EXPORT] {rel_path} (imgsz={imgsz}) -> {dst.name} ...")
        model = YOLO(str(src) if src.is_file() else rel_path)
        model.export(format="onnx", imgsz=imgsz, simplify=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
