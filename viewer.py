#!/usr/bin/env python3
"""
viewer.py - Launcher sederhana untuk menampilkan live video CCTV lewat ffplay.

Contoh pemakaian:
  python3 viewer.py
  python3 viewer.py --stream main
  python3 viewer.py --host 192.168.30.17 --port 8554 --user admin --password admin
  python3 viewer.py --url rtsp://admin:admin@192.168.30.14:8554/Streaming/Channels/102
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote


def load_local_env() -> None:
    """Muat .env di folder script jika ada."""
    env_file = Path(__file__).resolve().parent / ".env"
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def build_url(host: str, port: int, path: str, user: str, password: str) -> str:
    if not path.startswith("/"):
        path = "/" + path
    return f"rtsp://{quote(user, safe='')}:{quote(password, safe='')}@{host}:{port}{path}"


def main() -> int:
    load_local_env()

    parser = argparse.ArgumentParser(description="Tampilkan live video CCTV lewat ffplay")
    parser.add_argument("--url", help="URL rtsp:// lengkap (abaikan --host/--port/--stream)")
    parser.add_argument("--host", default=os.environ.get("CCTV_HOST", "192.168.30.14"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("CCTV_PORT", "8554")))
    parser.add_argument(
        "--stream",
        choices=("sub", "main"),
        default="sub",
        help="Pilih kualitas stream: sub (102, 640x360) atau main (101, HD). Default: sub",
    )
    parser.add_argument("--path", help="Override path RTSP (mis. /Streaming/Channels/102)")
    parser.add_argument("--user", default=os.environ.get("RTSP_USER", "admin"))
    parser.add_argument("--password", default=os.environ.get("RTSP_PASSWORD", "admin"))
    parser.add_argument("--no-audio", action="store_true", help="Matikan audio (-an)")
    args = parser.parse_args()

    ffplay = shutil.which("ffplay")
    if not ffplay:
        print("Error: ffplay tidak ditemukan. Install via: brew install ffmpeg", file=sys.stderr)
        return 1

    if args.url:
        rtsp_url = args.url
        title = "CCTV Viewer"
    else:
        default_path = "/Streaming/Channels/101" if args.stream == "main" else "/Streaming/Channels/102"
        path = args.path or default_path
        rtsp_url = build_url(args.host, args.port, path, args.user, args.password)
        title = f"CCTV {args.host} ({args.stream})"

    cmd = [
        ffplay,
        "-rtsp_transport", "tcp",
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-framedrop",
        "-window_title", title,
    ]
    if args.no_audio:
        cmd.append("-an")
    cmd.append(rtsp_url)

    print(f"Membuka {title} (tekan 'q' atau tutup jendela untuk keluar)...")
    try:
        return subprocess.run(cmd).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
