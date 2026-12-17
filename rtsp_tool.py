#!/usr/bin/env python3
"""
rtsp_tool.py - Uji coba koneksi RTSP dan viewer 1 kamera menggunakan ffplay/ffprobe.

Contoh pemakaian:
  python3 rtsp_tool.py probe 192.168.30.24
  python3 rtsp_tool.py probe 192.168.30.24 --user admin --password rahasia
  python3 rtsp_tool.py view rtsp://admin:rahasia@192.168.30.24:554/h264_stream
  python3 rtsp_tool.py view 192.168.30.24 --path /h264_stream --user admin --password rahasia
"""

import argparse
import base64
import getpass
import hashlib
import os
import shutil
import socket
import subprocess
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit
from xml.sax.saxutils import escape as xml_escape

DEFAULT_PATHS = [
    "/h264_stream",
    "/live/ch0",
    "/live/ch1",
    "/stream1",
    "/stream2",
    "/ch0_0.h264",
    "/ch0_1.h264",
    "/Streaming/Channels/101",
    "/11",
    "/12",
    "/",
]


def load_local_env() -> None:
    """Muat .env di folder script jika ada (tanpa butuh python-dotenv)."""
    env_file = Path(__file__).resolve().parent / ".env"
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def check_tcp_port(host: str, port: int, timeout: float = 2.5) -> tuple[bool, str]:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, "terbuka"
    except TimeoutError:
        return False, "timeout (kamera tidak merespons / sinyal lemah)"
    except ConnectionRefusedError:
        return False, "connection refused (port tertutup di kamera)"
    except OSError as exc:
        return False, str(exc)


def rtsp_describe_status(host: str, port: int, path: str, timeout: float = 3.0) -> str:
    """Kirim RTSP DESCRIBE tanpa kredensial untuk melihat kode respons server."""
    url = f"rtsp://{host}:{port}{path}"
    req = (
        f"DESCRIBE {url} RTSP/1.0\r\n"
        f"CSeq: 1\r\n"
        f"Accept: application/sdp\r\n"
        f"User-Agent: rtsp-tool/1.0\r\n\r\n"
    ).encode("ascii")
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.sendall(req)
            resp = sock.recv(2048).decode("utf-8", errors="replace")
        first_line = resp.splitlines()[0].strip() if resp else "(tanpa respons)"
        return first_line
    except OSError as exc:
        return f"error: {exc}"


def build_rtsp_url(
    host: str,
    port: int,
    path: str,
    user: str | None,
    password: str | None,
) -> str:
    if not path.startswith("/"):
        path = "/" + path
    if user:
        u = quote(user, safe="")
        p = quote(password or "", safe="")
        return f"rtsp://{u}:{p}@{host}:{port}{path}"
    return f"rtsp://{host}:{port}{path}"


def inject_rtsp_credentials(rtsp_url: str, user: str | None, password: str | None) -> str:
    """Sisipkan user/password ke URL rtsp:// jika belum ada kredensial di URL."""
    if not user:
        return rtsp_url
    parts = urlsplit(rtsp_url)
    if "@" in parts.netloc:
        return rtsp_url
    u = quote(user, safe="")
    p = quote(password or "", safe="")
    return urlunsplit((parts.scheme, f"{u}:{p}@{parts.netloc}", parts.path, parts.query, parts.fragment))


def resolve_credentials(args: argparse.Namespace, host_label: str) -> tuple[str | None, str | None]:
    user = args.user or os.environ.get("RTSP_USER")
    password = args.password if args.password is not None else os.environ.get("RTSP_PASSWORD")
    if user and password is None and sys.stdin.isatty():
        password = getpass.getpass(f"Password untuk {user}@{host_label}: ")
    return user, password


def _local_name(tag: str) -> str:
    return tag.split("}", 1)[-1]


def build_wsse_header(user: str, password: str) -> str:
    nonce = os.urandom(16)
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    digest = base64.b64encode(
        hashlib.sha1(nonce + created.encode("utf-8") + password.encode("utf-8")).digest()
    ).decode("ascii")
    nonce_b64 = base64.b64encode(nonce).decode("ascii")
    return (
        '<s:Header>'
        '<Security s:mustUnderstand="1" '
        'xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd">'
        '<UsernameToken>'
        f'<Username>{xml_escape(user)}</Username>'
        '<Password Type="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest">'
        f'{digest}</Password>'
        '<Nonce EncodingType="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary">'
        f'{nonce_b64}</Nonce>'
        '<Created xmlns="http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd">'
        f'{created}</Created>'
        '</UsernameToken>'
        '</Security>'
        '</s:Header>'
    )


def onvif_soap_call(
    url: str,
    body_xml: str,
    user: str | None = None,
    password: str | None = None,
    timeout: float = 5.0,
) -> tuple[int, str]:
    header = build_wsse_header(user, password or "") if user else ""
    envelope = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
        f'{header}'
        f'<s:Body>{body_xml}</s:Body>'
        '</s:Envelope>'
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=envelope,
        headers={"Content-Type": "application/soap+xml; charset=utf-8"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def extract_soap_fault(xml_text: str) -> str | None:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    for elem in root.iter():
        if _local_name(elem.tag) == "Fault":
            reasons = [
                sub.text.strip()
                for sub in elem.iter()
                if _local_name(sub.tag) in ("Text", "Reason", "faultstring") and sub.text and sub.text.strip()
            ]
            return reasons[0] if reasons else "SOAP Fault"
    return None


def get_onvif_media_url(host: str, port: int, user: str | None, password: str | None) -> str:
    device_url = f"http://{host}:{port}/onvif/device_service"
    fallback = f"http://{host}:{port}/onvif/media_service"
    body = (
        '<GetCapabilities xmlns="http://www.onvif.org/ver10/device/wsdl">'
        '<Category>Media</Category>'
        '</GetCapabilities>'
    )
    try:
        status, resp = onvif_soap_call(device_url, body, user, password)
    except OSError:
        return fallback
    if status != 200 or extract_soap_fault(resp):
        return fallback
    try:
        root = ET.fromstring(resp)
    except ET.ParseError:
        return fallback
    in_media = False
    for elem in root.iter():
        name = _local_name(elem.tag)
        if name == "Media":
            in_media = True
        elif in_media and name == "XAddr" and elem.text and elem.text.strip():
            xaddr = elem.text.strip()
            parsed = urlsplit(xaddr)
            if not parsed.netloc:
                return urlunsplit((parsed.scheme or "http", f"{host}:{port}", parsed.path, parsed.query, parsed.fragment))
            return xaddr
    return fallback


def get_onvif_profiles(media_url: str, user: str | None, password: str | None) -> tuple[list[tuple[str, str]], str | None]:
    body = '<GetProfiles xmlns="http://www.onvif.org/ver10/media/wsdl"/>'
    status, resp = onvif_soap_call(media_url, body, user, password)
    fault = extract_soap_fault(resp)
    if status != 200 or fault:
        return [], fault or f"HTTP {status}"
    try:
        root = ET.fromstring(resp)
    except ET.ParseError as exc:
        return [], f"XML tidak valid: {exc}"

    profiles: list[tuple[str, str]] = []
    for elem in root.iter():
        if _local_name(elem.tag) == "Profiles":
            token = elem.attrib.get("token", "")
            name = ""
            for child in elem:
                if _local_name(child.tag) == "Name" and child.text:
                    name = child.text.strip()
                    break
            if token:
                profiles.append((token, name or token))
    return profiles, None


def get_onvif_stream_uri(
    media_url: str,
    profile_token: str,
    user: str | None,
    password: str | None,
) -> tuple[str | None, str | None]:
    body = (
        '<GetStreamUri xmlns="http://www.onvif.org/ver10/media/wsdl">'
        '<StreamSetup>'
        '<Stream xmlns="http://www.onvif.org/ver10/schema">RTP-Unicast</Stream>'
        '<Transport xmlns="http://www.onvif.org/ver10/schema">'
        '<Protocol>RTSP</Protocol>'
        '</Transport>'
        '</StreamSetup>'
        f'<ProfileToken>{xml_escape(profile_token)}</ProfileToken>'
        '</GetStreamUri>'
    )
    status, resp = onvif_soap_call(media_url, body, user, password)
    fault = extract_soap_fault(resp)
    if status != 200 or fault:
        return None, fault or f"HTTP {status}"
    try:
        root = ET.fromstring(resp)
    except ET.ParseError as exc:
        return None, f"XML tidak valid: {exc}"
    for elem in root.iter():
        if _local_name(elem.tag) == "Uri" and elem.text and elem.text.strip():
            return elem.text.strip(), None
    return None, "Uri tidak ditemukan di respons ONVIF"


def probe_with_ffprobe(url: str, timeout_sec: int = 5) -> tuple[bool, str]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False, "ffprobe tidak ditemukan"
    cmd = [
        ffprobe,
        "-v", "error",
        "-rtsp_transport", "tcp",
        "-show_entries", "stream=codec_type,codec_name,width,height",
        "-of", "default=noprint_wrappers=1",
        url,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        return False, "timeout saat membaca stream"
    if res.returncode == 0 and res.stdout.strip():
        return True, res.stdout.strip().replace("\n", ", ")
    err = (res.stderr or "").strip().splitlines()
    return False, err[-1] if err else f"exit code {res.returncode}"


def cmd_probe(args: argparse.Namespace) -> int:
    ok, msg = check_tcp_port(args.host, args.port)
    print(f"[TCP {args.host}:{args.port}] {msg}")
    if not ok:
        return 1

    paths = [args.path] if args.path else DEFAULT_PATHS
    user, password = resolve_credentials(args, args.host)

    print("\nMenguji kandidat path RTSP:")
    found_urls: list[str] = []
    for p in paths:
        status = rtsp_describe_status(args.host, args.port, p)
        print(f"  {p:<26} -> {status}")
        if "200" in status or ("401" in status and user):
            url = build_rtsp_url(args.host, args.port, p, user, password)
            ok_ff, info = probe_with_ffprobe(url)
            tag = "VALID" if ok_ff else "GAGAL"
            print(f"      ffprobe [{tag}]: {info}")
            if ok_ff:
                found_urls.append(url)

    if found_urls:
        print("\nURL siap pakai (tutup password jika dibagikan):")
        for u in found_urls:
            print(f"  {u}")
        return 0

    print("\nBelum ada stream valid yang terbuka.")
    if not user:
        print("Tips: jika status 401 Unauthorized, jalankan ulang dengan --user <user>.")
    return 1


def cmd_view(args: argparse.Namespace) -> int:
    ffplay = shutil.which("ffplay")
    if not ffplay:
        print("Error: ffplay tidak ditemukan. Install via: brew install ffmpeg", file=sys.stderr)
        return 1

    if args.target.startswith("rtsp://"):
        url = args.target
    else:
        user, password = resolve_credentials(args, args.target)
        url = build_rtsp_url(args.target, args.port, args.path or "/h264_stream", user, password)

    cmd = [
        ffplay,
        "-rtsp_transport", "tcp",
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-window_title", f"CCTV Viewer - {args.target}",
        url,
    ]
    print("Membuka viewer (tekan 'q' atau tutup jendela untuk keluar)...")
    try:
        return subprocess.run(cmd).returncode
    except KeyboardInterrupt:
        return 0


def cmd_onvif(args: argparse.Namespace) -> int:
    ok, msg = check_tcp_port(args.host, args.port)
    print(f"[TCP {args.host}:{args.port}] {msg}")
    if not ok:
        return 1

    user, password = resolve_credentials(args, args.host)
    media_url = args.media_url or get_onvif_media_url(args.host, args.port, user, password)
    print(f"[ONVIF Media] {media_url}")

    try:
        profiles, err = get_onvif_profiles(media_url, user, password)
    except OSError as exc:
        print(f"Error koneksi ONVIF: {exc}", file=sys.stderr)
        return 1

    if err:
        print(f"Gagal GetProfiles: {err}", file=sys.stderr)
        if "not authorized" in err.lower() or "401" in err:
            print("Tips: periksa --user / --password (atau RTSP_USER / RTSP_PASSWORD di .env).", file=sys.stderr)
        return 1

    if not profiles:
        print("Tidak ada profil ONVIF yang ditemukan.")
        return 1

    print(f"\nDitemukan {len(profiles)} profil:")
    valid_urls: list[str] = []
    for token, name in profiles:
        try:
            raw_uri, uri_err = get_onvif_stream_uri(media_url, token, user, password)
        except OSError as exc:
            print(f"  - {name} (token={token}): error {exc}")
            continue

        if uri_err or not raw_uri:
            print(f"  - {name} (token={token}): gagal GetStreamUri ({uri_err})")
            continue

        auth_uri = inject_rtsp_credentials(raw_uri, user, password)
        print(f"  - {name} (token={token}) -> {raw_uri}")
        if not args.no_probe:
            ok_ff, info = probe_with_ffprobe(auth_uri)
            tag = "VALID" if ok_ff else "GAGAL"
            print(f"      ffprobe [{tag}]: {info}")
            if ok_ff:
                valid_urls.append(auth_uri)
        else:
            valid_urls.append(auth_uri)

    if valid_urls:
        print("\nURL siap pakai (tutup password jika dibagikan):")
        for u in valid_urls:
            print(f"  {u}")
        return 0
    return 1


def main() -> int:
    load_local_env()
    parser = argparse.ArgumentParser(description="Uji coba RTSP & viewer 1 kamera")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_probe = sub.add_parser("probe", help="Cek port & uji path RTSP pada IP kamera")
    p_probe.add_argument("host", help="IP kamera, mis. 192.168.30.24")
    p_probe.add_argument("--port", type=int, default=554)
    p_probe.add_argument("--path", help="Uji satu path tertentu saja")
    p_probe.add_argument("--user", help="Username RTSP")
    p_probe.add_argument("--password", help="Password RTSP")
    p_probe.set_defaults(func=cmd_probe)

    p_view = sub.add_parser("view", help="Tampilkan 1 kamera lewat ffplay")
    p_view.add_argument("target", help="IP kamera atau URL rtsp:// lengkap")
    p_view.add_argument("--port", type=int, default=554)
    p_view.add_argument("--path", default="/h264_stream", help="Path RTSP (default: /h264_stream)")
    p_view.add_argument("--user", help="Username RTSP")
    p_view.add_argument("--password", help="Password RTSP")
    p_view.set_defaults(func=cmd_view)

    p_onvif = sub.add_parser("onvif", help="Ambil profil & URL RTSP resmi via ONVIF")
    p_onvif.add_argument("host", help="IP kamera, mis. 192.168.30.24")
    p_onvif.add_argument("--port", type=int, default=10000, help="Port ONVIF (default: 10000)")
    p_onvif.add_argument("--media-url", help="Override URL media_service ONVIF")
    p_onvif.add_argument("--user", help="Username ONVIF")
    p_onvif.add_argument("--password", help="Password ONVIF")
    p_onvif.add_argument("--no-probe", action="store_true", help="Lewati verifikasi ffprobe")
    p_onvif.set_defaults(func=cmd_onvif)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
