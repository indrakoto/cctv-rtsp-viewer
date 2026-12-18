# CCTV RTSP Viewer, ONVIF Probe & AI YOLO11

Kumpulan skrip Python untuk menemukan stream RTSP kamera CCTV (termasuk via ONVIF), menampilkan live video dengan `ffplay`, dan menjalankan deteksi objek real-time menggunakan OpenCV + YOLO11.

## Konteks Perangkat & Jaringan

Semua kamera menggunakan **static DHCP lease** di MikroTik (`dhcp-iot`, `192.168.30.0/24` / `bridge-vlan-iot`). MikroTik **tidak memblokir** trafik RTSP/ONVIF antarperangkat di subnet ini.

| IP | MAC Address | Hostname | RTSP & ONVIF | Path Stream Resmi |
|---|---|---|---|---|
| `192.168.30.14` | `9C:1C:37:09:ED:78` | `106135362` | RTSP `8554`, ONVIF `8000` (`http://192.168.30.14:8000/onvif/Media`) | `/Streaming/Channels/101` (Main), `/Streaming/Channels/102` (Sub `640x360` H.264) |
| `192.168.30.17` | `F4:B1:9C:FA:BB:18` | `106001639` | RTSP `8554`, ONVIF `8000` (butuh kredensial ONVIF) | `/Streaming/Channels/101` (`401 Unauthorized`) |
| `192.168.30.24` | `C0:2E:DF:9E:8B:59` | `TUYA_IPC` | RTSP `554`, ONVIF `10000` (`http://192.168.30.24:10000/onvif/media_service`) | `/V_ENC_000` (`2304x1296` HEVC), `/V_ENC_001` (`640x360` H.264) |

> **Catatan keamanan:** Jangan simpan username/password asli di file yang di-commit. Gunakan argumen CLI `--password` atau file `.env` lokal (sudah di-ignore di `.gitignore`).

## Daftar File

- `rtsp_tool.py` — Probe port & path RTSP (`probe`), ambil profil & URL RTSP resmi via ONVIF (`onvif`), serta buka viewer (`view`).
- `viewer.py` — Launcher sederhana untuk membuka live video CCTV lewat `ffplay` (low-delay RTSP TCP).
- `detect.py` — Deteksi objek real-time pada stream RTSP menggunakan OpenCV + YOLO (`two-stage` masker & helm, stabilisasi label, dan suara bip/MP3).
- `server.py` — Web Dashboard VMS Multi-Kamera (gaya Shinobi/ONVIF Manager) di `http://localhost:8090` dengan MJPEG stream, log snapshot, dan tambah kamera via ONVIF.
- `export_onnx.py` — Ekspor model YOLO `.pt` ke `.onnx` untuk deployment ringan di mini-PC / Docker.

## Prasyarat

- `python3` dan `ffmpeg` (`ffplay`, `ffprobe` via `brew install ffmpeg`) untuk `rtsp_tool.py` dan `viewer.py`.
- Virtual environment `.venv` dengan `opencv-python` dan `ultralytics` untuk `detect.py`:

```bash
python3 -m venv .venv
.venv/bin/pip install opencv-python ultralytics
```

## Cara Pakai

### 1. Ambil URL RTSP via ONVIF (`rtsp_tool.py`)

```bash
# Kamera .24 (ONVIF port 10000)
python3 rtsp_tool.py onvif 192.168.30.24 --user admin

# Kamera .14 (ONVIF port 8000)
python3 rtsp_tool.py onvif 192.168.30.14 --port 8000 --user admin

# Uji kandidat path RTSP manual
python3 rtsp_tool.py probe 192.168.30.17 --port 8554 --user admin
```

### 2. Tampilkan Live Video (`viewer.py`)

```bash
# Default: kamera .14 SubStream
python3 viewer.py

# Kamera .24 kualitas penuh atau SubStream
python3 viewer.py --url rtsp://admin:<password>@192.168.30.24/V_ENC_000
python3 viewer.py --url rtsp://admin:<password>@192.168.30.24/V_ENC_001

# Tanpa audio
python3 viewer.py --no-audio
```

### 3. Deteksi AI YOLO (`detect.py`)

Model deteksi masker & helm (`models/ppe_mask_helmet.pt`, berbasis `keremberke/yolov8s-protective-equipment-detection`) mendukung kelas `helmet`, `mask`, `no_helmet`, dan `no_mask`.

```bash
# Deteksi masker & helm real-time pada kamera .24 (default)
.venv/bin/python detect.py --cam 24

# Kamera .14
.venv/bin/python detect.py --cam 14

# Mode deteksi orang (YOLO11n COCO)
.venv/bin/python detect.py --cam 24 --mode person

# Simpan snapshot otomatis saat ada deteksi (jeda 10 detik)
.venv/bin/python detect.py --cam 24 --save-dir snapshots

# Pakai model kustom lain (.pt / .onnx)
.venv/bin/python detect.py --cam 24 --model path/to/model.onnx --all-classes

# Pakai suara rekaman MP3 sendiri untuk masker & helm
.venv/bin/python detect.py --cam 14 --mode two-stage --model models/helmet_11m.pt \
  --mask-sound sounds/masker.mp3 --helmet-sound sounds/helm.mp3
```

### 4. Web Dashboard VMS Multi-Kamera (`server.py`)

```bash
# Jalankan dashboard web VMS di port 8090
.venv/bin/python server.py

# Dengan suara MP3 kustom
.venv/bin/python server.py --mask-sound sounds/masker.mp3 --helmet-sound sounds/helm.mp3
```

Buka `http://localhost:8090` di browser untuk melihat grid kamera `.24` dan `.14`, log deteksi & snapshot, serta tambah kamera baru via RTSP atau Auto-ONVIF.

### 5. Ekspor Model ke ONNX (`export_onnx.py`)

```bash
.venv/bin/python export_onnx.py
```

### 6. Jalankan di Docker (Mini-PC)

1. Pastikan folder `models/` berisi model (`.pt` atau hasil ekspor `.onnx`) dan `cameras.json` sudah ada di folder proyek.
2. Build dan jalankan container:

```bash
docker compose up -d --build
```

3. Buka `http://<IP_MINI_PC>:8090` di browser.

*(Untuk suara ke speaker yang dicolok ke mini-PC, aktifkan bagian `devices: /dev/snd:/dev/snd` di `docker-compose.yml` dan arahkan `--mask-sound` / `--helmet-sound` ke file MP3 di folder `sounds/`.)*

Opsional: buat file `.env` (jangan di-commit) berisi:

```env
RTSP_USER=admin
RTSP_PASSWORD=password_onvif_anda
```
