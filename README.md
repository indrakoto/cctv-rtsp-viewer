# CCTV RTSP Viewer & Probe

Skrip Python ringan untuk menguji koneksi RTSP dan menampilkan stream 1 kamera CCTV menggunakan `ffprobe` / `ffplay` (dari paket `ffmpeg` Homebrew).

## Konteks Perangkat & Jaringan

Semua kamera sudah di-**static DHCP lease** di MikroTik (`dhcp-iot`, `192.168.30.0/24` / `bridge-vlan-iot`). MikroTik **tidak memblokir** trafik RTSP antarperangkat di subnet ini.

| IP | MAC Address | Hostname | Status Port & Temuan Terakhir |
|---|---|---|---|
| `192.168.30.14` | `9C:1C:37:09:ED:78` | `106135362` | Port `554` *Connection refused* (RTSP/ONVIF nonaktif di kamera) |
| `192.168.30.17` | `F4:B1:9C:FA:BB:18` | `106001639` | Port `554` *Connection refused* (RTSP/ONVIF nonaktif di kamera) |
| `192.168.30.24` | `C0:2E:DF:9E:8B:59` | `TUYA_IPC` | Port `554` **terbuka** (`nginx/1.17.8`), port `6668` (Tuya) terbuka, **ONVIF** aktif di `http://192.168.30.24:10000/onvif/device_service` |

### Catatan ONVIF `192.168.30.24`
- Probe WS-Discovery (`UDP 3702`) mengembalikan `XAddrs: http://192.168.30.24:10000/onvif/device_service` dan `Media XAddr: http://192.168.30.24:10000/onvif/media_service`.
- Semua kandidat path RTSP umum tanpa autentikasi mengembalikan `404 Not Found`.
- Uji `GetProfiles` ke ONVIF dengan `admin` / `admin` mengembalikan `Sender not Authorized` (jam UTC kamera sinkron, jadi masalahnya murni username/password ONVIF belum cocok).
- **Langkah lanjut:** atur/reset password ONVIF di aplikasi **Bardi Smart Home** (Settings → Onvif) untuk `.24`, lalu tambahkan query ONVIF (`GetStreamUri`) ke `rtsp_tool.py` agar URL RTSP resmi bisa diambil otomatis dari port `10000`.

## Cara Pakai `rtsp_tool.py`

Prasyarat: `python3` dan `ffmpeg` (`ffplay`, `ffprobe`) sudah terpasang.

```bash
# Ambil profil & URL RTSP resmi via ONVIF (port default 10000)
python3 rtsp_tool.py onvif 192.168.30.24 --user admin

# Uji port dan kandidat path RTSP
python3 rtsp_tool.py probe 192.168.30.24 --user admin

# Uji satu path tertentu
python3 rtsp_tool.py probe 192.168.30.24 --path /nama_path --user admin

# Buka viewer 1 kamera (tekan 'q' untuk keluar)
python3 rtsp_tool.py view 192.168.30.24 --path /nama_path --user admin
```

Opsional: buat file `.env` (jangan di-commit) berisi:

```env
RTSP_USER=admin
RTSP_PASSWORD=password_onvif_anda
```
