# Suspicious Movement Detection with YOLO

Proyek ini mendeteksi gerakan mencurigakan dari kamera/video menggunakan:
- YOLO (deteksi manusia)
- ByteTrack (tracking ID objek)
- Analisis pola gerak sederhana (kecepatan tinggi, zig-zag, loitering di area terbatas)

## Fitur
- Deteksi dan tracking orang per frame
- Penilaian gerakan mencurigakan berdasarkan:
  - Kecepatan terlalu tinggi (indikasi lari)
  - Perubahan arah berulang (zig-zag)
  - Berdiam terlalu lama di area tertentu (loitering)
- Overlay visual + alasan kenapa objek ditandai
- Opsi simpan hasil video

## Instalasi
Gunakan Python **3.11** atau **3.12** (disarankan), lalu buat virtual environment.

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

Jika Python default Anda 3.14, instal Python 3.11 dulu lalu buat venv dari versi tersebut.

## Jalankan
```bash
.venv\\Scripts\\python main.py --config config.yaml
```

## Ubah Sumber Input
- Webcam: `source: 0`
- Video file: `source: path/to/video.mp4`

## Catatan Penting
- Ini baseline rule-based di atas YOLO + tracking.
- Python 3.14 saat ini sering bermasalah untuk paket visi komputer (khususnya OpenCV).
- Untuk akurasi produksi, biasanya perlu:
  - Kalibrasi threshold berdasarkan lokasi kamera
  - Data latih spesifik domain
  - Penambahan model action recognition (mis. SlowFast/TSM/3D CNN)
