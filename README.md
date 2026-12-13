# Klasifikasi Kerapian Sandal (Rapi vs Berantakan) — CRISP-DM & Ensemble Learning

Proyek **Proyek Sains Data (PSD) — Teknik Informatika 2026** untuk mendeteksi kerapian sandal (**Rapi** vs **Berantakan**) secara otomatis menggunakan ekstraksi **18 fitur citra terstandarisasi** (warna RGB, tepi & kesejajaran orientasi sudut, multi-GLCM, serta cakupan spasial objek), aturan domain **Lantai Kosong = Rapi**, dan metode **Ensemble Learning (`Soft Voting`)**.

## Anggota Kelompok

| No | Nama Lengkap | NIM |
| :-: | :--- | :---: |
| 1 | **Muhammad Ainul Fuady** | `240411100009` |
| 2 | **Irwan Dwi Mukhlisin** | `240411100010` |
| 3 | **A. Fikri Mutawakkil** | `240411100105` |

---

## Struktur Direktori Proyek

```text
ProjectImageClasification/
├── code/
│   ├── main.ipynb                   # Notebook utama end-to-end berbasis 6 fase CRISP-DM
│   └── rename_gambar.py             # Utilitas penamaan ulang dataset secara berurutan
├── hasil_ekstraksi/
│   ├── ekstraksi_fitur_image.csv    # Hasil ekstraksi 18 fitur dari 403 citra asli
│   ├── train_data.csv               # Data latih berstrata (80% — 322 citra)
│   └── test_data.csv                # Data uji berstrata (20% — 81 citra)
├── model/
│   └── model_sandal_ensemble.pkl    # Pipeline model terpadu (~9,5 MB, sudah termasuk di repo)
├── static/
│   └── style.css                    # Styling antarmuka web
├── templates/
│   └── index.html                   # Halaman utama web (Kamera Browser, ESP32-CAM, Upload)
├── app.py                           # Server Flask (mendukung env PORT, default 5000 / Docker 8032)
├── Dockerfile                       # Build image Python 3.12 ringan (khusus runtime Flask)
├── docker-compose.yml               # Konfigurasi kontainer (Port 8032:8032)
├── .dockerignore                    # Pengecualian file non-runtime saat build image
├── requirements-docker.txt          # Dependensi ringan khusus runtime Docker (tanpa Jupyter Book)
├── requirements.txt                 # Daftar dependensi lengkap (Notebook & Jupyter Book)
├── _config.yml                      # Konfigurasi Jupyter Book (GitHub Pages)
├── _toc.yml                         # Daftar isi Jupyter Book
├── panduan_web.md                   # Panduan aplikasi web untuk dokumentasi Jupyter Book
└── README.md                        # Dokumentasi proyek
```

---

## Artefak Model & Dataset

- **Model Terlatih (`model/model_sandal_ensemble.pkl`)**: Berukuran ~9,5 MB dan **sudah disertakan langsung** di dalam repository ini (tidak perlu mengunduh file model tambahan saat deployment).
- **Dataset Hasil Ekstraksi (`hasil_ekstraksi/*.csv`)**: Berisi fitur terstandarisasi untuk eksperimen ulang di `code/main.ipynb`.

---

## Deployment Server Lab via Docker (Port `8032`)

Aplikasi ini siap dijalankan langsung di server Proxmox / Linux maupun komputer lokal menggunakan Docker dengan **1 port terbuka (`8032`)**:

1. **Clone repository dan masuk ke direktori proyek:**
   ```bash
   git clone https://github.com/muhammadainulfuady/ProjectImageClasification.git
   cd ProjectImageClasification
   ```

2. **Build dan jalankan aplikasi dengan 1 perintah:**
   ```bash
   docker compose up --build -d
   ```
   *(Atau tanpa `-d` untuk melihat log langsung di terminal: `docker compose up --build`)*

3. **Akses aplikasi web:**
   - Buka browser menuju `http://<IP-SERVER-LAB>:8032` (atau `http://localhost:8032` secara lokal).
   - Catatan kamera browser: mode **Kamera Browser** (`getUserMedia`) membutuhkan akses melalui **HTTPS** (misal reverse proxy / ngrok) atau `localhost`. Pada akses HTTP biasa, fitur **Unggah Foto / Galeri** dan **Kamera ESP32** tetap dapat digunakan normal.

4. **Menghentikan kontainer:**
   ```bash
   docker compose down
   ```

---

## Menjalankan Secara Lokal (Tanpa Docker)

1. **Instalasi Dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Jalankan Server Flask (default port `5000`, atau set `PORT=8032`):**
   ```bash
   python app.py
   ```
   Buka `http://127.0.0.1:5000` pada browser.

3. **Fitur Utama Web App:**
   - **Kamera Browser**: Streaming langsung kamera perangkat, dilengkapi tombol **Tangkap Gambar** dan **Kunci Otomatis 5 Detik** saat kamera stabil tidak bergerak.
   - **Kamera ESP32 (`ShoeSense-CAM`)**: Cari otomatis (`UDP 4210` / `http://192.168.4.1`), ambil foto + prediksi tanpa CORS, dan kontrol LED indikator ESP32.
   - **Kamera Server Lokal**: Mengakses webcam fisik komputer tempat Flask berjalan.
   - **Unggah Foto / Galeri**: Analisis foto dari penyimpanan perangkat.

4. **Eksperimen Notebook & Build Web Statis (Jupyter Book):**
   ```bash
   jupyter-book build .
   ```

---

## 18 Fitur Citra yang Diekstrak

1. **Warna RGB (6 fitur)**: `mean_red`, `mean_green`, `mean_blue`, `std_red`, `std_green`, `std_blue`
2. **Tepi & Kesejajaran Orientasi Sudut (5 fitur)**: `edge_laplacian_variance`, `edge_density`, `orient_entropy`, `orient_dominance`, `orient_top2_ratio`
3. **Tekstur Multi-Arah GLCM (4 fitur)**: `glcm_contrast`, `glcm_homogeneity`, `glcm_energy`, `glcm_correlation`
4. **Cakupan & Sebaran Spasial Objek (3 fitur)**: `obj_coverage`, `spatial_spread_x`, `spatial_spread_y` (dilengkapi detektor morfologi lantai kosong otomatis dianggap **Rapi**)
