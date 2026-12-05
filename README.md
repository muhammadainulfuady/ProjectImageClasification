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
image-detection/
├── data/
│   ├── berantakan/                  # 201 citra sandal berantakan
│   └── rapi/                        # 202 citra sandal rapi
├── code/
│   ├── main.ipynb                   # Notebook utama end-to-end berbasis 6 fase CRISP-DM
│   └── rename_gambar.py             # Utilitas penamaan ulang dataset secara berurutan
├── hasil_ekstraksi/
│   ├── ekstraksi_fitur_image.csv    # Hasil ekstraksi 18 fitur dari 403 citra asli
│   ├── train_data.csv               # Data latih berstrata (80% — 322 citra)
│   └── test_data.csv                # Data uji berstrata (20% — 81 citra)
├── model/
│   └── model_sandal_ensemble.pkl    # 1 file Pipeline terpadu (StandardScaler + Ensemble + Metadata)
├── static/
│   └── style.css                    # Styling antarmuka web
├── templates/
│   └── index.html                   # Halaman utama aplikasi web (Live Stream & Upload)
├── app.py                           # Server Flask untuk deteksi realtime & unggah foto
├── panduan_web.md                   # Panduan aplikasi web untuk dokumentasi Jupyter Book
├── requirements.txt                 # Daftar dependensi library Python proyek
├── _config.yml                      # Konfigurasi Jupyter Book (GitHub Pages)
├── _toc.yml                         # Daftar isi Jupyter Book
└── README.md                        # Dokumentasi proyek
```

---

## 18 Fitur Citra yang Diekstrak

1. **Warna RGB (6 fitur)**: `mean_red`, `mean_green`, `mean_blue`, `std_red`, `std_green`, `std_blue`
2. **Tepi & Kesejajaran Orientasi Sudut (5 fitur)**: `edge_laplacian_variance`, `edge_density`, `orient_entropy`, `orient_dominance`, `orient_top2_ratio`
3. **Tekstur Multi-Arah GLCM (4 fitur)**: `glcm_contrast`, `glcm_homogeneity`, `glcm_energy`, `glcm_correlation`
4. **Cakupan & Sebaran Spasial Objek (3 fitur)**: `obj_coverage`, `spatial_spread_x`, `spatial_spread_y` (dilengkapi detektor morfologi lantai kosong otomatis dianggap **Rapi**)

---

## Cara Menjalankan

1. **Instalasi Dependensi**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Aplikasi Web (Streaming Kamera HP / Webcam & Upload Foto)**:
   ```bash
   python app.py
   ```
   Buka `http://127.0.0.1:5000` pada browser.

3. **Eksperimen & Dokumentasi CRISP-DM**:
   Buka file `code/main.ipynb` menggunakan VS Code atau Jupyter Notebook.

4. **Build Web Statis (Jupyter Book)**:
   ```bash
   jb build .
   ```
