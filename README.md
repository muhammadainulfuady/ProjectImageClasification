# Klasifikasi Kerapian Sandal (Rapi vs Berantakan) — CRISP-DM & Ensemble Learning

Proyek **Pengolahan Sinyal Digital (PSD) — Teknik Informatika 2026** untuk mendeteksi kerapian sandal (**Rapi** vs **Berantakan**) secara otomatis menggunakan ekstraksi **12 fitur citra klasik** dan metode **Ensemble Learning (`Soft Voting: XGBoost + Random Forest + Extra Trees`)**.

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
│   ├── berantakan/                  # 104 citra sandal berantakan
│   └── rapi/                        # 105 citra sandal rapi
├── code/
│   ├── main.ipynb                   # Notebook utama end-to-end berbasis 6 fase CRISP-DM
│   └── rename_gambar.py             # Utilitas penamaan ulang dataset secara berurutan
├── hasil_ekstraksi/
│   ├── ekstraksi_fitur_image.csv    # Hasil ekstraksi 12 fitur dari 209 citra asli
│   ├── train_data.csv               # Data latih berstrata (80% — 167 citra)
│   └── test_data.csv                # Data uji berstrata (20% — 42 citra)
├── model/
│   └── model_sandal_ensemble.pkl    # 1 file Pipeline terpadu (StandardScaler + Ensemble + Metadata)
├── static/
│   └── style.css                    # Styling antarmuka web
├── templates/
│   └── index.html                   # Halaman utama aplikasi web (Live Stream & Upload)
├── app.py                           # Server Flask untuk deteksi realtime & unggah foto
├── realtime_cv2.py                  # Aplikasi kamera desktop berbasis OpenCV
└── README.md                        # Dokumentasi proyek
```

---

## 12 Fitur Citra yang Diekstrak

1. **Warna RGB (6 fitur)**: `mean_red`, `mean_green`, `mean_blue`, `std_red`, `std_green`, `std_blue`
2. **Tepi / Edge (2 fitur)**: `edge_laplacian_variance`, `edge_density` (Canny)
3. **Tekstur GLCM (4 fitur)**: `glcm_contrast`, `glcm_homogeneity`, `glcm_energy`, `glcm_correlation`

---

## Cara Menjalankan

1. **Aplikasi Web (Streaming Kamera HP / Webcam & Upload Foto)**:
   ```bash
   python app.py
   ```
   Buka `http://127.0.0.1:5000` pada browser.

2. **Aplikasi Kamera Desktop (OpenCV)**:
   ```bash
   python realtime_cv2.py
   ```

3. **Eksperimen & Dokumentasi CRISP-DM**:
   Buka file `code/main.ipynb` menggunakan VS Code atau Jupyter Notebook.
