# Panduan Aplikasi Web Deteksi Realtime (`app.py`)

Selain analisis *offline* di dalam notebook [Pipeline CRISP-DM](code/main.ipynb), model tunggal **`model/model_sandal_ensemble.pkl`** juga telah diintegrasikan ke dalam aplikasi web interaktif berbasis **Flask** (`app.py`).

## Fitur Utama Aplikasi Web

1. **Streaming Kamera Live (HP via IP Webcam / Webcam Laptop)**
   - **Zero-Lag 3-Thread Pipeline**: Proses pembacaan frame kamera, inferensi AI di latar belakang, dan pengiriman stream video MJPEG ke browser dipisahkan ke 3 *thread* agar video berjalan mulus (~30 FPS).
   - **Peredam Antar-Frame (*Temporal Smoothing*)**: Menggunakan rata-rata 4 pembacaan terakhir dan batas *hysteresis* `±2%` di sekitar *threshold* `53%` untuk mencegah label berkedip sesaat akibat guncangan tangan.
   - **Deteksi Otomatis IP Kamera HP (`/detect_ip_cam`)**: Memindai jaringan Wi-Fi atau Hotspot aktif secara paralel untuk mengisi alamat IP Webcam (`:8080`) atau DroidCam (`:4747`) otomatis.

2. **Aturan Domain: Lantai Kosong = Rapi**
   - Sebelum diklasifikasikan oleh model Ensemble, citra melewati detektor morfologi lantai (`hitung_rasio_objek_lantai`).
   - Bila hanya menangkap lantai keramik/semen kosong tanpa objek alas kaki (rasio objek padat `< 2.0%`), sistem otomatis memutuskan status **RAPI**.

3. **Unggah Foto / Galeri**
   - Mendukung pengujian foto statis langsung dari perangkat melalui endpoint `POST /predict`.

## Cara Menjalankan di Lokal

1. Pastikan seluruh pustaka Python terpasang (`flask`, `opencv-python`, `scikit-image`, `scikit-learn`, `xgboost`, `pandas`, `numpy`, `joblib`).
2. Jalankan server Flask dari folder utama proyek:
   ```bash
   python app.py
   ```
3. Buka browser dan akses:
   - Laptop: `http://127.0.0.1:5000`
4. Untuk kamera HP via **IP Webcam**:
   - Sambungkan laptop dan HP ke jaringan Wi-Fi / Hotspot yang sama (disarankan menggunakan Hotspot HP agar tidak terblokir *AP isolation* router publik).
   - Buka aplikasi **IP Webcam** di HP dan tekan **Start Server**.
   - Klik **Deteksi Otomatis** (atau langsung **Mulai Streaming Kamera**) di halaman web.
