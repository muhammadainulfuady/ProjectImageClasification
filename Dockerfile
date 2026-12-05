# ==============================================================================
# Dockerfile: Klasifikasi Kerapian Sandal (Rapi vs Berantakan)
# Base Image: Python 3.12-slim-bookworm (cocok dengan scikit-learn==1.9.0)
# ==============================================================================

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8032 \
    MPLCONFIGDIR=/tmp/matplotlib

# Dependensi sistem Linux untuk OpenCV (libGL & GLib), XGBoost (libgomp1), dan healthcheck (curl)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Direktori kerja di dalam kontainer
WORKDIR /app

# Salin requirements.txt terlebih dahulu agar cache layer pip optimal
COPY requirements.txt .

# Install seluruh library proyek
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Salin source code aplikasi web, model terlatih, template, dan asset statis
COPY . .

# Direktori cache sementara Matplotlib
RUN mkdir -p /tmp/matplotlib && chmod -R 777 /tmp/matplotlib

# Buka 1 port sesuai ketentuan server lab (Port 8032)
EXPOSE 8032

# Healthcheck untuk monitoring kontainer di server lab (Proxmox)
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8032/ || exit 1

# Jalankan server web Flask pada port 8032
CMD ["python", "app.py"]
