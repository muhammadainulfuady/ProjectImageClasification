import json
import os
import re
import subprocess
import ipaddress
import socket
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import joblib
import time
import base64
import threading
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, Response
from skimage.feature import graycomatrix, graycoprops

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

# Path artefak model tunggal (Pipeline: StandardScaler + Ensemble + Metadata)
MODEL_PATH = os.path.join("model", "model_sandal_ensemble.pkl")

# Muat satu file model terpadu
print("Memuat model Ensemble terpadu...")
model = joblib.load(MODEL_PATH)
fitur_cols = list(model.feature_names_in_)
scaler_step = model.named_steps.get("scaler")
ensemble_step = model.named_steps.get("ensemble")
OPTIMAL_THRESHOLD = float(getattr(model, "optimal_threshold_", 0.50))
MODEL_NAME = getattr(model, "model_name_", "Soft Voting Ensemble")
print(f"Model '{MODEL_NAME}' berhasil dimuat (Threshold: {OPTIMAL_THRESHOLD})")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

# Global Camera Stream State (Async Zero-Lag Pipeline)
camera = None
camera_lock = threading.Lock()
camera_active = False

latest_frame = None
latest_frame_seq = 0
frame_cond = threading.Condition()

latest_overlay = {
    "prediksi": "MEMPROSES...",
    "confidence": 0.0,
    "prob_rapi": 0.0,
    "prob_berantakan": 0.0,
    "color_bgr": (150, 150, 150),
}
overlay_lock = threading.Lock()

# Shared POV stream from Phone (Sender) to Laptop (Monitor)
shared_phone_frame = None
shared_frame_lock = threading.Lock()
last_phone_update_time = 0

current_status = {
    "prediksi": "MENUNGGU SIARAN HP...",
    "confidence": 0.0,
    "prob_rapi": 0.0,
    "prob_berantakan": 0.0,
    "threshold_used": int(OPTIMAL_THRESHOLD * 100),
    "model_name": MODEL_NAME,
    "color": "secondary",
    "deskripsi": "Buka link di HP dan klik 'Mulai Siaran Kamera HP' untuk menyiarkan video ke laptop.",
    "has_live_feed": False
}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_local_wifi_ip():
    """Mendapatkan alamat IPv4 lokal aktif dari jaringan Wi-Fi / Hotspot saat ini."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.5)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and not ip.startswith("169.254."):
                return ip
    except Exception:
        pass
    return "127.0.0.1"


def get_active_network_info():
    """Mendapatkan IP lokal dan subnet jaringan aktif (mendukung /24 maupun jaringan lebar seperti /21 kampus)."""
    local_ip = get_local_wifi_ip()
    if local_ip == "127.0.0.1":
        return local_ip, None

    try:
        out = subprocess.check_output(["ipconfig"], text=True, encoding="oem", errors="ignore", timeout=2)
        blocks = re.split(r"\r?\n(?=\S)", out)
        for block in blocks:
            if local_ip in block:
                m_mask = re.search(r"Subnet Mask[.\s]*:\s*([\d.]+)", block, re.IGNORECASE)
                if m_mask:
                    mask = m_mask.group(1).strip()
                    net = ipaddress.IPv4Network(f"{local_ip}/{mask}", strict=False)
                    return local_ip, net
    except Exception:
        pass

    return local_ip, ipaddress.IPv4Network(f"{local_ip}/24", strict=False)


def get_arp_neighbors(local_ip):
    """Mengambil daftar IP perangkat aktif yang sudah tercatat di tabel ARP Windows."""
    arp_ips = []
    try:
        out = subprocess.check_output(["arp", "-a"], text=True, encoding="oem", errors="ignore", timeout=2)
        for ip_match in re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", out):
            if (
                ip_match != local_ip
                and not ip_match.startswith(("127.", "224.", "239.", "255."))
                and not ip_match.endswith(".255")
                and ip_match not in arp_ips
            ):
                arp_ips.append(ip_match)
    except Exception:
        pass
    return arp_ips


def _probe_ip_cam_candidate(ip_Port):
    """Mengecek apakah (ip, port) adalah server aplikasi IP Webcam (8080) atau DroidCam (4747)."""
    ip, port = ip_Port
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.22)
            if sock.connect_ex((ip, port)) != 0:
                return None
    except Exception:
        return None

    check_paths = ["/shot.jpg", "/status.json", "/video"] if port == 8080 else ["/video", "/mjpegfeed"]
    for path in check_paths:
        url_test = f"http://{ip}:{port}{path}"
        try:
            req = urllib.request.Request(url_test, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=0.7) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if resp.status == 200 and any(k in ctype for k in ["image", "json", "multipart", "octet-stream"]):
                    return f"http://{ip}:{port}"
        except Exception:
            continue
    return None


def discover_phone_ip_camera(requester_ip=None):
    """Memindai tabel ARP, Hotspot gateway, dan seluruh subnet aktif (termasuk /21-/24) secara cepat."""
    local_ip, network = get_active_network_info()
    parts = local_ip.split(".")
    subnet_prefix = ".".join(parts[:3]) if len(parts) == 4 and local_ip != "127.0.0.1" else None

    # Tahap 1: Cek perangkat prioritas (pengakses, gateway Hotspot HP, dan tabel ARP aktif) -> sangat cepat (<0.5s)
    priority_ips = []
    if requester_ip and not requester_ip.startswith("127.") and requester_ip != local_ip:
        priority_ips.append(requester_ip)

    for gw in ([f"{subnet_prefix}.1"] if subnet_prefix else []) + ["192.168.43.1", "192.168.137.1", "172.20.10.1"]:
        if gw not in priority_ips and gw != local_ip:
            priority_ips.append(gw)

    for arp_ip in get_arp_neighbors(local_ip):
        if arp_ip not in priority_ips:
            priority_ips.append(arp_ip)

    if priority_ips:
        prio_tasks = [(ip, 8080) for ip in priority_ips] + [(ip, 4747) for ip in priority_ips]
        with ThreadPoolExecutor(max_workers=min(64, len(prio_tasks))) as executor:
            futures = [executor.submit(_probe_ip_cam_candidate, t) for t in prio_tasks]
            for fut in as_completed(futures):
                found_url = fut.result()
                if found_url:
                    executor.shutdown(wait=False, cancel_futures=True)
                    return local_ip, subnet_prefix, found_url

    # Tahap 2: Pindai subnet penuh (mendukung /24 rumah/hotspot hingga /21 Wi-Fi besar maks 2048 host)
    if network is not None:
        seen = set(priority_ips) | {local_ip}
        # Prioritaskan blok /24 yang sama dulu, baru blok tetangga di dalam subnet yang sama
        same_24 = [
            f"{subnet_prefix}.{i}"
            for i in range(1, 255)
            if subnet_prefix and f"{subnet_prefix}.{i}" not in seen
        ]
        seen.update(same_24)

        other_hosts = []
        if network.num_addresses <= 2048:
            other_hosts = [str(h) for h in network.hosts() if str(h) not in seen]

        scan_ips = same_24 + other_hosts
        # Port 8080 adalah default utama IP Webcam Android
        tasks = [(ip, 8080) for ip in scan_ips]
        if len(scan_ips) <= 256:
            tasks += [(ip, 4747) for ip in scan_ips]

        if tasks:
            with ThreadPoolExecutor(max_workers=128) as executor:
                futures = [executor.submit(_probe_ip_cam_candidate, t) for t in tasks]
                for fut in as_completed(futures):
                    found_url = fut.result()
                    if found_url:
                        executor.shutdown(wait=False, cancel_futures=True)
                        return local_ip, subnet_prefix, found_url

    return local_ip, subnet_prefix, None

EMPTY_FLOOR_THRESHOLD = 0.020  # Rasio objek < 2.0% dianggap hanya lantai kosong -> RAPI


def hitung_rasio_objek_lantai(img):
    """Mendeteksi apakah citra hanya berisi lantai kosong secara cepat (~8 ms, mengabaikan bayangan halus & garis nat)."""
    h, w = img.shape[:2]
    scale = 160.0 / max(h, w)
    im = cv2.resize(img, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = cv2.GaussianBlur(lab, (0, 0), sigmaX=11, sigmaY=11)
    diff = np.sqrt(
        (lab[:, :, 0] - bg[:, :, 0]) ** 2
        + 1.8 * (lab[:, :, 1] - bg[:, :, 1]) ** 2
        + 1.8 * (lab[:, :, 2] - bg[:, :, 2]) ** 2
    )
    mask = (diff > 24.0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean_blobs = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return float(np.sum(clean_blobs > 0) / clean_blobs.size)


def ekstrak_fitur_citra(img):
    """Ekstraksi otomatis 18 fitur citra terstandarisasi (Warna RGB, Tepi & Orientasi Sudut, Multi-GLCM, & Spasial Objek)."""
    h, w = img.shape[:2]
    scale = 640.0 / max(h, w)
    if scale < 1.0:
        img_std = cv2.resize(img, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        img_std = img

    gray = cv2.cvtColor(img_std, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(img_std, cv2.COLOR_BGR2LAB)

    # 1. Fitur Warna RGB (6 fitur)
    b, g, r = img_std[:, :, 0], img_std[:, :, 1], img_std[:, :, 2]
    mean_red, std_red = float(np.mean(r)), float(np.std(r))
    mean_green, std_green = float(np.mean(g)), float(np.std(g))
    mean_blue, std_blue = float(np.mean(b)), float(np.std(b))

    # 2. Fitur Tepi & Kesejajaran Orientasi Sudut (5 fitur)
    edge_laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    canny = cv2.Canny(gray, 80, 180)
    edge_density = float(np.sum(canny > 0) / gray.size)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang_180 = np.mod(ang, 180.0)
    strong_mask = mag > np.percentile(mag, 75)
    hist_ang, _ = np.histogram(ang_180[strong_mask], bins=18, range=(0, 180), weights=mag[strong_mask])
    prob_ang = hist_ang / (np.sum(hist_ang) + 1e-8)
    orient_entropy = float(-np.sum(prob_ang * np.log2(prob_ang + 1e-12)))
    orient_dominance = float(np.max(prob_ang))
    orient_top2_ratio = float(np.sum(np.sort(prob_ang)[-2:]))

    # 3. Fitur Tekstur Multi-Arah GLCM (4 fitur)
    glcm = graycomatrix(
        gray, distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=256, symmetric=True, normed=True
    )
    glcm_contrast = float(np.mean(graycoprops(glcm, "contrast")))
    glcm_homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))
    glcm_energy = float(np.mean(graycoprops(glcm, "energy")))
    glcm_correlation = float(np.mean(graycoprops(glcm, "correlation")))

    # 4. Fitur Cakupan & Sebaran Spasial Objek (3 fitur)
    med_l, med_a, med_b = np.median(lab[:, :, 0]), np.median(lab[:, :, 1]), np.median(lab[:, :, 2])
    dist_lab = np.sqrt(
        (lab[:, :, 0].astype(np.float32) - med_l) ** 2
        + 1.5 * (lab[:, :, 1].astype(np.float32) - med_a) ** 2
        + 1.5 * (lab[:, :, 2].astype(np.float32) - med_b) ** 2
    )
    fg_mask = (dist_lab > 26).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    fg_clean = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    obj_coverage = float(np.sum(fg_clean > 0) / fg_clean.size)

    ys, xs = np.where(fg_clean > 0)
    spatial_spread_x = float(np.std(xs / gray.shape[1])) if len(xs) > 20 else 0.0
    spatial_spread_y = float(np.std(ys / gray.shape[0])) if len(ys) > 20 else 0.0

    return {
        "mean_red": mean_red, "mean_green": mean_green, "mean_blue": mean_blue,
        "std_red": std_red, "std_green": std_green, "std_blue": std_blue,
        "edge_laplacian_variance": edge_laplacian_var, "edge_density": edge_density,
        "orient_entropy": orient_entropy, "orient_dominance": orient_dominance,
        "orient_top2_ratio": orient_top2_ratio,
        "glcm_contrast": glcm_contrast, "glcm_homogeneity": glcm_homogeneity,
        "glcm_energy": glcm_energy, "glcm_correlation": glcm_correlation,
        "obj_coverage": obj_coverage,
        "spatial_spread_x": spatial_spread_x, "spatial_spread_y": spatial_spread_y,
    }


def proses_prediksi(img, max_dim=None):
    """Fungsi helper untuk prediksi satu citra (Lantai Kosong otomatis RAPI + Pipeline Ensemble)."""
    blob_ratio = hitung_rasio_objek_lantai(img)
    if blob_ratio < EMPTY_FLOOR_THRESHOLD:
        prob_rapi = round(max(0.92, 1.0 - (blob_ratio / EMPTY_FLOOR_THRESHOLD) * 0.08), 3)
        prob_berantakan = round(1.0 - prob_rapi, 3)
        return {
            "success": True,
            "prediksi": "RAPI",
            "confidence": round(prob_rapi * 100, 1),
            "prob_rapi": round(prob_rapi * 100, 1),
            "prob_berantakan": round(prob_berantakan * 100, 1),
            "threshold_used": int(OPTIMAL_THRESHOLD * 100),
            "model_name": MODEL_NAME,
            "color": "success",
            "deskripsi": "Lantai terdeteksi bersih tanpa objek sandal berserakan (dianggap Rapi)."
        }

    fitur_dict = ekstrak_fitur_citra(img)
    if scaler_step is not None and ensemble_step is not None:
        feat_arr = np.array([[fitur_dict[c] for c in fitur_cols]], dtype=np.float64)
        X_scaled = (feat_arr - scaler_step.mean_) / scaler_step.scale_
        prob_rapi = float(ensemble_step.predict_proba(X_scaled)[0, 1])
    else:
        df_fitur = pd.DataFrame([fitur_dict])[fitur_cols]
        prob_rapi = float(model.predict_proba(df_fitur)[0, 1])
    prob_berantakan = 1.0 - prob_rapi

    if prob_rapi >= OPTIMAL_THRESHOLD:
        pred_label = "RAPI"
        confidence = prob_rapi * 100
        color = "success"
        deskripsi = "Sandal terdeteksi tertata rapi, simetris, dan sejajar."
    else:
        pred_label = "BERANTAKAN"
        confidence = prob_berantakan * 100
        color = "danger"
        deskripsi = "Sandal terdeteksi berantakan, posisinya menyilang atau tidak sejajar."

    return {
        "success": True,
        "prediksi": pred_label,
        "confidence": round(confidence, 1),
        "prob_rapi": round(prob_rapi * 100, 1),
        "prob_berantakan": round(prob_berantakan * 100, 1),
        "threshold_used": int(OPTIMAL_THRESHOLD * 100),
        "model_name": MODEL_NAME,
        "color": color,
        "deskripsi": deskripsi
    }

def _camera_reader_loop():
    """Thread khusus membaca frame kamera tanpa henti agar buffer tidak menumpuk (Zero-Lag)."""
    global camera, camera_active, latest_frame, latest_frame_seq
    while camera_active:
        with camera_lock:
            cap = camera
        if cap is None or not cap.isOpened():
            break

        success, frame = cap.read()
        if not success or frame is None:
            time.sleep(0.02)
            continue

        # Perkecil resolusi display bila kamera mengirim >720px lebar agar streaming ringan & cepat
        h, w = frame.shape[:2]
        if w > 720:
            scale = 720.0 / w
            frame = cv2.resize(frame, (720, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

        with frame_cond:
            latest_frame = frame
            latest_frame_seq += 1
            frame_cond.notify_all()


def apply_temporal_smoothing(hasil_live, prob_window, last_label):
    """Terapkan moving average 4-frame + hysteresis +/-2% untuk meredam kedipan label."""
    prob_window.append(hasil_live["prob_rapi"] / 100.0)
    avg_prob_rapi = float(np.mean(prob_window))
    avg_prob_berantakan = 1.0 - avg_prob_rapi

    if last_label == "RAPI":
        pred_label = "RAPI" if avg_prob_rapi >= (OPTIMAL_THRESHOLD - 0.02) else "BERANTAKAN"
    elif last_label == "BERANTAKAN":
        pred_label = "RAPI" if avg_prob_rapi >= (OPTIMAL_THRESHOLD + 0.02) else "BERANTAKAN"
    else:
        pred_label = "RAPI" if avg_prob_rapi >= OPTIMAL_THRESHOLD else "BERANTAKAN"

    if pred_label == "RAPI":
        confidence = avg_prob_rapi * 100.0
        color_name = "success"
        color_bgr = (34, 197, 94)
        deskripsi = (
            hasil_live["deskripsi"]
            if "Lantai terdeteksi bersih" in hasil_live["deskripsi"]
            else "Sandal terdeteksi tertata rapi, simetris, dan sejajar."
        )
    else:
        confidence = avg_prob_berantakan * 100.0
        color_name = "danger"
        color_bgr = (68, 68, 239)
        deskripsi = "Sandal terdeteksi berantakan, posisinya menyilang atau tidak sejajar."

    smoothed = {
        "success": True,
        "prediksi": pred_label,
        "confidence": round(confidence, 1),
        "prob_rapi": round(avg_prob_rapi * 100, 1),
        "prob_berantakan": round(avg_prob_berantakan * 100, 1),
        "threshold_used": hasil_live["threshold_used"],
        "model_name": MODEL_NAME,
        "color": color_name,
        "deskripsi": deskripsi,
    }
    return smoothed, pred_label, color_bgr


def _inference_worker_loop():
    """Thread terpisah untuk inferensi AI asinkron dengan peredam antar-frame (Temporal Smoothing 4 frame)."""
    global camera_active, current_status, latest_overlay
    infer_interval = 0.25
    last_seq_seen = -1
    prob_window = deque(maxlen=4)
    last_label = None

    while camera_active:
        t_start = time.time()
        with frame_cond:
            if latest_frame is None or latest_frame_seq == last_seq_seen:
                frame_cond.wait(timeout=0.1)
                continue
            frame_copy = latest_frame.copy()
            last_seq_seen = latest_frame_seq

        h, w = frame_copy.shape[:2]
        box_w, box_h = int(w * 0.70), int(h * 0.70)
        x1 = int((w - box_w) / 2)
        y1 = int((h - box_h) / 2)
        roi = frame_copy[y1:y1 + box_h, x1:x1 + box_w]

        try:
            hasil_live = proses_prediksi(roi)
            smoothed, last_label, color_bgr = apply_temporal_smoothing(
                hasil_live, prob_window, last_label
            )

            with overlay_lock:
                latest_overlay = {
                    "prediksi": smoothed["prediksi"],
                    "confidence": smoothed["confidence"],
                    "prob_rapi": smoothed["prob_rapi"],
                    "prob_berantakan": smoothed["prob_berantakan"],
                    "color_bgr": color_bgr,
                }

            current_status = smoothed
        except Exception as e:
            print("Inference error:", e)

        elapsed = time.time() - t_start
        if elapsed < infer_interval:
            time.sleep(infer_interval - elapsed)


def generate_frames():
    """Generator streaming video MJPEG murni ~30 FPS tanpa jeda inferensi."""
    global camera_active
    last_sent_seq = -1

    while camera_active:
        with frame_cond:
            if latest_frame is None or latest_frame_seq == last_sent_seq:
                notified = frame_cond.wait(timeout=0.2)
                if not camera_active:
                    break
                if not notified and (latest_frame is None or latest_frame_seq == last_sent_seq):
                    continue
            frame = latest_frame.copy()
            last_sent_seq = latest_frame_seq

        h, w = frame.shape[:2]
        box_w, box_h = int(w * 0.70), int(h * 0.70)
        x1 = int((w - box_w) / 2)
        y1 = int((h - box_h) / 2)
        x2 = x1 + box_w
        y2 = y1 + box_h

        with overlay_lock:
            ov = dict(latest_overlay)

        color_bgr = ov["color_bgr"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, 2)
        cv2.rectangle(frame, (0, 0), (w, 46), (15, 23, 42), -1)
        text_status = f"{ov['prediksi']} ({ov['confidence']:.1f}%)"
        cv2.putText(frame, text_status, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_bgr, 2)

        text_prob = f"Rapi: {ov['prob_rapi']:.1f}% | Berantakan: {ov['prob_berantakan']:.1f}%"
        cv2.putText(frame, text_prob, (max(14, w - 320), 29), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if not ret:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    """Route streaming video MJPEG kontinu."""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/detect_ip_cam", methods=["GET"])
def detect_ip_cam():
    """Endpoint deteksi otomatis alamat IP Kamera HP pada jaringan Wi-Fi / Hotspot aktif."""
    local_ip, subnet_prefix, found_url = discover_phone_ip_camera(request.remote_addr)
    example_url = f"http://{subnet_prefix}.xxx:8080" if subnet_prefix else "http://192.168.x.xxx:8080"
    return jsonify({
        "success": True,
        "found": bool(found_url),
        "camera_url": found_url or "",
        "laptop_ip": local_ip,
        "subnet_prefix": subnet_prefix or "",
        "example_url": example_url,
    })


ESP32_DEFAULT_URL = "http://192.168.4.1"
ESP32_UDP_PORT = 4210
ESP32_DISCOVER_MSG = b"SHOESENSE_DISCOVER"


def normalize_esp32_url(raw_url):
    """Menormalisasi alamat URL ESP32-CAM tanpa trailing slash."""
    url = (raw_url or "").strip()
    if not url:
        return ESP32_DEFAULT_URL
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url.rstrip("/")


def probe_esp32_status(base_url, timeout=1.2):
    """Mengecek kesiapan ESP32-CAM melalui endpoint GET /status."""
    try:
        req = urllib.request.Request(
            f"{base_url}/status", headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                payload = resp.read().decode("utf-8", errors="ignore")
                try:
                    info = json.loads(payload)
                except Exception:
                    info = {"raw": payload}
                return True, info
    except Exception:
        pass
    return False, None


def discover_esp32_camera(udp_port=ESP32_UDP_PORT, candidate_urls=None):
    """Mencari ESP32-CAM via UDP Broadcast port 4210 (SHOESENSE_DISCOVER) dan fallback URL standar."""
    # 1. Coba UDP Broadcast port 4210 (cocok saat satu Wi-Fi kelas)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.settimeout(1.2)
            sock.sendto(ESP32_DISCOVER_MSG, ("<broadcast>", udp_port))
            data, addr = sock.recvfrom(1024)
            text = data.decode("utf-8", errors="ignore").strip()
            info = {}
            try:
                info = json.loads(text)
            except Exception:
                info = {"raw": text}

            ip_found = info.get("ip") or addr[0]
            if ip_found:
                found_url = normalize_esp32_url(str(ip_found))
                return True, found_url, info, "udp_broadcast"
    except Exception:
        pass

    # 2. Fallback ke Hotspot AP & mDNS hostname resmi ESP32-CAM
    targets = candidate_urls or [ESP32_DEFAULT_URL, "http://shoesense-cam.local"]
    for url in targets:
        norm = normalize_esp32_url(url)
        ok, info = probe_esp32_status(norm, timeout=1.2)
        if ok:
            return True, norm, info, "http_status"

    return False, "", None, "not_found"


@app.route("/detect_esp32", methods=["GET"])
def detect_esp32():
    """Endpoint Cari Otomatis ESP32-CAM (UDP port 4210 + 192.168.4.1 + shoesense-cam.local)."""
    found, esp32_url, info, method = discover_esp32_camera()
    return jsonify({
        "success": True,
        "found": found,
        "esp32_url": esp32_url or ESP32_DEFAULT_URL,
        "info": info or {},
        "method": method,
    })


@app.route("/predict_esp32", methods=["POST"])
def predict_esp32():
    """Menarik JPEG dari {ESP32_URL}/capture lewat backend Python, memprediksi, lalu mengontrol LED ESP32."""
    global current_status
    data = request.get_json(silent=True) or {}
    base_url = normalize_esp32_url(data.get("esp32_url"))

    try:
        req = urllib.request.Request(
            f"{base_url}/capture", headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            img_bytes = resp.read()
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Gagal mengambil foto dari {base_url}/capture ({e}). Pastikan laptop terhubung ke Wi-Fi ShoeSense-CAM atau Wi-Fi kelas yang sama."
        }), 502

    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({
            "success": False,
            "error": "Respon dari ESP32-CAM bukan file JPEG yang valid."
        }), 502

    hasil = proses_prediksi(frame)
    current_status = {**hasil, "has_live_feed": True}

    # Kirim sinyal LED indikator ESP32: ON jika BERANTAKAN, OFF jika RAPI
    led_state = "on" if hasil["prediksi"] == "BERANTAKAN" else "off"
    led_synced = False
    try:
        led_req = urllib.request.Request(
            f"{base_url}/led?state={led_state}", headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(led_req, timeout=2) as led_resp:
            led_synced = (led_resp.status == 200)
    except Exception:
        led_synced = False

    img_b64 = base64.b64encode(img_bytes).decode("utf-8")
    hasil["image_data"] = f"data:image/jpeg;base64,{img_b64}"
    hasil["esp32_url"] = base_url
    hasil["led_state"] = led_state
    hasil["led_synced"] = led_synced
    return jsonify(hasil)

@app.route("/start_camera", methods=["POST"])
def start_camera():
    """Mengaktifkan kamera (Webcam Laptop atau Kamera HP via URL IP Webcam)."""
    global camera, camera_active, latest_frame, latest_frame_seq
    data = request.get_json(silent=True) or {}
    source = data.get("source", "0")

    with camera_lock:
        # Jika kamera sedang aktif, hentikan dulu sebelum ganti sumber
        if camera is not None:
            camera_active = False
            camera.release()
            camera = None
            time.sleep(0.3)

        source_str = str(source).strip()
        print(f"Mencoba membuka kamera dari sumber: '{source_str}'...")

        if source_str.isdigit():
            # Sumber adalah nomor perangkat fisik laptop
            cam_idx = int(source_str)
            camera = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        else:
            # Sumber adalah URL IP Webcam dari HP
            url = source_str
            if not url.startswith("http://") and not url.startswith("https://"):
                url = "http://" + url
            if not url.endswith("/video") and not url.endswith("/mjpeg"):
                url = url.rstrip("/") + "/video"
            print(f"Menghubungkan ke stream URL HP: {url}")
            camera = cv2.VideoCapture(url)

        if camera is not None and camera.isOpened():
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            # Tes baca 1 frame untuk memastikan stream valid
            success, first_frame = camera.read()
            if success and first_frame is not None:
                h0, w0 = first_frame.shape[:2]
                if w0 > 720:
                    sc = 720.0 / w0
                    first_frame = cv2.resize(first_frame, (720, max(1, int(h0 * sc))), interpolation=cv2.INTER_AREA)
                with frame_cond:
                    latest_frame = first_frame
                    latest_frame_seq += 1
                    frame_cond.notify_all()
                camera_active = True
                threading.Thread(target=_camera_reader_loop, daemon=True).start()
                threading.Thread(target=_inference_worker_loop, daemon=True).start()
                return jsonify({"success": True, "message": "Kamera berhasil diaktifkan!"})

        # Jika gagal
        if camera is not None:
            camera.release()
            camera = None
        camera_active = False
        return jsonify({
            "success": False,
            "error": f"Tidak dapat membaca kamera dari '{source_str}'. Pastikan IP Webcam di HP sudah di-Start Server dan satu jaringan Wi-Fi."
        }), 500

@app.route("/stop_camera", methods=["POST"])
def stop_camera():
    """Menghentikan kamera."""
    global camera, camera_active, latest_frame
    with camera_lock:
        camera_active = False
        if camera is not None:
            camera.release()
            camera = None
    with frame_cond:
        latest_frame = None
        frame_cond.notify_all()
    return jsonify({"success": True, "message": "Kamera dinonaktifkan."})

@app.route("/status", methods=["GET"])
def get_status():
    """Mengembalikan status prediksi terkini dari video streaming."""
    global current_status, last_phone_update_time
    # Tandai apakah siaran dari HP sedang aktif (dalam 4 detik terakhir)
    current_status["has_live_feed"] = (time.time() - last_phone_update_time) < 4.0
    return jsonify(current_status)

def generate_phone_stream():
    """Streaming realtime POV dari kamera HP ke layar monitor laptop."""
    global shared_phone_frame, last_phone_update_time
    while True:
        with shared_frame_lock:
            frame_bytes = shared_phone_frame
            age = time.time() - last_phone_update_time

        if frame_bytes is not None and age < 6.0:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.04)  # ~25 FPS delivery
        else:
            time.sleep(0.1)

@app.route("/phone_stream")
def phone_stream():
    """Endpoint MJPEG untuk monitor laptop melihat POV kamera HP."""
    return Response(generate_phone_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

browser_prob_window = deque(maxlen=4)
browser_last_label = None
browser_smooth_lock = threading.Lock()


@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    """Menerima frame kamera langsung dari browser (laptop/HP) via JavaScript base64."""
    global current_status, shared_phone_frame, last_phone_update_time, browser_last_label
    try:
        data = request.get_json(silent=True) or {}
        if data.get("reset"):
            with browser_smooth_lock:
                browser_prob_window.clear()
                browser_last_label = None
            if not data.get("image"):
                return jsonify({"success": True, "reset": True})

        image_data = data.get("image")
        if not image_data:
            return jsonify({"success": False, "error": "Tidak ada data frame!"}), 400

        if "," in image_data:
            image_data = image_data.split(",", 1)[1]

        img_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"success": False, "error": "Gagal membaca frame kamera."}), 400

        # Ambil area tengah (RoI 70%) konsisten dengan pipeline stream server
        h, w, _ = frame.shape
        box_w, box_h = int(w * 0.70), int(h * 0.70)
        x1 = int((w - box_w) / 2)
        y1 = int((h - box_h) / 2)
        roi = frame[y1:y1 + box_h, x1:x1 + box_w]

        hasil_live = proses_prediksi(roi)
        with browser_smooth_lock:
            hasil, browser_last_label, color_bgr = apply_temporal_smoothing(
                hasil_live, browser_prob_window, browser_last_label
            )

        current_status = {**hasil, "has_live_feed": True}

        # Buat frame teranotasi untuk sinkronisasi opsional via /phone_stream
        annotated = frame.copy()
        cv2.rectangle(annotated, (x1, y1), (x1 + box_w, y1 + box_h), color_bgr, 3)

        badge_text = f"KAMERA: {hasil['prediksi']} ({hasil['confidence']}%)"
        cv2.rectangle(annotated, (x1, max(0, y1 - 28)), (x1 + 260, y1), color_bgr, -1)
        cv2.putText(annotated, badge_text, (x1 + 6, max(18, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)

        _, buf = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        with shared_frame_lock:
            shared_phone_frame = buf.tobytes()
            last_phone_update_time = time.time()

        return jsonify(hasil)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route("/predict", methods=["POST"])
def predict():
    """Upload foto manual."""
    if "image" not in request.files:
        return jsonify({"success": False, "error": "Tidak ada file gambar!"}), 400
    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"success": False, "error": "Format file tidak didukung!"}), 400

    try:
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"success": False, "error": "Gagal membaca format gambar."}), 400
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

    hasil = proses_prediksi(img)
    return jsonify(hasil)

if __name__ == "__main__":
    active_ip = get_local_wifi_ip()
    print("===============================================================")
    print("Server Flask Aktif (HTTP):")
    print("  - Akses Laptop : http://127.0.0.1:5000")
    print(f"  - Akses HP     : http://{active_ip}:5000")
    print("===============================================================")
    app.run(host="0.0.0.0", port=5000, debug=False)
