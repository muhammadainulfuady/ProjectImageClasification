import os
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
OPTIMAL_THRESHOLD = float(getattr(model, "optimal_threshold_", 0.50))
MODEL_NAME = getattr(model, "model_name_", "Soft Voting Ensemble")
print(f"Model '{MODEL_NAME}' berhasil dimuat (Threshold: {OPTIMAL_THRESHOLD})")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

# Global Camera Stream State
camera = None
camera_lock = threading.Lock()
camera_active = False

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

def ekstrak_12_fitur(img, max_dim=None):
    """Ekstraksi otomatis 12 fitur citra (konsisten dengan pipeline pelatihan dataset)."""
    if max_dim is not None and max(img.shape[:2]) > max_dim:
        scale = max_dim / float(max(img.shape[:2]))
        new_w = max(1, int(img.shape[1] * scale))
        new_h = max(1, int(img.shape[0] * scale))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    r = img[:, :, 2]
    g = img[:, :, 1]
    b = img[:, :, 0]
    mean_red, std_red = float(np.mean(r)), float(np.std(r))
    mean_green, std_green = float(np.mean(g)), float(np.std(g))
    mean_blue, std_blue = float(np.mean(b)), float(np.std(b))

    edge_laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    canny = cv2.Canny(gray, 100, 200)
    edge_density = float(np.sum(canny > 0) / gray.size)

    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    glcm_contrast = float(graycoprops(glcm, 'contrast')[0, 0])
    glcm_homogeneity = float(graycoprops(glcm, 'homogeneity')[0, 0])
    glcm_energy = float(graycoprops(glcm, 'energy')[0, 0])
    glcm_correlation = float(graycoprops(glcm, 'correlation')[0, 0])

    return {
        "mean_red": mean_red, "mean_green": mean_green, "mean_blue": mean_blue,
        "std_red": std_red, "std_green": std_green, "std_blue": std_blue,
        "edge_laplacian_variance": edge_laplacian_var, "edge_density": edge_density,
        "glcm_contrast": glcm_contrast, "glcm_homogeneity": glcm_homogeneity,
        "glcm_energy": glcm_energy, "glcm_correlation": glcm_correlation
    }

def proses_prediksi(img, max_dim=None):
    """Fungsi helper untuk prediksi satu citra menggunakan Pipeline Ensemble tunggal."""
    fitur_dict = ekstrak_12_fitur(img, max_dim=max_dim)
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

def generate_frames():
    """Generator streaming video kontinu dari kamera (Webcam / HP via Iriun/DroidCam)."""
    global camera, current_status, camera_active
    last_infer_time = 0
    infer_interval = 0.20  # Prediksi setiap 200ms (5 FPS AI update, 30 FPS video)

    label_pred = "MEMPROSES..."
    confidence = 0.0
    prob_rapi = 0.0
    prob_berantakan = 0.0
    color_bgr = (150, 150, 150)
    color_name = "secondary"
    deskripsi = "Sedang menganalisis objek..."

    while camera_active:
        with camera_lock:
            if camera is None or not camera.isOpened():
                break
            cap = camera

        success, frame = cap.read()

        if not success:
            time.sleep(0.05)
            continue

        h, w, _ = frame.shape
        # Kotak RoI tengah (fokus ke area sandal)
        box_w, box_h = int(w * 0.70), int(h * 0.70)
        x1 = int((w - box_w) / 2)
        y1 = int((h - box_h) / 2)
        x2 = x1 + box_w
        y2 = y1 + box_h
        roi = frame[y1:y2, x1:x2]

        now = time.time()
        if now - last_infer_time >= infer_interval:
            last_infer_time = now
            try:
                fitur_dict = ekstrak_12_fitur(roi, max_dim=960)
                df_fitur = pd.DataFrame([fitur_dict])[fitur_cols]

                prob_rapi = float(model.predict_proba(df_fitur)[0, 1])
                prob_berantakan = 1.0 - prob_rapi

                if prob_rapi >= OPTIMAL_THRESHOLD:
                    label_pred = "RAPI"
                    confidence = prob_rapi * 100
                    color_bgr = (34, 197, 94)  # Hijau (BGR)
                    color_name = "success"
                    deskripsi = "Sandal terdeteksi tertata rapi, simetris, dan sejajar."
                else:
                    label_pred = "BERANTAKAN"
                    confidence = prob_berantakan * 100
                    color_bgr = (239, 68, 68)  # Merah (BGR)
                    color_name = "danger"
                    deskripsi = "Sandal terdeteksi berantakan, posisinya menyilang atau tidak sejajar."

                current_status = {
                    "prediksi": label_pred,
                    "confidence": round(confidence, 1),
                    "prob_rapi": round(prob_rapi * 100, 1),
                    "prob_berantakan": round(prob_berantakan * 100, 1),
                    "threshold_used": int(OPTIMAL_THRESHOLD * 100),
                    "model_name": MODEL_NAME,
                    "color": color_name,
                    "deskripsi": deskripsi
                }
            except Exception as e:
                print("Inference error:", e)

        # Gambar Kotak RoI di frame
        cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, 2)
        # Gambar Banner HUD Status di atas video
        cv2.rectangle(frame, (0, 0), (w, 50), (15, 23, 42), -1)
        text_status = f"{label_pred} ({confidence:.1f}%)"
        cv2.putText(frame, text_status, (15, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color_bgr, 2)

        text_prob = f"Rapi: {prob_rapi*100:.1f}% | Berantakan: {prob_berantakan*100:.1f}%"
        cv2.putText(frame, text_prob, (w - 350, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    """Route streaming video MJPEG kontinu."""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/start_camera", methods=["POST"])
def start_camera():
    """Mengaktifkan kamera (Webcam Laptop atau Kamera HP via URL IP Webcam)."""
    global camera, camera_active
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
            # Tes baca 1 frame untuk memastikan stream valid
            success, _ = camera.read()
            if success:
                camera_active = True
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
    global camera, camera_active
    with camera_lock:
        camera_active = False
        if camera is not None:
            camera.release()
            camera = None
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

@app.route("/predict_frame", methods=["POST"])
def predict_frame():
    """Menerima frame kamera langsung dari browser HP via JavaScript base64."""
    global current_status, shared_phone_frame, last_phone_update_time
    try:
        data = request.get_json(silent=True) or {}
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

        # Ambil area tengah (RoI 75%) untuk fokus ke objek sandal
        h, w, _ = frame.shape
        box_w, box_h = int(w * 0.75), int(h * 0.75)
        x1 = int((w - box_w) / 2)
        y1 = int((h - box_h) / 2)
        roi = frame[y1:y1 + box_h, x1:x1 + box_w]

        hasil = proses_prediksi(roi, max_dim=960)

        # Update status global untuk disinkronkan ke monitor laptop
        current_status = {
            "prediksi": hasil["prediksi"],
            "confidence": hasil["confidence"],
            "prob_rapi": hasil["prob_rapi"],
            "prob_berantakan": hasil["prob_berantakan"],
            "threshold_used": hasil["threshold_used"],
            "model_name": MODEL_NAME,
            "color": hasil["color"],
            "deskripsi": hasil["deskripsi"],
            "has_live_feed": True
        }

        # Buat frame teranotasi (POV HP + Bounding Box + HUD Status) untuk streaming ke laptop
        annotated = frame.copy()
        color_bgr = (34, 197, 94) if hasil["color"] == "success" else (38, 38, 220)
        cv2.rectangle(annotated, (x1, y1), (x1 + box_w, y1 + box_h), color_bgr, 3)

        # Label HUD di atas kotak deteksi
        badge_text = f"POV HP: {hasil['prediksi']} ({hasil['confidence']}%)"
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
    print("===============================================================")
    print("Server Flask Aktif (HTTP):")
    print("  - Akses Laptop : http://127.0.0.1:5000")
    print("  - Akses HP     : http://192.168.18.23:5000")
    print("===============================================================")
    app.run(host="0.0.0.0", port=5000, debug=False)
