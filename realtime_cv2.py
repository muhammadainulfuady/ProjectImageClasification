import cv2
import joblib
import numpy as np
import pandas as pd
import time
from skimage.feature import graycomatrix, graycoprops

# 1. Muat model, scaler, dan metadata
MODEL_PATH = "model/model_sandal_xgboost.pkl"
SCALER_PATH = "model/scaler_sandal.pkl"
METADATA_PATH = "model/metadata_sandal.pkl"

print("Memuat artefak model XGBoost...")
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
metadata = joblib.load(METADATA_PATH)
fitur_cols = metadata["features"]
OPTIMAL_THRESHOLD = metadata.get("optimal_threshold", 0.60)
print(f"Model siap! Ambang batas Rapi: {OPTIMAL_THRESHOLD * 100}%")

def ekstrak_12_fitur(img_crop):
    """Ekstraksi 12 fitur citra dari area Region of Interest (RoI)."""
    img_resized = cv2.resize(img_crop, (256, 256))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    
    r = img_resized[:, :, 2]
    g = img_resized[:, :, 1]
    b = img_resized[:, :, 0]
    mean_red, std_red = float(np.mean(r)), float(np.std(r))
    mean_green, std_green = float(np.mean(g)), float(np.std(g))
    mean_blue, std_blue = float(np.mean(b)), float(np.std(b))
    
    edge_laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    canny = cv2.Canny(gray, 100, 200)
    edge_density = float(np.sum(canny > 0) / (256 * 256))
    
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

def main():
    # 0 untuk webcam bawaan laptop, atau URL IP Camera / DroidCam
    # Contoh DroidCam: cap = cv2.VideoCapture("http://192.168.1.5:4747/video")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Tidak dapat membuka kamera!")
        print("Tips: Jika menggunakan kamera HP, pasang aplikasi DroidCam atau Iriun Webcam.")
        return

    print("Kamera aktif! Tekan 'q' pada jendela video untuk keluar.")
    
    last_infer_time = 0
    infer_interval = 0.25  # Prediksi setiap 250ms (4 FPS) agar ringan
    
    label_pred = "MEMPROSES..."
    confidence = 0.0
    prob_rapi = 0.0
    color = (200, 200, 200)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        h, w, _ = frame.shape
        
        # Tentukan area Region of Interest (RoI) kotak tengah agar fokus ke sandal
        box_w, box_h = int(w * 0.70), int(h * 0.70)
        x1 = int((w - box_w) / 2)
        y1 = int((h - box_h) / 2)
        x2 = x1 + box_w
        y2 = y1 + box_h
        
        roi = frame[y1:y2, x1:x2]
        
        current_time = time.time()
        if current_time - last_infer_time >= infer_interval:
            last_infer_time = current_time
            
            fitur_dict = ekstrak_12_fitur(roi)
            df_fitur = pd.DataFrame([fitur_dict])[fitur_cols]
            X_scaled = scaler.transform(df_fitur)
            
            prob_rapi = float(model.predict_proba(X_scaled)[0, 1])
            prob_berantakan = 1.0 - prob_rapi
            
            if prob_rapi >= OPTIMAL_THRESHOLD:
                label_pred = "RAPI"
                confidence = prob_rapi * 100
                color = (0, 200, 0)      # Hijau
            else:
                label_pred = "BERANTAKAN"
                confidence = prob_berantakan * 100
                color = (0, 0, 230)      # Merah

        # Gambar Kotak Target RoI
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Gambar Banner Header Status
        cv2.rectangle(frame, (0, 0), (w, 55), (20, 20, 20), -1)
        text_status = f"{label_pred} ({confidence:.1f}%)"
        cv2.putText(frame, text_status, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)
        
        text_prob = f"Rapi: {prob_rapi*100:.1f}% | Berantakan: {(1-prob_rapi)*100:.1f}%"
        cv2.putText(frame, text_prob, (w - 380, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1)
        
        # Instruksi footer
        cv2.putText(frame, "Posisikan sandal di dalam kotak | Tekan 'q' untuk keluar", (x1, y2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        cv2.imshow("Deteksi Kerapian Sandal Realtime (XGBoost)", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Kamera ditutup.")

if __name__ == "__main__":
    main()
