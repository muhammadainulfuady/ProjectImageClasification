import os
import cv2
import joblib
import numpy as np
import pandas as pd
import time
from app import proses_prediksi, MODEL_NAME, OPTIMAL_THRESHOLD


def main():
    print(f"Model '{MODEL_NAME}' siap! Ambang batas Rapi: {OPTIMAL_THRESHOLD * 100:.0f}%")
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Tidak dapat membuka kamera!")
        return

    print("Kamera aktif! Tekan 'q' pada jendela video untuk keluar.")

    last_infer_time = 0
    infer_interval = 0.25  # Prediksi setiap 250ms (4 FPS)

    label_pred = "MEMPROSES..."
    confidence = 0.0
    prob_rapi = 0.0
    color = (200, 200, 200)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        box_w, box_h = int(w * 0.70), int(h * 0.70)
        x1 = int((w - box_w) / 2)
        y1 = int((h - box_h) / 2)
        x2 = x1 + box_w
        y2 = y1 + box_h

        roi = frame[y1:y2, x1:x2]

        current_time = time.time()
        if current_time - last_infer_time >= infer_interval:
            last_infer_time = current_time
            hasil = proses_prediksi(roi)
            label_pred = hasil["prediksi"]
            confidence = hasil["confidence"]
            prob_rapi = hasil["prob_rapi"] / 100.0
            color = (0, 200, 0) if hasil["color"] == "success" else (0, 0, 230)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(frame, (0, 0), (w, 55), (20, 20, 20), -1)
        text_status = f"{label_pred} ({confidence:.1f}%)"
        cv2.putText(frame, text_status, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)

        text_prob = f"Rapi: {prob_rapi*100:.1f}% | Berantakan: {(1-prob_rapi)*100:.1f}%"
        cv2.putText(frame, text_prob, (w - 380, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1)
        cv2.putText(frame, "Posisikan sandal di dalam kotak | Tekan 'q' untuk keluar", (x1, y2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        cv2.imshow(f"Deteksi Kerapian Sandal Realtime ({MODEL_NAME})", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Kamera ditutup.")


if __name__ == "__main__":
    main()
