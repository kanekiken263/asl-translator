import os
import cv2
import pickle
import numpy as np
import mediapipe as mp
import urllib.request
import base64
from flask import Flask, request, jsonify
from flask_cors import CORS
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from collections import deque

app = Flask(__name__)
CORS(app)

# ── Load model ───────────────────────────────────────────────────────────────
with open("./asl_model.pkl", "rb") as f:
    clf = pickle.load(f)
with open("./label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# ── Load MediaPipe ────────────────────────────────────────────────────────────
MODEL_PATH = "./hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading MediaPipe hand landmarker model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        MODEL_PATH
    )

base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.4,
    min_hand_presence_confidence=0.4,
    min_tracking_confidence=0.4,
)
detector = vision.HandLandmarker.create_from_options(options)

# ── Smoothing buffer (last 5 predictions) ────────────────────────────────────
pred_buffer = deque(maxlen=5)


def extract_landmarks(img_rgb):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = detector.detect(mp_image)
    if not result.hand_landmarks:
        return None, None
    lm = result.hand_landmarks[0]
    wrist = lm[0]
    coords = []
    for point in lm:
        coords.extend([point.x - wrist.x, point.y - wrist.y, point.z - wrist.z])
    # Return landmarks for drawing too
    raw = [(p.x, p.y) for p in lm]
    return coords, raw


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "No image provided"}), 400

    # Decode base64 image
    img_data = data["image"].split(",")[1] if "," in data["image"] else data["image"]
    img_bytes = base64.b64decode(img_data)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"error": "Could not decode image"}), 400

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    landmarks, raw_lm = extract_landmarks(img_rgb)

    if landmarks is None:
        pred_buffer.clear()
        return jsonify({"letter": None, "confidence": 0, "landmarks": []})

    # Predict
    X = np.array(landmarks).reshape(1, -1)
    proba = clf.predict_proba(X)[0]
    top_idx = np.argmax(proba)
    confidence = float(proba[top_idx])
    letter = le.classes_[top_idx]

    # Smooth: only count if confidence > 60%
    if confidence > 0.6:
        pred_buffer.append(letter)

    # Return most common in buffer
    if pred_buffer:
        smoothed = max(set(pred_buffer), key=list(pred_buffer).count)
    else:
        smoothed = letter

    return jsonify({
        "letter": smoothed,
        "raw_letter": letter,
        "confidence": round(confidence * 100, 1),
        "landmarks": raw_lm,
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "classes": list(le.classes_)})


if __name__ == "__main__":
    app.run(debug=False, port=5000, threaded=True)
