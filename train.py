import os
import cv2
import csv
import numpy as np
import mediapipe as mp
import pickle
import urllib.request
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from tqdm import tqdm

# ── Config ──────────────────────────────────────────────────────────────────
DATASET_PATH = "./asl_alphabet_train/asl_alphabet_train"
LANDMARKS_CSV = "./landmarks.csv"
MODEL_OUT = "./asl_model.pkl"
ENCODER_OUT = "./label_encoder.pkl"
MODEL_PATH = "./hand_landmarker.task"
IMG_LIMIT = None  # Use ALL images for max accuracy
# ────────────────────────────────────────────────────────────────────────────

if not os.path.exists(MODEL_PATH):
    print("Downloading MediaPipe hand landmarker model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        MODEL_PATH
    )

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)
detector = vision.HandLandmarker.create_from_options(options)


def extract_landmarks(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = detector.detect(mp_image)
    if not result.hand_landmarks:
        return None
    lm = result.hand_landmarks[0]
    wrist = lm[0]
    coords = []
    for point in lm:
        coords.extend([point.x - wrist.x, point.y - wrist.y, point.z - wrist.z])
    return coords


def build_csv():
    print("Extracting landmarks from ALL images (this takes ~45 mins)...")
    classes = sorted(os.listdir(DATASET_PATH))
    total_saved = 0
    with open(LANDMARKS_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        header = [f"{axis}{i}" for i in range(21) for axis in ["x", "y", "z"]] + ["label"]
        writer.writerow(header)
        for cls in classes:
            cls_path = os.path.join(DATASET_PATH, cls)
            if not os.path.isdir(cls_path):
                continue
            images = os.listdir(cls_path)
            if IMG_LIMIT:
                images = images[:IMG_LIMIT]
            saved = 0
            for fname in tqdm(images, desc=f"{cls:10s}", leave=False):
                fpath = os.path.join(cls_path, fname)
                landmarks = extract_landmarks(fpath)
                if landmarks:
                    writer.writerow(landmarks + [cls])
                    saved += 1
            print(f"  {cls}: {saved}/{len(images)} extracted")
            total_saved += saved
    print(f"\nTotal saved: {total_saved} samples → {LANDMARKS_CSV}")


def train():
    print("\nLoading landmarks CSV...")
    data = np.genfromtxt(LANDMARKS_CSV, delimiter=",", skip_header=1, dtype=str)
    X = data[:, :-1].astype(float)
    y = data[:, -1]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.15, random_state=42, stratify=y_enc
    )

    print(f"Training on {len(X_train)} samples, testing on {len(X_test)}...")
    print("Building ensemble (Random Forest + MLP)...\n")

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        n_jobs=-1,
        random_state=42,
        verbose=1,
    )

    mlp = MLPClassifier(
        hidden_layer_sizes=(512, 256, 128),
        activation="relu",
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42,
        verbose=True,
    )

    ensemble = VotingClassifier(
        estimators=[("rf", rf), ("mlp", mlp)],
        voting="soft",
        n_jobs=1,
    )

    ensemble.fit(X_train, y_train)

    y_pred = ensemble.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ Ensemble Accuracy: {acc*100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    with open(MODEL_OUT, "wb") as f:
        pickle.dump(ensemble, f)
    with open(ENCODER_OUT, "wb") as f:
        pickle.dump(le, f)

    print(f"\nModel saved → {MODEL_OUT}")
    print(f"Encoder saved → {ENCODER_OUT}")


if __name__ == "__main__":
    if not os.path.exists(LANDMARKS_CSV):
        build_csv()
    else:
        print(f"Found existing {LANDMARKS_CSV}.")
        ans = input("Re-extract landmarks with full dataset? (y/n): ").strip().lower()
        if ans == "y":
            os.remove(LANDMARKS_CSV)
            build_csv()
    train()
