import cv2
import mediapipe as mp
import numpy as np
import csv

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

CSV_FILE = "seperate_hand_gestures.csv"

import os
print("Running from:", os.getcwd())
print("Saving to:", os.path.abspath(CSV_FILE))

# ─────────────────────────── Feature extraction ──────────────────────────────
# Must stay identical to the extraction used in finger_cursor_with_gestures.py

def distance(a, b):
    return np.linalg.norm(np.array([a.x, a.y, a.z]) - np.array([b.x, b.y, b.z]))

def angle(a, b, c):
    ba = np.array([a.x - b.x, a.y - b.y, a.z - b.z])
    bc = np.array([c.x - b.x, c.y - b.y, c.z - b.z])
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.arccos(np.clip(cos_angle, -1.0, 1.0))

def extract_features(landmarks):
    wrist     = landmarks[0]
    palm_size = distance(wrist, landmarks[9])
    features  = []

    # Tip distances (normalised by palm size)
    for i in [4, 8, 12, 16, 20]:
        features.append(distance(wrist, landmarks[i]) / palm_size)

    # Joint angles
    for a, b, c in [(2, 3, 4), (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]:
        features.append(angle(landmarks[a], landmarks[b], landmarks[c]))

    # Thumb–index pinch distance
    features.append(distance(landmarks[4], landmarks[8]) / palm_size)

    # Padding — keeps feature count identical to training shape
    features.append(0.0)

    return features   # 12 features total

# ─────────────────────────── CSV header ──────────────────────────────────────
HEADER = [
    "thumb_wrist", "index_wrist", "middle_wrist", "ring_wrist", "pinky_wrist",
    "thumb_angle", "index_angle", "middle_angle", "ring_angle", "pinky_angle",
    "thumb_index_dist", "wrist_distance",
    "label"
]

with open(CSV_FILE, "w", newline="") as f:
    csv.writer(f).writerow(HEADER)

# ─────────────────────────── Gesture map ─────────────────────────────────────
# label 0 = Open Hand  (→ left click)
# label 1 = Fist       (→ right click)
GESTURE_MAP = {
    '1': (0, "Open Hand"),
    '2': (1, "Fist"),
}

# ─────────────────────────── Tips for each gesture ───────────────────────────
GESTURE_TIPS = {
    0: "Spread all 5 fingers wide and flat — palm facing camera.",
    1: "Curl ALL fingers tight into palm, thumb tucked across knuckles.",
}

# ─────────────────────────── State ───────────────────────────────────────────
current_label = None
current_name  = None
collecting    = False
count         = 0

# ─────────────────────────── Camera ──────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("=" * 60)
print("  Data Collection — Open Hand & Fist")
print("=" * 60)
print("\nPress  1  →  Open Hand  (left click gesture)")
print("Press  2  →  Fist       (right click gesture)")
print("Press  ESC to quit\n")
print("Aim for 200+ samples per gesture for best accuracy.")
print("=" * 60 + "\n")

# ─────────────────────────── Main loop ───────────────────────────────────────
with mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    model_complexity=1,
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame   = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result  = hands.process(rgb)
        rgb.flags.writeable = True

        # ── HUD ──────────────────────────────────────────────────────────────
        if collecting and current_label is not None:
            color = (0, 200, 255) if current_label == 0 else (0, 100, 255)
            cv2.putText(frame, f"Collecting: {current_name}", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.putText(frame, f"Samples: {count}", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, GESTURE_TIPS[current_label], (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
        else:
            cv2.putText(frame, "Press 1 = Open Hand | 2 = Fist", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1)

        # ── Hand detection ────────────────────────────────────────────────────
        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            if collecting:
                features = extract_features(hand.landmark)
                with open(CSV_FILE, "a", newline="") as f:
                    csv.writer(f).writerow(features + [current_label])
                count += 1
                cv2.putText(frame, "SAVED", (10, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No hand detected", (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 80, 255), 2)

        # ── Sample-count progress bar ─────────────────────────────────────────
        if collecting:
            target  = 200
            fill    = min(int(w * count / target), w)
            bar_y   = h - 18
            cv2.rectangle(frame, (0, bar_y), (w, h), (40, 40, 40), -1)
            bar_color = (0, 200, 100) if current_label == 0 else (0, 80, 255)
            cv2.rectangle(frame, (0, bar_y), (fill, h), bar_color, -1)
            cv2.putText(frame, f"{count}/{target}", (w // 2 - 30, h - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        cv2.imshow("Data Collection  |  1=Open Hand  2=Fist  ESC=quit", frame)

        key      = cv2.waitKey(1) & 0xFF
        key_char = chr(key).lower() if key < 128 else None

        if key_char in GESTURE_MAP:
            current_label, current_name = GESTURE_MAP[key_char]
            collecting = True
            count      = 0
            print(f"\n📸 Collecting: {current_name}  (label {current_label})")
            print(f"   Tip: {GESTURE_TIPS[current_label]}")

        elif key == 27:   # ESC
            break

cap.release()
cv2.destroyAllWindows()

# ─────────────────────────── Summary ─────────────────────────────────────────
print("\n✅ Data collection finished!")
print(f"   Data saved to: {CSV_FILE}\n")

try:
    import pandas as pd
    df = pd.read_csv(CSV_FILE)
    print("📊 Dataset summary:")
    for label, name in [(0, "Open Hand"), (1, "Fist")]:
        n = len(df[df["label"] == label])
        bar = "█" * (n // 5)
        ok  = "✅" if n >= 200 else "⚠️ "
        print(f"   {ok}  {label} ({name:12s}): {n:4d} samples  {bar}")
    print(f"\n   Total: {len(df)} samples")
except Exception:
    pass
