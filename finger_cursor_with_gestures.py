import sys
import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import joblib
import time
from collections import deque, Counter

# ─────────────────────────── PyAutoGUI safety ────────────────────────────────
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

# ─────────────────────────── Load ML model ───────────────────────────────────
print("=" * 60)
print("  Finger Cursor Control + Gesture Click System")
print("=" * 60)
print("Loading gesture model...")

try:
    model  = joblib.load("gesture_model.pkl")
    scaler = joblib.load("scaler_gestures.pkl")
    print(" Model loaded successfully!")
except Exception as e:
    print(f" ERROR loading model: {e}")
    sys.exit(1)

# ─────────────────────────── MediaPipe setup ─────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

# ─────────────────────────── Cursor movement config ──────────────────────────
ZONE_MARGIN  = 0.20
SMOOTH_SLOW  = 0.12
SMOOTH_FAST  = 0.60
SPEED_THRESH = 80
DEAD_ZONE    = 4
POS_BUFFER_SIZE = 3

prev_x, prev_y = None, None
pos_buffer_x   = deque(maxlen=POS_BUFFER_SIZE)
pos_buffer_y   = deque(maxlen=POS_BUFFER_SIZE)

# ─────────────────────────── Gesture / click config ──────────────────────────
ACTIVE_GESTURES = {"Open Hand", "Fist"}

GESTURE_ACTION = {
    "Open Hand": "left_click",
    "Fist":      "right_click",
}

LABEL_MAP = {
    0: "Open Hand",
    1: "Fist",
}

# ── Confidence & stability ────────────────────────────────────────────────────
# FIX: lowered threshold from 0.85 to 0.75 so gestures register more reliably
CONFIDENCE_THRESHOLD = 0.75

GESTURE_BUFFER_SIZE  = 12     # FIX: reduced from 15 — faster response
MIN_CONSENSUS        = 9      # FIX: reduced from 13 — 9/12 frames (75%)
MIN_STABLE_FRAMES    = 4      # FIX: reduced from 5 — slightly faster trigger

# ── Cooldown ─────────────────────────────────────────────────────────────────
CLICK_COOLDOWN = {
    "Open Hand": 0.8,
    "Fist":      0.8,
}

# ─────────────────────────── Runtime state ───────────────────────────────────
gesture_buffer        = deque(maxlen=GESTURE_BUFFER_SIZE)
stable_frame_counter  = 0
last_detected_gesture = None
last_click_time       = {"Open Hand": 0.0, "Fist": 0.0}

# ─────────────────────────── Helper: cursor movement ─────────────────────────

def map_to_screen(norm_x, norm_y, screen_w, screen_h):
    lo, hi = ZONE_MARGIN, 1.0 - ZONE_MARGIN
    cx = max(0.0, min(1.0, (norm_x - lo) / (hi - lo)))
    cy = max(0.0, min(1.0, (norm_y - lo) / (hi - lo)))
    return int(cx * screen_w), int(cy * screen_h)


def weighted_avg(buf):
    if not buf:
        return 0
    w = np.arange(1, len(buf) + 1, dtype=float)
    w /= w.sum()
    return int(np.dot(w, list(buf)))


def dynamic_smooth(target, prev, speed):
    t     = min(speed / SPEED_THRESH, 1.0)
    alpha = SMOOTH_SLOW + t * (SMOOTH_FAST - SMOOTH_SLOW)
    return int(prev + (target - prev) * alpha)


def move_cursor(lms, screen_w, screen_h):
    global prev_x, prev_y

    raw_x, raw_y = lms[8].x, lms[8].y
    tx, ty = map_to_screen(raw_x, raw_y, screen_w, screen_h)

    pos_buffer_x.append(tx)
    pos_buffer_y.append(ty)
    tx = weighted_avg(pos_buffer_x)
    ty = weighted_avg(pos_buffer_y)

    if prev_x is None:
        prev_x, prev_y = tx, ty

    speed = ((tx - prev_x) ** 2 + (ty - prev_y) ** 2) ** 0.5
    sx = dynamic_smooth(tx, prev_x, speed)
    sy = dynamic_smooth(ty, prev_y, speed)

    if abs(sx - prev_x) > DEAD_ZONE or abs(sy - prev_y) > DEAD_ZONE:
        prev_x, prev_y = sx, sy
        pyautogui.moveTo(sx, sy)

# ─────────────────────────── Helper: feature extraction ──────────────────────

def _dist(a, b):
    return np.linalg.norm(
        np.array([a.x, a.y, a.z]) - np.array([b.x, b.y, b.z])
    )


def _angle(a, b, c):
    ba = np.array([a.x - b.x, a.y - b.y, a.z - b.z])
    bc = np.array([c.x - b.x, c.y - b.y, c.z - b.z])
    cos_a = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.arccos(np.clip(cos_a, -1.0, 1.0))


def extract_features(lms):
    wrist     = lms[0]
    palm_size = _dist(wrist, lms[9])
    features  = []

    for i in [4, 8, 12, 16, 20]:
        features.append(_dist(wrist, lms[i]) / palm_size)

    for a, b, c in [(2, 3, 4), (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]:
        features.append(_angle(lms[a], lms[b], lms[c]))

    features.append(_dist(lms[4], lms[8]) / palm_size)
    features.append(0.0)
    return np.array(features).reshape(1, -1)

# ─────────────────────────── Helper: geometric validation ────────────────────

def geometric_fist(lms):
    """All 4 fingers must be curled (tip below pip) AND thumb tucked."""
    for tip, pip in zip([8, 12, 16, 20], [6, 10, 14, 18]):
        if lms[tip].y < lms[pip].y:   # finger is extended — not a fist
            return False
    thumb_dist = ((lms[4].x - lms[5].x) ** 2 + (lms[4].y - lms[5].y) ** 2) ** 0.5
    return thumb_dist <= 0.10          # FIX: relaxed from 0.08


def geometric_open_palm(lms):
    """
    FIX: Original check required ALL 4 fingers extended, which failed
    whenever one finger wasn't perfectly straight.
    New check: at least 3 out of 4 fingers must be extended.
    This matches how people naturally hold an open hand.
    """
    extended = 0
    for tip, pip in zip([8, 12, 16, 20], [6, 10, 14, 18]):
        if lms[tip].y < lms[pip].y:   # finger is extended
            extended += 1
    return extended >= 3               # 3/4 fingers extended is enough

# ─────────────────────────── Gesture detection ───────────────────────────────

def detect_click_gesture(lms):
    global stable_frame_counter, last_detected_gesture

    features        = extract_features(lms)
    features_scaled = scaler.transform(features)
    pred_probs      = model.predict(features_scaled)[0]
    pred_class      = int(np.argmax(pred_probs))
    confidence      = float(pred_probs[pred_class])
    predicted_name  = LABEL_MAP.get(pred_class, "Unknown")

    # Gate 1: only process the two active gestures
    if predicted_name not in ACTIVE_GESTURES:
        gesture_buffer.clear()
        stable_frame_counter  = 0
        last_detected_gesture = None
        return None, 0.0

    # Gate 2: model must meet confidence threshold
    if confidence < CONFIDENCE_THRESHOLD:
        gesture_buffer.clear()
        stable_frame_counter  = 0
        last_detected_gesture = None
        return None, confidence

    # Gate 3: rolling buffer consensus
    gesture_buffer.append(pred_class)

    if len(gesture_buffer) < GESTURE_BUFFER_SIZE:
        return None, confidence

    counter = Counter(gesture_buffer)
    best_class, best_count = counter.most_common(1)[0]

    if best_count < MIN_CONSENSUS:
        return None, confidence

    consensus_name = LABEL_MAP[best_class]

    # Gate 4: stability counter
    if consensus_name == last_detected_gesture:
        stable_frame_counter += 1
    else:
        stable_frame_counter  = 1
        last_detected_gesture = consensus_name

    if stable_frame_counter < MIN_STABLE_FRAMES:
        return None, confidence

    # Gate 5: geometric backup validation
    if consensus_name == "Fist" and not geometric_fist(lms):
        return None, confidence
    if consensus_name == "Open Hand" and not geometric_open_palm(lms):
        return None, confidence

    return consensus_name, confidence

# ─────────────────────────── Click executor ──────────────────────────────────

def try_execute_click(gesture_name):
    global stable_frame_counter

    now = time.time()
    if now - last_click_time[gesture_name] < CLICK_COOLDOWN[gesture_name]:
        return False

    last_click_time[gesture_name] = now
    stable_frame_counter = 0
    gesture_buffer.clear()

    action = GESTURE_ACTION[gesture_name]
    if action == "left_click":
        pyautogui.click()
        print("  LEFT CLICK  (Open Palm)")
    elif action == "right_click":
        pyautogui.rightClick()
        print("  RIGHT CLICK (Fist)")
    return True

# ─────────────────────────── Display helpers ─────────────────────────────────

def draw_splash(frame):
    overlay = frame.copy()
    h, w    = frame.shape[:2]
    cv2.rectangle(overlay, (0, 0), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, "Finger Cursor + Gesture Click",
                (w // 2 - 250, h // 2 - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 200, 0), 2)
    cv2.putText(frame, "Loading... please wait",
                (w // 2 - 140, h // 2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)


def draw_confidence_bar(frame, confidence, x=10, y=200, width=200):
    bar_h  = 14
    filled = int(width * confidence)
    color  = (0, 255, 0) if confidence >= CONFIDENCE_THRESHOLD else (0, 140, 255)
    cv2.rectangle(frame, (x, y), (x + width, y + bar_h), (60, 60, 60), -1)
    cv2.rectangle(frame, (x, y), (x + filled, y + bar_h), color, -1)
    cv2.rectangle(frame, (x, y), (x + width, y + bar_h), (180, 180, 180), 1)
    thresh_x = x + int(width * CONFIDENCE_THRESHOLD)
    cv2.line(frame, (thresh_x, y - 2), (thresh_x, y + bar_h + 2), (255, 255, 255), 1)
    cv2.putText(frame, f"Confidence: {confidence * 100:.0f}%",
                (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)


def draw_overlay(frame, hand_landmarks, gesture, confidence,
                 last_click_label, fps, zone_rect):
    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    x1, y1, x2, y2 = zone_rect
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
    cv2.putText(frame, "Active Zone", (x1 + 4, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)

    click_color = (0, 0, 255) if last_click_label else (0, 255, 0)
    status_text = last_click_label if last_click_label else "Tracking"
    cv2.putText(frame, f"Status : {status_text}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, click_color, 2)

    cv2.putText(frame, f"FPS    : {fps:.1f}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    g_color = (0, 255, 200) if gesture else (150, 150, 150)
    cv2.putText(frame, f"Gesture: {gesture or 'None'}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, g_color, 2)

    draw_confidence_bar(frame, confidence, x=10, y=115)

    now = time.time()
    y_cd = 145
    for g_name, label in [("Open Hand", "L-Click"), ("Fist", "R-Click")]:
        remaining = max(0.0, CLICK_COOLDOWN[g_name] - (now - last_click_time[g_name]))
        if remaining > 0:
            cv2.putText(frame, f"Cooldown {label}: {remaining:.1f}s",
                        (10, y_cd), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 100, 255), 1)
            y_cd += 18

    h = frame.shape[0]
    cv2.putText(frame, "Index finger = move cursor", (10, h - 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)
    cv2.putText(frame, "Open Palm = Left Click", (10, h - 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    cv2.putText(frame, "Fist      = Right Click", (10, h - 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    cv2.putText(frame, "Press Q to quit", (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

# ─────────────────────────── Main loop ───────────────────────────────────────

def main():
    global prev_x, prev_y

    screen_w, screen_h = pyautogui.size()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        err = np.zeros((200, 500, 3), dtype=np.uint8)
        cv2.putText(err, "ERROR: Cannot open webcam!", (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("Error", err)
        cv2.waitKey(0)
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_frame_time = time.time()
    start_time      = time.time()
    SPLASH_DURATION = 1.5

    last_click_label   = ""
    last_click_flash_t = 0.0
    CLICK_FLASH_SECS   = 0.8

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.75,
        min_tracking_confidence=0.75,
        model_complexity=1,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_h, frame_w = frame.shape[:2]
            frame = cv2.flip(frame, 1)

            zone = (
                int(ZONE_MARGIN * frame_w), int(ZONE_MARGIN * frame_h),
                int((1 - ZONE_MARGIN) * frame_w), int((1 - ZONE_MARGIN) * frame_h),
            )

            if time.time() - start_time < SPLASH_DURATION:
                draw_splash(frame)
                cv2.imshow("Finger Cursor + Gesture Click  |  Q to quit", frame)
                cv2.waitKey(1)
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            now = time.time()
            fps = 1.0 / (now - prev_frame_time + 1e-9)
            prev_frame_time = now

            if last_click_label and now - last_click_flash_t > CLICK_FLASH_SECS:
                last_click_label = ""

            detected_gesture = None
            confidence       = 0.0

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                lms  = hand.landmark

                move_cursor(lms, screen_w, screen_h)
                detected_gesture, confidence = detect_click_gesture(lms)

                if detected_gesture:
                    fired = try_execute_click(detected_gesture)
                    if fired:
                        action = GESTURE_ACTION[detected_gesture]
                        last_click_label   = "LEFT CLICK ✓" if action == "left_click" else "RIGHT CLICK ✓"
                        last_click_flash_t = now

                draw_overlay(frame, hand, detected_gesture, confidence,
                             last_click_label, fps, zone)

            else:
                prev_x, prev_y = None, None
                gesture_buffer.clear()

                x1, y1, x2, y2 = zone
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
                cv2.putText(frame, "No hand detected — show your hand", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)

            cv2.imshow("Finger Cursor + Gesture Click  |  Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("\n System ended cleanly.")


if __name__ == "__main__":
    main()
