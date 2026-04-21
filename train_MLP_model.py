import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.regularizers import l2

# ─────────────────────────── Configuration ───────────────────────────────────
CLASS_NAMES = ["Open Hand", "Fist"]
NUM_CLASSES  = 2
CSV_FILE = "data_gestures_rightClick&leftClick.csv"

print("=" * 60)
print("  Gesture MLP Training — Open Hand & Fist")
print("=" * 60)

# ─────────────────────────── Step 1: Load data ───────────────────────────────
print("\nSTEP 1: LOADING DATA")

try:
    df = pd.read_csv(CSV_FILE, on_bad_lines="skip")
except FileNotFoundError:
    print(f" {CSV_FILE} not found. Run data_collection.py first.")
    exit(1)

df = df[df["label"].isin([0, 1])].reset_index(drop=True)

X = df.drop(columns=["label"]).values
y = df["label"].values.astype(int)

print(f"   Samples loaded  : {len(X)}")
print(f"   Features/sample : {X.shape[1]}")
print(f"   Classes present : {sorted(np.unique(y).tolist())}")

# ─────────────────────────── Step 2: Distribution ────────────────────────────
print("\nSTEP 2: DATA DISTRIBUTION")

counts = {}
for label, name in enumerate(CLASS_NAMES):
    n = int(np.sum(y == label))
    counts[label] = n
    bar = "█" * (n // 5)
    ok  = "✅" if n >= 150 else "⚠️  LOW"
    print(f"   {label} ({name:12s}): {n:4d} samples  {bar}  {ok}")

if any(v < 50 for v in counts.values()):
    print("\n Not enough data. Collect at least 100 samples per gesture.")
    exit(1)

# ─────────────────────────── Step 3: Augmentation ────────────────────────────
print("\nSTEP 3: AUGMENTATION (for classes with < 150 samples)")

def augment(X_cls, y_cls, noise=0.02, copies=2):
    Xa, ya = [X_cls], [y_cls]
    for _ in range(copies):
        Xa.append(X_cls + np.random.normal(0, noise, X_cls.shape))
        ya.append(y_cls)
    return np.vstack(Xa), np.hstack(ya)

original_size = len(X)
for label in [0, 1]:
    if counts[label] < 150:
        mask       = y == label
        Xc, yc     = X[mask], y[mask]
        Xaug, yaug = augment(Xc, yc)
        X = np.vstack([X, Xaug])
        y = np.hstack([y, yaug])
        print(f"   {CLASS_NAMES[label]}: {counts[label]} → {len(Xaug)} samples after augmentation")

if len(X) > original_size:
    print(f"   Total after augmentation: {len(X)} (was {original_size})")
else:
    print("   No augmentation needed — both classes have sufficient data.")

# ─────────────────────────── Step 4: Split ───────────────────────────────────
print("\nSTEP 4: TRAIN / VALIDATION SPLIT  (80 / 20)")

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"   Training   : {len(X_train)} samples")
print(f"   Validation : {len(X_val)} samples")

# ─────────────────────────── Step 5: Scaling ─────────────────────────────────
print("\nSTEP 5: FEATURE SCALING")

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)
joblib.dump(scaler, "scaler_gestures.pkl")
print("   StandardScaler fitted and saved → scaler_gestures.pkl")

# ─────────────────────────── Step 6: Class weights ───────────────────────────
print("\nSTEP 6: CLASS WEIGHTS")

cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
class_weight_dict = {0: cw[0], 1: cw[1]}
for label, name in enumerate(CLASS_NAMES):
    print(f"   {name:12s}: {class_weight_dict[label]:.3f}")

# ─────────────────────────── Step 7: One-hot encode ──────────────────────────
y_train_cat = to_categorical(y_train, NUM_CLASSES)
y_val_cat   = to_categorical(y_val,   NUM_CLASSES)

# ─────────────────────────── Step 8: Build model ─────────────────────────────
print("\nSTEP 7: BUILDING MODEL")

# FIX: Much smaller network for a 2-class, 12-feature problem.
# The original 256→256→128→128→64 model was massively oversized,
# which caused it to memorize training data (accuracy = 1.0 = overfitting).
# This smaller model forces it to actually learn generalizable patterns.
model = Sequential([
    Dense(64, activation="relu", input_shape=(X_train.shape[1],),
          kernel_regularizer=l2(0.01)),   # stronger L2 regularization
    BatchNormalization(),
    Dropout(0.4),

    Dense(32, activation="relu", kernel_regularizer=l2(0.01)),
    BatchNormalization(),
    Dropout(0.3),

    Dense(16, activation="relu", kernel_regularizer=l2(0.01)),
    BatchNormalization(),
    Dropout(0.2),

    Dense(NUM_CLASSES, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()
print(f"\n   Total parameters: {model.count_params():,}")

# ─────────────────────────── Step 9: Callbacks ───────────────────────────────
print("\nSTEP 8: CALLBACKS")

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=20,                  # reduced from 30 — stop earlier if overfitting
    restore_best_weights=True,
    min_delta=0.001,              # increased — ignore tiny improvements
    verbose=1,
)
reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=8,
    min_lr=1e-6,
    verbose=1,
)
checkpoint = ModelCheckpoint(
    "best_model_gestures.h5",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1,
)

# ─────────────────────────── Step 10: Train ──────────────────────────────────
print("\nSTEP 9: TRAINING  (up to 150 epochs, early stopping enabled)")
print("-" * 60)

history = model.fit(
    X_train, y_train_cat,
    validation_data=(X_val, y_val_cat),
    epochs=150,
    batch_size=16,                # smaller batch — better generalization
    class_weight=class_weight_dict,
    callbacks=[early_stop, reduce_lr, checkpoint],
    verbose=1,
)

# ─────────────────────────── Step 11: Evaluate ───────────────────────────────
print("\nSTEP 10: EVALUATION")

y_pred_prob = model.predict(X_val)
y_pred      = np.argmax(y_pred_prob, axis=1)

acc = accuracy_score(y_val, y_pred)
train_acc = history.history["accuracy"][-1]
val_acc   = history.history["val_accuracy"][-1]

print(f"\n   Training Accuracy   : {train_acc * 100:.2f}%")
print(f"   Validation Accuracy : {val_acc * 100:.2f}%")
gap = train_acc - val_acc
if gap > 0.05:
    print(f"     Gap: {gap*100:.1f}% — some overfitting still present")
else:
    print(f"    Gap: {gap*100:.1f}% — model is generalizing well")

cm = confusion_matrix(y_val, y_pred)
print("\n   Per-class accuracy:")
for i, name in enumerate(CLASS_NAMES):
    if cm[i].sum() > 0:
        ca = cm[i, i] / cm[i].sum()
        ok = " EXCELLENT" if ca > 0.90 else (" GOOD" if ca > 0.80 else "  NEEDS WORK")
        print(f"     {i} ({name:12s}): {ca * 100:5.2f}%  {ok}")

print("\n" + classification_report(y_val, y_pred, target_names=CLASS_NAMES, zero_division=0))

# ─────────────────────────── Step 12: Visualisations ─────────────────────────
print("STEP 11: SAVING VISUALISATIONS")

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            cmap="Blues", square=True)
plt.xlabel("Predicted", fontsize=12, fontweight="bold")
plt.ylabel("True",      fontsize=12, fontweight="bold")
plt.title("Confusion Matrix — Open Hand vs Fist", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()
print("   Saved: confusion_matrix.png")

plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"],     label="Train",      linewidth=2)
plt.plot(history.history["val_accuracy"], label="Validation", linewidth=2)
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.title("Accuracy — train vs validation")
plt.legend(); plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"],     label="Train",      linewidth=2)
plt.plot(history.history["val_loss"], label="Validation", linewidth=2)
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.title("Loss — train vs validation")
plt.legend(); plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("training_history.png", dpi=150)
plt.close()
print("   Saved: training_history.png")

# ─────────────────────────── Step 13: Save model ─────────────────────────────
print("\nSTEP 12: SAVING MODEL")

model.save("gesture_mlp_model.h5")
joblib.dump(model, "gesture_model.pkl")

print("    gesture_model.pkl")
print("    scaler_gestures.pkl")
print("    best_model_gestures.h5")

# ─────────────────────────── Final summary ───────────────────────────────────
print("\n" + "=" * 60)
print("  TRAINING COMPLETE")
print("=" * 60)
print(f"\n   Training Accuracy   : {train_acc * 100:.2f}%")
print(f"   Validation Accuracy : {val_acc * 100:.2f}%")

if val_acc >= 0.95:
    print("\n EXCELLENT — model is ready for use!")
elif val_acc >= 0.85:
    print("\n GOOD — you can run the cursor control now.")
    print("   Tip: collect more varied samples to push above 95%.")
else:
    print("\n  Accuracy below 85%. Recommendations:")
    print("   • Collect 200+ samples per gesture")
    print("   • Make gestures more exaggerated and consistent")
    print("   • Ensure good, even lighting")

print("\nNext step:")
print("   python finger_cursor_with_gestures.py")
print("=" * 60)
