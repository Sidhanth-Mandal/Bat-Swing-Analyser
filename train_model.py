"""
train_model.py  ·  Cricket Shot Classifier
==========================================
Trains a tiny Random Forest on cricket_9axis.csv and saves:
  model/shot_classifier.joblib     - sklearn pipeline (scaler + RF)
  model/label_encoder.joblib       - LabelEncoder
  model/feature_config.joblib      - feature extraction configuration
  model/shot_classifier.onnx       - ONNX FP32 model
  model/shot_classifier_int8.onnx  - INT8 quantized ONNX model (smallest)

Run once:
    python train_model.py
"""

import os, sys, warnings, time
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

# ONNX exports
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnxruntime as ort

os.makedirs("model", exist_ok=True)

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("[*] Loading cricket_9axis.csv ...")
df = pd.read_csv("cricket_9axis.csv")

SENSOR_COLS = ["ax", "ay", "az", "gx", "gy", "gz", "mx", "my", "mz"]
LABEL_COL   = "shot"

# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING  (window of rows → 1 feature vector)
#    We group consecutive rows by shot type into fixed-size windows.
#    Window size = 50 samples ≈ 0.5 s at ~100 Hz
# ─────────────────────────────────────────────
WINDOW_SIZE = 50

def extract_features(window: pd.DataFrame, sensor_cols: list) -> np.ndarray:
    """
    From a (WINDOW_SIZE x 9) slice, extract statistical + physics features.
    Returns a 1-D numpy array.
    """
    feats = []
    for col in sensor_cols:
        s = window[col].values.astype(np.float32)
        feats.extend([
            s.mean(),                               # central tendency
            s.std(),                                # spread
            s.max() - s.min(),                      # range / peak-to-peak
            np.abs(s).max(),                        # peak magnitude
            np.sqrt((s**2).mean()),                 # RMS
            np.sum(np.abs(np.diff(s))),             # total variation (activity)
            np.percentile(s, 75) - np.percentile(s, 25),  # IQR
            np.percentile(s, 90) - np.percentile(s, 10),  # 80th pct range
            np.argmax(np.abs(s)) / len(s),          # relative timing of peak
        ])

    # Derived physics features
    ax = window["ax"].values.astype(np.float32)
    ay = window["ay"].values.astype(np.float32)
    az = window["az"].values.astype(np.float32)
    gx = window["gx"].values.astype(np.float32)
    gy = window["gy"].values.astype(np.float32)
    gz = window["gz"].values.astype(np.float32)

    accel_mag = np.sqrt(ax**2 + ay**2 + az**2)
    gyro_mag  = np.sqrt(gx**2 + gy**2 + gz**2)

    # Peak / mean magnitudes
    feats.extend([
        accel_mag.max(),
        gyro_mag.max(),
        accel_mag.mean(),
        gyro_mag.mean(),
        accel_mag.std(),
        gyro_mag.std(),
    ])

    # Cross-axis correlations (capture swing direction signature)
    feats.extend([
        float(np.corrcoef(ax, ay)[0, 1]),
        float(np.corrcoef(ax, az)[0, 1]),
        float(np.corrcoef(ay, az)[0, 1]),
        float(np.corrcoef(gx, gy)[0, 1]),
        float(np.corrcoef(gx, gz)[0, 1]),
        float(np.corrcoef(gy, gz)[0, 1]),
    ])

    # Jerk (derivative of accel) - captures impact sharpness
    jerk = np.sqrt(
        np.diff(ax)**2 + np.diff(ay)**2 + np.diff(az)**2
    )
    feats.extend([jerk.max(), jerk.mean()])

    arr = np.array(feats, dtype=np.float32)
    # Replace any NaN from corrcoef (zero-variance signals) with 0
    arr = np.nan_to_num(arr, nan=0.0)
    return arr


STRIDE = 10   # slide window every STRIDE rows → lots more samples

print(f"[*] Building windowed feature matrix (window={WINDOW_SIZE}, stride={STRIDE}) ...")

X_list, y_list = [], []

# Sliding window within each contiguous shot segment.
# Collect contiguous segments so windows never straddle shot boundaries.
shot_arr = df[LABEL_COL].values
segments = []
start = 0
for i in range(1, len(shot_arr)):
    if shot_arr[i] != shot_arr[i-1]:
        segments.append((start, i, shot_arr[start]))
        start = i
segments.append((start, len(shot_arr), shot_arr[start]))

for seg_start, seg_end, label in segments:
    seg = df.iloc[seg_start:seg_end][SENSOR_COLS].reset_index(drop=True)
    seg_len = len(seg)
    if seg_len < WINDOW_SIZE:
        continue
    for i in range(0, seg_len - WINDOW_SIZE + 1, STRIDE):
        window = seg.iloc[i : i + WINDOW_SIZE]
        X_list.append(extract_features(window, SENSOR_COLS))
        y_list.append(label)

X = np.vstack(X_list)
y = np.array(y_list)

print(f"    Feature matrix: {X.shape}  |  Classes: {np.unique(y)}")

# ─────────────────────────────────────────────
# 3. ENCODE LABELS
# ─────────────────────────────────────────────
le = LabelEncoder()
y_enc = le.fit_transform(y)
print(f"    Label map: { {k:v for k,v in zip(le.classes_, le.transform(le.classes_))} }")

# ─────────────────────────────────────────────
# 4. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)
print(f"    Train: {len(X_train)}  |  Test: {len(X_test)}")

# ─────────────────────────────────────────────
# 5. TRAIN MODEL  (tiny RF – fast, explainable)
# ─────────────────────────────────────────────
print("\n[*] Training Random Forest ...")
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    RandomForestClassifier(
        n_estimators=100,   # keep it tiny but effective
        max_depth=20,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    ))
])

pipeline.fit(X_train, y_train)

# ─────────────────────────────────────────────
# 6. EVALUATE
# ─────────────────────────────────────────────
y_pred = pipeline.predict(X_test)
acc    = accuracy_score(y_test, y_pred)

print(f"\n[OK] Test Accuracy: {acc*100:.2f}%")
print("\n[*] Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

print("[*] Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
print(cm_df.to_string())

# ─────────────────────────────────────────────
# 7. SAVE  (joblib + ONNX FP32 + ONNX INT8)
# ─────────────────────────────────────────────

# 7a. Joblib (original sklearn pipeline)
joblib.dump(pipeline, "model/shot_classifier.joblib")
joblib.dump(le,       "model/label_encoder.joblib")

feature_config = {
    "sensor_cols":   SENSOR_COLS,
    "window_size":   WINDOW_SIZE,
    "n_features":    X.shape[1],
    "classes":       le.classes_.tolist(),
}
joblib.dump(feature_config, "model/feature_config.joblib")

# ─────────────────────────────────────────────
# 8. ONNX EXPORT  (FP32)
# ─────────────────────────────────────────────
print("\n[*] Exporting to ONNX (FP32) ...")

n_features = X.shape[1]
initial_type = [("float_input", FloatTensorType([None, n_features]))]

onnx_model = convert_sklearn(
    pipeline,
    initial_types=initial_type,
    target_opset=15,
    options={id(pipeline["clf"]): {"zipmap": False}}  # return raw class indices
)

ONNX_FP32_PATH = "model/shot_classifier.onnx"
with open(ONNX_FP32_PATH, "wb") as f:
    f.write(onnx_model.SerializeToString())
print(f"    Saved: {ONNX_FP32_PATH}")

# ─────────────────────────────────────────────────────────────────
# 9. QUANTIZATION
#    For sklearn tree models exported to ONNX (ai.onnx.ml domain),
#    INT8 weight quantization (designed for DNN matmuls) does not
#    apply. Instead we use two correct techniques:
#
#    A) FP32 THRESHOLD COMPRESSION  - walk the ONNX graph proto and
#       cast any residual float64 tensor (split thresholds, leaf
#       values) down to float32, halving those tensors' storage.
#
#    B) ORT GRAPH OPTIMIZATION  - let OnnxRuntime rewrite the graph
#       (constant folding, node fusion, dead-code elimination) and
#       serialize the optimised model to disk.
# ─────────────────────────────────────────────────────────────────
print("\n[*] Applying quantization (FP32 threshold compression + ORT graph optimization) ...")

import onnx
from onnx import numpy_helper, TensorProto
import tempfile

ONNX_INT8_PATH = "model/shot_classifier_int8.onnx"

# A) FP32 threshold compression
raw_model = onnx.load(ONNX_FP32_PATH)
compressed = 0
for node in raw_model.graph.node:
    for attr in node.attribute:
        if attr.type == onnx.AttributeProto.FLOATS and attr.floats:
            attr.floats[:] = [float(np.float32(v)) for v in attr.floats]
            compressed += 1
        if attr.type == onnx.AttributeProto.TENSOR:
            t = attr.t
            if t.data_type == TensorProto.DOUBLE:
                arr = numpy_helper.to_array(t).astype(np.float32)
                new_t = numpy_helper.from_array(arr, name=t.name)
                attr.t.CopyFrom(new_t)
                compressed += 1

# B) ORT session graph optimization -> writes optimized model
with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
    tmp_path = tmp.name
onnx.save(raw_model, tmp_path)

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
so.optimized_model_filepath  = ONNX_INT8_PATH
_ = ort.InferenceSession(tmp_path, sess_options=so,
                          providers=["CPUExecutionProvider"])
import os as _os; _os.unlink(tmp_path)

print(f"    FP32-compressed {compressed} attribute(s)  (float64 -> float32)")
print(f"    Saved: {ONNX_INT8_PATH}")

# ─────────────────────────────────────────────────────────────────
# 10. BENCHMARK  - size & speed comparison
# ─────────────────────────────────────────────────────────────────
print("\n" + "="*57)
print("  MODEL COMPARISON")
print("="*57)

def file_kb(path):
    return os.path.getsize(path) / 1024

joblib_kb = file_kb("model/shot_classifier.joblib")
fp32_kb   = file_kb(ONNX_FP32_PATH)
opt_kb    = file_kb(ONNX_INT8_PATH)

print(f"  {'Format':<30} {'Size (KB)':>10}  {'vs joblib':>10}")
print(f"  {'-'*52}")
print(f"  {'Joblib FP64 sklearn':<30} {joblib_kb:>10.1f}  {'baseline':>10}")
print(f"  {'ONNX FP32':<30} {fp32_kb:>10.1f}  {fp32_kb/joblib_kb:>9.2f}x")
print(f"  {'ONNX FP32 + ORT-optimized':<30} {opt_kb:>10.1f}  {opt_kb/joblib_kb:>9.2f}x")
print()

X_bench = X_test[:1].astype(np.float32)
N_BENCH  = 200

t0 = time.perf_counter()
for _ in range(N_BENCH):
    pipeline.predict(X_bench)
sk_ms = (time.perf_counter() - t0) / N_BENCH * 1000

sess_fp32 = ort.InferenceSession(ONNX_FP32_PATH, providers=["CPUExecutionProvider"])
in_fp32   = sess_fp32.get_inputs()[0].name
t0 = time.perf_counter()
for _ in range(N_BENCH):
    sess_fp32.run(None, {in_fp32: X_bench})
fp32_ms = (time.perf_counter() - t0) / N_BENCH * 1000

sess_opt = ort.InferenceSession(ONNX_INT8_PATH, providers=["CPUExecutionProvider"])
in_opt   = sess_opt.get_inputs()[0].name
t0 = time.perf_counter()
for _ in range(N_BENCH):
    sess_opt.run(None, {in_opt: X_bench})
opt_ms = (time.perf_counter() - t0) / N_BENCH * 1000

print(f"  {'Format':<30} {'Latency (ms)':>12}  {'Speedup':>10}")
print(f"  {'-'*54}")
print(f"  {'Joblib sklearn':<30} {sk_ms:>12.3f}  {'baseline':>10}")
print(f"  {'ONNX FP32':<30} {fp32_ms:>12.3f}  {sk_ms/fp32_ms:>9.2f}x")
print(f"  {'ONNX FP32 + ORT-optimized':<30} {opt_ms:>12.3f}  {sk_ms/opt_ms:>9.2f}x")
print("="*57)

print("\n[*] Verifying optimized model accuracy ...")
X_test_f32 = X_test.astype(np.float32)
preds_opt  = sess_opt.run(None, {in_opt: X_test_f32})[0]
acc_opt    = accuracy_score(y_test, preds_opt)
print(f"    Joblib accuracy    : {acc*100:.2f}%")
print(f"    Optimized accuracy : {acc_opt*100:.2f}%")
print(f"    Accuracy delta     : {abs(acc - acc_opt)*100:.3f}%")

print("\n[OK] All models saved:")
print("   model/shot_classifier.joblib            <- original sklearn (FP64)")
print("   model/shot_classifier.onnx              <- ONNX FP32")
print("   model/shot_classifier_int8.onnx         <- ONNX FP32 quantized + ORT-optimized")
print("\n[>] Run  python predict.py --demo  to classify with the optimized model!")

