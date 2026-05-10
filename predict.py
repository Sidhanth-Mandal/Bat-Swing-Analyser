"""
predict.py  . Cricket Shot Predictor
======================================
Given a CSV of raw 9-axis IMU data (same format as cricket_9axis.csv,
but WITHOUT the 'shot' column), predicts the cricket shot type.

Usage
-----
    # Demo mode - 5 random samples, INT8 quantized model (default):
    python predict.py --demo

    # Choose backend explicitly:
    python predict.py --demo --backend int8     # ONNX INT8 quantized (default)
    python predict.py --demo --backend onnx     # ONNX FP32
    python predict.py --demo --backend sklearn  # original joblib sklearn

    # Predict from a CSV file:
    python predict.py --file my_swing.csv

    # Predict from a single row (replicated to window size):
    python predict.py --row "0.27,-0.35,9.72,0.12,-0.05,0.08,35.3,33.9,49.3"

The model expects at least WINDOW_SIZE (50) consecutive rows.
If your file has more rows, it predicts each non-overlapping 50-row window
then reports the majority-vote result.
"""

import argparse, sys, warnings
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import joblib

# ── Model paths ────────────────────────────────────────────────────────────────
INT8_PATH = "model/shot_classifier_int8.onnx"
FP32_PATH = "model/shot_classifier.onnx"
SKL_PATH  = "model/shot_classifier.joblib"


# ── Load model + metadata ─────────────────────────────────────────────────────
def load_model(backend: str = "int8"):
    """
    Load the appropriate model backend.
    backend: 'int8' (ONNX quantized) | 'onnx' (ONNX FP32) | 'sklearn' (joblib)
    Returns: (model, le, feature_config, model_type)
      model_type is 'onnx' or 'sklearn'
    """
    try:
        le             = joblib.load("model/label_encoder.joblib")
        feature_config = joblib.load("model/feature_config.joblib")
    except FileNotFoundError:
        print("[ERROR] Model artifacts not found. Run  python train_model.py  first.")
        sys.exit(1)

    if backend == "sklearn":
        try:
            model = joblib.load(SKL_PATH)
            model_type = "sklearn"
            print(f"[*] Backend: SKLEARN  ({SKL_PATH})")
        except FileNotFoundError:
            print(f"[ERROR] {SKL_PATH} not found.")
            sys.exit(1)
    else:
        import onnxruntime as ort
        path = INT8_PATH if backend == "int8" else FP32_PATH
        tag  = "INT8-QUANTIZED" if backend == "int8" else "FP32"
        try:
            model = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            model_type = "onnx"
            print(f"[*] Backend: ONNX-{tag}  ({path})")
        except Exception:
            print(f"[WARN] {path} not found, falling back to sklearn.")
            model = joblib.load(SKL_PATH)
            model_type = "sklearn"
            print(f"[*] Backend: SKLEARN  ({SKL_PATH})")

    return model, le, feature_config, model_type


# ── Feature extraction (must match train_model.py EXACTLY) ───────────────────
def extract_features(window: pd.DataFrame, sensor_cols: list) -> np.ndarray:
    feats = []
    for col in sensor_cols:
        s = window[col].values.astype(np.float32)
        feats.extend([
            s.mean(),
            s.std(),
            s.max() - s.min(),
            np.abs(s).max(),
            np.sqrt((s**2).mean()),
            np.sum(np.abs(np.diff(s))),
            np.percentile(s, 75) - np.percentile(s, 25),
            np.percentile(s, 90) - np.percentile(s, 10),
            np.argmax(np.abs(s)) / len(s),
        ])

    ax = window["ax"].values.astype(np.float32)
    ay = window["ay"].values.astype(np.float32)
    az = window["az"].values.astype(np.float32)
    gx = window["gx"].values.astype(np.float32)
    gy = window["gy"].values.astype(np.float32)
    gz = window["gz"].values.astype(np.float32)

    accel_mag = np.sqrt(ax**2 + ay**2 + az**2)
    gyro_mag  = np.sqrt(gx**2 + gy**2 + gz**2)

    feats.extend([
        accel_mag.max(), gyro_mag.max(),
        accel_mag.mean(), gyro_mag.mean(),
        accel_mag.std(), gyro_mag.std(),
    ])

    feats.extend([
        float(np.corrcoef(ax, ay)[0, 1]),
        float(np.corrcoef(ax, az)[0, 1]),
        float(np.corrcoef(ay, az)[0, 1]),
        float(np.corrcoef(gx, gy)[0, 1]),
        float(np.corrcoef(gx, gz)[0, 1]),
        float(np.corrcoef(gy, gz)[0, 1]),
    ])

    jerk = np.sqrt(np.diff(ax)**2 + np.diff(ay)**2 + np.diff(az)**2)
    feats.extend([jerk.max(), jerk.mean()])

    arr = np.array(feats, dtype=np.float32).reshape(1, -1)
    return np.nan_to_num(arr, nan=0.0)


# ── Unified inference ─────────────────────────────────────────────────────────
def infer(feat: np.ndarray, model, model_type: str, le):
    """
    Run one inference pass. Returns (class_index, probabilities_array).
    feat shape: (1, n_features) float32
    """
    if model_type == "onnx":
        input_name = model.get_inputs()[0].name
        outputs    = model.run(None, {input_name: feat})
        # skl2onnx with zipmap=False returns [labels, probabilities]
        pred_idx = int(outputs[0][0])
        proba    = np.array(outputs[1][0])
    else:
        pred_idx = int(model.predict(feat)[0])
        proba    = model.predict_proba(feat)[0]
    return pred_idx, proba


# ── Multi-window prediction on a DataFrame ────────────────────────────────────
def predict_from_df(df: pd.DataFrame, model, le, feature_config, model_type: str) -> str:
    sensor_cols = feature_config["sensor_cols"]
    window_size = feature_config["window_size"]

    # Validate columns
    missing = [c for c in sensor_cols if c not in df.columns]
    if missing:
        print(f"[ERROR] Missing columns: {missing}")
        print(f"        Required: {sensor_cols}")
        sys.exit(1)

    n_rows = len(df)
    if n_rows < window_size:
        pad = pd.concat([df.iloc[[-1]]] * (window_size - n_rows), ignore_index=True)
        df  = pd.concat([df, pad], ignore_index=True)
        print(f"[WARN] Only {n_rows} rows. Padded to {window_size}.")
        n_windows = 1
    else:
        n_windows = n_rows // window_size

    predictions, probabilities = [], []
    for i in range(n_windows):
        window = df.iloc[i * window_size : (i + 1) * window_size]
        feat   = extract_features(window, sensor_cols)
        pred_idx, proba = infer(feat, model, model_type, le)
        predictions.append(pred_idx)
        probabilities.append(proba)

    # Majority vote
    from collections import Counter
    majority_idx   = Counter(predictions).most_common(1)[0][0]
    majority_label = le.inverse_transform([majority_idx])[0]
    avg_proba      = np.mean(probabilities, axis=0)
    confidence     = avg_proba[majority_idx] * 100

    print("\n" + "=" * 50)
    print(f"  [SHOT] Predicted  : {majority_label.upper()}")
    print(f"  [CONF] Confidence : {confidence:.1f}%")
    if n_windows > 1:
        print(f"  [WIN]  Windows    : {n_windows} (majority vote)")
    print("=" * 50)
    print("\n  Full probability breakdown:")
    for idx in np.argsort(avg_proba)[::-1]:
        bar = "#" * int(avg_proba[idx] * 20)
        print(f"    {le.classes_[idx]:<18} {avg_proba[idx]*100:5.1f}%  {bar}")
    print()

    return majority_label


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Cricket Shot Predictor")
    parser.add_argument("--backend", choices=["int8", "onnx", "sklearn"],
                        default="int8",
                        help="Inference backend (default: int8 quantized ONNX)")

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", type=str,
                       help="CSV file with 9-axis sensor data")
    group.add_argument("--row",  type=str,
                       help="Comma-separated: ax,ay,az,gx,gy,gz,mx,my,mz")
    group.add_argument("--demo", action="store_true",
                       help="Demo: predict 5 random windows from training CSV")
    args = parser.parse_args()

    model, le, feature_config, model_type = load_model(args.backend)
    sensor_cols = feature_config["sensor_cols"]
    window_size = feature_config["window_size"]

    if args.file:
        print(f"[*] Loading {args.file} ...")
        df = pd.read_csv(args.file)
        df = df.drop(columns=["shot"], errors="ignore")
        df = df.drop(columns=["time"], errors="ignore")
        predict_from_df(df, model, le, feature_config, model_type)

    elif args.row:
        values = [float(v.strip()) for v in args.row.split(",")]
        if len(values) != 9:
            print(f"[ERROR] Expected 9 values, got {len(values)}")
            sys.exit(1)
        row_df = pd.DataFrame([values] * window_size, columns=sensor_cols)
        predict_from_df(row_df, model, le, feature_config, model_type)

    elif args.demo:
        print("[*] Demo: 5 random windows from cricket_9axis.csv ...")
        full_df = pd.read_csv("cricket_9axis.csv")
        for i in range(5):
            max_start  = len(full_df) - window_size
            start      = np.random.randint(0, max_start // window_size) * window_size
            window     = full_df.iloc[start : start + window_size].copy()
            true_label = window["shot"].iloc[0]
            window     = window[sensor_cols]
            print(f"\n--- Sample {i+1}  (true label: {true_label}) ---")
            predict_from_df(window, model, le, feature_config, model_type)


if __name__ == "__main__":
    main()
