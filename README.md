# 🏏 Cricket Bat Swing Analyser

A real-time cricket bat swing analysis system powered by an **ESP32 IMU sensor** and a **machine-learning shot classifier**. The system streams 9-axis sensor data over Serial/USB, renders a live 3D bat visualization, tracks 11 swing metrics in real-time, and classifies the shot type using a trained Random Forest model.

---

## 📁 Project Structure

```
Bat Swing Analysr/
├── bat_3d.py            # Main app — 3D bat visualizer + swing analyser
├── train_model.py       # Train the shot classifier from CSV data
├── predict.py           # Run inference (CLI) on new IMU data
├── wifi_monitor.py      # Serial monitor — live raw sensor data viewer
├── caliberation.py      # Collect sensor data and compute IMU offsets
├── plot.py              # Live matplotlib roll/pitch/yaw plot over Serial
├── cricket_9axis.csv    # Labelled 9-axis IMU training dataset
├── offsets.csv          # Saved IMU calibration offsets
└── model/               # Trained model artifacts (auto-generated)
    ├── shot_classifier.joblib
    ├── label_encoder.joblib
    ├── feature_config.joblib
    ├── shot_classifier.onnx
    └── shot_classifier_int8.onnx
```

---

## ✨ Features

### 3D Visualizer (`bat_3d.py`)
- Real-time **OpenGL 3D bat model** that rotates with live sensor orientation
- **Madgwick AHRS filter** fusing accelerometer + gyroscope + magnetometer (9-axis)
- Also supports 3-value Euler angle input (WiFi firmware mode)
- Live **analytics side panel** with 11 swing metrics:

| Metric | Unit |
|---|---|
| Maximum Bat Speed | m/s |
| Bat Speed at Impact | m/s |
| Power Generated | J |
| Back-lift Angle | ° |
| Downswing Angle | ° |
| Follow-through Angle | ° |
| Swing Efficiency | % |
| Time to Impact | s |
| Back-lift Direction Angle | ° |
| Downswing Direction Angle | ° |
| Bat Face Angle | ° |

- Live tip-speed mini-chart
- Swing phase detection: **Idle → Back-lift → Downswing → Follow-through**
- Press **`R`** to reset swing metrics | **`ESC`** to quit

### Shot Classifier (`train_model.py` + `predict.py`)
- Trains a **Random Forest** classifier on windowed 9-axis IMU data
- Feature engineering: statistical (mean, std, range, RMS, IQR, jerk) + physics (accel/gyro magnitude, cross-axis correlations)
- Exports models in three formats:
  - `shot_classifier.joblib` — scikit-learn pipeline (FP64)
  - `shot_classifier.onnx` — ONNX FP32
  - `shot_classifier_int8.onnx` — ONNX FP32 + ORT graph-optimized (smallest & fastest)
- `predict.py` supports **demo**, **CSV file**, and **single-row** inference modes

### Serial Monitor (`wifi_monitor.py`)
- Live connection status with **pulsing indicator**
- Displays latest 9-axis IMU or 3-value Euler values in a structured card
- Colour-coded **raw data log** (newest first)
- Auto-reconnects on disconnect

### Calibration (`caliberation.py`)
- Collects 1500 still samples from the ESP32 over Serial
- Computes per-axis mean offsets and saves them to `offsets.csv`

### Orientation Plotter (`plot.py`)
- Streams and plots **Roll / Pitch / Yaw** live using matplotlib
- Uses the Madgwick filter with calibration offsets applied

---

## ⚙️ Hardware Requirements

- **ESP32** with an IMU (e.g., MPU-9250 / MPU-6050 + magnetometer)
- The ESP32 firmware should stream CSV data over Serial at **115200 baud**
- **9-axis mode**: `ax,ay,az,gx,gy,gz,mx,my,mz` (raw LSB values)
- **Euler mode**: `roll,pitch,yaw` (degrees, for WiFi-based firmware)

Default serial port: `COM6` — change `COM_PORT` at the top of each script as needed.

---

## 🐍 Python Dependencies

Install all dependencies with:

```bash
pip install pyserial pygame PyOpenGL ahrs numpy pandas scikit-learn joblib \
            skl2onnx onnxruntime onnx matplotlib
```

| Package | Used In |
|---|---|
| `pyserial` | All serial scripts |
| `pygame` | `bat_3d.py`, `wifi_monitor.py` |
| `PyOpenGL` | `bat_3d.py`, `3dmain.py` |
| `ahrs` | `bat_3d.py`, `plot.py` |
| `numpy` | All scripts |
| `pandas` | `train_model.py`, `predict.py`, `caliberation.py` |
| `scikit-learn` | `train_model.py`, `predict.py` |
| `joblib` | `train_model.py`, `predict.py` |
| `skl2onnx` | `train_model.py` |
| `onnxruntime` | `train_model.py`, `predict.py` |
| `onnx` | `train_model.py` |
| `matplotlib` | `plot.py` |

---

## 🚀 Quick Start

### 1. Calibrate the Sensor
Place the sensor perfectly still and run:
```bash
python caliberation.py
```
Copy the printed offsets into the `OFFSETS` dict in `bat_3d.py` and `plot.py`.

### 2. Train the Shot Classifier
```bash
python train_model.py
```
This reads `cricket_9axis.csv`, trains the model, and saves all artifacts to the `model/` folder.

### 3. Run the Main Visualizer
Connect the ESP32 to `COM6`, then:
```bash
python bat_3d.py
```

### 4. Classify a Swing
```bash
# Demo (5 random windows from training CSV):
python predict.py --demo

# From a CSV file:
python predict.py --file my_swing.csv

# From a single sensor row:
python predict.py --row "0.27,-0.35,9.72,0.12,-0.05,0.08,35.3,33.9,49.3"

# Choose backend (default: int8 quantized ONNX):
python predict.py --demo --backend sklearn   # original sklearn
python predict.py --demo --backend onnx      # ONNX FP32
python predict.py --demo --backend int8      # ONNX INT8 (default)
```

### 5. Monitor Raw Serial Data
```bash
python wifi_monitor.py
```

### 6. Plot Orientation Live
```bash
python plot.py
```

---

## 📊 Dataset Format (`cricket_9axis.csv`)

The training CSV must have 10 columns:

| Column | Description |
|---|---|
| `ax` | Accelerometer X (raw LSB) |
| `ay` | Accelerometer Y (raw LSB) |
| `az` | Accelerometer Z (raw LSB) |
| `gx` | Gyroscope X (raw LSB) |
| `gy` | Gyroscope Y (raw LSB) |
| `gz` | Gyroscope Z (raw LSB) |
| `mx` | Magnetometer X |
| `my` | Magnetometer Y |
| `mz` | Magnetometer Z |
| `shot` | Shot label (e.g., `drive`, `cut`, `pull`) |

---

## 🧠 Model Details

- **Algorithm**: Random Forest (100 trees, max depth 20)
- **Window size**: 50 samples (~0.5 s at 100 Hz) with stride 10
- **Features per window**: 97 (9 statistical features × 9 axes + 8 derived physics features)
- **Preprocessing**: `StandardScaler` inside a sklearn `Pipeline`
- **Inference**: Majority vote across non-overlapping windows

---

## 🔑 Key Configuration (in `bat_3d.py`)

```python
COM_PORT       = "COM6"      # Serial port of ESP32
BAUD           = 115200      # Baud rate
SWEET_SPOT_M   = 0.60        # Sweet-spot distance from handle (m)
BAT_MASS_KG    = 1.20        # Bat mass (kg)
SPEED_THRESH   = 0.40        # Gyro magnitude to start detecting swing (m/s)
IMPACT_THRESH  = 2.0         # Minimum speed to count as impact (m/s)
SAMPLE_RATE    = 100         # Sensor sampling rate (Hz)
```

---

## 📄 License

This project is open-source. Feel free to use, modify, and share.
