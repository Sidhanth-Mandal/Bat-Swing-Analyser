import serial
import time
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from ahrs.filters import Madgwick

# 🔧 CONFIG
PORT = "COM6"   # change this
BAUD = 115200

# Load calibration offsets
offsets = {
    'AccX' :-695.744 , 
'AccY' : -24.389333333333333,
'AccZ' :19873.714666666667,
'GyroX' : 39.86933333333333,
'GyroY' :67.09066666666666,
'GyroZ' :142.32933333333332,
'MagX' :-71.41,
'MagY':-39.071099999999994,
'MagZ':-48.3195,
}

# 🔁 Serial
ser = serial.Serial(PORT, BAUD, timeout=1)
time.sleep(2)

# 🧠 Madgwick filter
madgwick = Madgwick(sampleperiod=1/100, beta=0.1)
q = np.array([1.0, 0.0, 0.0, 0.0])  # initial quaternion

# 📊 Plot buffers
window = 200
roll_data = deque(maxlen=window)
pitch_data = deque(maxlen=window)
yaw_data = deque(maxlen=window)

plt.ion()
fig, ax = plt.subplots()
line1, = ax.plot([], [], label="Roll")
line2, = ax.plot([], [], label="Pitch")
line3, = ax.plot([], [], label="Yaw")

ax.set_ylim(-180, 180)
ax.legend()

def quaternion_to_euler(q):
    w, x, y, z = q

    roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(2*(w*y - z*x))
    yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))

    return np.degrees([roll, pitch, yaw])

print("Streaming... Move sensor")

while True:
    try:
        line = ser.readline().decode().strip()

        if not line or line == "START":
            continue

        vals = list(map(float, line.split(',')))

        if len(vals) != 9:
            continue

        # Raw values
        ax_raw, ay_raw, az_raw, gx_raw, gy_raw, gz_raw, mx_raw, my_raw, mz_raw = vals

        # 🔧 Apply calibration
        # 🔧 Apply calibration (RENAMED VARIABLES)
        acc_x = (ax_raw - offsets["AccX"]) / 16384.0
        acc_y = (ay_raw - offsets["AccY"]) / 16384.0
        acc_z = (az_raw - offsets["AccZ"]) / 16384.0

        gx = (gx_raw - offsets["GyroX"]) * (np.pi / 180.0) / 131.0
        gy = (gy_raw - offsets["GyroY"]) * (np.pi / 180.0) / 131.0
        gz = (gz_raw - offsets["GyroZ"]) * (np.pi / 180.0) / 131.0

        mx = mx_raw - offsets["MagX"]
        my = my_raw - offsets["MagY"]
        mz = mz_raw - offsets["MagZ"]

        # 🧠 Update filter
        q = madgwick.updateMARG(
    q,
    gyr=[gx, gy, gz],
    acc=[acc_x, acc_y, acc_z],
    mag=[mx, my, mz]
)

        # Convert to angles
        roll, pitch, yaw = quaternion_to_euler(q)

        # Store
        roll_data.append(roll)
        pitch_data.append(pitch)
        yaw_data.append(yaw)

        # 📊 Update plot
        line1.set_data(range(len(roll_data)), roll_data)
        line2.set_data(range(len(pitch_data)), pitch_data)
        line3.set_data(range(len(yaw_data)), yaw_data)

        ax.set_xlim(0, len(roll_data))

        plt.draw()
        plt.pause(0.001)

    except KeyboardInterrupt:
        break

ser.close()