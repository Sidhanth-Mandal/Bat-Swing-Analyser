import serial
import time
import pandas as pd


PORT = "COM6"   
BAUD = 115200

SAMPLES = 1500

ser = serial.Serial(PORT, BAUD, timeout=1)
time.sleep(2)  # wait for connection

data = []

print("Collecting data... Keep sensor STILL")

while len(data) < SAMPLES:
    line = ser.readline().decode('utf-8').strip()

    if not line or line == "START":
        continue

    try:
        values = list(map(float, line.split(',')))

        if len(values) == 9:
            data.append(values)
            print(f"{len(data)}/{SAMPLES}", end="\r")

    except:
        continue

ser.close()

print("\nData collection complete!")

# Create DataFrame
columns = [
    "AccX","AccY","AccZ",
    "GyroX","GyroY","GyroZ",
    "MagX","MagY","MagZ"
]

df = pd.DataFrame(data, columns=columns)

# Save CSV
df.to_csv("raw_data.csv", index=False)
print("Saved to raw_data.csv")

#  CALIBRATION (mean offsets)
offsets = df.mean()

print("\n=== CALIBRATION OFFSETS ===")
print(offsets)

# Save offsets
offsets.to_csv("offsets.csv")
print("\nOffsets saved to offsets.csv")