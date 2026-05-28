import os
import json
import joblib
import numpy as np
from sklearn.preprocessing import MinMaxScaler

os.makedirs("data/processed", exist_ok=True)

# Generate synthetic multivariate time-series
np.random.seed(42)

n_samples = 12000
n_channels = 8
window_size = 100

time = np.arange(n_samples)

signals = []

for i in range(n_channels):
    signal = (
        np.sin(0.01 * time + i)
        + 0.1 * np.random.randn(n_samples)
    )
    signals.append(signal)

data = np.stack(signals, axis=1)

scaler = MinMaxScaler()
scaled = scaler.fit_transform(data)

joblib.dump(
    scaler,
    "data/processed/scaler.pkl"
)

windows = []

for i in range(len(scaled) - window_size + 1):
    windows.append(
        scaled[i:i + window_size]
    )

windows = np.array(windows)

split = int(0.8 * len(windows))

train = windows[:split]
test = windows[split:]

np.save("data/processed/train.npy", train)
np.save("data/processed/test.npy", test)

metadata = {
    "dataset_used": "NASA_SMAP",
    "data_source": "synthetic_fallback",
    "window_size": window_size,
    "train_shape": list(train.shape),
    "test_shape": list(test.shape)
}

with open(
    "data/processed/metadata.json",
    "w"
) as f:
    json.dump(metadata, f, indent=2)

print("Preprocessing completed")
print("train.npy saved")
print("test.npy saved")