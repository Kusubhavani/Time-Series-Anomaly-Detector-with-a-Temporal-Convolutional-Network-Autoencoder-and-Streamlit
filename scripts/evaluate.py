import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from src.model import TCNAutoencoder

Path("results").mkdir(exist_ok=True)

test = np.load("data/processed/test.npy")

samples, window_size, channels = test.shape

test_tensor = torch.tensor(
    test.transpose(0, 2, 1),
    dtype=torch.float32
)

model = TCNAutoencoder(
    in_channels=channels,
    window_size=window_size
)

model.load_state_dict(
    torch.load(
        "models/tcn_autoencoder.pth",
        map_location="cpu"
    )
)

model.eval()

with torch.no_grad():
    reconstruction, _ = model(test_tensor)

errors = (
    (test_tensor - reconstruction) ** 2
)

sample_errors = errors.mean(
    dim=(1, 2)
).numpy()

channel_errors = errors.mean(
    dim=2
).numpy()

np.save(
    "results/channel_errors.npy",
    channel_errors
)

reconstruction_np = (
    reconstruction
    .permute(0, 2, 1)
    .numpy()
)

# dashboard expects 2D series
test_series = test[:, -1, :]
reconstruction_series = reconstruction_np[:, -1, :]

np.save(
    "data/processed/test_series.npy",
    test_series
)

np.save(
    "results/reconstruction.npy",
    reconstruction_series
)

ema = pd.Series(sample_errors).ewm(
    span=10
).mean()

scores = pd.DataFrame({
    "timestamp": range(len(sample_errors)),
    "raw_error": sample_errors,
    "smoothed_error": ema
})

scores.to_csv(
    "results/anomaly_scores.csv",
    index=False
)

threshold = np.percentile(
    ema,
    99
)

anomalies = scores[
    scores["smoothed_error"] > threshold
]

anomalies.to_csv(
    "results/anomalies_percentile.csv",
    index=False
)

anomalies.to_csv(
    "results/anomalies_pot.csv",
    index=False
)

print("Evaluation Complete")