import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn

from src.model import TCNAutoencoder

train_data = np.load("data/processed/train.npy")

samples, window_size, channels = train_data.shape

train_tensor = torch.tensor(
    train_data.transpose(0, 2, 1),
    dtype=torch.float32
)

model = TCNAutoencoder(
    in_channels=channels,
    window_size=window_size
)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 5

model.train()

for epoch in range(epochs):

    optimizer.zero_grad()

    reconstruction, _ = model(train_tensor)

    loss = criterion(
        reconstruction,
        train_tensor
    )

    loss.backward()

    optimizer.step()

    print(
        f"Epoch {epoch+1}/{epochs} Loss={loss.item():.6f}"
    )

Path("models").mkdir(exist_ok=True)

torch.save(
    model.state_dict(),
    "models/tcn_autoencoder.pth"
)

print("Model Saved Successfully")