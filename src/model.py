import torch
import torch.nn as nn


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, :-self.chomp_size]


class CausalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
        )
        self.chomp = Chomp1d(padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.chomp(self.conv(x))


class TCNResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(in_channels, out_channels, kernel_size, dilation),
            nn.ReLU(),
            nn.BatchNorm1d(out_channels),
            nn.Dropout(dropout),
            CausalConv1d(out_channels, out_channels, kernel_size, dilation),
            nn.ReLU(),
            nn.BatchNorm1d(out_channels),
            nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.downsample is None else self.downsample(x)
        out = self.net(x)
        return self.activation(out + residual)


class TCNEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, num_layers: int, kernel_size: int, latent_dim: int):
        super().__init__()
        blocks = []
        current = in_channels
        for i in range(num_layers):
            dilation = 2 ** i
            blocks.append(TCNResidualBlock(current, hidden_channels, kernel_size, dilation))
            current = hidden_channels
        self.tcn = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.to_latent = nn.Linear(hidden_channels, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tcn(x)
        pooled = self.pool(h).squeeze(-1)
        z = self.to_latent(pooled)
        return z


class TCNDecoder(nn.Module):
    def __init__(self, out_channels: int, hidden_channels: int, num_layers: int, kernel_size: int, latent_dim: int, window_size: int):
        super().__init__()
        self.window_size = window_size
        self.from_latent = nn.Linear(latent_dim, hidden_channels * window_size)
        blocks = []
        current = hidden_channels
        for i in range(num_layers - 1, -1, -1):
            dilation = 2 ** i
            blocks.append(TCNResidualBlock(current, hidden_channels, kernel_size, dilation))
        self.tcn = nn.Sequential(*blocks)
        self.output_conv = nn.Conv1d(hidden_channels, out_channels, kernel_size=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_latent(z).view(z.shape[0], -1, self.window_size)
        h = self.tcn(h)
        out = self.output_conv(h)
        return out


class TCNAutoencoder(nn.Module):
    def __init__(self, in_channels: int, window_size: int, hidden_channels: int = 32, num_layers: int = 4, kernel_size: int = 3, latent_dim: int = 32):
        super().__init__()
        self.encoder = TCNEncoder(in_channels, hidden_channels, num_layers, kernel_size, latent_dim)
        self.decoder = TCNDecoder(in_channels, hidden_channels, num_layers, kernel_size, latent_dim, window_size)

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


class LSTMAutoencoder(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int = 64, latent_dim: int = 32, num_layers: int = 1):
        super().__init__()
        self.encoder = nn.LSTM(
            input_size=in_channels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.out = nn.Linear(hidden_dim, in_channels)

    def forward(self, x: torch.Tensor):
        encoded, _ = self.encoder(x)
        z = self.to_latent(encoded[:, -1, :])
        repeated = self.from_latent(z).unsqueeze(1).repeat(1, x.size(1), 1)
        decoded, _ = self.decoder(repeated)
        recon = self.out(decoded)
        return recon, z
