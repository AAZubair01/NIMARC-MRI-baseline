"""
NIMARC-MRI baseline 2D U-Net (v8).

Architecture exactly matches the released checkpoint `best_model_ft.pth`
(7,701,825 parameters) as described in:

    Zubair et al., "NIMARC-MRI: Abdominal HASTE Dataset and a Baseline U-Net
    Exposing the Synthetic-to-Real Gap in Low-Resource Motion Correction",
    MICCAI MIRASOL 2026 (Springer LNCS).

Input : single-channel 256x256 magnitude slice, intensity in [0, 1]
Output: single-channel corrected slice (raw network output, no activation)
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two 3x3 convolutions, each followed by BatchNorm + ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet2D(nn.Module):
    """2D U-Net, filters 64 -> 128 -> 256 -> 512 (bottleneck), 7,701,825 params."""

    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_filters: int = 64):
        super().__init__()
        f = base_filters
        self.enc1 = ConvBlock(in_channels, f)          # 1 -> 64
        self.enc2 = ConvBlock(f, f * 2)                # 64 -> 128
        self.enc3 = ConvBlock(f * 2, f * 4)            # 128 -> 256
        self.bottleneck = ConvBlock(f * 4, f * 8)      # 256 -> 512

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(f * 8, f * 4)            # cat(256 up, 256 skip) -> 256
        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(f * 4, f * 2)            # cat(128 up, 128 skip) -> 128
        self.up1 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(f * 2, f)                # cat(64 up, 64 skip) -> 64

        self.out = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


def load_model(weights_path: str, device: str = "cpu") -> UNet2D:
    """Instantiate UNet2D and load the released checkpoint."""
    model = UNet2D()
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)  # strict=True: fails loudly on mismatch
    model.to(device).eval()
    return model


if __name__ == "__main__":
    m = UNet2D()
    n = sum(p.numel() for p in m.parameters())
    print(f"UNet2D parameters: {n:,}")
    x = torch.randn(1, 1, 256, 256)
    print(f"forward OK: {x.shape} -> {m(x).shape}")
