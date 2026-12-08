"""
define_model_wifi.py — the WiFi CSI presence classifier architecture.

SimpleCNN2D_BN: a small 2D-CNN (bn0 -> conv1 -> conv2 -> optional SE
attention -> pool -> FC) over CSI window tensors, batch-normalized,
quantization (QAT) friendly. Trained with float or QAT precision by main.py.

Imported by main.py — not run directly.
"""
import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: (B, C, H, W)
        w = x.mean(dim=(2, 3))          # squeeze: (B, C)
        w = self.fc(w).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        return x * w                    # scale channels


class SimpleCNN2D_BN(nn.Module):

    def __init__(self, in_channels=52, num_classes=2, k=3, dropout_p=0.2, channel_drop_p=0.1, use_se=True):
        super(SimpleCNN2D_BN, self).__init__()
        c1, c2, c3 = 16, 32, 64

        self.bn0      = nn.BatchNorm2d(in_channels)
        self.conv1    = nn.Conv2d(in_channels, c1, kernel_size=(1, k), padding=(0, k // 2), bias=False)
        self.bn1      = nn.BatchNorm2d(c1)
        self.relu1    = nn.ReLU(inplace=True)
        self.conv2    = nn.Conv2d(c1, c2, kernel_size=(1, k), padding=(0, k // 2), bias=False)
        self.bn2      = nn.BatchNorm2d(c2)
        self.relu2    = nn.ReLU(inplace=True)

        self.se        = SEBlock(c2, reduction=4) if use_se else nn.Identity()
        self.dropout2d = nn.Dropout2d(p=channel_drop_p)
        self.pool      = nn.AdaptiveMaxPool2d((1, 1))
        self.dropout   = nn.Dropout(p=dropout_p)
        self.fc        = nn.Linear(c2, num_classes)

    def forward(self, x):
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.bn0(x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.se(x)
        x = self.dropout2d(x)
        x = self.pool(x).view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x
