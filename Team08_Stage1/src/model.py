"""Original small CNN. No pretrained weights or named backbone."""

import torch
from torch import nn


class ScratchCNN(nn.Module):
    def __init__(self, dropout: bool = False):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AvgPool2d(kernel_size=5),
        )
        layers = [nn.Flatten(), nn.Linear(64 * 5 * 5, 128), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(p=0.3))
        layers.append(nn.Linear(128, 6))
        self.classifier = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))
