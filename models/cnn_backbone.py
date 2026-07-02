from __future__ import annotations

import torch
import torch.nn as nn

from hw_cnn_eeg_emotion.config import N_CLASSES
from hw_cnn_eeg_emotion.models.channel_encoder import FeatureBandProjector


class EEG1DCNN(nn.Module):
    def __init__(self, n_classes: int = N_CLASSES, dropout: float = 0.5) -> None:
        super().__init__()
        self.projector = FeatureBandProjector()
        self.features = nn.Sequential(
            nn.Conv1d(62, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.projector(x)
        x = self.features(x)
        return self.classifier(x)

