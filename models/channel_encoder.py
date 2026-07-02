from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from hw_cnn_eeg_emotion.config import N_BANDS, N_CHANNELS
from hw_cnn_eeg_emotion.utils.channel_map import CHANNEL_INDEX, CHANNEL_NAMES, channel_grid_index


class FeatureBandProjector(nn.Module):
    """Learn a shared 5-band weighting per EEG channel."""

    def __init__(self, n_channels: int = N_CHANNELS, n_bands: int = N_BANDS) -> None:
        super().__init__()
        self.band_logits = nn.Parameter(torch.zeros(n_channels, n_bands))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [batch, time, channels, bands], got {tuple(x.shape)}")
        weights = torch.softmax(self.band_logits, dim=-1)
        projected = (x * weights.unsqueeze(0).unsqueeze(0)).sum(dim=-1)
        return projected.transpose(1, 2).contiguous()

    def export_band_weights(self) -> np.ndarray:
        weights = torch.softmax(self.band_logits.detach().cpu(), dim=-1)
        return weights.numpy()


@dataclass(frozen=True)
class GridEncoding:
    grid: np.ndarray
    mask: np.ndarray


class ChannelGridEncoder:
    def __init__(self) -> None:
        self._grid_map = channel_grid_index()

    def encode(self, channel_values: Sequence[float]) -> GridEncoding:
        values = np.asarray(channel_values, dtype=np.float32)
        if values.shape != (N_CHANNELS,):
            raise ValueError(f"Expected {N_CHANNELS} channel values, got shape {values.shape}")
        grid = np.full((8, 8), np.nan, dtype=np.float32)
        mask = np.zeros((8, 8), dtype=bool)
        for name, channel_idx in CHANNEL_INDEX.items():
            row, col = self._grid_map[name]
            grid[row, col] = values[channel_idx]
            mask[row, col] = True
        return GridEncoding(grid=grid, mask=mask)


def flatten_feature_to_channel_band(feature: np.ndarray) -> np.ndarray:
    if feature.ndim != 2 or feature.shape[1] != N_CHANNELS * N_BANDS:
        raise ValueError(f"Expected feature shape [time, {N_CHANNELS * N_BANDS}], got {feature.shape}")
    return feature.reshape(feature.shape[0], N_CHANNELS, N_BANDS)

