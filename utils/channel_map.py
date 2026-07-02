from __future__ import annotations

from typing import Dict, List, Tuple


CHANNEL_NAMES: List[str] = [
    "Fp1", "Fpz", "Fp2", "AF3", "AF4",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8",
    "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POz", "PO4", "PO6", "PO8",
    "CB1", "O1", "Oz", "O2", "CB2",
]

CHANNEL_INDEX: Dict[str, int] = {name: index for index, name in enumerate(CHANNEL_NAMES)}

CHANNEL_GRID_8X8: List[List[str | None]] = [
    [None, "Fp1", "Fpz", "Fp2", None, None, None, None],
    [None, "AF3", None, None, "AF4", None, None, None],
    ["F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6"],
    ["FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6"],
    ["T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6"],
    ["TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"],
    ["P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6"],
    ["PO7", "PO5", "PO3", "O1", "Oz", "O2", "PO4", "PO6"],
]

# Extra channels not placed on the compact 8x8 board are gently merged with nearest neighbours.
CHANNEL_FALLBACK_NEIGHBORS: Dict[str, str] = {
    "F8": "F6",
    "FT8": "FC6",
    "T8": "C6",
    "TP8": "CP6",
    "P8": "P6",
    "POz": "Oz",
    "PO8": "PO6",
    "CB1": "O1",
    "CB2": "O2",
}


def channel_grid_index() -> Dict[str, Tuple[int, int]]:
    mapping: Dict[str, Tuple[int, int]] = {}
    for row, row_values in enumerate(CHANNEL_GRID_8X8):
        for col, name in enumerate(row_values):
            if name is not None:
                mapping[name] = (row, col)
    for name, neighbor in CHANNEL_FALLBACK_NEIGHBORS.items():
        mapping[name] = mapping[neighbor]
    return mapping
