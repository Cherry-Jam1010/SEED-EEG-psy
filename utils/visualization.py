from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage


def _fill_missing(grid: np.ndarray, mask: np.ndarray) -> np.ndarray:
    filled = grid.copy()
    missing = ~mask
    if not missing.any():
        return filled

    filled[missing] = np.nanmean(filled[mask])
    for _ in range(4):
        blurred = ndimage.uniform_filter(filled, size=3, mode="nearest")
        filled[missing] = blurred[missing]
    return filled


def upsample_grid(grid: np.ndarray, mask: np.ndarray, image_size: int) -> np.ndarray:
    filled = _fill_missing(grid, mask)
    zoom = image_size / grid.shape[0]
    topo = ndimage.zoom(filled, zoom=zoom, order=3)

    yy, xx = np.mgrid[:image_size, :image_size]
    center = (image_size - 1) / 2.0
    radius = image_size * 0.46
    scalp_mask = (xx - center) ** 2 + (yy - center) ** 2 <= radius ** 2
    topo = np.where(scalp_mask, topo, np.nan)

    finite = topo[np.isfinite(topo)]
    if finite.size:
        topo = (topo - finite.min()) / max(finite.max() - finite.min(), 1e-6)
    return np.nan_to_num(topo, nan=0.0).astype(np.float32)


def render_topomap_png(topomap: np.ndarray, path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "matplotlib is required to export topomap PNG files."
        ) from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(4, 4), dpi=128)
    ax = fig.add_subplot(111)
    ax.imshow(topomap, cmap="coolwarm", interpolation="bilinear", origin="lower")
    ax.set_axis_off()
    fig.tight_layout(pad=0)
    fig.savefig(path, bbox_inches="tight", pad_inches=0, transparent=True)
    plt.close(fig)
