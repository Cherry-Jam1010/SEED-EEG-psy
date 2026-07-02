from __future__ import annotations

import gzip
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from hw_cnn_eeg_emotion.config import PACKAGE_ROOT


BRAINBROWSER_ROOT = PACKAGE_ROOT / "brainbrowser-2.5.5" / "brainbrowser-2.5.5"
BRAINBROWSER_BUILD_DIR = BRAINBROWSER_ROOT / "build" / "brainbrowser-2.5.5"
BRAINBROWSER_ASSET_DIR = PACKAGE_ROOT / "server" / "static" / "brainbrowser-assets"
BRAINBROWSER_MODEL_PATH = BRAINBROWSER_ASSET_DIR / "brain-surface.obj"
BRAINBROWSER_COLOR_MAP_PATH = BRAINBROWSER_ASSET_DIR / "emotion-spectrum.txt"
BRAINBROWSER_INTENSITY_DIR = BRAINBROWSER_ASSET_DIR / "intensity"

_COLOR_PALETTE = [
    (38, 65, 128),
    (97, 139, 205),
    (237, 240, 242),
    (245, 171, 131),
    (205, 61, 58),
]


def ensure_brainbrowser_assets(topomaps: Dict[str, object]) -> Dict[str, Path]:
    BRAINBROWSER_ASSET_DIR.mkdir(parents=True, exist_ok=True)
    BRAINBROWSER_INTENSITY_DIR.mkdir(parents=True, exist_ok=True)

    source_model = BRAINBROWSER_ROOT / "examples" / "models" / "brain-surface.obj.gz"
    _ensure_gzip_unpacked(source_model, BRAINBROWSER_MODEL_PATH)
    _ensure_color_map(BRAINBROWSER_COLOR_MAP_PATH)

    vertices = _read_mni_obj_vertices(BRAINBROWSER_MODEL_PATH)
    bounds = _compute_bounds(vertices)

    emotions = topomaps.get("emotions", {})
    for label_id_str, emotion_payload in emotions.items():
        label_id = int(label_id_str)
        output_path = BRAINBROWSER_INTENSITY_DIR / f"emotion_{label_id}.txt"
        _write_intensity_file(output_path, vertices, bounds, emotion_payload["topomap128"])

    return {
        "build_dir": BRAINBROWSER_BUILD_DIR,
        "asset_dir": BRAINBROWSER_ASSET_DIR,
        "model_path": BRAINBROWSER_MODEL_PATH,
        "color_map_path": BRAINBROWSER_COLOR_MAP_PATH,
        "intensity_dir": BRAINBROWSER_INTENSITY_DIR,
    }


def _ensure_gzip_unpacked(source_path: Path, output_path: Path) -> None:
    if output_path.exists() and output_path.stat().st_size > 0:
        return
    with gzip.open(source_path, "rb") as source_file:
        output_path.write_bytes(source_file.read())


def _ensure_color_map(output_path: Path) -> None:
    if output_path.exists() and output_path.stat().st_size > 0:
        return

    lines: List[str] = []
    total_steps = 256
    for step in range(total_steps):
        t = step / (total_steps - 1)
        r, g, b = _interpolate_color(_COLOR_PALETTE, t)
        lines.append(f"{r / 255:.12f}    {g / 255:.12f}    {b / 255:.12f}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _interpolate_color(palette: List[Tuple[int, int, int]], t: float) -> Tuple[int, int, int]:
    scaled = t * (len(palette) - 1)
    index = min(len(palette) - 2, int(scaled))
    local_t = scaled - index
    start = palette[index]
    end = palette[index + 1]
    return tuple(int(round(start[i] + (end[i] - start[i]) * local_t)) for i in range(3))


def _read_mni_obj_vertices(model_path: Path) -> List[Tuple[float, float, float]]:
    with model_path.open("r", encoding="utf-8") as handle:
        header = handle.readline().strip().split()
        if not header or header[0] != "P":
            raise ValueError(f"Unexpected MNI OBJ header in {model_path}")
        num_vertices = int(header[-1])
        vertices = []
        for _ in range(num_vertices):
            x_str, y_str, z_str = handle.readline().split()[:3]
            vertices.append((float(x_str), float(y_str), float(z_str)))
    return vertices


def _compute_bounds(vertices: Iterable[Tuple[float, float, float]]) -> Dict[str, float]:
    xs, ys, zs = zip(*vertices)
    return {
        "min_x": min(xs),
        "max_x": max(xs),
        "min_y": min(ys),
        "max_y": max(ys),
        "min_z": min(zs),
        "max_z": max(zs),
    }


def _write_intensity_file(
    output_path: Path,
    vertices: List[Tuple[float, float, float]],
    bounds: Dict[str, float],
    topomap: List[List[float]],
) -> None:
    values = [_vertex_intensity(vertex, bounds, topomap) for vertex in vertices]
    output_path.write_text("\n".join(f"{value:.6f}" for value in values) + "\n", encoding="utf-8")


def _vertex_intensity(
    vertex: Tuple[float, float, float],
    bounds: Dict[str, float],
    topomap: List[List[float]],
) -> float:
    x, y, z = vertex
    norm_x = _normalize(x, bounds["min_x"], bounds["max_x"])
    norm_y = _normalize(y, bounds["min_y"], bounds["max_y"])
    norm_z = _normalize(z, bounds["min_z"], bounds["max_z"])

    row = int(round((1.0 - norm_y) * (len(topomap) - 1)))
    col = int(round(norm_x * (len(topomap[0]) - 1)))
    row = max(0, min(len(topomap) - 1, row))
    col = max(0, min(len(topomap[0]) - 1, col))

    base = float(topomap[row][col])
    superior_weight = 0.45 + 0.55 * norm_z
    return max(0.0, min(1.0, base * superior_weight))


def _normalize(value: float, minimum: float, maximum: float) -> float:
    scale = maximum - minimum
    if scale <= 1e-8:
        return 0.5
    return (value - minimum) / scale
