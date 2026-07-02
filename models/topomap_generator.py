from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np

from hw_cnn_eeg_emotion.config import (
    BAND_NAMES,
    DEFAULT_CACHE_MANIFEST,
    DEFAULT_TOPO_DIR,
    DEFAULT_TOPO_SIZE,
    EMOTION_NAMES,
)
from hw_cnn_eeg_emotion.data.preprocess import ManifestRow, load_feature, read_manifest
from hw_cnn_eeg_emotion.models.channel_encoder import ChannelGridEncoder, flatten_feature_to_channel_band
from hw_cnn_eeg_emotion.utils.visualization import render_topomap_png, upsample_grid


def build_emotion_channel_means(rows: Sequence[ManifestRow]) -> Dict[int, np.ndarray]:
    grouped: Dict[int, List[np.ndarray]] = {label_id: [] for label_id in EMOTION_NAMES}
    for row in rows:
        feature = load_feature(row.feature_path)
        channel_band = flatten_feature_to_channel_band(feature)
        grouped[row.label_id].append(channel_band.mean(axis=0))
    return {label_id: np.stack(items, axis=0).mean(axis=0) for label_id, items in grouped.items()}


def export_topomaps(
    emotion_channel_band_means: Dict[int, np.ndarray],
    output_dir: Path,
    image_size: int = DEFAULT_TOPO_SIZE,
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder = ChannelGridEncoder()

    payload: Dict[str, object] = {"image_size": image_size, "emotions": {}}
    for label_id, channel_band_mean in emotion_channel_band_means.items():
        channel_mean = channel_band_mean.mean(axis=1)
        encoded = encoder.encode(channel_mean)
        topo = upsample_grid(encoded.grid, encoded.mask, image_size)
        png_path = output_dir / f"{EMOTION_NAMES[label_id].lower()}.png"
        try:
            render_topomap_png(topo, png_path)
            image_path = str(png_path.resolve())
        except ModuleNotFoundError:
            image_path = None
        payload["emotions"][str(label_id)] = {
            "label_id": label_id,
            "emotion": EMOTION_NAMES[label_id],
            "channel_mean": channel_mean.tolist(),
            "band_mean": channel_band_mean.mean(axis=0).tolist(),
            "band_names": BAND_NAMES,
            "grid8x8": np.nan_to_num(encoded.grid, nan=0.0).tolist(),
            "mask8x8": encoded.mask.astype(int).tolist(),
            "topomap128": topo.tolist(),
            "image_path": image_path,
        }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate educational EEG topomap templates from cached features.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_TOPO_DIR)
    parser.add_argument("--image-size", type=int, default=DEFAULT_TOPO_SIZE)
    args = parser.parse_args()

    rows = read_manifest(args.manifest)
    means = build_emotion_channel_means(rows)
    payload = export_topomaps(means, args.output_dir, args.image_size)
    json_path = args.output_dir / "topomaps.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Topomap json written to: {json_path}")


if __name__ == "__main__":
    main()
