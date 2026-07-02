from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np

from hw_cnn_eeg_emotion.config import (
    DEFAULT_CACHE_MANIFEST,
    DEFAULT_OUTPUT_DIR,
    EMOTION_NAMES,
    N_BANDS,
    N_CHANNELS,
)


@dataclass(frozen=True)
class ManifestRow:
    subject_id: int
    session_id: int
    trial_id: int
    label_id: int
    emotion: str
    seq_len: int
    feature_dim: int
    feature_path: Path


def read_manifest(path: Path) -> List[ManifestRow]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = [
            ManifestRow(
                subject_id=int(row["subject_id"]),
                session_id=int(row["session_id"]),
                trial_id=int(row["trial_id"]),
                label_id=int(row["label_id"]),
                emotion=row["emotion"],
                seq_len=int(row["seq_len"]),
                feature_dim=int(row["feature_dim"]),
                feature_path=Path(row["feature_path"]),
            )
            for row in reader
        ]
    return rows


def load_feature(path: Path) -> np.ndarray:
    feature = np.load(path).astype(np.float32)
    if feature.ndim != 2:
        raise ValueError(f"Expected 2D feature array in {path}, got shape {feature.shape}")
    return feature


def feature_to_channel_band(feature: np.ndarray) -> np.ndarray:
    if feature.shape[1] != N_CHANNELS * N_BANDS:
        raise ValueError(
            f"Expected feature dim {N_CHANNELS * N_BANDS}, got {feature.shape[1]}"
        )
    return feature.reshape(feature.shape[0], N_CHANNELS, N_BANDS)


def summarize_manifest(rows: Sequence[ManifestRow]) -> Dict[str, object]:
    counts: Dict[str, int] = {name: 0 for name in EMOTION_NAMES.values()}
    lengths = []
    for row in rows:
        counts[row.emotion] += 1
        lengths.append(row.seq_len)
    return {
        "num_subjects": len({row.subject_id for row in rows}),
        "num_trials": len(rows),
        "feature_dim": rows[0].feature_dim if rows else 0,
        "time_steps_min": int(min(lengths)) if lengths else 0,
        "time_steps_max": int(max(lengths)) if lengths else 0,
        "time_steps_mean": float(np.mean(lengths)) if lengths else 0.0,
        "trials_per_emotion": counts,
    }


def compute_class_channel_statistics(rows: Sequence[ManifestRow]) -> Dict[str, object]:
    grouped: Dict[int, List[np.ndarray]] = {label_id: [] for label_id in EMOTION_NAMES}
    for row in rows:
        feature = load_feature(row.feature_path)
        channel_band = feature_to_channel_band(feature)
        grouped[row.label_id].append(channel_band.mean(axis=0))

    payload: Dict[str, object] = {}
    for label_id, tensors in grouped.items():
        stack = np.stack(tensors, axis=0)
        payload[str(label_id)] = {
            "emotion": EMOTION_NAMES[label_id],
            "channel_band_mean": stack.mean(axis=0).tolist(),
            "channel_band_std": stack.std(axis=0).tolist(),
            "num_trials": int(stack.shape[0]),
        }
    return payload


def export_trial_preview(rows: Sequence[ManifestRow], limit: int) -> List[Dict[str, object]]:
    preview = []
    for row in rows[:limit]:
        preview.append(
            {
                "subject_id": row.subject_id,
                "trial_id": row.trial_id,
                "label_id": row.label_id,
                "emotion": row.emotion,
                "seq_len": row.seq_len,
                "feature_path": str(row.feature_path),
            }
        )
    return preview


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and summarize cached SEED-VII DE features.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "preprocess")
    parser.add_argument("--preview-limit", type=int, default=8)
    args = parser.parse_args()

    rows = read_manifest(args.manifest)
    summary = summarize_manifest(rows)
    stats = compute_class_channel_statistics(rows)

    summary_path = args.output_dir / "summary.json"
    class_stats_path = args.output_dir / "class_channel_stats.json"
    preview_path = args.output_dir / "preview.json"

    write_json(summary_path, summary)
    write_json(class_stats_path, stats)
    write_json(preview_path, {"trials": export_trial_preview(rows, args.preview_limit)})

    print(f"Manifest summary written to: {summary_path}")
    print(f"Class channel statistics written to: {class_stats_path}")
    print(f"Trial preview written to: {preview_path}")


if __name__ == "__main__":
    main()

