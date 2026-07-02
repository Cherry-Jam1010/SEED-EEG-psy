from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from hw_cnn_eeg_emotion.config import (
    DEFAULT_CACHE_MANIFEST,
    DEFAULT_MODEL_DIR,
    DEFAULT_TOPO_DIR,
    DEFAULT_WINDOW_LEN,
    DEFAULT_WINDOW_STRIDE,
    EDUCATIONAL_NOTES,
    EMOTION_NAMES,
)
from hw_cnn_eeg_emotion.data.preprocess import ManifestRow, load_feature, read_manifest
from hw_cnn_eeg_emotion.models.channel_encoder import flatten_feature_to_channel_band
from hw_cnn_eeg_emotion.models.cnn_backbone import EEG1DCNN


def normalize_window(window: np.ndarray) -> np.ndarray:
    mean = window.mean(axis=0, keepdims=True)
    std = window.std(axis=0, keepdims=True)
    return (window - mean) / np.maximum(std, 1e-6)


def window_starts(seq_len: int, window_len: int, stride: int) -> List[int]:
    return list(range(0, max(seq_len - window_len + 1, 0), stride))


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def ranked_probabilities(probabilities: np.ndarray) -> List[Dict[str, object]]:
    return sorted(
        [
            {
                "label_id": int(label_id),
                "emotion": EMOTION_NAMES[label_id],
                "probability": float(probability),
                "note": EDUCATIONAL_NOTES[label_id],
            }
            for label_id, probability in enumerate(probabilities)
        ],
        key=lambda item: item["probability"],
        reverse=True,
    )


def build_prototypes(rows: Sequence[ManifestRow]) -> Dict[int, np.ndarray]:
    grouped: Dict[int, List[np.ndarray]] = {label_id: [] for label_id in EMOTION_NAMES}
    for row in rows:
        feature = flatten_feature_to_channel_band(load_feature(row.feature_path))
        grouped[row.label_id].append(feature.mean(axis=0))
    return {label_id: np.stack(items, axis=0).mean(axis=0) for label_id, items in grouped.items()}


def prototype_predict(feature: np.ndarray, prototypes: Dict[int, np.ndarray]) -> Dict[str, object]:
    query = feature.mean(axis=0).reshape(-1)
    scores = []
    for label_id in sorted(prototypes):
        prototype = prototypes[label_id].reshape(-1)
        distance = np.linalg.norm(query - prototype)
        scores.append(-distance)
    probabilities = softmax(np.asarray(scores, dtype=np.float32))
    ranked = ranked_probabilities(probabilities)
    return {
        "backend": "prototype",
        "predicted_label_id": ranked[0]["label_id"],
        "predicted_emotion": ranked[0]["emotion"],
        "probabilities": ranked,
        "window_count": 1,
    }


def load_model(checkpoint_path: Path) -> tuple[Dict[str, object], EEG1DCNN]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = EEG1DCNN(dropout=float(checkpoint.get("dropout", 0.5)))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return checkpoint, model


def model_predict(feature: np.ndarray, model: EEG1DCNN, window_len: int, stride: int) -> Dict[str, object]:
    starts = window_starts(feature.shape[0], window_len, stride)
    if not starts:
        raise ValueError(f"Feature sequence too short for window_len={window_len}")

    windows = []
    summaries = []
    for start in starts:
        stop = start + window_len
        window = normalize_window(feature[start:stop])
        windows.append(window)
    tensor = torch.from_numpy(np.stack(windows, axis=0).astype(np.float32))
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    mean_prob = probs.mean(axis=0)
    ranked = ranked_probabilities(mean_prob)
    for index, (start, prob) in enumerate(zip(starts, probs)):
        summaries.append(
            {
                "window_index": index,
                "start_index": start,
                "end_index": start + window_len,
                "probabilities": ranked_probabilities(prob),
            }
        )
    return {
        "backend": "cnn",
        "predicted_label_id": ranked[0]["label_id"],
        "predicted_emotion": ranked[0]["emotion"],
        "probabilities": ranked,
        "window_count": len(starts),
        "window_summaries": summaries,
    }


def find_row(rows: Sequence[ManifestRow], subject_id: int, trial_id: int) -> ManifestRow:
    for row in rows:
        if row.subject_id == subject_id and row.trial_id == trial_id:
            return row
    raise FileNotFoundError(f"Could not find subject_id={subject_id}, trial_id={trial_id}")


def predict_from_manifest(
    manifest_path: Path,
    subject_id: int,
    trial_id: int,
    checkpoint_path: Path | None,
    stride: int,
) -> Dict[str, object]:
    rows = read_manifest(manifest_path)
    row = find_row(rows, subject_id, trial_id)
    feature = flatten_feature_to_channel_band(load_feature(row.feature_path))

    if checkpoint_path and checkpoint_path.exists():
        checkpoint, model = load_model(checkpoint_path)
        result = model_predict(
            feature,
            model,
            window_len=int(checkpoint.get("window_len", DEFAULT_WINDOW_LEN)),
            stride=stride,
        )
    else:
        prototypes = build_prototypes(rows)
        result = prototype_predict(feature, prototypes)

    return {
        "subject_id": subject_id,
        "trial_id": trial_id,
        "true_label_id": row.label_id,
        "true_emotion": row.emotion,
        "feature_path": str(row.feature_path.resolve()),
        **result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one SEED-VII inference example.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL_DIR / "loso_cnn" / "subject_01" / "best_model.pt")
    parser.add_argument("--subject-id", type=int, default=1)
    parser.add_argument("--trial-id", type=int, default=1)
    parser.add_argument("--stride", type=int, default=DEFAULT_WINDOW_STRIDE)
    parser.add_argument("--allow-prototype", action="store_true")
    args = parser.parse_args()

    checkpoint = args.checkpoint if args.checkpoint.exists() else None
    if checkpoint is None and not args.allow_prototype:
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}. Use --allow-prototype to fall back to class prototypes."
        )

    payload = predict_from_manifest(
        manifest_path=args.manifest,
        subject_id=args.subject_id,
        trial_id=args.trial_id,
        checkpoint_path=checkpoint,
        stride=args.stride,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
