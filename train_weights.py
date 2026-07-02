from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

try:
    from tqdm import tqdm
except ModuleNotFoundError:
    def tqdm(iterable, **_: object):
        return iterable

from hw_cnn_eeg_emotion.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CACHE_MANIFEST,
    DEFAULT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_MODEL_DIR,
    DEFAULT_TOPO_DIR,
    DEFAULT_WINDOW_LEN,
    DEFAULT_WINDOW_STRIDE,
    DEFAULT_WEIGHT_DECAY,
    EMOTION_NAMES,
    N_BANDS,
    N_CHANNELS,
    N_CLASSES,
)
from hw_cnn_eeg_emotion.data.preprocess import ManifestRow, feature_to_channel_band, load_feature, read_manifest
from hw_cnn_eeg_emotion.models.channel_encoder import ChannelGridEncoder
from hw_cnn_eeg_emotion.models.cnn_backbone import EEG1DCNN
from hw_cnn_eeg_emotion.utils.visualization import render_topomap_png, upsample_grid


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tensorize(batch: np.ndarray) -> torch.Tensor:
    batch_size, time_steps, _ = batch.shape
    return torch.from_numpy(batch.reshape(batch_size, time_steps, N_CHANNELS, N_BANDS).astype(np.float32))


def normalize_window(window: np.ndarray) -> np.ndarray:
    mean = window.mean(axis=0, keepdims=True)
    std = window.std(axis=0, keepdims=True)
    return (window - mean) / np.maximum(std, 1e-6)


def window_starts(seq_len: int, window_len: int, stride: int) -> List[int]:
    return list(range(0, max(seq_len - window_len + 1, 0), stride))


def group_rows_by_subject(rows: List[ManifestRow]) -> Dict[int, List[ManifestRow]]:
    grouped: Dict[int, List[ManifestRow]] = {}
    for row in rows:
        grouped.setdefault(row.subject_id, []).append(row)
    return grouped


def load_subject_arrays(subject_rows: List[ManifestRow]) -> Tuple[np.ndarray, np.ndarray]:
    samples: List[np.ndarray] = []
    labels: List[int] = []
    for row in subject_rows:
        feature = load_feature(row.feature_path)
        channel_band = feature_to_channel_band(feature)
        samples.append(channel_band.reshape(channel_band.shape[0], -1))
        labels.append(row.label_id)
    return np.stack(samples, axis=0).astype(np.float32), np.asarray(labels, dtype=np.int64)


def build_window_dataset(
    subject_rows: List[ManifestRow],
    window_len: int,
    stride: int,
) -> Tuple[np.ndarray, np.ndarray]:
    windows: List[np.ndarray] = []
    labels: List[int] = []
    for row in subject_rows:
        feature = feature_to_channel_band(load_feature(row.feature_path))
        starts = window_starts(feature.shape[0], window_len, stride)
        for start in starts:
            stop = start + window_len
            windows.append(normalize_window(feature[start:stop]).reshape(window_len, -1))
            labels.append(row.label_id)
    if not windows:
        raise ValueError("No windows were created from the supplied subject rows.")
    return np.stack(windows, axis=0).astype(np.float32), np.asarray(labels, dtype=np.int64)


def split_train_val(X: np.ndarray, y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(y) < 5:
        return X, y, X[:0], y[:0]
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y))
    val_size = max(1, int(round(len(y) * 0.2)))
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def evaluate(model: EEG1DCNN, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_count = 0
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            total_loss += loss.item() * len(y_batch)
            total_count += len(y_batch)
            all_preds.append(torch.argmax(logits, dim=1).cpu().numpy())
            all_targets.append(y_batch.cpu().numpy())
    if total_count == 0:
        return 0.0, 0.0
    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    return total_loss / total_count, float(np.mean(preds == targets))


def train_subject_model(
    subject_id: int,
    grouped_rows: Dict[int, List[ManifestRow]],
    output_dir: Path,
    epochs: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    batch_size: int,
    device: torch.device,
    window_len: int,
    stride: int,
) -> Dict[str, object]:
    train_subjects = [sid for sid in sorted(grouped_rows) if sid != subject_id]
    if not train_subjects:
        raise ValueError("Need at least two subjects for LOSO training.")

    train_parts: List[np.ndarray] = []
    train_labels: List[np.ndarray] = []
    val_parts: List[np.ndarray] = []
    val_labels: List[np.ndarray] = []
    for sid in train_subjects:
        X_subject, y_subject = build_window_dataset(grouped_rows[sid], window_len=window_len, stride=stride)
        X_train, y_train, X_val, y_val = split_train_val(X_subject, y_subject, seed=sid)
        train_parts.append(X_train)
        train_labels.append(y_train)
        if len(y_val) > 0:
            val_parts.append(X_val)
            val_labels.append(y_val)

    X_test, y_test = build_window_dataset(grouped_rows[subject_id], window_len=window_len, stride=stride)
    X_train = np.concatenate(train_parts, axis=0)
    y_train = np.concatenate(train_labels, axis=0)
    X_val = np.concatenate(val_parts, axis=0) if val_parts else X_train[:0]
    y_val = np.concatenate(val_labels, axis=0) if val_labels else y_train[:0]

    model = EEG1DCNN(n_classes=N_CLASSES, dropout=dropout).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TensorDataset(tensorize(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(tensorize(X_val), torch.from_numpy(y_val)),
        batch_size=batch_size,
        shuffle=False,
    ) if len(y_val) > 0 else None

    best_state = None
    best_val_loss = float("inf")

    for _ in tqdm(range(epochs), desc=f"subject {subject_id:02d}", leave=False):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if val_loader is not None:
            val_loss, _ = evaluate(model, val_loader, criterion, device)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_loss = 0.0

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_val_loss = 0.0

    subject_dir = output_dir / f"subject_{subject_id:02d}"
    subject_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = subject_dir / "best_model.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "subject_id": subject_id,
            "dropout": dropout,
            "window_len": int(window_len),
            "n_classes": N_CLASSES,
            "n_channels": N_CHANNELS,
            "n_bands": N_BANDS,
            "best_val_loss": float(best_val_loss),
            "trained_at": datetime.now().isoformat(),
        },
        checkpoint_path,
    )

    model.load_state_dict(best_state)
    test_loader = DataLoader(
        TensorDataset(tensorize(X_test), torch.from_numpy(y_test)),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    return {
        "subject_id": subject_id,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "best_val_loss": float(best_val_loss),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
    }


def export_topomaps(rows: List[ManifestRow], output_dir: Path) -> None:
    encoder = ChannelGridEncoder()
    grouped: Dict[int, List[np.ndarray]] = {label_id: [] for label_id in range(N_CLASSES)}
    for row in rows:
        feature = feature_to_channel_band(load_feature(row.feature_path))
        grouped[row.label_id].append(feature.mean(axis=(0, 2)))

    payload: Dict[str, object] = {"image_size": 128, "emotions": {}}
    output_dir.mkdir(parents=True, exist_ok=True)
    for label_id in range(N_CLASSES):
        if grouped[label_id]:
            channel_mean = np.stack(grouped[label_id], axis=0).mean(axis=0)
        else:
            channel_mean = np.full((N_CHANNELS,), 0.5, dtype=np.float32)
        encoded = encoder.encode(channel_mean)
        topomap = upsample_grid(encoded.grid, encoded.mask, 128)
        png_path = output_dir / f"{EMOTION_NAMES[label_id].lower()}.png"
        try:
            render_topomap_png(topomap, png_path)
            image_path = str(png_path.resolve())
        except ModuleNotFoundError:
            image_path = None
        payload["emotions"][str(label_id)] = {
            "label_id": label_id,
            "emotion": EMOTION_NAMES[label_id],
            "topomap128": topomap.tolist(),
            "grid8x8": np.nan_to_num(encoded.grid, nan=0.0).tolist(),
            "mask8x8": encoded.mask.astype(int).tolist(),
            "channel_mean": channel_mean.tolist(),
            "image_path": image_path,
        }
    (output_dir / "topomaps.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LOSO checkpoints for the brain demo.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_DIR / "loso_cnn")
    parser.add_argument("--subjects", type=int, nargs="+", default=[1])
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--window-len", type=int, default=DEFAULT_WINDOW_LEN)
    parser.add_argument("--stride", type=int, default=DEFAULT_WINDOW_STRIDE)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")

    set_seed(args.seed)
    device = torch.device(args.device)
    rows = read_manifest(args.manifest)
    grouped_rows = group_rows_by_subject(rows)

    results = []
    for subject_id in args.subjects:
        if subject_id not in grouped_rows:
            raise ValueError(f"Unknown subject_id: {subject_id}")
        results.append(
            train_subject_model(
                subject_id=subject_id,
                grouped_rows=grouped_rows,
                output_dir=args.output,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                dropout=args.dropout,
                batch_size=args.batch_size,
                device=device,
                window_len=args.window_len,
                stride=args.stride,
            )
        )

    export_topomaps(rows, DEFAULT_TOPO_DIR)
    summary = {
        "subjects": results,
        "mean_accuracy": float(np.mean([result["test_accuracy"] for result in results])) if results else 0.0,
        "device": str(device),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
