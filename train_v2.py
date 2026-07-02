from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import dataclass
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
except ImportError:
    def tqdm(iterable, **_: object):  # type: ignore[misc]
        return iterable

from hw_cnn_eeg_emotion.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CACHE_MANIFEST,
    DEFAULT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_MODEL_DIR,
    DEFAULT_TOPO_DIR,
    DEFAULT_WEIGHT_DECAY,
    DEFAULT_WINDOW_LEN,
    DEFAULT_WINDOW_STRIDE,
    EMOTION_NAMES,
    N_BANDS,
    N_CHANNELS,
    N_CLASSES,
)
from hw_cnn_eeg_emotion.data.preprocess import (
    ManifestRow,
    feature_to_channel_band,
    load_feature,
    read_manifest,
)
from hw_cnn_eeg_emotion.models.channel_encoder import ChannelGridEncoder
from hw_cnn_eeg_emotion.models.cnn_backbone import EEG1DCNN
from hw_cnn_eeg_emotion.utils.channel_map import CHANNEL_NAMES


@dataclass
class SubjectData:
    subject_id: int
    X_train: np.ndarray
    y_train: np.ndarray
    train_trial_ids: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    val_trial_ids: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    test_trial_ids: np.ndarray


class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def window_starts(seq_len: int, window_len: int, stride: int) -> List[int]:
    if seq_len <= 0:
        return []
    if seq_len <= window_len:
        return [0]
    return list(range(0, seq_len - window_len + 1, stride))


def build_trial_key(row: ManifestRow) -> int:
    return int(row.session_id * 100 + row.trial_id)


def extract_window(sequence: np.ndarray, start: int, window_len: int) -> np.ndarray:
    stop = start + window_len
    window = sequence[start:stop]
    if window.shape[0] == window_len:
        return window
    pad = window_len - window.shape[0]
    return np.pad(window, ((0, pad), (0, 0)), mode="edge")


def build_windows_from_rows(
    rows: List[ManifestRow],
    window_len: int,
    stride: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    windows: List[np.ndarray] = []
    labels: List[int] = []
    trial_ids: List[int] = []

    for row in rows:
        feature = load_feature(row.feature_path)
        feature_cb = feature_to_channel_band(feature).reshape(feature.shape[0], -1)
        starts = window_starts(feature_cb.shape[0], window_len, stride)
        trial_key = build_trial_key(row)
        for start in starts:
            windows.append(extract_window(feature_cb, start, window_len))
            labels.append(row.label_id)
            trial_ids.append(trial_key)

    if not windows:
        return (
            np.zeros((0, window_len, N_CHANNELS * N_BANDS), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )

    return (
        np.stack(windows, axis=0).astype(np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(trial_ids, dtype=np.int64),
    )


def split_subject_rows(
    subject_rows: List[ManifestRow],
    subject_id: int,
    val_ratio: float = 0.2,
) -> Tuple[List[ManifestRow], List[ManifestRow]]:
    if len(subject_rows) < 5:
        return subject_rows, []

    rng = np.random.default_rng(subject_id)
    indices = rng.permutation(len(subject_rows))
    val_size = max(1, int(round(len(subject_rows) * val_ratio)))
    val_indices = set(indices[:val_size].tolist())

    train_rows = [row for idx, row in enumerate(subject_rows) if idx not in val_indices]
    val_rows = [row for idx, row in enumerate(subject_rows) if idx in val_indices]
    return train_rows, val_rows


def load_subject_data(rows: List[ManifestRow], window_len: int, stride: int) -> Dict[int, SubjectData]:
    by_subject: Dict[int, List[ManifestRow]] = {}
    for row in rows:
        by_subject.setdefault(row.subject_id, []).append(row)

    result: Dict[int, SubjectData] = {}
    for subject_id, subject_rows in by_subject.items():
        train_rows, val_rows = split_subject_rows(subject_rows, subject_id=subject_id)
        X_train, y_train, train_trial_ids = build_windows_from_rows(train_rows, window_len, stride)
        X_val, y_val, val_trial_ids = build_windows_from_rows(val_rows, window_len, stride)
        X_test, y_test, test_trial_ids = build_windows_from_rows(subject_rows, window_len, stride)

        result[subject_id] = SubjectData(
            subject_id=subject_id,
            X_train=X_train,
            y_train=y_train,
            train_trial_ids=train_trial_ids,
            X_val=X_val,
            y_val=y_val,
            val_trial_ids=val_trial_ids,
            X_test=X_test,
            y_test=y_test,
            test_trial_ids=test_trial_ids,
        )

    return result


def prepare_loso_split(
    all_data: Dict[int, SubjectData],
    train_subject_ids: List[int],
    test_subject_id: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train_list: List[np.ndarray] = []
    y_train_list: List[np.ndarray] = []
    train_trial_id_list: List[np.ndarray] = []
    X_val_list: List[np.ndarray] = []
    y_val_list: List[np.ndarray] = []
    val_trial_id_list: List[np.ndarray] = []

    for subject_id in train_subject_ids:
        subject_data = all_data[subject_id]
        if subject_data.X_train.shape[0] > 0:
            X_train_list.append(subject_data.X_train)
            y_train_list.append(subject_data.y_train)
            train_trial_id_list.append(subject_data.train_trial_ids)
        if subject_data.X_val.shape[0] > 0:
            X_val_list.append(subject_data.X_val)
            y_val_list.append(subject_data.y_val)
            val_trial_id_list.append(subject_data.val_trial_ids)

    X_test = np.zeros((0, 1, N_CHANNELS * N_BANDS), dtype=np.float32)
    y_test = np.zeros((0,), dtype=np.int64)
    test_trial_ids = np.zeros((0,), dtype=np.int64)
    if test_subject_id is not None:
        test_data = all_data[test_subject_id]
        X_test = test_data.X_test
        y_test = test_data.y_test
        test_trial_ids = test_data.test_trial_ids

    return (
        np.concatenate(X_train_list, axis=0) if X_train_list else np.zeros((0, 1, N_CHANNELS * N_BANDS), dtype=np.float32),
        np.concatenate(y_train_list, axis=0) if y_train_list else np.zeros((0,), dtype=np.int64),
        np.concatenate(train_trial_id_list, axis=0) if train_trial_id_list else np.zeros((0,), dtype=np.int64),
        np.concatenate(X_val_list, axis=0) if X_val_list else np.zeros((0, 1, N_CHANNELS * N_BANDS), dtype=np.float32),
        np.concatenate(y_val_list, axis=0) if y_val_list else np.zeros((0,), dtype=np.int64),
        np.concatenate(val_trial_id_list, axis=0) if val_trial_id_list else np.zeros((0,), dtype=np.int64),
        X_test,
        y_test,
        test_trial_ids,
    )


def compute_feature_stats(X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if X_train.size == 0:
        feature_dim = N_CHANNELS * N_BANDS
        return (
            np.zeros((1, 1, feature_dim), dtype=np.float32),
            np.ones((1, 1, feature_dim), dtype=np.float32),
        )
    mean = X_train.mean(axis=(0, 1), keepdims=True, dtype=np.float64).astype(np.float32)
    std = X_train.std(axis=(0, 1), keepdims=True, dtype=np.float64).astype(np.float32)
    std = np.maximum(std, 1e-6)
    return mean, std


def apply_feature_normalization(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    if X.size == 0:
        return X.astype(np.float32, copy=False)
    return ((X - mean) / std).astype(np.float32, copy=False)


def compute_balanced_class_weights(y_train: np.ndarray) -> np.ndarray:
    counts = np.bincount(y_train, minlength=N_CLASSES).astype(np.float32)
    weights = np.zeros((N_CLASSES,), dtype=np.float32)
    nonzero = counts > 0
    if np.any(nonzero):
        weights[nonzero] = float(len(y_train)) / (float(N_CLASSES) * counts[nonzero])
    return weights


def numpy_to_tensor(X: np.ndarray) -> torch.Tensor:
    batch, time_steps, _ = X.shape
    reshaped = X.reshape(batch, time_steps, N_CHANNELS, N_BANDS)
    return torch.from_numpy(reshaped.astype(np.float32))


def train_one_epoch(
    model: EEG1DCNN,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    num_items = 0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(y_batch)
        num_items += len(y_batch)
    return total_loss / max(num_items, 1)


@torch.no_grad()
def evaluate(
    model: EEG1DCNN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    num_items = 0
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        total_loss += float(loss.item()) * len(y_batch)
        num_items += len(y_batch)
        all_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        all_targets.append(y_batch.cpu().numpy())

    if not all_probs:
        return 0.0, 0.0, np.zeros((0, N_CLASSES), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    probs = np.concatenate(all_probs, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    window_accuracy = float(np.mean(np.argmax(probs, axis=1) == targets))
    return total_loss / max(num_items, 1), window_accuracy, probs, targets


def aggregate_trial_predictions(
    trial_ids: np.ndarray,
    targets: np.ndarray,
    probs: np.ndarray,
    aggregation: str = "mean",
) -> Tuple[float, List[Dict[str, object]]]:
    grouped: Dict[int, Dict[str, object]] = {}
    for trial_id, target, prob in zip(trial_ids.tolist(), targets.tolist(), probs.tolist()):
        bucket = grouped.setdefault(
            int(trial_id),
            {"true_label_id": int(target), "probabilities": [], "num_windows": 0},
        )
        bucket["probabilities"].append(prob)
        bucket["num_windows"] += 1

    predictions: List[Dict[str, object]] = []
    correct = 0
    for trial_id in sorted(grouped):
        item = grouped[trial_id]
        prob_array = np.asarray(item["probabilities"], dtype=np.float32)
        if aggregation == "confidence":
            weights = np.max(prob_array, axis=1)
            weights = np.maximum(weights, 1e-6)
            merged_probs = np.average(prob_array, axis=0, weights=weights)
        else:
            merged_probs = np.mean(prob_array, axis=0)
        pred_label = int(np.argmax(merged_probs))
        true_label = int(item["true_label_id"])
        correct += int(pred_label == true_label)
        predictions.append(
            {
                "trial_id": trial_id,
                "true_label_id": true_label,
                "pred_label_id": pred_label,
                "probabilities": merged_probs.tolist(),
                "num_windows": int(item["num_windows"]),
                "aggregation": aggregation,
            }
        )

    accuracy = float(correct / len(predictions)) if predictions else 0.0
    return accuracy, predictions


def write_prediction_csv(subject_id: int, predictions: List[Dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "subject_id",
                "trial_id",
                "true_label_id",
                "pred_label_id",
                "probabilities",
                "num_windows",
                "aggregation",
            ],
        )
        writer.writeheader()
        for row in predictions:
            writer.writerow(
                {
                    "subject_id": subject_id,
                    "trial_id": row["trial_id"],
                    "true_label_id": row["true_label_id"],
                    "pred_label_id": row["pred_label_id"],
                    "probabilities": json.dumps(row["probabilities"]),
                    "num_windows": row["num_windows"],
                    "aggregation": row.get("aggregation", "mean"),
                }
            )


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_trial_ids: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_trial_ids: np.ndarray,
    subject_id: int,
    output_dir: Path,
    epochs: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    batch_size: int,
    class_weighting: str,
    loss_type: str,
    focal_gamma: float,
    aggregation: str,
    device: torch.device,
    use_tqdm: bool = True,
) -> Dict[str, object]:
    feature_mean, feature_std = compute_feature_stats(X_train)
    X_train_norm = apply_feature_normalization(X_train, feature_mean, feature_std)
    X_val_norm = apply_feature_normalization(X_val, feature_mean, feature_std)
    X_test_norm = apply_feature_normalization(X_test, feature_mean, feature_std)

    model = EEG1DCNN(n_classes=N_CLASSES, dropout=dropout).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    class_weights_tensor = None
    class_weights_list = None
    if class_weighting == "balanced":
        class_weights = compute_balanced_class_weights(y_train)
        class_weights_tensor = torch.from_numpy(class_weights).to(device)
        class_weights_list = class_weights.tolist()
    if loss_type == "focal":
        criterion = FocalLoss(gamma=focal_gamma, weight=class_weights_tensor)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    train_loader = DataLoader(
        TensorDataset(numpy_to_tensor(X_train_norm), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    val_loader = None
    if X_val_norm.shape[0] > 0:
        val_loader = DataLoader(
            TensorDataset(numpy_to_tensor(X_val_norm), torch.from_numpy(y_val)),
            batch_size=batch_size,
            shuffle=False,
        )

    best_val_loss = float("inf")
    best_val_trial_accuracy = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, float]] = []

    epochs_range = range(epochs)
    if use_tqdm:
        epochs_range = tqdm(epochs_range, desc=f"subject {subject_id:02d}", leave=False)

    for epoch in epochs_range:
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        epoch_result: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "lr": float(scheduler.get_last_lr()[0]),
        }

        if val_loader is not None:
            val_loss, val_window_acc, val_probs, val_targets = evaluate(model, val_loader, criterion, device)
            val_trial_acc, _ = aggregate_trial_predictions(
                val_trial_ids,
                val_targets,
                val_probs,
                aggregation=aggregation,
            )
            epoch_result["val_loss"] = float(val_loss)
            epoch_result["val_window_accuracy"] = float(val_window_acc)
            epoch_result["val_trial_accuracy"] = float(val_trial_acc)
            is_better = val_trial_acc > best_val_trial_accuracy or (
                np.isclose(val_trial_acc, best_val_trial_accuracy) and val_loss < best_val_loss
            )
            if is_better:
                best_val_loss = float(val_loss)
                best_val_trial_accuracy = float(val_trial_acc)
                best_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}
        else:
            best_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}
            best_val_trial_accuracy = 0.0
            best_val_loss = float(train_loss)

        history.append(epoch_result)

    output_dir.mkdir(parents=True, exist_ok=True)
    if best_state is None:
        best_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}

    model.load_state_dict({key: value.to(device) for key, value in best_state.items()})
    checkpoint = {
        "model_state_dict": best_state,
        "subject_id": subject_id,
        "dropout": dropout,
        "window_len": int(X_train.shape[1]) if X_train.shape[0] > 0 else 0,
        "n_classes": N_CLASSES,
        "n_channels": N_CHANNELS,
        "n_bands": N_BANDS,
        "best_val_loss": float(best_val_loss),
        "best_val_trial_accuracy": float(best_val_trial_accuracy),
        "normalization_mode": "train_set_feature",
        "feature_mean": feature_mean.squeeze(0).squeeze(0),
        "feature_std": feature_std.squeeze(0).squeeze(0),
        "class_weighting": class_weighting,
        "class_weights": class_weights_list,
        "loss_type": loss_type,
        "focal_gamma": focal_gamma,
        "aggregation": aggregation,
        "trained_at": datetime.now().isoformat(),
    }
    torch.save(checkpoint, output_dir / "best_model.pt")
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    if X_test_norm.shape[0] > 0:
        test_loader = DataLoader(
            TensorDataset(numpy_to_tensor(X_test_norm), torch.from_numpy(y_test)),
            batch_size=batch_size,
            shuffle=False,
        )
        test_loss, test_window_acc, test_probs, test_targets = evaluate(model, test_loader, criterion, device)
        test_trial_acc, trial_predictions = aggregate_trial_predictions(
            test_trial_ids,
            test_targets,
            test_probs,
            aggregation=aggregation,
        )
    else:
        test_loss = 0.0
        test_window_acc = 0.0
        test_trial_acc = 0.0
        trial_predictions = []

    prediction_csv_path = output_dir / "test_predictions.csv"
    write_prediction_csv(subject_id, trial_predictions, prediction_csv_path)

    return {
        "subject_id": subject_id,
        "best_val_loss": float(best_val_loss),
        "best_val_trial_accuracy": float(best_val_trial_accuracy),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_trial_acc),
        "trial_test_accuracy": float(test_trial_acc),
        "window_test_accuracy": float(test_window_acc),
        "num_test_trials": int(len(trial_predictions)),
        "num_test_windows": int(X_test.shape[0]),
        "normalization_mode": "train_set_feature",
        "class_weighting": class_weighting,
        "loss_type": loss_type,
        "focal_gamma": focal_gamma,
        "aggregation": aggregation,
        "prediction_csv": str(prediction_csv_path.resolve()),
    }


def generate_cnn_topomaps(
    all_data: Dict[int, SubjectData],
    output_dir: Path,
    device: torch.device,
) -> Dict[str, object]:
    encoder = ChannelGridEncoder()
    model = EEG1DCNN(n_classes=N_CLASSES, dropout=0.0).to(device)
    model.eval()
    all_features: Dict[int, List[np.ndarray]] = {label_id: [] for label_id in range(N_CLASSES)}

    for subject_data in all_data.values():
        for window, label in zip(subject_data.X_train, subject_data.y_train):
            window_tensor = torch.from_numpy(
                window.reshape(1, window.shape[0], N_CHANNELS, N_BANDS).astype(np.float32)
            ).to(device)
            with torch.no_grad():
                projected = model.projector(window_tensor)
                channel_mean = projected.mean(dim=(0, 2)).cpu().numpy()
            all_features[int(label)].append(channel_mean)

    emotion_channel_means: Dict[int, np.ndarray] = {}
    for label_id in range(N_CLASSES):
        if all_features[label_id]:
            stacked = np.stack(all_features[label_id], axis=0)
            emotion_channel_means[label_id] = stacked.mean(axis=0)
        else:
            emotion_channel_means[label_id] = np.ones((N_CHANNELS,), dtype=np.float32) * 0.5

    from hw_cnn_eeg_emotion.utils.visualization import render_topomap_png, upsample_grid

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"image_size": 128, "emotions": {}}

    for label_id in range(N_CLASSES):
        channel_mean = emotion_channel_means[label_id]
        encoded = encoder.encode(channel_mean)
        topo = upsample_grid(encoded.grid, encoded.mask, 128)
        png_path = output_dir / f"{EMOTION_NAMES[label_id].lower()}.png"
        render_topomap_png(topo, png_path)

        payload["emotions"][str(label_id)] = {
            "label_id": label_id,
            "emotion": EMOTION_NAMES[label_id],
            "topomap128": topo.tolist(),
            "grid8x8": np.nan_to_num(encoded.grid, nan=0.0).tolist(),
            "mask8x8": encoded.mask.tolist(),
            "channel_values": {
                channel_name: float(channel_mean[channel_index])
                for channel_index, channel_name in enumerate(CHANNEL_NAMES)
            },
            "image_path": str(png_path.resolve()),
        }

    json_path = output_dir / "topomaps.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def run_loso_training(
    manifest_path: Path,
    output_dir: Path,
    subject_ids: Optional[List[int]],
    epochs: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    batch_size: int,
    window_len: int,
    stride: int,
    skip_train: bool,
    skip_topomaps: bool,
    class_weighting: str,
    loss_type: str,
    focal_gamma: float,
    aggregation: str,
    device: torch.device,
) -> Dict[str, object]:
    print("=" * 60)
    print("LOSO training v2")
    print("=" * 60)

    print(f"\n[1/4] Loading manifest: {manifest_path}")
    rows = read_manifest(manifest_path)
    all_data = load_subject_data(rows, window_len=window_len, stride=stride)
    available_subjects = sorted(all_data.keys())
    print(f"  subjects: {len(available_subjects)} | trials: {len(rows)}")
    print(
        f"  window_len: {window_len} | stride: {stride} | "
        f"class_weighting: {class_weighting} | loss: {loss_type} | aggregation: {aggregation}"
    )

    if subject_ids:
        target_subjects = [subject_id for subject_id in available_subjects if subject_id in subject_ids]
    else:
        target_subjects = available_subjects

    print(f"\n[2/4] Running LOSO folds: {target_subjects}")
    results: List[Dict[str, object]] = []
    total_start = time.time()

    for fold_index, test_subject_id in enumerate(target_subjects, start=1):
        train_subject_ids = [subject_id for subject_id in available_subjects if subject_id != test_subject_id]
        print(f"\n--- Fold {fold_index}/{len(target_subjects)} | test subject {test_subject_id:02d} ---")
        (
            X_train,
            y_train,
            _train_trial_ids,
            X_val,
            y_val,
            val_trial_ids,
            X_test,
            y_test,
            test_trial_ids,
        ) = prepare_loso_split(all_data, train_subject_ids, test_subject_id)
        print(
            "    train windows: "
            f"{X_train.shape[0]} | val windows: {X_val.shape[0]} | test windows: {X_test.shape[0]}"
        )

        if skip_train:
            results.append({"subject_id": test_subject_id, "test_accuracy": 0.0, "skipped": True})
            print("    skipped training")
            continue

        subject_output = output_dir / f"subject_{test_subject_id:02d}"
        fold_result = train_model(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            val_trial_ids=val_trial_ids,
            X_test=X_test,
            y_test=y_test,
            test_trial_ids=test_trial_ids,
            subject_id=test_subject_id,
            output_dir=subject_output,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            dropout=dropout,
            batch_size=batch_size,
            class_weighting=class_weighting,
            loss_type=loss_type,
            focal_gamma=focal_gamma,
            aggregation=aggregation,
            device=device,
        )
        results.append(fold_result)
        print(
            "    test trial acc: "
            f"{fold_result['trial_test_accuracy']:.1%} | "
            f"test window acc: {fold_result['window_test_accuracy']:.1%}"
        )

    total_time = time.time() - total_start
    print(f"\n[3/4] Training finished in {total_time:.0f}s")

    if not skip_train:
        trial_accs = [float(result["trial_test_accuracy"]) for result in results if not result.get("skipped")]
        window_accs = [float(result["window_test_accuracy"]) for result in results if not result.get("skipped")]
        mean_trial_acc = float(np.mean(trial_accs)) if trial_accs else 0.0
        mean_window_acc = float(np.mean(window_accs)) if window_accs else 0.0
        print(
            f"\nMean trial accuracy: {mean_trial_acc:.1%} (n={len(trial_accs)}) | "
            f"mean window accuracy: {mean_window_acc:.1%}"
        )

        summary = {
            "mode": "loso",
            "accuracy_level": "trial",
            "num_subjects": len(results),
            "mean_accuracy": mean_trial_acc,
            "mean_trial_accuracy": mean_trial_acc,
            "mean_window_accuracy": mean_window_acc,
            "results": results,
            "total_time_seconds": total_time,
            "config": {
                "epochs": epochs,
                "lr": lr,
                "weight_decay": weight_decay,
                "dropout": dropout,
                "batch_size": batch_size,
                "window_len": window_len,
                "stride": stride,
                "class_weighting": class_weighting,
                "loss_type": loss_type,
                "focal_gamma": focal_gamma,
                "aggregation": aggregation,
                "normalization_mode": "train_set_feature",
                "validation_split": "trial_level_within_train_subjects",
            },
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = output_dir / "loso_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  summary: {summary_path}")
    else:
        summary = {"mode": "loso", "skipped": True, "num_subjects": len(results)}

    if skip_topomaps:
        print("\n[4/4] Skipping topomap generation")
    else:
        print("\n[4/4] Generating topomaps")
        topo_payload = generate_cnn_topomaps(all_data, DEFAULT_TOPO_DIR, device)
        print(f"  generated {len(topo_payload['emotions'])} emotion topomaps -> {DEFAULT_TOPO_DIR}")

    print("\n" + "=" * 60)
    print("Training complete")
    print("=" * 60)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Improved LOSO CNN training for SEED EEG emotion recognition.")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_DIR / "loso_cnn_v2")
    parser.add_argument("--subject", type=int, default=None, help="Run a single test subject.")
    parser.add_argument("--subjects", type=int, nargs="+", default=None, help="Run a subset of test subjects.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--window-len", type=int, default=DEFAULT_WINDOW_LEN)
    parser.add_argument("--stride", type=int, default=DEFAULT_WINDOW_STRIDE)
    parser.add_argument("--class-weighting", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--loss-type", choices=["cross_entropy", "focal"], default="cross_entropy")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--aggregation", choices=["mean", "confidence"], default="mean")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-topomaps", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = args.manifest or DEFAULT_CACHE_MANIFEST
    if not manifest.exists():
        print(f"Error: manifest file not found: {manifest}")
        sys.exit(1)

    selected_subjects = args.subjects
    if args.subject is not None:
        selected_subjects = [args.subject]

    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"Using device: {device}")

    run_loso_training(
        manifest_path=manifest,
        output_dir=args.output,
        subject_ids=selected_subjects,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        batch_size=args.batch_size,
        window_len=args.window_len,
        stride=args.stride,
        skip_train=args.skip_train,
        skip_topomaps=args.skip_topomaps,
        class_weighting=args.class_weighting,
        loss_type=args.loss_type,
        focal_gamma=args.focal_gamma,
        aggregation=args.aggregation,
        device=device,
    )


if __name__ == "__main__":
    main()
