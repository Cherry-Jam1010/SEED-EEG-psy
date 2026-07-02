"""
CNN 训练脚本 — LOSO（留一被试）交叉验证

用法:
  python train.py                          # 完整 LOSO 训练（所有被试）
  python train.py --subject 1               # 训练单个被试模型
  python train.py --subjects 1 2 3         # 指定被试列表
  python train.py --epochs 30               # 自定义轮数
  python train.py --lr 5e-4                # 自定义学习率
  python train.py --skip-train              # 仅生成脑地形图（不训练）

训练流程:
  1. 加载特征缓存（每个被试的 EEG 特征，shape: [trials, time, 62*5]）
  2. 对每个被试：其余被试训练，该被试测试
  3. 保存每个被试的 best_model.pt（验证集 loss 最低的 checkpoint）
  4. 所有 LOSO 完成后生成脑地形图（7 类情绪的典型激活模式）
"""
from __future__ import annotations

import argparse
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
from tqdm import tqdm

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
from hw_cnn_eeg_emotion.data.preprocess import (
    ManifestRow,
    feature_to_channel_band,
    load_feature,
    read_manifest,
)
from hw_cnn_eeg_emotion.models.channel_encoder import (
    ChannelGridEncoder,
)
from hw_cnn_eeg_emotion.models.cnn_backbone import EEG1DCNN


# =============================================================================
# 数据加载
# =============================================================================

@dataclass
class SubjectData:
    subject_id: int
    X_train: np.ndarray   # (n_train, window_len, channels*bands)
    y_train: np.ndarray   # (n_train,)
    X_val: np.ndarray     # (n_val, window_len, channels*bands)
    y_val: np.ndarray     # (n_val,)
    X_test: np.ndarray    # (n_test, window_len, channels*bands)
    y_test: np.ndarray    # (n_test,)


def normalize_window(window: np.ndarray) -> np.ndarray:
    mean = window.mean(axis=0, keepdims=True)
    std = window.std(axis=0, keepdims=True)
    return (window - mean) / np.maximum(std, 1e-6)


def window_starts(seq_len: int, window_len: int, stride: int) -> List[int]:
    return list(range(0, max(seq_len - window_len + 1, 0), stride))


def build_subject_windows(
    subject_rows: List[ManifestRow],
    window_len: int,
    stride: int,
) -> Tuple[np.ndarray, np.ndarray]:
    windows: List[np.ndarray] = []
    labels: List[int] = []
    for row in subject_rows:
        feat = load_feature(row.feature_path)
        feat_cb = feature_to_channel_band(feat).reshape(feat.shape[0], -1)
        starts = window_starts(feat_cb.shape[0], window_len, stride)
        for start in starts:
            stop = start + window_len
            windows.append(normalize_window(feat_cb[start:stop]))
            labels.append(row.label_id)

    if not windows:
        raise ValueError(f"Subject {subject_rows[0].subject_id} did not yield any windows.")

    return np.stack(windows, axis=0).astype(np.float32), np.asarray(labels, dtype=np.int64)


def load_subject_data(rows: List[ManifestRow], window_len: int, stride: int) -> Dict[int, SubjectData]:
    """按 subject_id 分组，加载并切成固定长度窗口"""
    by_subject: Dict[int, List[ManifestRow]] = {}
    for row in rows:
        by_subject.setdefault(row.subject_id, []).append(row)

    result: Dict[int, SubjectData] = {}
    for subject_id, subject_rows in by_subject.items():
        X, y = build_subject_windows(subject_rows, window_len=window_len, stride=stride)
        n_samples = len(y)

        if n_samples >= 5:
            rng = np.random.default_rng(subject_id)
            indices = rng.permutation(n_samples)
            val_size = max(1, int(round(n_samples * 0.2)))
            val_idx = indices[:val_size]
            train_idx = indices[val_size:]
        else:
            val_idx = np.arange(0, 0, dtype=np.int64)
            train_idx = np.arange(n_samples, dtype=np.int64)

        result[subject_id] = SubjectData(
            subject_id=subject_id,
            X_train=X[train_idx], y_train=y[train_idx],
            X_val=X[val_idx], y_val=y[val_idx],
            X_test=X, y_test=y,
        )

    return result


def prepare_loso_split(
    all_data: Dict[int, SubjectData],
    train_subject_ids: List[int],
    val_subject_id: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """准备 LOSO 训练/测试数据"""
    X_train_list, y_train_list = [], []
    X_val_list, y_val_list = [], []

    for sid in train_subject_ids:
        sd = all_data[sid]
        X_train_list.append(sd.X_train)
        y_train_list.append(sd.y_train)
        if val_subject_id is not None and sd.X_val.shape[0] > 0:
            X_val_list.append(sd.X_val)
            y_val_list.append(sd.y_val)

    X_test_list, y_test_list = [], []
    if val_subject_id is not None:
        test_sd = all_data[val_subject_id]
        X_test_list.append(test_sd.X_test)
        y_test_list.append(test_sd.y_test)

    X_train = np.concatenate(X_train_list, axis=0) if X_train_list else np.zeros((0, 1, N_CHANNELS * N_BANDS))
    y_train = np.concatenate(y_train_list) if y_train_list else np.zeros((0,), dtype=np.int64)
    X_val = np.concatenate(X_val_list) if X_val_list else np.zeros((0, 1, N_CHANNELS * N_BANDS))
    y_val = np.concatenate(y_val_list) if y_val_list else np.zeros((0,), dtype=np.int64)
    X_test = np.concatenate(X_test_list) if X_test_list else np.zeros((0, 1, N_CHANNELS * N_BANDS))
    y_test = np.concatenate(y_test_list) if y_test_list else np.zeros((0,), dtype=np.int64)

    return X_train, y_train, X_val, y_val, X_test, y_test


def numpy_to_tensor(X: np.ndarray) -> torch.Tensor:
    """(batch, time, features) → (batch, time, channels, bands)"""
    B, T, _ = X.shape
    X = X.reshape(B, T, N_CHANNELS, N_BANDS)
    return torch.from_numpy(X.astype(np.float32))


# =============================================================================
# 训练循环
# =============================================================================

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model: EEG1DCNN, loader: DataLoader, optimizer: optim.Optimizer, criterion: nn.Module, device: torch.device) -> float:
    model.train()
    total_loss, n = 0.0, 0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
        n += len(y_batch)
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model: EEG1DCNN, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float, np.ndarray]:
    model.eval()
    total_loss, n = 0.0, 0
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        total_loss += loss.item() * len(y_batch)
        n += len(y_batch)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(y_batch.cpu().numpy())
    if not all_probs:
        return 0.0, 0.0, np.zeros((0, N_CLASSES), dtype=np.float32)
    all_probs = np.concatenate(all_probs, axis=0)
    all_targets_arr = np.concatenate(all_targets, axis=0)
    accuracy = float(np.mean(np.argmax(all_probs, axis=1) == all_targets_arr))
    return total_loss / max(n, 1), accuracy, all_probs


def train_model(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    subject_id: int,
    output_dir: Path,
    epochs: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    batch_size: int,
    device: torch.device,
    use_tqdm: bool = True,
) -> Dict[str, object]:
    """训练单个 LOSO 模型"""
    model = EEG1DCNN(n_classes=N_CLASSES, dropout=dropout).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    train_ds = TensorDataset(numpy_to_tensor(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    val_loader = None
    if X_val.shape[0] > 0:
        val_ds = TensorDataset(numpy_to_tensor(X_val), torch.from_numpy(y_val))
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    best_val_loss = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None

    epochs_range = range(epochs)
    if use_tqdm:
        epochs_range = tqdm(epochs_range, desc=f"被试 {subject_id:02d}", leave=False)

    for epoch in epochs_range:
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        epoch_result = {"epoch": epoch, "train_loss": train_loss}

        if val_loader is not None:
            val_loss, _, _ = evaluate(model, val_loader, criterion, device)
            epoch_result["val_loss"] = val_loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # 保存最佳模型
    output_dir.mkdir(parents=True, exist_ok=True)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    torch.save(
        {
            "model_state_dict": best_state,
            "subject_id": subject_id,
            "dropout": dropout,
            "window_len": X_train.shape[1],
            "n_classes": N_CLASSES,
            "n_channels": N_CHANNELS,
            "n_bands": N_BANDS,
            "best_val_loss": best_val_loss,
            "trained_at": datetime.now().isoformat(),
        },
        output_dir / "best_model.pt",
    )

    # 最终测试评估
    if X_test.shape[0] > 0:
        test_ds = TensorDataset(numpy_to_tensor(X_test), torch.from_numpy(y_test))
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
        test_loss, test_acc, test_probs = evaluate(model, test_loader, criterion, device)
    else:
        test_loss, test_acc, test_probs = 0.0, 0.0, np.zeros((0, N_CLASSES))

    return {
        "subject_id": subject_id,
        "best_val_loss": best_val_loss,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "test_probabilities": test_probs.tolist(),
    }


# =============================================================================
# 脑地形图生成（从 CNN 特征）
# =============================================================================

def generate_cnn_topomaps(
    all_data: Dict[int, SubjectData],
    output_dir: Path,
    device: torch.device,
) -> Dict[str, object]:
    """从所有被试数据提取 CNN 特征，生成 7 类情绪的脑地形图"""
    encoder = ChannelGridEncoder()
    all_features: Dict[int, List[np.ndarray]] = {lid: [] for lid in range(N_CLASSES)}

    # 收集每类情绪的通道均值
    model = EEG1DCNN(n_classes=N_CLASSES, dropout=0.0).to(device)
    model.eval()

    for sd in all_data.values():
        for xi, yi in zip(sd.X_train, sd.y_train):
            x_t = torch.from_numpy(
                xi.reshape(1, xi.shape[0], N_CHANNELS, N_BANDS).astype(np.float32)
            ).to(device)
            with torch.no_grad():
                # 取 CNN 第一层之后的空间特征（所有通道的激活均值）
                proj = model.projector(x_t)  # (1, 62, 5)
                channel_mean = proj.mean(dim=(0, 2)).cpu().numpy()  # (62,)
            all_features[int(yi)].append(channel_mean)

    # 计算每类情绪的均值
    emotion_channel_means: Dict[int, np.ndarray] = {}
    for lid in range(N_CLASSES):
        if all_features[lid]:
            stacked = np.stack(all_features[lid], axis=0)
            emotion_channel_means[lid] = stacked.mean(axis=0)
        else:
            emotion_channel_means[lid] = np.ones(N_CHANNELS, dtype=np.float32) * 0.5

    # 导出脑地形图
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"Image_size": 128, "emotions": {}}

    for lid in range(N_CLASSES):
        channel_mean = emotion_channel_means[lid]
        encoded = encoder.encode(channel_mean)

        from hw_cnn_eeg_emotion.utils.visualization import upsample_grid
        topo = upsample_grid(encoded.grid, encoded.mask, 128)

        from hw_cnn_eeg_emotion.utils.visualization import render_topomap_png
        png_path = output_dir / f"{EMOTION_NAMES[lid].lower()}.png"
        render_topomap_png(topo, png_path)

        grid8_str = np.nan_to_num(encoded.grid, nan=0.0).tolist()
        mask8 = [[bool(v > 0.0) for v in row] for row in encoded.grid]

        payload["emotions"][str(lid)] = {
            "label_id": lid,
            "emotion": EMOTION_NAMES[lid],
            "topomap128": topo.tolist(),
            "grid8x8": grid8_str,
            "mask8x8": mask8,
            "channel_values": {name: float(channel_mean[ci]) for ci, name in enumerate(
                ["Fp1", "Fpz", "Fp2", "AF3", "AF4", "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6",
                 "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "T7", "C5", "C3", "C1", "Cz",
                 "C2", "C4", "C6", "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
                 "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6",
                 "PO7", "PO5", "PO3", "O1", "Oz", "O2", "PO4", "PO6", "CB1", "CB2"]
            ) if ci < len(channel_mean)},
            "image_path": str(png_path.resolve()),
        }

    json_path = output_dir / "topomaps.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


# =============================================================================
# LOSO 主循环
# =============================================================================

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
    device: torch.device,
) -> Dict[str, object]:
    print("=" * 60)
    print("LOSO 交叉验证训练")
    print("=" * 60)

    print(f"\n[1/4] 加载特征清单: {manifest_path}")
    rows = read_manifest(manifest_path)
    all_data = load_subject_data(rows, window_len=window_len, stride=stride)
    available_subjects = sorted(all_data.keys())
    print(f"  被试数量: {len(available_subjects)}, 总样本: {len(rows)}")
    print(f"  窗口长度: {window_len}, 步长: {stride}")

    if subject_ids:
        target_subjects = [s for s in available_subjects if s in subject_ids]
    else:
        target_subjects = available_subjects

    print(f"\n[2/4] LOSO 训练")
    results: List[Dict[str, object]] = []
    total_start = time.time()

    for i, test_sid in enumerate(target_subjects):
        train_sids = [s for s in available_subjects if s != test_sid]
        print(f"\n--- LOSO Fold {i+1}/{len(target_subjects)}: 测试被试 {test_sid} ---")
        print(f"    训练: {len(train_sids)} 被试 | 测试: {test_sid}")

        X_train, y_train, X_val, y_val, X_test, y_test = prepare_loso_split(
            all_data, train_sids, test_sid
        )
        print(f"    训练样本: {X_train.shape[0]} | 测试样本: {X_test.shape[0]}")

        if skip_train:
            print("    [跳过训练]")
            results.append({
                "subject_id": test_sid,
                "test_accuracy": 0.0,
                "skipped": True,
            })
            continue

        subject_output = output_dir / f"subject_{test_sid:02d}"
        fold_result = train_model(
            X_train, y_train,
            X_val, y_val,
            X_test, y_test,
            subject_id=test_sid,
            output_dir=subject_output,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            dropout=dropout,
            batch_size=batch_size,
            device=device,
        )
        results.append(fold_result)
        print(f"    测试准确率: {fold_result['test_accuracy']:.1%}")

    total_time = time.time() - total_start
    print(f"\n[3/4] 训练完成，耗时: {total_time:.0f}s")

    # 汇总
    if not skip_train:
        accs = [r["test_accuracy"] for r in results if not r.get("skipped")]
        mean_acc = float(np.mean(accs)) if accs else 0.0
        print(f"\nLOSO 准确率: {mean_acc:.1%} (n={len(accs)})")

        summary = {
            "mode": "loso",
            "num_subjects": len(results),
            "mean_accuracy": mean_acc,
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
            },
        }
        summary_path = output_dir / "loso_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"  汇总: {summary_path}")
    else:
        summary = {"mode": "loso", "skipped": True, "num_subjects": len(results)}

    print(f"\n[4/4] 生成脑地形图")
    topo_payload = generate_cnn_topomaps(all_data, DEFAULT_TOPO_DIR, device)
    print(f"  地形图: {len(topo_payload['emotions'])} 种情绪 → {DEFAULT_TOPO_DIR}")

    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)
    return summary


# =============================================================================
# CLI
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="LOSO CNN 训练")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_DIR / "loso_cnn")
    parser.add_argument("--subjects", type=int, nargs="+", default=None, help="指定被试 ID 列表")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--window-len", type=int, default=DEFAULT_WINDOW_LEN)
    parser.add_argument("--stride", type=int, default=DEFAULT_WINDOW_STRIDE)
    parser.add_argument("--skip-train", action="store_true", help="仅生成脑地形图，跳过训练")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = args.manifest or DEFAULT_CACHE_MANIFEST
    if not manifest.exists():
        print(f"\n错误: manifest 文件不存在: {manifest}")
        print("请先运行数据预处理脚本生成特征缓存。")
        sys.exit(1)

    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"使用设备: {device}")

    run_loso_training(
        manifest_path=manifest,
        output_dir=args.output,
        subject_ids=args.subjects,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        batch_size=args.batch_size,
        window_len=args.window_len,
        stride=args.stride,
        skip_train=args.skip_train,
        device=device,
    )


if __name__ == "__main__":
    main()
