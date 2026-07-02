from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch

from hw_cnn_eeg_emotion.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CACHE_MANIFEST,
    DEFAULT_DROPOUT,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_MODEL_DIR,
    DEFAULT_WEIGHT_DECAY,
    DEFAULT_WINDOW_STRIDE,
)
from hw_cnn_eeg_emotion.train_v2 import run_loso_training, set_seed


def render_markdown(rows: List[Dict[str, object]]) -> str:
    lines = [
        "# Window Sweep Report",
        "",
        "| window_len | stride | loss_type | aggregation | mean_trial_accuracy | mean_window_accuracy | output_dir |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row['window_len']} | "
            f"{row['stride']} | "
            f"{row['loss_type']} | "
            f"{row['aggregation']} | "
            f"{row['mean_trial_accuracy'] * 100:.2f}% | "
            f"{row['mean_window_accuracy'] * 100:.2f}% | "
            f"`{row['output_dir']}` |"
        )
    lines.extend(
        [
            "",
            "Recommended next step:",
            "",
            "- Re-run the best window length with the full 20-subject LOSO setup using the same normalization and trial-level evaluation pipeline.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LOSO sweeps for multiple window lengths.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_CACHE_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_MODEL_DIR / "window_sweep_v2")
    parser.add_argument("--window-lens", type=int, nargs="+", required=True)
    parser.add_argument("--stride", type=int, default=DEFAULT_WINDOW_STRIDE)
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--class-weighting", choices=["none", "balanced"], default="balanced")
    parser.add_argument("--loss-type", choices=["cross_entropy", "focal"], default="cross_entropy")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--aggregation", choices=["mean", "confidence"], default="mean")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    rows: List[Dict[str, object]] = []

    for window_len in args.window_lens:
        output_dir = args.output_root / f"wl_{window_len}_s_{args.stride}"
        summary = run_loso_training(
            manifest_path=args.manifest,
            output_dir=output_dir,
            subject_ids=args.subjects,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            batch_size=args.batch_size,
            window_len=window_len,
            stride=args.stride,
            skip_train=False,
            skip_topomaps=True,
            class_weighting=args.class_weighting,
            loss_type=args.loss_type,
            focal_gamma=args.focal_gamma,
            aggregation=args.aggregation,
            device=device,
        )
        rows.append(
            {
                "window_len": window_len,
                "stride": args.stride,
                "mean_trial_accuracy": float(summary.get("mean_trial_accuracy", 0.0)),
                "mean_window_accuracy": float(summary.get("mean_window_accuracy", 0.0)),
                "loss_type": args.loss_type,
                "aggregation": args.aggregation,
                "output_dir": str(output_dir.resolve()),
            }
        )

    args.output_root.mkdir(parents=True, exist_ok=True)
    json_path = args.output_root / "window_sweep_summary.json"
    md_path = args.output_root / "window_sweep_summary.md"
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown(rows), encoding="utf-8")
    print(f"Window sweep summary written to: {json_path}")
    print(f"Window sweep report written to: {md_path}")


if __name__ == "__main__":
    main()
