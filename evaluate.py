from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from hw_cnn_eeg_emotion.config import DEFAULT_EVAL_DIR, DEFAULT_MODEL_DIR, EMOTION_NAMES


def read_prediction_rows(path: Path) -> List[Dict[str, object]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            row["subject_id"] = int(row["subject_id"])
            row["trial_id"] = int(row["trial_id"])
            row["true_label_id"] = int(row["true_label_id"])
            row["pred_label_id"] = int(row["pred_label_id"])
            row["probabilities"] = json.loads(row["probabilities"])
            rows.append(row)
    return rows


def collect_predictions(run_dir: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for path in sorted(run_dir.glob("subject_*/test_predictions.csv")):
        rows.extend(read_prediction_rows(path))
    return rows


def render_confusion_matrix(y_true: List[int], y_pred: List[int], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y_true, y_pred, labels=sorted(EMOTION_NAMES))
    display = ConfusionMatrixDisplay(matrix, display_labels=[EMOTION_NAMES[index] for index in sorted(EMOTION_NAMES)])
    fig, ax = plt.subplots(figsize=(8, 7), dpi=140)
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("SEED-VII LOSO Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate LOSO predictions and draw a confusion matrix.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_MODEL_DIR / "loso_cnn")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EVAL_DIR / "loso_cnn")
    args = parser.parse_args()

    rows = collect_predictions(args.run_dir)
    if not rows:
        raise FileNotFoundError(f"No prediction csv files found under {args.run_dir}")

    y_true = [row["true_label_id"] for row in rows]
    y_pred = [row["pred_label_id"] for row in rows]
    confusion_path = args.output_dir / "confusion_matrix.png"
    summary_path = args.output_dir / "summary.json"

    render_confusion_matrix(y_true, y_pred, confusion_path)
    payload = {
        "num_trials": len(rows),
        "confusion_matrix_image": str(confusion_path.resolve()),
        "subjects": sorted({row["subject_id"] for row in rows}),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Confusion matrix written to: {confusion_path}")
    print(f"Evaluation summary written to: {summary_path}")


if __name__ == "__main__":
    main()

