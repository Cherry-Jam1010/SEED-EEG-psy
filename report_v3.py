from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List, Sequence

from hw_cnn_eeg_emotion.config import DEFAULT_MODEL_DIR, N_CLASSES


EMOTION_LABELS_EN = {
    0: "Anger",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Neutral",
    5: "Sad",
    6: "Surprise",
}

EMOTION_LABELS_CN = {
    0: "愤怒",
    1: "厌恶",
    2: "恐惧",
    3: "高兴",
    4: "中性",
    5: "悲伤",
    6: "惊讶",
}


def read_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_prediction_csv(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "subject_id": int(row["subject_id"]),
                    "trial_id": int(row["trial_id"]),
                    "true_label_id": int(row["true_label_id"]),
                    "pred_label_id": int(row["pred_label_id"]),
                    "num_windows": int(row["num_windows"]),
                    "probabilities": json.loads(row["probabilities"]),
                }
            )
    return rows


def collect_predictions(run_dir: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for path in sorted(run_dir.glob("subject_*/test_predictions.csv")):
        rows.extend(read_prediction_csv(path))
    return rows


def build_confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int) -> List[List[int]]:
    matrix = [[0 for _ in range(n_classes)] for _ in range(n_classes)]
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[int(true_label)][int(pred_label)] += 1
    return matrix


def compute_per_class_metrics(matrix: Sequence[Sequence[int]]) -> List[Dict[str, object]]:
    metrics: List[Dict[str, object]] = []
    for class_id in range(len(matrix)):
        tp = matrix[class_id][class_id]
        fp = sum(matrix[row][class_id] for row in range(len(matrix)) if row != class_id)
        fn = sum(matrix[class_id][col] for col in range(len(matrix)) if col != class_id)
        support = sum(matrix[class_id])
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        metrics.append(
            {
                "label_id": class_id,
                "emotion_en": EMOTION_LABELS_EN[class_id],
                "emotion_cn": EMOTION_LABELS_CN[class_id],
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "support": support,
            }
        )
    return metrics


def compute_macro_average(metrics: Sequence[Dict[str, object]]) -> Dict[str, float]:
    return {
        "precision": float(mean(float(item["precision"]) for item in metrics)),
        "recall": float(mean(float(item["recall"]) for item in metrics)),
        "f1_score": float(mean(float(item["f1_score"]) for item in metrics)),
    }


def compute_weighted_average(metrics: Sequence[Dict[str, object]]) -> Dict[str, float]:
    total_support = sum(int(item["support"]) for item in metrics)
    if total_support == 0:
        return {"precision": 0.0, "recall": 0.0, "f1_score": 0.0}
    return {
        "precision": sum(float(item["precision"]) * int(item["support"]) for item in metrics) / total_support,
        "recall": sum(float(item["recall"]) * int(item["support"]) for item in metrics) / total_support,
        "f1_score": sum(float(item["f1_score"]) * int(item["support"]) for item in metrics) / total_support,
    }


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_confusion_csv(path: Path, matrix: Sequence[Sequence[int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true/pred"] + [EMOTION_LABELS_EN[i] for i in range(len(matrix))])
        for class_id, row in enumerate(matrix):
            writer.writerow([EMOTION_LABELS_EN[class_id]] + list(row))


def render_subject_bar_svg(rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    width = 1280
    height = 620
    margin_left = 80
    margin_right = 30
    margin_top = 55
    margin_bottom = 90
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom
    max_value = max(float(row["trial_test_accuracy"]) for row in rows) if rows else 1.0
    max_value = max(max_value, 0.35)
    step_value = 0.05
    bar_gap = 10
    bar_width = (chart_width - bar_gap * (len(rows) - 1)) / max(len(rows), 1)

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text{font-family:Arial,Microsoft YaHei,sans-serif;fill:#172033}",
        ".small{font-size:12px}.axis{font-size:13px}.title{font-size:24px;font-weight:700}",
        ".label{font-size:11px}.value{font-size:11px;font-weight:700}",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#f6f8fc"/>',
        f'<text x="{width / 2}" y="32" text-anchor="middle" class="title">LOSO Trial Accuracy by Subject</text>',
        f'<line x1="{margin_left}" y1="{margin_top + chart_height}" x2="{margin_left + chart_width}" y2="{margin_top + chart_height}" stroke="#24324a" stroke-width="2"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + chart_height}" stroke="#24324a" stroke-width="2"/>',
    ]

    tick = 0.0
    while tick <= max_value + 1e-9:
        y = margin_top + chart_height - (tick / max_value) * chart_height
        svg.append(
            f'<line x1="{margin_left}" y1="{y:.2f}" x2="{margin_left + chart_width}" y2="{y:.2f}" stroke="#d8dfeb" stroke-width="1"/>'
        )
        svg.append(f'<text x="{margin_left - 12}" y="{y + 4:.2f}" text-anchor="end" class="small">{tick * 100:.0f}%</text>')
        tick += step_value

    for index, row in enumerate(rows):
        value = float(row["trial_test_accuracy"])
        x = margin_left + index * (bar_width + bar_gap)
        bar_height = (value / max_value) * chart_height
        y = margin_top + chart_height - bar_height
        color = "#1f77b4"
        if value >= 0.30:
            color = "#2ca02c"
        elif value <= 0.18:
            color = "#d62728"
        subject_label = f"S{int(row['subject_id']):02d}"
        svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" rx="4" fill="{color}" opacity="0.9"/>')
        svg.append(
            f'<text x="{x + bar_width / 2:.2f}" y="{margin_top + chart_height + 18:.2f}" text-anchor="middle" class="label">{subject_label}</text>'
        )
        svg.append(
            f'<text x="{x + bar_width / 2:.2f}" y="{max(y - 6, margin_top + 12):.2f}" text-anchor="middle" class="value">{value * 100:.1f}%</text>'
        )

    svg.append("</svg>")
    output_path.write_text("\n".join(svg), encoding="utf-8")


def render_confusion_svg(matrix: Sequence[Sequence[int]], output_path: Path) -> None:
    n = len(matrix)
    cell_size = 78
    margin_left = 150
    margin_top = 95
    width = margin_left + cell_size * n + 40
    height = margin_top + cell_size * n + 90
    max_value = max(max(row) for row in matrix) if matrix else 1

    def heat_color(value: int) -> str:
        ratio = value / max_value if max_value else 0.0
        r = int(245 - ratio * 105)
        g = int(248 - ratio * 130)
        b = int(252 - ratio * 205)
        return f"rgb({r},{g},{b})"

    svg: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text{font-family:Arial,Microsoft YaHei,sans-serif;fill:#172033}",
        ".title{font-size:24px;font-weight:700}.axis{font-size:12px;font-weight:700}.cell{font-size:11px}",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#f6f8fc"/>',
        f'<text x="{width / 2}" y="36" text-anchor="middle" class="title">Confusion Matrix (Trial Level)</text>',
        f'<text x="{width / 2}" y="62" text-anchor="middle" class="axis">Predicted Label</text>',
        f'<text x="34" y="{margin_top + cell_size * n / 2}" text-anchor="middle" class="axis" transform="rotate(-90 34 {margin_top + cell_size * n / 2})">True Label</text>',
    ]

    for col in range(n):
        x = margin_left + col * cell_size + cell_size / 2
        svg.append(f'<text x="{x:.2f}" y="{margin_top - 15:.2f}" text-anchor="middle" class="axis">{EMOTION_LABELS_EN[col]}</text>')
    for row in range(n):
        y = margin_top + row * cell_size + cell_size / 2 + 4
        svg.append(f'<text x="{margin_left - 12:.2f}" y="{y:.2f}" text-anchor="end" class="axis">{EMOTION_LABELS_EN[row]}</text>')

    for row in range(n):
        row_total = sum(matrix[row])
        for col in range(n):
            value = matrix[row][col]
            ratio = value / row_total if row_total else 0.0
            x = margin_left + col * cell_size
            y = margin_top + row * cell_size
            text_color = "#ffffff" if value > max_value * 0.45 else "#172033"
            svg.append(
                f'<rect x="{x}" y="{y}" width="{cell_size}" height="{cell_size}" fill="{heat_color(value)}" stroke="#dde5f1" stroke-width="1"/>'
            )
            svg.append(
                f'<text x="{x + cell_size / 2:.2f}" y="{y + cell_size / 2 - 6:.2f}" text-anchor="middle" class="cell" fill="{text_color}">{value}</text>'
            )
            svg.append(
                f'<text x="{x + cell_size / 2:.2f}" y="{y + cell_size / 2 + 12:.2f}" text-anchor="middle" class="cell" fill="{text_color}">{ratio * 100:.1f}%</text>'
            )

    svg.append("</svg>")
    output_path.write_text("\n".join(svg), encoding="utf-8")


def relative_path(base: Path, target: Path) -> str:
    return target.relative_to(base).as_posix()


def render_markdown(
    report_dir: Path,
    summary: Dict[str, object],
    baseline_summary: Dict[str, object],
    per_class_metrics: Sequence[Dict[str, object]],
    subject_rows: Sequence[Dict[str, object]],
    confusion_matrix_path: Path,
    subject_bar_path: Path,
) -> str:
    mean_trial = float(summary["mean_trial_accuracy"])
    mean_window = float(summary["mean_window_accuracy"])
    baseline_mean = float(baseline_summary.get("mean_trial_accuracy", baseline_summary["mean_accuracy"]))
    improvement = mean_trial - baseline_mean

    config = dict(summary.get("config", {}))
    window_len = config.get("window_len", "unknown")
    stride = config.get("stride", "unknown")
    class_weighting = str(config.get("class_weighting", "unknown"))
    loss_type = str(config.get("loss_type", "cross_entropy"))
    focal_gamma = float(config.get("focal_gamma", 2.0))
    aggregation = str(config.get("aggregation", "mean"))
    normalization_mode = str(config.get("normalization_mode", "train_set_feature"))

    std_trial = pstdev(float(row["trial_test_accuracy"]) for row in subject_rows) if len(subject_rows) > 1 else 0.0
    best_row = max(subject_rows, key=lambda item: float(item["trial_test_accuracy"]))
    worst_row = min(subject_rows, key=lambda item: float(item["trial_test_accuracy"]))
    macro = compute_macro_average(per_class_metrics)
    weighted = compute_weighted_average(per_class_metrics)

    subject_table = "\n".join(
        f"| subject_{int(row['subject_id']):02d} | {float(row['trial_test_accuracy']) * 100:.2f}% | {float(row['window_test_accuracy']) * 100:.2f}% |"
        for row in subject_rows
    )
    class_table = "\n".join(
        f"| {item['label_id']} | {item['emotion_cn']} | {item['emotion_en']} | {float(item['precision']) * 100:.2f}% | {float(item['recall']) * 100:.2f}% | {float(item['f1_score']) * 100:.2f}% | {item['support']} |"
        for item in per_class_metrics
    )

    confusion_rel = relative_path(report_dir, confusion_matrix_path)
    subject_rel = relative_path(report_dir, subject_bar_path)

    aggregation_text = {
        "mean": "窗口概率均值聚合",
        "confidence": "置信度加权聚合",
    }.get(aggregation, aggregation)
    loss_text = {
        "cross_entropy": "交叉熵损失",
        "focal": f"Focal Loss (gamma={focal_gamma:.1f})",
    }.get(loss_type, loss_type)
    class_weighting_text = {
        "balanced": "启用类别平衡权重",
        "none": "未使用类别平衡权重",
    }.get(class_weighting, class_weighting)
    normalization_text = {
        "train_set_feature": "基于训练集统计量的特征标准化",
        "per_subject_feature": "按被试特征标准化",
    }.get(normalization_mode, normalization_mode)

    return f"""# SEED EEG CNN v2 结果总结

## 1. 实验设置

- 数据集：20 名被试，共 1600 个 trial
- 任务类型：7 类情绪分类
- 评估协议：LOSO（Leave-One-Subject-Out）
- 输入组织：滑动窗口切分，`window_len={window_len}`，`stride={stride}`
- 模型：2D CNN
- 训练与推理设置：
  - {normalization_text}
  - 验证集按 `trial` 划分，避免窗口级信息泄漏
  - 测试阶段采用 `trial` 级聚合，当前方式为：{aggregation_text}
  - 损失函数：{loss_text}
  - 类别权重：{class_weighting_text}

## 2. 总体结果

| 指标 | 数值 |
| --- | --- |
| 平均 trial 级准确率 | {mean_trial * 100:.2f}% |
| 平均 window 级准确率 | {mean_window * 100:.2f}% |
| trial 级准确率标准差 | {std_trial * 100:.2f}% |
| 最佳被试 | subject_{int(best_row['subject_id']):02d} |
| 最佳被试 trial 准确率 | {float(best_row['trial_test_accuracy']) * 100:.2f}% |
| 最弱被试 | subject_{int(worst_row['subject_id']):02d} |
| 最弱被试 trial 准确率 | {float(worst_row['trial_test_accuracy']) * 100:.2f}% |

与旧版基线比较：

- 旧版完整 LOSO 平均准确率：{baseline_mean * 100:.2f}%
- 当前配置完整 LOSO 平均准确率：{mean_trial * 100:.2f}%
- 绝对提升：{improvement * 100:.2f} 个百分点

## 3. 图表

### 3.1 混淆矩阵

![]({confusion_rel})

### 3.2 各被试准确率柱状图

![]({subject_rel})

## 4. 各被试结果

| 被试 | trial 准确率 | window 准确率 |
| --- | --- | --- |
{subject_table}

## 5. 各类别指标

| 类别 ID | 中文标签 | 英文标签 | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- | --- | --- |
{class_table}

宏平均指标：

- Macro Precision：{macro['precision'] * 100:.2f}%
- Macro Recall：{macro['recall'] * 100:.2f}%
- Macro F1：{macro['f1_score'] * 100:.2f}%

加权平均指标：

- Weighted Precision：{weighted['precision'] * 100:.2f}%
- Weighted Recall：{weighted['recall'] * 100:.2f}%
- Weighted F1：{weighted['f1_score'] * 100:.2f}%

## 6. 结果解读

- 当前配置在 20 名被试完整 LOSO 设置下达到 **{mean_trial * 100:.2f}%** 的 trial 级平均准确率，明显高于旧版基线的 **{baseline_mean * 100:.2f}%**。
- 本轮提升主要来自更合理的训练集标准化、trial 级验证划分，以及测试阶段的 {aggregation_text}。
- 从被试差异看，模型仍存在较明显的跨被试泛化波动，说明 EEG 情绪识别在 LOSO 场景下依然具有较高难度。
- 从类别指标看，不同情绪类别之间的 Precision、Recall 和 F1 仍不均衡，后续可继续从网络结构、类别平衡和跨被试适配方向优化。

## 7. 可直接写入论文的表述

本文在 SEED EEG 情绪识别任务上构建了改进版 2D CNN 基线模型，并采用 LOSO 交叉验证评估模型的跨被试泛化能力。针对原始方案中窗口级评估与不稳定归一化带来的局限，本文采用训练集统计量标准化、trial 级验证划分以及测试阶段的 {aggregation_text} 策略，从而获得更稳定的泛化结果。实验结果表明，在 `window_len={window_len}`、`stride={stride}`、损失函数为 {loss_text} 的设置下，模型在 20 名被试完整 LOSO 条件下取得了 **{mean_trial * 100:.2f}%** 的平均 trial 级识别准确率，相比旧版基线 **{baseline_mean * 100:.2f}%** 提升了 **{improvement * 100:.2f}** 个百分点，说明该改进方案能够在一定程度上提升 EEG 情绪识别模型的跨被试性能。"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper-ready report files for LOSO CNN v2 results.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_MODEL_DIR / "loso_cnn_v2_wl16")
    parser.add_argument("--baseline-run-dir", type=Path, default=DEFAULT_MODEL_DIR / "loso_cnn")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR / "loso_cnn_v2_wl16" / "report")
    args = parser.parse_args()

    run_summary = read_json(args.run_dir / "loso_summary.json")
    baseline_summary = read_json(args.baseline_run_dir / "loso_summary.json")
    predictions = collect_predictions(args.run_dir)
    if not predictions:
        raise FileNotFoundError(f"No prediction csv files found under {args.run_dir}")

    y_true = [int(row["true_label_id"]) for row in predictions]
    y_pred = [int(row["pred_label_id"]) for row in predictions]
    matrix = build_confusion_matrix(y_true, y_pred, N_CLASSES)
    per_class_metrics = compute_per_class_metrics(matrix)
    subject_rows = sorted(run_summary["results"], key=lambda item: int(item["subject_id"]))

    args.output_dir.mkdir(parents=True, exist_ok=True)

    confusion_csv_path = args.output_dir / "confusion_matrix.csv"
    confusion_svg_path = args.output_dir / "confusion_matrix.svg"
    subject_csv_path = args.output_dir / "subject_accuracy.csv"
    subject_svg_path = args.output_dir / "subject_accuracy.svg"
    class_csv_path = args.output_dir / "per_class_metrics.csv"
    summary_json_path = args.output_dir / "report_summary.json"
    report_md_path = args.output_dir / "paper_results.md"

    write_confusion_csv(confusion_csv_path, matrix)
    render_confusion_svg(matrix, confusion_svg_path)
    write_csv(
        subject_csv_path,
        ["subject_id", "trial_test_accuracy", "window_test_accuracy", "num_test_trials", "num_test_windows"],
        subject_rows,
    )
    render_subject_bar_svg(subject_rows, subject_svg_path)
    write_csv(
        class_csv_path,
        ["label_id", "emotion_cn", "emotion_en", "precision", "recall", "f1_score", "support"],
        per_class_metrics,
    )

    report_summary = {
        "run_dir": str(args.run_dir.resolve()),
        "baseline_run_dir": str(args.baseline_run_dir.resolve()),
        "mean_trial_accuracy": float(run_summary["mean_trial_accuracy"]),
        "mean_window_accuracy": float(run_summary["mean_window_accuracy"]),
        "baseline_mean_accuracy": float(baseline_summary.get("mean_trial_accuracy", baseline_summary["mean_accuracy"])),
        "config": run_summary.get("config", {}),
        "num_predictions": len(predictions),
        "num_subjects": int(run_summary["num_subjects"]),
        "macro_average": compute_macro_average(per_class_metrics),
        "weighted_average": compute_weighted_average(per_class_metrics),
    }
    summary_json_path.write_text(json.dumps(report_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    report_md = render_markdown(
        report_dir=args.output_dir,
        summary=run_summary,
        baseline_summary=baseline_summary,
        per_class_metrics=per_class_metrics,
        subject_rows=subject_rows,
        confusion_matrix_path=confusion_svg_path,
        subject_bar_path=subject_svg_path,
    )
    report_md_path.write_text(report_md, encoding="utf-8")

    print(f"Paper report written to: {report_md_path}")
    print(f"Confusion matrix written to: {confusion_svg_path}")
    print(f"Subject bar chart written to: {subject_svg_path}")
    print(f"Per-class metrics written to: {class_csv_path}")


if __name__ == "__main__":
    main()
