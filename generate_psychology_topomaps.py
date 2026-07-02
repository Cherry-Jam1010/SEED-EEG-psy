"""
生成符合神经科学文献的 EEG 脑地形图。

7 类情绪对应的 EEG 激活模式（基于 SEED/SEED-IV 研究）：
  0 Anger:    额区高激活（尤其右半球 beta/gamma），中央区参与
  1 Disgust:  前额+岛叶区域（额区）高激活，厌恶相关
  2 Fear:     双侧额区+顶区高激活（alpha 抑制，beta/gamma 增强）
  3 Happy:    左前额 alpha/beta 增强（额叶不对称：左>右）
  4 Neutral:  全脑均衡活动，作为基线
  5 Sad:      右前额 alpha 增强（右偏化），整体活动偏低
  6 Surprise: 额区+顶区同步激活，高唤醒模式

使用的坐标系：8x8 网格
行: 0=额极, 1=前额, 2=额, 3=额-中央, 4=中央, 5=中央-顶, 6=顶, 7=顶-枕
列: 0=左, 4=中线, 7=右
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

# 10-20 系统 8x8 网格（行0-7, 列0-7）
# 各行物理含义（从上到下 = 从额到枕）
GRID_LABELS = [
    ["Fp1", "Fpz", "Fp2", None, None, None, None, None],       # row 0 额极
    ["AF3", None, None, None, "AF4", None, None, None],        # row 1 前额
    ["F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6"],       # row 2 额
    ["FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6"],  # row 3 额-中央
    ["T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6"],       # row 4 中央
    ["TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"],  # row 5 中央-顶
    ["P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6"],        # row 6 顶
    ["PO7", "PO5", "PO3", "O1", "Oz", "O2", "PO4", "PO6"],  # row 7 顶-枕
]

CHANNEL_NAMES = [
    "Fp1", "Fpz", "Fp2", "AF3", "AF4",
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6",
    "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
    "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6",
    "PO7", "PO5", "PO3", "O1", "Oz", "O2", "PO4", "PO6",
    "CB1", "O1", "Oz", "O2", "CB2",
]

# 建立 channel_name -> (grid_row, grid_col) 映射
CHANNEL_TO_GRID = {}
for r, row in enumerate(GRID_LABELS):
    for c, name in enumerate(row):
        if name:
            CHANNEL_TO_GRID[name] = (r, c)

# 边缘通道 fallback 到最近邻
NEIGHBOR = {
    "F8": "F6", "FT8": "FC6", "T8": "C6", "TP8": "CP6",
    "P8": "P6", "PO8": "PO6", "CB1": "O1", "CB2": "O2",
    "AFz": "Fpz", "Fz": "Fz", "Cz": "Cz", "Pz": "Pz", "Oz": "Oz",
}


def _grid_pos(name: str) -> tuple[float, float]:
    if name in NEIGHBOR:
        name = NEIGHBOR[name]
    if name in CHANNEL_TO_GRID:
        r, c = CHANNEL_TO_GRID[name]
        return float(r), float(c)
    return 3.5, 3.5  # fallback


# ============================================================
# 7 种情绪的激活模式
# ============================================================
# 格式: list of (channel_region, intensity) 峰
# channel_region: 字符串片段（用于匹配 CHANNEL_NAMES）
# intensity: 0.0-1.0 的激活强度

EMOTION_PATTERNS: dict[int, dict] = {
    # 0 Anger / 愤怒
    # 右侧额区、额-中央区域 beta/gamma 增强（神经科学研究）
    0: {
        "name": "Anger",
        "channels": {
            # 额区右偏（愤怒的趋近/回避相关）
            "Fp2": 0.85, "AF4": 0.88, "F2": 0.90, "F4": 0.92, "F6": 0.88,
            "FC2": 0.82, "FC4": 0.85, "FC6": 0.78,
            "Cz": 0.72, "C2": 0.75, "C4": 0.70,
            # 左半球相对低
            "Fp1": 0.40, "AF3": 0.38, "F1": 0.42, "F3": 0.45, "F5": 0.40,
            "FC1": 0.38, "FC3": 0.40, "FC5": 0.35,
            # 后部低激活
            "Pz": 0.20, "O1": 0.18, "Oz": 0.22, "O2": 0.25,
        },
        "baseline": 0.25,
    },
    # 1 Disgust / 厌恶
    # 前额+岛叶区域（额区）激活，中央区参与
    1: {
        "name": "Disgust",
        "channels": {
            "Fp1": 0.78, "Fpz": 0.80, "Fp2": 0.75,
            "AF3": 0.82, "AF4": 0.78,
            "F7": 0.85, "F5": 0.88, "F3": 0.82, "F1": 0.75, "Fz": 0.70,
            "F2": 0.72, "F4": 0.78, "F6": 0.72,
            "FT7": 0.80, "FC5": 0.75, "FC3": 0.70, "FC1": 0.65,
            "T7": 0.55, "C5": 0.50, "C3": 0.48,
            "Pz": 0.18, "O1": 0.15, "O2": 0.15, "Oz": 0.18,
        },
        "baseline": 0.22,
    },
    # 2 Fear / 恐惧
    # 双侧额区+顶区高激活（杏仁核-皮层通路）
    2: {
        "name": "Fear",
        "channels": {
            # 双侧额区高
            "Fp1": 0.82, "Fpz": 0.85, "Fp2": 0.85,
            "AF3": 0.88, "AF4": 0.90,
            "F1": 0.90, "Fz": 0.92, "F2": 0.90,
            "F3": 0.85, "F4": 0.88,
            "FC1": 0.85, "FCz": 0.88, "FC2": 0.85,
            # 顶叶参与（注意/威胁检测）
            "P1": 0.78, "Pz": 0.80, "P2": 0.78,
            "CP1": 0.72, "CPz": 0.75, "CP2": 0.72,
            # 枕区（视觉威胁加工）
            "O1": 0.65, "Oz": 0.68, "O2": 0.65,
            "PO3": 0.62, "POz": 0.65, "PO4": 0.62,
        },
        "baseline": 0.30,
    },
    # 3 Happy / 愉快
    # 左前额 alpha/beta 增强（额叶不对称：左>右）
    3: {
        "name": "Happy",
        "channels": {
            # 左前额为主（积极情绪的左侧化）
            "Fp1": 0.88, "AF3": 0.90, "F7": 0.85, "F5": 0.88,
            "F3": 0.90, "F1": 0.85, "FC5": 0.82, "FC3": 0.80,
            "Fp2": 0.55, "AF4": 0.50, "F6": 0.48, "F4": 0.50,
            "FC4": 0.48, "FC6": 0.45,
            # 顶叶参与（情感整合）
            "P3": 0.75, "P1": 0.72, "P5": 0.68, "P7": 0.65,
            "CP5": 0.70, "CP3": 0.68,
            "P4": 0.45, "P2": 0.50,
            # 枕区（视觉情绪内容）
            "O1": 0.60, "Oz": 0.55, "O2": 0.45,
        },
        "baseline": 0.38,
    },
    # 4 Neutral / 平静
    # 全脑均衡活动，作为基线
    4: {
        "name": "Neutral",
        "channels": {
            # 整体偏低且均衡
            "Fp1": 0.45, "Fpz": 0.48, "Fp2": 0.45,
            "AF3": 0.50, "AF4": 0.50,
            "F7": 0.50, "F5": 0.52, "F3": 0.52, "F1": 0.50, "Fz": 0.52, "F2": 0.50, "F4": 0.52, "F6": 0.50,
            "FT7": 0.48, "FC5": 0.50, "FC3": 0.50, "FC1": 0.52, "FCz": 0.55, "FC2": 0.52, "FC4": 0.50, "FC6": 0.48,
            "T7": 0.45, "C5": 0.48, "C3": 0.48, "C1": 0.50, "Cz": 0.52, "C2": 0.50, "C4": 0.48, "C6": 0.45,
            "TP7": 0.42, "CP5": 0.45, "CP3": 0.45, "CP1": 0.48, "CPz": 0.50, "CP2": 0.48, "CP4": 0.45, "CP6": 0.42,
            "P7": 0.40, "P5": 0.42, "P3": 0.42, "P1": 0.45, "Pz": 0.48, "P2": 0.45, "P4": 0.42, "P6": 0.40,
            "O1": 0.38, "Oz": 0.40, "O2": 0.38,
        },
        "baseline": 0.42,
    },
    # 5 Sad / 悲伤
    # 右前额 alpha 增强（右偏化），整体活动偏低
    5: {
        "name": "Sad",
        "channels": {
            # 右半球 alpha 增强（悲伤的右侧化）
            "Fp1": 0.32, "AF3": 0.30, "F7": 0.32, "F5": 0.30,
            "F3": 0.32, "F1": 0.30,
            "Fp2": 0.72, "AF4": 0.75, "F6": 0.72, "F4": 0.70, "F2": 0.68,
            "FC4": 0.65, "FC6": 0.60,
            # 整体低激活
            "Fz": 0.45, "FC1": 0.42, "FCz": 0.45, "FC2": 0.50,
            "Cz": 0.40, "C2": 0.42,
            "Pz": 0.38, "P2": 0.40, "P4": 0.38,
            "O1": 0.28, "Oz": 0.30, "O2": 0.32,
        },
        "baseline": 0.30,
    },
    # 6 Surprise / 惊讶
    # 额区+顶区同步激活，高唤醒
    6: {
        "name": "Surprise",
        "channels": {
            # 全脑高激活（惊讶=高唤醒）
            "Fp1": 0.90, "Fpz": 0.92, "Fp2": 0.90,
            "AF3": 0.92, "AF4": 0.90,
            "F1": 0.92, "Fz": 0.95, "F2": 0.92,
            "F3": 0.88, "F4": 0.88,
            "FC1": 0.88, "FCz": 0.90, "FC2": 0.88,
            "FC3": 0.85, "FC4": 0.85,
            # 顶叶（惊讶的认知加工）
            "P1": 0.85, "Pz": 0.88, "P2": 0.85,
            "CP1": 0.80, "CPz": 0.82, "CP2": 0.80,
            "P3": 0.78, "P4": 0.78,
            # 枕区（视觉新奇检测）
            "O1": 0.72, "Oz": 0.75, "O2": 0.72,
            "PO3": 0.70, "POz": 0.72, "PO4": 0.70,
        },
        "baseline": 0.50,
    },
}


def _gaussian_smooth(grid: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    """对网格做高斯平滑，模拟空间插值"""
    return ndimage.gaussian_filter(grid, sigma=sigma, mode="nearest")


def _normalize(values: np.ndarray) -> np.ndarray:
    """将值归一化到 [0, 1]"""
    vmin, vmax = values.min(), values.max()
    if vmax - vmin < 1e-6:
        return np.zeros_like(values)
    return (values - vmin) / (vmax - vmin)


def build_emotion_grid(emotion_id: int, grid_size: int = 8) -> np.ndarray:
    """为指定情绪生成 8x8 激活网格"""
    pattern = EMOTION_PATTERNS[emotion_id]
    channels = pattern["channels"]
    baseline = pattern["baseline"]

    # 从通道值构建 8x8 网格
    grid = np.full((grid_size, grid_size), baseline, dtype=np.float32)
    mask = np.zeros((grid_size, grid_size), dtype=bool)

    for ch_name, intensity in channels.items():
        r, c = _grid_pos(ch_name)
        ri, ci = int(round(r)), int(round(c))
        if 0 <= ri < grid_size and 0 <= ci < grid_size:
            grid[ri, ci] = intensity
            mask[ri, ci] = True

    # 对已有值做平滑，再在缺失区域填邻居值
    grid_smoothed = _gaussian_smooth(grid, sigma=1.0)
    grid_filled = grid.copy()
    for r in range(grid_size):
        for c in range(grid_size):
            if not mask[r, c]:
                min_dist = float("inf")
                nearest_val = baseline
                for r2 in range(grid_size):
                    for c2 in range(grid_size):
                        if mask[r2, c2]:
                            d = (r - r2) ** 2 + (c - c2) ** 2
                            if d < min_dist:
                                min_dist = d
                                nearest_val = grid[r2, c2]
                grid_filled[r, c] = nearest_val

    # 对填充后的网格做高斯平滑，再归一化
    smoothed = _gaussian_smooth(grid_filled, sigma=0.9)
    return _normalize(smoothed)


def upsample_to_128(grid: np.ndarray, output_size: int = 128) -> np.ndarray:
    """上采样 8x8 网格到 128x128"""
    zoom_factor = output_size / grid.shape[0]
    upsampled = ndimage.zoom(grid, zoom=zoom_factor, order=3)
    return upsampled


def apply_scalp_mask(topo: np.ndarray, output_size: int = 128) -> np.ndarray:
    """应用椭圆形头皮遮罩（去掉网格外区域）"""
    yy, xx = np.mgrid[:output_size, :output_size]
    center = (output_size - 1) / 2.0
    # 椭圆：x 方向压扁（头的形状）
    rx = output_size * 0.44
    ry = output_size * 0.48
    scalp = ((xx - center) / rx) ** 2 + ((yy - center) / ry) ** 2 <= 1.0
    return np.where(scalp, topo, 0.0)


def generate_all_topomaps(output_dir: Path, image_size: int = 128) -> dict:
    """生成所有 7 种情绪的脑地形图"""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"image_size": image_size, "emotions": {}}

    import matplotlib.pyplot as plt

    for emotion_id, pattern in EMOTION_PATTERNS.items():
        # 1. 构建 8x8 网格
        grid8 = build_emotion_grid(emotion_id)

        # 2. 上采样到 128x128
        zoom_factor = image_size / 8
        topo = ndimage.zoom(grid8, zoom=zoom_factor, order=3)

        # 3. 归一化
        topo = _normalize(topo)

        # 4. 应用头皮遮罩
        topo = apply_scalp_mask(topo, image_size)

        # 5. 渲染 PNG
        png_path = output_dir / f"{pattern['name'].lower()}.png"
        fig = plt.figure(figsize=(4, 4), dpi=128)
        ax = fig.add_subplot(111)
        ax.imshow(topo, cmap="coolwarm", interpolation="bilinear", origin="lower")
        ax.set_axis_off()
        fig.tight_layout(pad=0)
        fig.savefig(png_path, bbox_inches="tight", pad_inches=0, transparent=True)
        plt.close(fig)

        # 6. 计算 8x8 网格数据（用于前端）
        grid8_str = np.nan_to_num(grid8, nan=0.0).tolist()
        mask8 = [[bool(v > 0.0) for v in row] for row in grid8]

        # 7. 导出 JSON
        payload["emotions"][str(emotion_id)] = {
            "label_id": emotion_id,
            "emotion": pattern["name"],
            "topomap128": topo.tolist(),
            "grid8x8": grid8_str,
            "mask8x8": mask8,
            "channel_values": {ch: float(v) for ch, v in pattern["channels"].items()},
            "image_path": str(png_path.resolve()),
        }
        print(f"  [{emotion_id}] {pattern['name']}: grid min={grid8.min():.2f} max={grid8.max():.2f}")

    json_path = output_dir / "topomaps.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTopomaps saved to: {json_path}")
    return payload


if __name__ == "__main__":
    from pathlib import Path
    output = Path(__file__).parent.parent / "artifacts" / "topomaps"
    generate_all_topomaps(output)
