from __future__ import annotations

from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent

DEFAULT_CACHE_MANIFEST = REPO_ROOT / "artifacts" / "seed_vii" / "feature_cache" / "de" / "manifest.csv"
DEFAULT_FEATURE_CACHE_DIR = REPO_ROOT / "artifacts" / "seed_vii" / "feature_cache" / "de"
DEFAULT_LABEL_FILE = REPO_ROOT / "emotion_label_and_stimuli_order.xlsx"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "artifacts"
DEFAULT_MODEL_DIR = DEFAULT_OUTPUT_DIR / "models"
DEFAULT_TOPO_DIR = DEFAULT_OUTPUT_DIR / "topomaps"
DEFAULT_EVAL_DIR = DEFAULT_OUTPUT_DIR / "evaluation"
DEFAULT_FRONTEND_VENDOR_DIR = REPO_ROOT / "frontend" / "vendor"
DEFAULT_FACE_API_MODEL_DIR = REPO_ROOT / "frontend" / "face-api-models"

N_CLASSES = 7
N_CHANNELS = 62
N_BANDS = 5
DEFAULT_WINDOW_LEN = 8
DEFAULT_WINDOW_STRIDE = 4
DEFAULT_EVAL_MAX_WINDOWS = 12
DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 20
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_DROPOUT = 0.35
DEFAULT_RANDOM_SEED = 42
DEFAULT_GRID_SIZE = 8
DEFAULT_TOPO_SIZE = 128

BAND_NAMES = ["delta", "theta", "alpha", "beta", "gamma"]
EMOTION_NAMES = {
    0: "Anger",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Neutral",
    5: "Sad",
    6: "Surprise",
}
EMOTION_DISPLAY_NAMES = {
    0: "愤怒",
    1: "厌恶",
    2: "恐惧",
    3: "愉快",
    4: "平静",
    5: "悲伤",
    6: "惊讶",
}
EMOTION_TO_ID = {value: key for key, value in EMOTION_NAMES.items()}
ID_TO_COLOR = {
    0: "#d1495b",
    1: "#c97a2b",
    2: "#5f6ad4",
    3: "#f3b83d",
    4: "#6aaed6",
    5: "#55758f",
    6: "#f08a4b",
}
FACE_API_TO_EMOTION_ID = {
    "angry": 0,
    "disgusted": 1,
    "fearful": 2,
    "happy": 3,
    "neutral": 4,
    "sad": 5,
    "surprised": 6,
}
EDUCATIONAL_NOTES = {
    0: "愤怒状态下，前额区域常会被强调，用来展示紧张感和行动准备度的上升。",
    1: "厌恶状态下，前额到中央区域的不对称变化，常被拿来做课堂上的 EEG 示意示例。",
    2: "恐惧状态下，前额和顶叶区域可能一起增强，用来说明警觉水平提升。",
    3: "愉快状态下，左前额相关活动常被用作积极情绪的教学例子。",
    4: "平静状态下，整体活动相对均衡，适合作为脑区颜色展示的基线。",
    5: "悲伤状态下，右前额相关活动常在简化演示里被突出出来。",
    6: "惊讶状态下，前额和顶叶区域可能出现短时的高唤醒着色。",
}
