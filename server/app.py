from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from hw_cnn_eeg_emotion.config import (
    DEFAULT_CACHE_MANIFEST,
    DEFAULT_FACE_API_MODEL_DIR,
    DEFAULT_FRONTEND_VENDOR_DIR,
    DEFAULT_MODEL_DIR,
    DEFAULT_TOPO_DIR,
    EDUCATIONAL_NOTES,
    EMOTION_DISPLAY_NAMES,
    EMOTION_NAMES,
    ID_TO_COLOR,
    PACKAGE_ROOT,
)
from hw_cnn_eeg_emotion.data.preprocess import read_manifest
from hw_cnn_eeg_emotion.inference_demo import predict_from_manifest
from hw_cnn_eeg_emotion.models.topomap_generator import build_emotion_channel_means, export_topomaps
from hw_cnn_eeg_emotion.server.brainbrowser_support import BRAINBROWSER_BUILD_DIR, ensure_brainbrowser_assets


def discover_checkpoint(subject_id: Optional[int] = None, fallback_to_any: bool = True) -> Optional[Path]:
    if subject_id is not None:
        candidate = DEFAULT_MODEL_DIR / "loso_cnn" / f"subject_{subject_id:02d}" / "best_model.pt"
        if candidate.exists():
            return candidate
        if not fallback_to_any:
            return None
    candidates = sorted(DEFAULT_MODEL_DIR.glob("loso_cnn/subject_*/best_model.pt"))
    return candidates[0] if candidates else None


def ensure_topomap_payload() -> Dict[str, object]:
    json_path = DEFAULT_TOPO_DIR / "topomaps.json"
    if json_path.exists():
        return json.loads(json_path.read_text(encoding="utf-8"))
    rows = read_manifest(DEFAULT_CACHE_MANIFEST)
    means = build_emotion_channel_means(rows)
    payload = export_topomaps(means, DEFAULT_TOPO_DIR)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


class PredictResponse(BaseModel):
    subject_id: int
    trial_id: int
    true_label_id: int
    true_emotion: str
    feature_path: str
    backend: str
    predicted_label_id: int
    predicted_emotion: str
    probabilities: List[Dict[str, object]]
    window_count: int
    window_summaries: Optional[List[Dict[str, object]]] = None


class BrainRegionResponse(BaseModel):
    region_id: str
    title: str
    x: float
    y: float
    activation: float
    state: str
    summary: str
    why: str
    accent_color: str


class BrainStateResponse(BaseModel):
    backend: str
    subject_id: int
    trial_id: int
    true_emotion: str
    predicted_emotion: str
    predicted_label_id: int
    refresh_interval_ms: int
    topomap: List[List[float]]
    note: str
    probabilities: List[Dict[str, object]]
    regions: List[BrainRegionResponse]


app = FastAPI(
    title="SEED EEG Emotion Demo",
    version="0.1.0",
    description="Educational SEED-VII brain emotion visualization service.",
)

STATIC_DIR = PACKAGE_ROOT / "server" / "static"
try:
    _manifest_rows = read_manifest(DEFAULT_CACHE_MANIFEST)
    _manifest_available = True
except FileNotFoundError:
    _manifest_rows = []
    _manifest_available = False

_checkpoint_path = discover_checkpoint()
_checkpoint_mtime = _checkpoint_path.stat().st_mtime if _checkpoint_path else None
_topomaps = ensure_topomap_payload()
_brainbrowser_assets = ensure_brainbrowser_assets(_topomaps)
_default_trial = _manifest_rows[0] if _manifest_rows else None
DEFAULT_REFRESH_INTERVAL_MS = 1200

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
if BRAINBROWSER_BUILD_DIR.exists():
    app.mount("/brainbrowser-build", StaticFiles(directory=BRAINBROWSER_BUILD_DIR), name="brainbrowser-build")
if DEFAULT_FACE_API_MODEL_DIR.exists():
    app.mount("/face-api-models", StaticFiles(directory=DEFAULT_FACE_API_MODEL_DIR), name="face-api-models")
if DEFAULT_FRONTEND_VENDOR_DIR.exists():
    app.mount("/vendor", StaticFiles(directory=DEFAULT_FRONTEND_VENDOR_DIR), name="vendor")
if DEFAULT_TOPO_DIR.exists():
    app.mount("/topomap-images", StaticFiles(directory=DEFAULT_TOPO_DIR), name="topomap-images")


@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse(url="/static/emotion-studio/index.html")


@app.get("/api/health")
def health() -> Dict[str, object]:
    num_subjects = len({row.subject_id for row in _manifest_rows}) if _manifest_rows else 0
    checkpoint_path = discover_checkpoint()
    return {
        "ok": True,
        "manifest_path": str(DEFAULT_CACHE_MANIFEST.resolve()),
        "manifest_available": _manifest_available,
        "checkpoint_path": str(checkpoint_path.resolve()) if checkpoint_path else None,
        "predict_backend": "cnn" if checkpoint_path else ("demo" if _topomaps else "none"),
        "num_trials": len(_manifest_rows),
        "num_subjects": num_subjects,
        "topomaps_available": bool(_topomaps and _topomaps.get("emotions")),
    }


@app.get("/api/emotion_notes")
def emotion_notes() -> Dict[str, object]:
    return {
        "emotions": [
            {
                "label_id": label_id,
                "emotion": EMOTION_NAMES[label_id],
                "note": EDUCATIONAL_NOTES[label_id],
                "color": ID_TO_COLOR[label_id],
            }
            for label_id in sorted(EMOTION_NAMES)
        ]
    }


@app.get("/api/topomaps")
def topomaps() -> Dict[str, object]:
    return _topomaps


@app.get("/api/topomaps/{label_id}")
def topomap_by_label(label_id: int) -> Dict[str, object]:
    emotion = _topomaps["emotions"].get(str(label_id))
    if emotion is None:
        raise HTTPException(status_code=404, detail=f"Unknown label_id={label_id}")
    return emotion


@app.post("/api/regenerate_topomaps")
def regenerate_topomaps() -> Dict[str, object]:
    global _topomaps, _brainbrowser_assets, _manifest_rows, _default_trial
    _manifest_rows = read_manifest(DEFAULT_CACHE_MANIFEST)
    _topomaps = ensure_topomap_payload()
    _brainbrowser_assets = ensure_brainbrowser_assets(_topomaps)
    _default_trial = _manifest_rows[0]
    return {
        "ok": True,
        "message": "地形图与脑模型数据已重新生成",
        "num_emotions": len(_topomaps.get("emotions", {})),
        "num_trials": len(_manifest_rows),
    }


@app.get("/api/demo_trials")
def demo_trials(limit: int = Query(default=12, ge=1, le=50)) -> Dict[str, object]:
    previews = []
    for row in _manifest_rows[:limit]:
        previews.append(
            {
                "subject_id": row.subject_id,
                "trial_id": row.trial_id,
                "true_label_id": row.label_id,
                "true_emotion": row.emotion,
            }
        )
    return {"trials": previews}


def _sample_topomap_value(topomap: List[List[float]], x: float, y: float) -> float:
    size = len(topomap)
    px = max(0, min(size - 1, int(round((x / 100.0) * (size - 1)))))
    py = max(0, min(size - 1, int(round((y / 100.0) * (size - 1)))))
    return float(topomap[py][px])


def _activation_state(value: float) -> str:
    if value >= 0.68:
        return "高激活"
    if value >= 0.5:
        return "中等激活"
    return "相对平稳"


def _region_explanation(region_name: str, state: str, emotion: str) -> tuple[str, str]:
    if region_name == "左前额叶":
        return (
            f"{region_name}当前处于{state}",
            f"这块区域常被用来讲解情绪调节与趋近动机。在当前 {emotion} 示意图里，这里被突出显示，用来帮助理解情绪与前额活动的关系。",
        )
    if region_name == "中前额区":
        return (
            f"{region_name}当前处于{state}",
            f"这里可以把它理解成课堂上的整合区。当前着色更强，表示模型把这部分当成当前情绪模式中的重要中线区域。",
        )
    if region_name == "右前额叶":
        return (
            f"{region_name}当前处于{state}",
            f"教学演示里，右前额叶常被拿来对比左右差异。当前颜色变化提示这类情绪可能更偏向警觉、抑制或负向体验的解释框架。",
        )
    if region_name == "中央区":
        return (
            f"{region_name}当前处于{state}",
            f"中央区在演示里更多承担‘全局参与程度’的说明作用。颜色越亮，表示当前情绪模式不只是局部变化，而是更广泛地带动中线活动。",
        )
    if region_name == "顶叶区":
        return (
            f"{region_name}当前处于{state}",
            f"顶叶区常用于说明注意、整合和空间加工的参与。当前状态说明模型认为这部分对 {emotion} 的课堂示意也有贡献。",
        )
    return (
        f"{region_name}当前处于{state}",
        f"后部区域更多用来展示全脑分布的尾端变化。它不是临床判断，而是帮助你直观看到这类情绪在示意脑图中的后部着色程度。",
    )


def _build_brain_regions(label_id: int) -> List[Dict[str, object]]:
    topo = _topomaps["emotions"][str(label_id)]["topomap128"]
    color = ID_TO_COLOR[label_id]
    emotion_name = EMOTION_DISPLAY_NAMES[label_id]
    templates = [
        {"region_id": "left_frontal", "title": "左前额叶", "x": 30.0, "y": 24.0},
        {"region_id": "mid_frontal", "title": "中前额区", "x": 50.0, "y": 22.0},
        {"region_id": "right_frontal", "title": "右前额叶", "x": 70.0, "y": 24.0},
        {"region_id": "central", "title": "中央区", "x": 50.0, "y": 46.0},
        {"region_id": "parietal", "title": "顶叶区", "x": 50.0, "y": 66.0},
        {"region_id": "occipital", "title": "枕叶区", "x": 50.0, "y": 82.0},
    ]

    regions = []
    for item in templates:
        activation = _sample_topomap_value(topo, item["x"], item["y"])
        state = _activation_state(activation)
        summary, why = _region_explanation(item["title"], state, emotion_name)
        regions.append(
            {
                **item,
                "activation": activation,
                "state": state,
                "summary": summary,
                "why": why,
                "accent_color": color,
            }
        )
    return regions


@app.get("/api/predict", response_model=PredictResponse)
def predict(
    subject_id: int = Query(..., ge=1),
    trial_id: int = Query(..., ge=1),
    stride: int = Query(default=4, ge=1),
) -> PredictResponse:
    try:
        checkpoint_path = discover_checkpoint(subject_id, fallback_to_any=False)
        payload = predict_from_manifest(
            manifest_path=DEFAULT_CACHE_MANIFEST,
            subject_id=subject_id,
            trial_id=trial_id,
            checkpoint_path=checkpoint_path,
            stride=stride,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PredictResponse(**payload)


_demo_label_id = 3  # Happy as default demo emotion
_demo_counter = 0


@app.get("/api/brain_state", response_model=BrainStateResponse)
def brain_state(
    subject_id: Optional[int] = Query(default=None, ge=1),
    trial_id: Optional[int] = Query(default=None, ge=1),
    stride: int = Query(default=4, ge=1),
) -> BrainStateResponse:
    global _checkpoint_path, _checkpoint_mtime, _topomaps, _brainbrowser_assets, _default_trial, _demo_label_id, _demo_counter

    # --- Real data path ---
    if _manifest_available and _default_trial is not None:
        if subject_id is None and trial_id is None:
            sampled_row = random.choice(_manifest_rows)
        elif subject_id is not None and trial_id is not None:
            sampled_row = None
        elif subject_id is not None:
            matching_rows = [row for row in _manifest_rows if row.subject_id == subject_id]
            sampled_row = random.choice(matching_rows) if matching_rows else None
        else:
            matching_rows = [row for row in _manifest_rows if row.trial_id == trial_id]
            sampled_row = random.choice(matching_rows) if matching_rows else None

        effective_subject = subject_id if subject_id is not None else (
            sampled_row.subject_id if sampled_row is not None else _default_trial.subject_id
        )
        effective_trial = trial_id if trial_id is not None else (
            sampled_row.trial_id if sampled_row is not None else _default_trial.trial_id
        )

        subject_checkpoint = discover_checkpoint(effective_subject, fallback_to_any=False)
        active_checkpoint = subject_checkpoint or _checkpoint_path

        if active_checkpoint and active_checkpoint.exists():
            current_mtime = active_checkpoint.stat().st_mtime
            if current_mtime != _checkpoint_mtime:
                _checkpoint_mtime = current_mtime
                _checkpoint_path = active_checkpoint
        else:
            _checkpoint_path = discover_checkpoint()
            _checkpoint_mtime = _checkpoint_path.stat().st_mtime if _checkpoint_path else None

        try:
            payload = predict_from_manifest(
                manifest_path=DEFAULT_CACHE_MANIFEST,
                subject_id=effective_subject,
                trial_id=effective_trial,
                checkpoint_path=subject_checkpoint,
                stride=stride,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        label_id = int(payload["predicted_label_id"])
        emotion_payload = _topomaps["emotions"][str(label_id)]
        return BrainStateResponse(
            backend=str(payload["backend"]),
            subject_id=int(payload["subject_id"]),
            trial_id=int(payload["trial_id"]),
            true_emotion=str(payload["true_emotion"]),
            predicted_emotion=str(payload["predicted_emotion"]),
            predicted_label_id=label_id,
            refresh_interval_ms=DEFAULT_REFRESH_INTERVAL_MS,
            topomap=emotion_payload["topomap128"],
            note=EDUCATIONAL_NOTES[label_id],
            probabilities=payload["probabilities"],
            regions=[BrainRegionResponse(**region) for region in _build_brain_regions(label_id)],
        )

    # --- Demo mode: cycle through all 7 emotions ---
    _demo_counter += 1
    if _demo_counter % 20 == 0:
        _demo_label_id = (_demo_label_id + 1) % 7

    label_id = _demo_label_id
    emotion_payload = _topomaps["emotions"][str(label_id)]
    emotion_name = EMOTION_NAMES[label_id]

    probabilities = [
        {
            "label_id": lid,
            "emotion": EMOTION_NAMES[lid],
            "probability": 0.95 if lid == label_id else 0.05 / 6,
            "note": EDUCATIONAL_NOTES[lid],
        }
        for lid in range(7)
    ]
    probabilities.sort(key=lambda x: x["probability"], reverse=True)

    return BrainStateResponse(
        backend="demo",
        subject_id=1,
        trial_id=1,
        true_emotion=emotion_name,
        predicted_emotion=emotion_name,
        predicted_label_id=label_id,
        refresh_interval_ms=1200,
        topomap=emotion_payload["topomap128"],
        note=EDUCATIONAL_NOTES[label_id],
        probabilities=probabilities,
        regions=[BrainRegionResponse(**region) for region in _build_brain_regions(label_id)],
    )
