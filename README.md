# SEED EEG Emotion Educational Demo

This directory contains a self-contained teaching demo built around the cached SEED-VII features already present in this repository.

## What is included

- `data/preprocess.py`: inspect and summarize cached `DE` feature trials
- `models/cnn_backbone.py`: 1D-CNN classifier with a learnable 5-band projector
- `models/topomap_generator.py`: generate per-emotion topomap `json/png`
- `train.py`: LOSO training over cached features
- `evaluate.py`: aggregate fold predictions and draw a confusion matrix
- `inference_demo.py`: run inference on one trial, with prototype fallback if no checkpoint exists
- `server/app.py`: FastAPI demo service with a static topomap + camera page

## Quick start

From the repository root:

```bash
python -m hw_cnn_eeg_emotion.data.preprocess
python -m hw_cnn_eeg_emotion.models.topomap_generator
uvicorn hw_cnn_eeg_emotion.server.app:app --reload
```

Then open `http://127.0.0.1:8000/`.

## Training

Run LOSO training:

```bash
python -m hw_cnn_eeg_emotion.train
```

A faster smoke run on a few subjects:

```bash
python -m hw_cnn_eeg_emotion.train --subjects 1 2 3 --epochs 3
```

## Notes

- The cached features are expected at `artifacts/seed_vii/feature_cache/de/manifest.csv`.
- The camera demo uses the local `face-api` assets already stored under the repository `frontend/` directory.
- If no trained checkpoint exists yet, the demo server falls back to a prototype classifier so the teaching UI can still work.

