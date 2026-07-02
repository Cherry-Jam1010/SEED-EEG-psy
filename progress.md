# Frontend Rebuild Progress

## 2026-07-02

### Current goal
- Rebuild the frontend for the camera-to-emotion-to-EEG visualization flow.
- Keep the brain model, camera panel, emotion labels, and electrode labels in one new product-style page.
- Avoid overwriting the old static page until the new page is verified.

### References confirmed
- Brain model rendering and intensity assets:
  - `server/static/app.js`
  - `server/brainbrowser_support.py`
  - `server/static/brainbrowser-assets/`
- Camera emotion recognition module:
  - `F:\SEED_EEG_3D\frontend\app.js`
  - `F:\SEED_EEG_3D\frontend\index.html`
- Electrode layout reference:
  - `neurometric-main/neurometric-main/app/components/ThreeBrain.tsx`

### Decisions
- Build a brand-new frontend under `server/static/emotion-studio/`.
- Reuse the current FastAPI API endpoints and static mounts.
- Use BrainBrowser first, with 2D topomap fallback if WebGL fails.
- Reuse `face-api` models from `/face-api-models/`.
- Use projected anchor binding for labels so the label positions rotate with the brain view.
- Add a floating in-stage inspector so users can read hotspot and electrode descriptions without scrolling.

### Implemented
- New page scaffold in `server/static/emotion-studio/` with camera, pipeline, brain stage, EEG status, and palette sections.
- BrainBrowser 3D viewer wired to existing backend intensity assets.
- Region hotspots and electrode tags now bind to projected anchors and update on viewer draw events.
- Added an in-stage inspector card to keep selected tag explanations visible inside the brain panel.
- Switched the brain intensity mapping to adaptive CNN-value ranges and strengthened the blue-orange heat contrast so warm hotspots can appear clearly.
- Redirected the app root to the new frontend entry.

### Remaining verification
- Run syntax check for the refreshed frontend files.
- Start the frontend and confirm projected labels track correctly while rotating the brain.
- Verify the in-stage inspector avoids the need to scroll for introductions.

### Hugging Face share prep
- Added a `Docker Space` deployment path so the project can be shared online without depending on the repo folder name.
- Planned Docker runtime to keep the import path as `/app/hw_cnn_eeg_emotion`.
- Planned `.dockerignore` to exclude large training artifacts while retaining the frontend, BrainBrowser runtime assets, and generated topomaps.
