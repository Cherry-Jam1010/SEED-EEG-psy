const state = {
  brainState: null,
  selectedRegionId: null,
  refreshTimer: null,
  refreshInFlight: false,
  viewer: null,
  viewerPromise: null,
  viewerReady: false,
  currentIntensityUrl: null,
  cameraActive: false,
  faceApiLoaded: false,
  currentEmotionId: null,
  emotionCycleTimer: null,
  canvasViewer: null,
};

const FACE_API_TO_EMOTION_ID = {
  angry: 0,
  disgusted: 1,
  fearful: 2,
  happy: 3,
  neutral: 4,
  sad: 5,
  surprised: 6,
};

const emotionEmoji = {
  0: "😠",
  1: "🤢",
  2: "😨",
  3: "😊",
  4: "😐",
  5: "😢",
  6: "😲",
};

const brainbrowserModelUrl = "/static/brainbrowser-assets/brain-surface.obj";
const brainbrowserColorMapUrl = "/static/brainbrowser-assets/emotion-spectrum.txt";

const dom = {
  detectedEmotion: document.getElementById("detectedEmotion"),
  mappedEmotion: document.getElementById("mappedEmotion"),
  backendPill: document.getElementById("backendPill"),
  cameraVideo: document.getElementById("cameraVideo"),
  cameraCanvas: document.getElementById("cameraCanvas"),
  cameraOverlay: document.getElementById("cameraOverlay"),
  startCameraBtn: document.getElementById("startCameraBtn"),
  emotionBadge: document.getElementById("emotionBadge"),
  badgeEmoji: document.getElementById("badgeEmoji"),
  badgeText: document.getElementById("badgeText"),
  cameraStatus: document.getElementById("cameraStatus"),
  viewerStatus: document.getElementById("viewerStatus"),
  brainbrowserViewer: document.getElementById("brainbrowserViewer"),
  brainGlow: document.getElementById("brainGlow"),
  hotspotLayer: document.getElementById("hotspotLayer"),
  regionCard: document.getElementById("regionCard"),
  regionState: document.getElementById("regionState"),
  regionTitle: document.getElementById("regionTitle"),
  regionNameText: document.getElementById("regionNameText"),
  regionSummary: document.getElementById("regionSummary"),
  regionWhy: document.getElementById("regionWhy"),
  closeCardBtn: document.getElementById("closeCardBtn"),
  emotionGrid: document.getElementById("emotionGrid"),
};

function api(path) {
  return fetch(path).then(async (response) => {
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || data.error || `Request failed: ${path}`);
    }
    return data;
  });
}

function setViewerStatus(message, isError = false) {
  dom.viewerStatus.textContent = message;
  dom.viewerStatus.classList.toggle("is-error", isError);
  dom.viewerStatus.classList.toggle("is-ready", !isError && state.viewerReady);
}

function intensityUrlFor(labelId) {
  return `/static/brainbrowser-assets/intensity/emotion_${labelId}.txt?v=${labelId}`;
}

function waitForBrainBrowser(timeoutMs = 15000) {
  return new Promise((resolve, reject) => {
    const startedAt = Date.now();

    function check() {
      if (window.BrainBrowser) {
        console.log("[BrainBrowser] ✓ window.BrainBrowser found, version:", window.BrainBrowser.version);
        if (window.BrainBrowser.SurfaceViewer) {
          console.log("[BrainBrowser] ✓ window.BrainBrowser.SurfaceViewer found");
          resolve(window.BrainBrowser);
          return;
        } else {
          console.log("[BrainBrowser] ✗ window.BrainBrowser exists but SurfaceViewer is undefined. Available keys:", Object.keys(window.BrainBrowser));
        }
      }

      if (Date.now() - startedAt >= timeoutMs) {
        const msg = `BrainBrowser 加载超时 (${timeoutMs}ms)，已加载的对象: ${Object.keys(window).filter(k => k.toLowerCase().includes('brain') || k.toLowerCase().includes('three'))}`;
        console.error("[BrainBrowser]", msg);
        reject(new Error(msg));
        return;
      }

      window.setTimeout(check, 120);
    }

    console.log("[BrainBrowser] waitForBrainBrowser called, checking...");
    check();
  });
}

window.addEventListener("error", (event) => {
  if (
    event.filename &&
    (event.filename.includes("brainbrowser") || event.filename.includes("/brainbrowser-build/"))
  ) {
    console.error("[BrainBrowser JS Error]", event.message, "at", event.filename, ":", event.lineno);
    setViewerStatus(`3D 库加载出错：${event.message}`, true);
  }
});

function findRegion(regionId) {
  return state.brainState?.regions?.find((region) => region.region_id === regionId) || null;
}

function renderCard() {
  if (!state.selectedRegionId) {
    dom.regionCard.hidden = true;
    return;
  }

  const region = findRegion(state.selectedRegionId);
  if (!region) {
    dom.regionCard.hidden = true;
    return;
  }

  dom.regionCard.hidden = false;
  dom.regionCard.style.setProperty("--accent", region.accent_color);
  dom.regionState.textContent = region.state;
  dom.regionTitle.textContent = region.title;
  dom.regionNameText.textContent = region.title;
  dom.regionSummary.textContent = region.summary;
  dom.regionWhy.textContent = region.why;
}

function toggleRegion(regionId) {
  state.selectedRegionId = state.selectedRegionId === regionId ? null : regionId;
  renderHotspots();
  renderCard();
}

function renderHotspots() {
  const regions = state.brainState?.regions || [];
  dom.hotspotLayer.innerHTML = "";

  regions.forEach((region) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "brain-hotspot";
    if (region.region_id === state.selectedRegionId) {
      button.classList.add("is-active");
    }
    button.style.left = `${region.x}%`;
    button.style.top = `${region.y}%`;
    button.style.setProperty("--accent", region.accent_color);
    button.setAttribute("aria-label", region.title);
    button.title = `查看${region.title}`;
    button.addEventListener("click", () => toggleRegion(region.region_id));
    dom.hotspotLayer.appendChild(button);
  });
}

function initViewer() {
  if (state.viewerReady && state.viewer) {
    return Promise.resolve(state.viewer);
  }

  if (state.viewerPromise) {
    return state.viewerPromise;
  }

  state.viewerPromise = waitForBrainBrowser()
    .then((BrainBrowser) => {
      console.log("[BrainBrowser] ✓ waitForBrainBrowser resolved");
      console.log("[BrainBrowser] SurfaceViewer:", typeof BrainBrowser.SurfaceViewer);
      console.log("[BrainBrowser] WEBGL_ENABLED:", BrainBrowser.WEBGL_ENABLED);
      console.log("[BrainBrowser] worker_dir:", BrainBrowser.config.get("worker_dir"));

      if (!BrainBrowser.WEBGL_ENABLED) {
        throw new Error("当前环境不支持 WebGL");
      }

      BrainBrowser.config.set("worker_dir", "/brainbrowser-build/workers/");
      setViewerStatus("3D 脑模型加载中...");

      return new Promise((resolve, reject) => {
        BrainBrowser.SurfaceViewer.start("brainbrowserViewer", (viewer) => {
          console.log("[BrainBrowser] SurfaceViewer.start callback fired, viewer:", !!viewer);

          viewer.addEventListener("displaymodel", () => {
            console.log("[BrainBrowser] displaymodel event fired");
            state.viewer = viewer;
            state.viewerReady = true;
            dom.brainbrowserViewer.classList.add("is-ready");
            viewer.zoom = 1.15;
            viewer.updated = true;
            setViewerStatus("3D 脑模型已就绪");
            resolve(viewer);
          });

          viewer.addEventListener("error", (event) => {
            const msg = event?.message || "3D 脑模型加载出错";
            console.error("[BrainBrowser] viewer error:", msg);
            setViewerStatus(msg, true);
          });

          viewer.render();
          if (typeof viewer.setClearColor === "function") {
            viewer.setClearColor(0xf7efe4);
          }
          console.log("[BrainBrowser] loading color map:", brainbrowserColorMapUrl);
          viewer.loadColorMapFromURL(brainbrowserColorMapUrl);
          console.log("[BrainBrowser] loading model:", brainbrowserModelUrl);
          viewer.loadModelFromURL(brainbrowserModelUrl, {
            format: "mniobj",
            parse: { split: true },
          });

          window.addEventListener("resize", () => {
            viewer.updateViewport();
          });
        });
      });
    })
    .catch((error) => {
      state.viewerPromise = null;
      console.warn("[BrainBrowser] 加载失败:", error.message);
      setViewerStatus("WebGL 不可用，显示 2D 脑电地形图...");
      return initCanvasViewer().then((canvasViewer) => {
        state.canvasViewer = canvasViewer;
        state.viewerReady = true;
        dom.brainbrowserViewer.classList.add("is-ready", "is-canvas");
        setViewerStatus("脑电地形图已就绪");
        return { _isCanvasFallback: true };
      }).catch((err) => {
        setViewerStatus(`脑模型加载失败：${err.message}`, true);
        throw err;
      });
    });

  return state.viewerPromise;
}

function initCanvasViewer() {
  const el = dom.brainbrowserViewer;
  const existingCanvas = el.querySelector("canvas.topomap-canvas");
  if (existingCanvas) {
    return Promise.resolve({ el: existingCanvas, ctx: existingCanvas.getContext("2d") });
  }

  return new Promise((resolve, reject) => {
    const canvas = document.createElement("canvas");
    canvas.className = "topomap-canvas";
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    el.appendChild(canvas);

    function resize() {
      const rect = el.getBoundingClientRect();
      canvas.width = rect.width || 500;
      canvas.height = rect.height || 400;
    }
    resize();

    const ctx = canvas.getContext("2d");
    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(el);

    resolve({ el: canvas, ctx, resizeObserver });
  });
}

async function applyEmotionIntensity(labelId) {
  if (state.canvasViewer || dom.brainbrowserViewer.classList.contains("is-canvas")) {
    const result = await initCanvasViewer();
    await applyCanvasTopomap(result.ctx, result.el, labelId);
    return;
  }

  const viewer = await initViewer();
  const nextUrl = intensityUrlFor(labelId);
  if (state.currentIntensityUrl === nextUrl) {
    return;
  }

  state.currentIntensityUrl = nextUrl;
  setViewerStatus("正在刷新脑表情绪颜色...");

  await new Promise((resolve) => {
    viewer.loadIntensityDataFromURL(nextUrl, {
      format: "text",
      min: 0,
      max: 1,
      complete: () => {
        setViewerStatus("3D 脑模型已就绪");
        resolve();
      },
    });
  });
}

async function applyCanvasTopomap(ctx, canvas, labelId) {
  const apiData = await api("/api/topomaps/" + labelId);
  const topo = apiData.topomap128;
  if (!topo || !topo.length) {
    return;
  }

  const w = canvas.width;
  const h = canvas.height;
  const size = topo.length;

  ctx.fillStyle = "#f7efe4";
  ctx.fillRect(0, 0, w, h);

  const imageData = ctx.createImageData(w, h);
  const palette = buildColorPalette();
  const colorMap = document.createElement("canvas");
  colorMap.width = 256;
  colorMap.height = 1;
  const cmCtx = colorMap.getContext("2d");
  const cmImageData = cmCtx.createImageData(256, 1);
  for (let i = 0; i < 256; i++) {
    const c = palette[i];
    cmImageData.data[i * 4] = c[0];
    cmImageData.data[i * 4 + 1] = c[1];
    cmImageData.data[i * 4 + 2] = c[2];
    cmImageData.data[i * 4 + 3] = 255;
  }
  cmCtx.putImageData(cmImageData, 0, 0);

  for (let py = 0; py < h; py++) {
    for (let px = 0; px < w; px++) {
      const tx = Math.floor((px / w) * (size - 1));
      const ty = Math.floor((py / h) * (size - 1));
      const val = Math.max(0, Math.min(1, topo[ty][tx] || 0));
      const colorIdx = Math.min(255, Math.floor(val * 255));
      const c = palette[colorIdx];
      const idx = (py * w + px) * 4;
      imageData.data[idx] = c[0];
      imageData.data[idx + 1] = c[1];
      imageData.data[idx + 2] = c[2];
      imageData.data[idx + 3] = 220;
    }
  }
  ctx.putImageData(imageData, 0, 0);

  ctx.strokeStyle = "#ccc";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.ellipse(w / 2, h / 2, w * 0.44, h * 0.46, 0, 0, Math.PI * 2);
  ctx.stroke();

  ctx.font = "bold 13px sans-serif";
  ctx.fillStyle = "#555";
  ctx.textAlign = "center";
  ctx.fillText(apiData.emotion || `情绪 #${labelId}`, w / 2, h - 10);
}

function buildColorPalette() {
  const palette = [
    [38, 65, 128],
    [97, 139, 205],
    [237, 240, 242],
    [245, 171, 131],
    [205, 61, 58],
  ];
  const result = [];
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    const scaled = t * (palette.length - 1);
    const idx = Math.min(palette.length - 2, Math.floor(scaled));
    const local = scaled - idx;
    result.push([
      Math.round(palette[idx][0] + (palette[idx + 1][0] - palette[idx][0]) * local),
      Math.round(palette[idx][1] + (palette[idx + 1][1] - palette[idx][1]) * local),
      Math.round(palette[idx][2] + (palette[idx + 1][2] - palette[idx][2]) * local),
    ]);
  }
  return result;
}

function highlightEmotionLabel(emotionId) {
  const items = dom.emotionGrid.querySelectorAll(".emotion-item");
  items.forEach((item) => {
    const id = parseInt(item.dataset.emotionId, 10);
    item.classList.toggle("is-active", id === emotionId);
  });
}

function updateEmotionBadge(emotionId) {
  if (emotionId === null || emotionId === undefined) {
    dom.emotionBadge.hidden = true;
    return;
  }
  dom.emotionBadge.hidden = false;
  dom.badgeEmoji.textContent = emotionEmoji[emotionId] || "😐";
  dom.badgeText.textContent = `#${emotionId}`;
  dom.badgeText.style.color =
    getComputedStyle(document.documentElement).getPropertyValue(
      `--emotion-${emotionId}`
    ).trim() || "#fff";
}

async function applyEmotionToBrain(emotionId) {
  if (state.currentEmotionId === emotionId) {
    return;
  }
  state.currentEmotionId = emotionId;

  dom.mappedEmotion.textContent = emotionId !== null ? `#${emotionId}` : "-";
  highlightEmotionLabel(emotionId);
  updateEmotionBadge(emotionId);

  if (emotionId !== null) {
    await applyEmotionIntensity(emotionId);
  }
}

function renderBrainState(payload) {
  state.brainState = payload;
  const pillMap = { cnn: "CNN", prototype: "原型", demo: "演示" };
  dom.backendPill.textContent = pillMap[payload.backend] || payload.backend;
  const emotionId = parseInt(payload.predicted_label_id, 10);
  applyEmotionToBrain(emotionId);
}

function scheduleNextRefresh(delay) {
  if (state.refreshTimer) {
    clearTimeout(state.refreshTimer);
  }
  state.refreshTimer = window.setTimeout(() => {
    refreshBrainState().catch(() => {});
  }, delay);
}

async function refreshBrainState() {
  if (state.refreshInFlight) {
    return;
  }
  state.refreshInFlight = true;
  try {
    const payload = await api("/api/brain_state");
    renderBrainState(payload);
    scheduleNextRefresh(payload.refresh_interval_ms);
  } catch (error) {
    setViewerStatus(`脑图区刷新失败：${error.message}`, true);
    scheduleNextRefresh(2000);
  } finally {
    state.refreshInFlight = false;
  }
}

function startEmotionCycle() {
  stopEmotionCycle();
  let index = 0;
  const total = 7;
  applyEmotionToBrain(index);
  state.emotionCycleTimer = window.setInterval(() => {
    index = (index + 1) % total;
    applyEmotionToBrain(index);
  }, 3000);
}

function stopEmotionCycle() {
  if (state.emotionCycleTimer) {
    clearInterval(state.emotionCycleTimer);
    state.emotionCycleTimer = null;
  }
}

function setCameraStatus(message, isError = false) {
  dom.cameraStatus.textContent = message;
  dom.cameraStatus.classList.toggle("is-error", isError);
}

function drawFaceDetection(detection) {
  const ctx = dom.cameraCanvas.getContext("2d");
  const video = dom.cameraVideo;
  dom.cameraCanvas.width = video.videoWidth || 640;
  dom.cameraCanvas.height = video.videoHeight || 480;
  ctx.clearRect(0, 0, dom.cameraCanvas.width, dom.cameraCanvas.height);

  if (detection && detection.detection) {
    const box = detection.detection.box;
    ctx.strokeStyle = "#2d708b";
    ctx.lineWidth = 3;
    ctx.strokeRect(box.x, box.y, box.width, box.height);

    const expressions = detection.detection.expressions;
    if (expressions) {
      const sorted = Object.entries(expressions).sort((a, b) => b[1] - a[1]);
      const top = sorted[0];
      const label = `${top[0]} (${(top[1] * 100).toFixed(0)}%)`;
      ctx.fillStyle = "rgba(45, 112, 139, 0.85)";
      ctx.fillRect(box.x, box.y - 28, ctx.measureText(label).width + 16, 26);
      ctx.fillStyle = "#fff";
      ctx.font = "bold 14px sans-serif";
      ctx.fillText(label, box.x + 8, box.y - 8);
    }
  }
}

async function loadFaceApi() {
  if (state.faceApiLoaded) {
    return;
  }

  setCameraStatus("正在加载 face-api.js 模型...");
  await new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "/face-api-models/face-api.min.js";
    script.onload = resolve;
    script.onerror = () => reject(new Error("face-api.js 加载失败"));
    document.head.appendChild(script);
  });

  setCameraStatus("正在加载表情识别模型...");
  await faceapi.nets.tinyFaceDetector.loadFromUri("/face-api-models/");
  await faceapi.nets.faceExpressionNet.loadFromUri("/face-api-models/");
  state.faceApiLoaded = true;
}

async function startCamera() {
  try {
    await loadFaceApi();
  } catch (error) {
    setCameraStatus(`模型加载失败：${error.message}`, true);
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: "user" },
    });
    dom.cameraVideo.srcObject = stream;
    await dom.cameraVideo.play();
  } catch (error) {
    setCameraStatus(`摄像头启动失败：${error.message}`, true);
    return;
  }

  state.cameraActive = true;
  dom.cameraOverlay.hidden = true;
  setCameraStatus("正在检测表情...");

  async function detectLoop() {
    if (!state.cameraActive) {
      return;
    }

    try {
      const detection = await faceapi
        .detectSingleFace(dom.cameraVideo, new faceapi.TinyFaceDetectorOptions())
        .withFaceExpressions();

      drawFaceDetection(detection);

      if (detection && detection.detection && detection.detection.expressions) {
        const expressions = detection.detection.expressions;
        const sorted = Object.entries(expressions).sort((a, b) => b[1] - a[1]);
        const topExpression = sorted[0][0];
        const confidence = sorted[0][1];

        dom.detectedEmotion.textContent = `${topExpression} (${(confidence * 100).toFixed(0)}%)`;

        const emotionId = FACE_API_TO_EMOTION_ID[topExpression];
        if (emotionId !== undefined) {
          dom.mappedEmotion.textContent = `#${emotionId}`;
          applyEmotionToBrain(emotionId);
        }
      }
    } catch (error) {
      console.warn("Detection error:", error);
    }

    window.setTimeout(detectLoop, 500);
  }

  detectLoop();
}

function stopCamera() {
  state.cameraActive = false;
  const stream = dom.cameraVideo.srcObject;
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    dom.cameraVideo.srcObject = null;
  }
  const ctx = dom.cameraCanvas.getContext("2d");
  ctx.clearRect(0, 0, dom.cameraCanvas.width, dom.cameraCanvas.height);
}

function handleVisibilityChange() {
  if (document.hidden) {
    if (state.refreshTimer) {
      clearTimeout(state.refreshTimer);
      state.refreshTimer = null;
    }
    return;
  }
  refreshBrainState().catch(() => {});
}

function init() {
  console.log("[init] start, BrainBrowser:", typeof window.BrainBrowser, "SurfaceViewer:", typeof window.BrainBrowser?.SurfaceViewer);
  const bbScript = document.querySelector('script[src*="brainbrowser"]');
  if (bbScript) {
    console.log("[init] brainbrowser script tag found, src:", bbScript.src);
    bbScript.addEventListener("error", () => {
      console.error("[BrainBrowser] 脚本加载失败");
      setViewerStatus("BrainBrowser 库加载失败", true);
    });
  } else {
    console.warn("[init] no brainbrowser script tag found!");
  }

  dom.closeCardBtn.addEventListener("click", () => {
    state.selectedRegionId = null;
    renderHotspots();
    renderCard();
  });

  dom.startCameraBtn.addEventListener("click", () => {
    if (!state.cameraActive) {
      startCamera();
    }
  });

  document.addEventListener("visibilitychange", handleVisibilityChange);
  initViewer().catch(() => {});
  startEmotionCycle();
  refreshBrainState().catch(() => {});
}

init();
