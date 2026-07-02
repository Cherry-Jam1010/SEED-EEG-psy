const EMOTIONS = {
  0: { en: "Anger", cn: "愤怒", accent: "#d1495b", note: "前额区域会更紧张，适合表现高唤醒、强反应的情绪驱动。" },
  1: { en: "Disgust", cn: "厌恶", accent: "#c97a2b", note: "前额到中央区域会呈现更明显的抑制和回避感，适合说明排斥类情绪。" },
  2: { en: "Fear", cn: "恐惧", accent: "#5f6ad4", note: "额叶和顶叶会更强调警觉性，常用于展示高压力和快速防御反应。" },
  3: { en: "Happy", cn: "高兴", accent: "#f3b83d", note: "左前额与前额中线更容易被强调，适合表现积极、开放的情绪体验。" },
  4: { en: "Neutral", cn: "中性", accent: "#6aaed6", note: "整体更均衡，适合做默认背景态和不同情绪切换时的参考基线。" },
  5: { en: "Sad", cn: "悲伤", accent: "#55758f", note: "右前额和后部区域会更沉稳，适合说明低唤醒和收缩型情绪表达。" },
  6: { en: "Surprise", cn: "惊讶", accent: "#f08a4b", note: "前额和顶叶会短时拉高，适合说明快速注意切换和突然刺激。" },
};

const FACE_API_TO_LABEL = {
  angry: 0,
  disgusted: 1,
  fearful: 2,
  happy: 3,
  neutral: 4,
  sad: 5,
  surprised: 6,
};

const REGION_COPY = {
  left_frontal: {
    title: "左前额区",
    subtitle: "与积极表达、计划和主动趋近相关",
    summary: "适合说明前额左侧的情绪准备、积极动机与认知进入状态。",
    why: "当面部情绪映射到更积极、更外放的 EEG 标签时，这里通常会更容易被点亮。",
  },
  mid_frontal: {
    title: "前额中线区",
    subtitle: "与控制、整合和情绪判断相关",
    summary: "适合用来解释当前情绪是否已经形成稳定的认知调节与前额控制。",
    why: "如果这一带激活升高，往往说明当前情绪不只是局部波动，而是开始影响整体前额网络。",
  },
  right_frontal: {
    title: "右前额区",
    subtitle: "与抑制、警觉和回避反应相关",
    summary: "适合说明偏警觉、偏负向或偏收缩的情绪风格。",
    why: "当识别到更紧张、恐惧、悲伤或愤怒的面部信号时，这一区域通常更容易增强。",
  },
  central: {
    title: "中央区",
    subtitle: "与感觉运动整合和全局参与相关",
    summary: "适合说明脑模型是否已经进入更完整、更广泛的参与状态。",
    why: "它像一个中继位点，激活提高时通常说明变化不只是单点，而是开始形成整体响应。",
  },
  parietal: {
    title: "顶叶区",
    subtitle: "与注意分配、空间整合和切换相关",
    summary: "适合解释惊讶、恐惧与注意切换带来的中后部变化。",
    why: "当情绪需要更强的注意切换时，顶叶区域会在脑模型里表现出更明显的参与。",
  },
  occipital: {
    title: "枕叶区",
    subtitle: "与视觉加工和后部响应相关",
    summary: "适合说明视觉刺激与脑后部反馈在当前情绪里的补充作用。",
    why: "它通常不是情绪判断主角，但能帮助观众看到后部区域如何随当前标签一起变化。",
  },
};

const ELECTRODES = [
  { id: "fp1", label: "Fp1", x: 34, y: 18, regionId: "left_frontal", subtitle: "左额极电极", summary: "适合说明前额左侧的情绪准备和注意进入。" },
  { id: "fz", label: "Fz", x: 50, y: 19, regionId: "mid_frontal", subtitle: "前额中线电极", summary: "适合说明情绪判断与认知控制是否开始稳定。" },
  { id: "fp2", label: "Fp2", x: 66, y: 18, regionId: "right_frontal", subtitle: "右额极电极", summary: "适合说明警觉、抑制和偏回避的前额反应。" },
  { id: "f3", label: "F3", x: 37, y: 29, regionId: "left_frontal", subtitle: "左前额电极", summary: "常用于表达积极趋近和左侧前额参与。" },
  { id: "f4", label: "F4", x: 63, y: 29, regionId: "right_frontal", subtitle: "右前额电极", summary: "常用于表达紧张、警觉或负向趋避。" },
  { id: "c3", label: "C3", x: 35, y: 45, regionId: "central", subtitle: "左中央电极", summary: "适合解释身体感和情绪动作准备之间的联系。" },
  { id: "cz", label: "Cz", x: 50, y: 47, regionId: "central", subtitle: "中央中线电极", summary: "适合说明全局参与度和中线反应强弱。" },
  { id: "c4", label: "C4", x: 65, y: 45, regionId: "central", subtitle: "右中央电极", summary: "用于补充右侧中央区域的参与状态。" },
  { id: "p3", label: "P3", x: 38, y: 61, regionId: "parietal", subtitle: "左顶叶电极", summary: "适合说明注意分配和空间整合的参与。" },
  { id: "pz", label: "Pz", x: 50, y: 66, regionId: "parietal", subtitle: "顶叶中线电极", summary: "适合说明惊讶或认知切换时的中后部变化。" },
  { id: "p4", label: "P4", x: 62, y: 61, regionId: "parietal", subtitle: "右顶叶电极", summary: "用于说明右侧注意切换和后部参与。" },
  { id: "o1", label: "O1", x: 43, y: 80, regionId: "occipital", subtitle: "左枕叶电极", summary: "适合说明后部视觉加工和整体收尾反应。" },
  { id: "o2", label: "O2", x: 57, y: 80, regionId: "occipital", subtitle: "右枕叶电极", summary: "适合说明后部区域在当前情绪映射中的补充变化。" },
];

const REGION_ANCHORS = {
  left_frontal: { x: 34, y: 24 },
  mid_frontal: { x: 50, y: 22 },
  right_frontal: { x: 66, y: 24 },
  central: { x: 50, y: 46 },
  parietal: { x: 50, y: 65 },
  occipital: { x: 50, y: 83 },
};

const state = {
  faceApiLoaded: false,
  cameraActive: false,
  cameraLoopHandle: null,
  viewer: null,
  viewerPromise: null,
  viewerReady: false,
  canvasFallback: null,
  currentIntensityUrl: null,
  lastDrawCamera: null,
  brainState: null,
  activeEmotionId: 4,
  activeSource: "eeg",
  selectedFocus: { type: "electrode", id: "fz" },
  refreshTimer: null,
  refreshInFlight: false,
  cameraEmotion: null,
  anchorElements: new Map(),
  intensityRangeCache: new Map(),
};

const dom = {
  backendPill: document.getElementById("backendPill"),
  pipelineRefresh: document.getElementById("pipelineRefresh"),
  brainDriveSource: document.getElementById("brainDriveSource"),
  cameraVideo: document.getElementById("cameraVideo"),
  cameraCanvas: document.getElementById("cameraCanvas"),
  cameraOverlay: document.getElementById("cameraOverlay"),
  cameraStatus: document.getElementById("cameraStatus"),
  startCameraBtn: document.getElementById("startCameraBtn"),
  stopCameraBtn: document.getElementById("stopCameraBtn"),
  cameraPrimaryEmotion: document.getElementById("cameraPrimaryEmotion"),
  cameraConfidence: document.getElementById("cameraConfidence"),
  cameraProbabilityList: document.getElementById("cameraProbabilityList"),
  pipelineCurrentCamera: document.getElementById("pipelineCurrentCamera"),
  pipelineMappedEmotion: document.getElementById("pipelineMappedEmotion"),
  pipelineMappedText: document.getElementById("pipelineMappedText"),
  pipelineDriveMode: document.getElementById("pipelineDriveMode"),
  pipelineBackendEmotion: document.getElementById("pipelineBackendEmotion"),
  brainActiveEmotionCn: document.getElementById("brainActiveEmotionCn"),
  brainActiveEmotionEn: document.getElementById("brainActiveEmotionEn"),
  brainStageGlow: document.getElementById("brainStageGlow"),
  brainbrowserViewer: document.getElementById("brainbrowserViewer"),
  brainStageInspector: document.getElementById("brainStageInspector"),
  inspectorType: document.getElementById("inspectorType"),
  inspectorActivation: document.getElementById("inspectorActivation"),
  inspectorTitle: document.getElementById("inspectorTitle"),
  inspectorSubtitle: document.getElementById("inspectorSubtitle"),
  inspectorSummary: document.getElementById("inspectorSummary"),
  regionHotspots: document.getElementById("regionHotspots"),
  electrodeTags: document.getElementById("electrodeTags"),
  brainLivePill: document.getElementById("brainLivePill"),
  viewerStatus: document.getElementById("viewerStatus"),
  focusType: document.getElementById("focusType"),
  focusActivation: document.getElementById("focusActivation"),
  focusTitle: document.getElementById("focusTitle"),
  focusSubtitle: document.getElementById("focusSubtitle"),
  focusSummary: document.getElementById("focusSummary"),
  focusWhy: document.getElementById("focusWhy"),
  backendEmotionCn: document.getElementById("backendEmotionCn"),
  backendEmotionEn: document.getElementById("backendEmotionEn"),
  dataSourceText: document.getElementById("dataSourceText"),
  subjectTrialText: document.getElementById("subjectTrialText"),
  regionCountText: document.getElementById("regionCountText"),
  eegProbabilityList: document.getElementById("eegProbabilityList"),
  backendNote: document.getElementById("backendNote"),
  emotionPalette: document.getElementById("emotionPalette"),
};

const brainbrowserModelUrl = "/static/brainbrowser-assets/brain-surface.obj";
const brainbrowserColorMapUrl = "/static/brainbrowser-assets/emotion-spectrum.txt";

function api(path) {
  return fetch(path).then(async (response) => {
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || payload.error || `Request failed: ${path}`);
    }
    return payload;
  });
}

function formatPercent(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "-";
  }
  return `${(Number(value) * 100).toFixed(0)}%`;
}

function formatActivation(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "-";
  }
  return Number(value).toFixed(2);
}

function emotionById(labelId) {
  return EMOTIONS[labelId] || EMOTIONS[4];
}

function colorForEmotion(labelId) {
  return emotionById(labelId).accent;
}

function colorToRgb(hex) {
  const normalized = hex.replace("#", "");
  const full = normalized.length === 3
    ? normalized.split("").map((char) => char + char).join("")
    : normalized;
  const int = Number.parseInt(full, 16);
  return {
    r: (int >> 16) & 255,
    g: (int >> 8) & 255,
    b: int & 255,
  };
}

function looksGarbled(text) {
  return /[æåä]/.test(text || "");
}

function percentile(sortedValues, ratio) {
  if (!sortedValues.length) {
    return 0;
  }
  const index = Math.min(sortedValues.length - 1, Math.max(0, Math.floor((sortedValues.length - 1) * ratio)));
  return sortedValues[index];
}

async function resolveIntensityRange(url) {
  if (!state.intensityRangeCache) {
    state.intensityRangeCache = new Map();
  }
  if (state.intensityRangeCache.has(url)) {
    return state.intensityRangeCache.get(url);
  }

  try {
    const response = await fetch(url);
    const raw = await response.text();
    const values = raw
      .split(/\s+/)
      .map((value) => Number.parseFloat(value))
      .filter((value) => Number.isFinite(value) && value > 0);

    if (!values.length) {
      const fallback = { min: 0.01, max: 0.04 };
      state.intensityRangeCache.set(url, fallback);
      return fallback;
    }

    values.sort((a, b) => a - b);
    const floor = values[0];
    const ceiling = values[values.length - 1];
    const min = Math.max(0, percentile(values, 0.16));
    const max = Math.max(min + 0.002, percentile(values, 0.94));
    const range = {
      min: Math.min(min, Math.max(0, ceiling - 0.01)),
      max: Math.max(max, floor + 0.01),
    };
    state.intensityRangeCache.set(url, range);
    return range;
  } catch (error) {
    const fallback = { min: 0.01, max: 0.04 };
    state.intensityRangeCache.set(url, fallback);
    return fallback;
  }
}

function setViewerStatus(message, isError = false) {
  dom.viewerStatus.textContent = message;
  dom.viewerStatus.classList.toggle("error", isError);
}

function intensityUrlFor(labelId) {
  return `/static/brainbrowser-assets/intensity/emotion_${labelId}.txt?v=${labelId}`;
}

function waitForBrainBrowser(timeoutMs = 12000) {
  return new Promise((resolve, reject) => {
    const startedAt = Date.now();

    function check() {
      if (window.BrainBrowser && window.BrainBrowser.SurfaceViewer) {
        resolve(window.BrainBrowser);
        return;
      }

      if (Date.now() - startedAt >= timeoutMs) {
        reject(new Error("BrainBrowser 加载超时"));
        return;
      }

      window.setTimeout(check, 120);
    }

    check();
  });
}

function buildCanvasPalette() {
  const palette = [
    [38, 65, 128],
    [97, 139, 205],
    [237, 240, 242],
    [245, 171, 131],
    [205, 61, 58],
  ];
  const output = [];
  for (let i = 0; i < 256; i += 1) {
    const t = i / 255;
    const scaled = t * (palette.length - 1);
    const index = Math.min(palette.length - 2, Math.floor(scaled));
    const local = scaled - index;
    output.push([
      Math.round(palette[index][0] + (palette[index + 1][0] - palette[index][0]) * local),
      Math.round(palette[index][1] + (palette[index + 1][1] - palette[index][1]) * local),
      Math.round(palette[index][2] + (palette[index + 1][2] - palette[index][2]) * local),
    ]);
  }
  return output;
}

function initCanvasFallback() {
  if (state.canvasFallback) {
    return Promise.resolve(state.canvasFallback);
  }

  return new Promise((resolve) => {
    const canvas = document.createElement("canvas");
    canvas.className = "topomap-canvas";
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    dom.brainbrowserViewer.appendChild(canvas);

    function resize() {
      const rect = dom.brainbrowserViewer.getBoundingClientRect();
      canvas.width = rect.width || 900;
      canvas.height = rect.height || 700;
    }

    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(dom.brainbrowserViewer);

    state.canvasFallback = {
      canvas,
      ctx: canvas.getContext("2d"),
      observer,
    };

    resolve(state.canvasFallback);
  });
}

function percentToLocalPoint(xPercent, yPercent, zScale = 0.95) {
  const nx = (xPercent - 50) / 24;
  const ny = (yPercent - 50) / 34;
  const distance = Math.min(1, (nx * nx) + (ny * ny));
  const nz = Math.sqrt(Math.max(0, 1 - distance)) * zScale;
  return { x: nx * 130, y: -ny * 115, z: nz * 145 };
}

function getAnchorLocalPoint(anchor) {
  const THREE = window.BrainBrowser?.SurfaceViewer?.THREE;
  if (!THREE) {
    return null;
  }

  const point = percentToLocalPoint(anchor.x, anchor.y, anchor.zScale || 0.95);
  return new THREE.Vector3(point.x, point.y, point.z);
}

function projectAnchor(anchor, camera) {
  const THREE = window.BrainBrowser?.SurfaceViewer?.THREE;
  if (!THREE || !state.viewer?.model || !camera) {
    return null;
  }

  const localPoint = getAnchorLocalPoint(anchor);
  if (!localPoint) {
    return null;
  }

  state.viewer.model.updateMatrixWorld(true);
  camera.updateMatrixWorld(true);

  const worldPoint = localPoint.clone().applyMatrix4(state.viewer.model.matrixWorld);
  const projected = worldPoint.clone().project(camera);
  if (projected.z < -1 || projected.z > 1) {
    return null;
  }

  const center = new THREE.Vector3().setFromMatrixPosition(state.viewer.model.matrixWorld);
  const surfaceNormal = worldPoint.clone().sub(center).normalize();
  const toCamera = camera.position.clone().sub(worldPoint).normalize();
  if (surfaceNormal.dot(toCamera) <= 0.03) {
    return null;
  }

  const rect = dom.brainbrowserViewer.getBoundingClientRect();
  return {
    x: (projected.x * 0.5 + 0.5) * rect.width,
    y: (-projected.y * 0.5 + 0.5) * rect.height,
    depth: projected.z,
  };
}

function bindAnchorElement(key, anchor, element) {
  state.anchorElements.set(key, { anchor, element });
}

function clearAnchorElements() {
  state.anchorElements.clear();
}

function updateAnchorPositions(camera = state.lastDrawCamera) {
  if (!camera || !state.anchorElements.size) {
    return;
  }

  const rect = dom.brainbrowserViewer.getBoundingClientRect();
  const centerX = rect.width / 2;
  const centerY = rect.height / 2;

  state.anchorElements.forEach((entry) => {
    const projected = projectAnchor(entry.anchor, camera);
    if (!projected) {
      entry.element.hidden = true;
      return;
    }

    let nextX = projected.x;
    let nextY = projected.y;
    if (entry.element.classList.contains("electrode-tag")) {
      nextX += (centerX - nextX) * 0.12;
      nextY += (centerY - nextY) * 0.12;
    }

    entry.element.hidden = false;
    entry.element.style.left = `${nextX}px`;
    entry.element.style.top = `${nextY}px`;
    entry.element.style.zIndex = `${30 + Math.round((1 - projected.depth) * 20)}`;
  });
}

function applyViewerEmotionAccent(labelId) {
  const THREE = window.BrainBrowser?.SurfaceViewer?.THREE;
  if (!THREE || !state.viewer?.model) {
    return;
  }

  const cool = { r: 59, g: 98, b: 188 };
  const warm = { r: 242, g: 158, b: 84 };
  const neutralBoost = labelId === 4 ? 0.16 : 0.22;

  state.viewer.model.traverse((child) => {
    if (!child.material) {
      return;
    }

    const material = child.material;
    if (material.emissive && typeof material.emissive.setRGB === "function") {
      material.emissive.setRGB(cool.r / 255 * 0.08, cool.g / 255 * 0.08, warm.b / 255 * 0.05);
    }
    if (material.specular && typeof material.specular.setRGB === "function") {
      material.specular.setRGB(warm.r / 255 * neutralBoost, warm.g / 255 * neutralBoost, cool.b / 255 * 0.18);
    }
    if ("shininess" in material) {
      material.shininess = 54;
    }
    material.needsUpdate = true;
  });

  state.viewer.updated = true;
}

async function applyCanvasTopomap(labelId) {
  const fallback = await initCanvasFallback();
  const data = await api(`/api/topomaps/${labelId}`);
  const topo = data.topomap128 || [];
  const { canvas, ctx } = fallback;
  const width = canvas.width;
  const height = canvas.height;
  const palette = buildCanvasPalette();
  const size = topo.length;

  ctx.fillStyle = "#0f1420";
  ctx.fillRect(0, 0, width, height);

  if (!size) {
    return;
  }

  const imageData = ctx.createImageData(width, height);
  for (let py = 0; py < height; py += 1) {
    for (let px = 0; px < width; px += 1) {
      const tx = Math.floor((px / width) * (size - 1));
      const ty = Math.floor((py / height) * (size - 1));
      const rawValue = Math.max(0, Math.min(1, topo[ty][tx] || 0));
      const stretched = Math.min(1, Math.max(0, (rawValue - 0.14) / 0.68));
      const boosted = Math.pow(stretched, 0.82);
      const color = palette[Math.min(255, Math.floor(boosted * 255))];
      const index = (py * width + px) * 4;
      imageData.data[index] = color[0];
      imageData.data[index + 1] = color[1];
      imageData.data[index + 2] = color[2];
      imageData.data[index + 3] = 212;
    }
  }

  ctx.putImageData(imageData, 0, 0);
  ctx.strokeStyle = "rgba(255,255,255,0.25)";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.ellipse(width / 2, height / 2, width * 0.28, height * 0.34, 0, 0, Math.PI * 2);
  ctx.stroke();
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
      if (!BrainBrowser.WEBGL_ENABLED) {
        throw new Error("当前环境不支持 WebGL");
      }

      BrainBrowser.config.set("worker_dir", "/brainbrowser-build/workers/");
      setViewerStatus("正在加载 3D 脑模型...");

      return new Promise((resolve, reject) => {
        BrainBrowser.SurfaceViewer.start("brainbrowserViewer", (viewer) => {
          viewer.addEventListener("displaymodel", () => {
            state.viewer = viewer;
            state.viewerReady = true;
            viewer.zoom = 1.18;
            viewer.updated = true;
            if (typeof viewer.setClearColor === "function") {
              viewer.setClearColor(0x0f1420);
            }
            setViewerStatus("3D 脑模型已就绪");
            resolve(viewer);
          });

          viewer.addEventListener("draw", (event) => {
            state.lastDrawCamera = event.camera;
            updateAnchorPositions(event.camera);
          });

          viewer.addEventListener("error", (event) => {
            const message = event?.message || "3D 脑模型加载失败";
            setViewerStatus(message, true);
            reject(new Error(message));
          });

          viewer.render();
          viewer.loadColorMapFromURL(brainbrowserColorMapUrl);
          viewer.loadModelFromURL(brainbrowserModelUrl, {
            format: "mniobj",
            parse: { split: true },
          });
        });
      });
    })
    .catch(async (error) => {
      state.viewerPromise = null;
      setViewerStatus(`3D 不可用，切换 2D 脑图：${error.message}`);
      await initCanvasFallback();
      state.viewerReady = true;
      return { canvasFallback: true };
    });

  return state.viewerPromise;
}

async function applyEmotionIntensity(labelId) {
  const viewer = await initViewer();
  const url = intensityUrlFor(labelId);
  if (viewer.canvasFallback) {
    await applyCanvasTopomap(labelId);
    return;
  }

  if (state.currentIntensityUrl === url) {
    applyViewerEmotionAccent(labelId);
    return;
  }

  state.currentIntensityUrl = url;
  const range = await resolveIntensityRange(url);
  setViewerStatus(`正在刷新脑模型强度 (${range.min.toFixed(3)} - ${range.max.toFixed(3)})...`);

  await new Promise((resolve) => {
    viewer.loadIntensityDataFromURL(url, {
      format: "text",
      min: range.min,
      max: range.max,
      complete: () => {
        applyViewerEmotionAccent(labelId);
        if (typeof viewer.setIntensityRange === "function") {
          const intensityData = viewer.model_data?.getDefaultIntensityData?.();
          if (intensityData) {
            viewer.setIntensityRange(intensityData, range.min, range.max);
          }
        }
        setViewerStatus("脑模型强度已同步");
        resolve();
      },
    });
  });
}

function renderProbabilityList(container, items, mode = "eeg") {
  container.innerHTML = "";
  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "probability-row";

    const meta = item.label_id !== undefined
      ? emotionById(Number(item.label_id))
      : Object.entries(FACE_API_TO_LABEL).find((entry) => entry[0] === item.key)?.[1] !== undefined
        ? emotionById(FACE_API_TO_LABEL[item.key])
        : null;

    const label = document.createElement("strong");
    label.textContent = meta ? `${meta.cn}` : item.label || item.key || "Unknown";

    const bar = document.createElement("div");
    bar.className = "probability-bar";
    bar.style.setProperty("--bar-color", meta ? meta.accent : "#6aaed6");

    const fill = document.createElement("span");
    fill.style.width = `${Math.max(0, Math.min(100, Number(item.probability || 0) * 100))}%`;
    bar.appendChild(fill);

    const pct = document.createElement("span");
    pct.textContent = formatPercent(item.probability || 0);

    row.appendChild(label);
    row.appendChild(bar);
    row.appendChild(pct);
    container.appendChild(row);
  });

  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "probability-row";
    empty.innerHTML = "<strong>暂无数据</strong><div class=\"probability-bar\"><span style=\"width:0\"></span></div><span>-</span>";
    container.appendChild(empty);
  }
}

function getRegionState(regionId) {
  return state.brainState?.regions?.find((item) => item.region_id === regionId) || null;
}

function renderEmotionPalette() {
  dom.emotionPalette.innerHTML = "";

  Object.entries(EMOTIONS).forEach(([id, meta]) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "emotion-card";
    card.dataset.emotionId = id;
    card.style.setProperty("--emotion-color", meta.accent);
    card.innerHTML = `<span></span><strong>${meta.cn}</strong><small>${meta.en}</small>`;
    card.addEventListener("click", () => {
      state.cameraEmotion = null;
      setActiveEmotion(Number(id), "manual");
    });
    dom.emotionPalette.appendChild(card);
  });
}

function highlightEmotionPalette(labelId) {
  const cards = dom.emotionPalette.querySelectorAll(".emotion-card");
  cards.forEach((card) => {
    card.classList.toggle("active", Number(card.dataset.emotionId) === Number(labelId));
  });
}

function renderProjectedOverlays() {
  clearAnchorElements();
  renderRegionHotspots();
  renderElectrodeTags();
  updateAnchorPositions();
}

function selectFocus(type, id) {
  state.selectedFocus = { type, id };
  renderProjectedOverlays();
  renderFocusPanel();
}

function renderRegionHotspots() {
  dom.regionHotspots.innerHTML = "";
  const regions = state.brainState?.regions || [];

  regions.forEach((region) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "region-hotspot";
    button.style.setProperty("--accent-color", colorForEmotion(state.activeEmotionId));
    if (state.selectedFocus.type === "region" && state.selectedFocus.id === region.region_id) {
      button.classList.add("active");
    }
    button.title = REGION_COPY[region.region_id]?.title || region.region_id;
    button.addEventListener("click", () => {
      selectFocus("region", region.region_id);
    });
    dom.regionHotspots.appendChild(button);
    bindAnchorElement(
      `region:${region.region_id}`,
      REGION_ANCHORS[region.region_id] || { x: region.x, y: region.y },
      button,
    );
  });
}

function renderElectrodeTags() {
  dom.electrodeTags.innerHTML = "";

  ELECTRODES.forEach((electrode) => {
    const region = getRegionState(electrode.regionId);
    const activation = region?.activation ?? 0.4;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "electrode-tag";
    button.textContent = electrode.label;
    button.style.setProperty("--tag-color", colorForEmotion(state.activeEmotionId));
    button.style.opacity = `${0.58 + Math.min(0.42, activation * 0.5)}`;
    if (state.selectedFocus.type === "electrode" && state.selectedFocus.id === electrode.id) {
      button.classList.add("active");
    }
    button.addEventListener("click", () => {
      selectFocus("electrode", electrode.id);
    });
    dom.electrodeTags.appendChild(button);
    bindAnchorElement(`electrode:${electrode.id}`, electrode, button);
  });
}

function renderFocusPanel() {
  if (state.selectedFocus.type === "region") {
    const copy = REGION_COPY[state.selectedFocus.id];
    const region = getRegionState(state.selectedFocus.id);
    dom.focusType.textContent = "脑区标签";
    dom.focusTitle.textContent = copy?.title || state.selectedFocus.id;
    dom.focusSubtitle.textContent = copy?.subtitle || "脑区说明";
    dom.focusSummary.textContent = copy?.summary || "当前脑区用于说明当前情绪在大脑中的参与位置。";
    dom.focusWhy.textContent = copy?.why || "该脑区会随着情绪标签切换而变化。";
    dom.focusActivation.textContent = `激活值 ${formatActivation(region?.activation)}`;
    dom.focusActivation.style.borderColor = colorForEmotion(state.activeEmotionId);
    dom.inspectorType.textContent = "脑区标签";
    dom.inspectorActivation.textContent = `激活值 ${formatActivation(region?.activation)}`;
    dom.inspectorTitle.textContent = copy?.title || state.selectedFocus.id;
    dom.inspectorSubtitle.textContent = copy?.subtitle || "脑区说明";
    dom.inspectorSummary.textContent = copy?.summary || "当前脑区用于说明当前情绪在大脑中的参与位置。";
    return;
  }

  const electrode = ELECTRODES.find((item) => item.id === state.selectedFocus.id) || ELECTRODES[0];
  const region = getRegionState(electrode.regionId);
  const regionCopy = REGION_COPY[electrode.regionId];
  dom.focusType.textContent = "电极标签";
  dom.focusTitle.textContent = electrode.label;
  dom.focusSubtitle.textContent = electrode.subtitle;
  dom.focusSummary.textContent = `${electrode.summary} 当前关联脑区为${regionCopy?.title || electrode.regionId}。`;
  dom.focusWhy.textContent = `该电极在本页面中被映射到${regionCopy?.title || electrode.regionId}，因此会跟随当前情绪标签 ${emotionById(state.activeEmotionId).cn} 一起变化。`;
  dom.focusActivation.textContent = `激活值 ${formatActivation(region?.activation)}`;
  dom.focusActivation.style.borderColor = colorForEmotion(state.activeEmotionId);
  dom.inspectorType.textContent = "电极标签";
  dom.inspectorActivation.textContent = `激活值 ${formatActivation(region?.activation)}`;
  dom.inspectorTitle.textContent = electrode.label;
  dom.inspectorSubtitle.textContent = electrode.subtitle;
  dom.inspectorSummary.textContent = `${electrode.summary} 当前关联脑区为${regionCopy?.title || electrode.regionId}。`;
}

function renderBackendState(payload) {
  state.brainState = payload;
  const predictedId = Number(payload.predicted_label_id);
  const emotion = emotionById(predictedId);
  const sourceLabel = payload.backend === "cnn" ? "CNN EEG" : payload.backend === "demo" ? "Demo EEG" : payload.backend;
  const backendNote = payload.note && !looksGarbled(payload.note) ? payload.note : emotion.note;

  dom.backendPill.textContent = sourceLabel;
  dom.pipelineRefresh.textContent = `${payload.refresh_interval_ms || 0} ms`;
  dom.backendEmotionCn.textContent = emotion.cn;
  dom.backendEmotionEn.textContent = emotion.en;
  dom.dataSourceText.textContent = sourceLabel;
  dom.subjectTrialText.textContent = `S${payload.subject_id} / T${payload.trial_id}`;
  dom.regionCountText.textContent = `${(payload.regions || []).length} 个热点`;
  dom.pipelineBackendEmotion.textContent = `EEG 预测为 ${emotion.cn} (${emotion.en})`;
  dom.backendNote.textContent = backendNote;

  const normalizedProbabilities = (payload.probabilities || []).map((item) => ({
    label_id: Number(item.label_id),
    probability: Number(item.probability || 0),
  }));
  renderProbabilityList(dom.eegProbabilityList, normalizedProbabilities);
  renderProjectedOverlays();
  renderFocusPanel();

  if (!state.cameraEmotion) {
    setActiveEmotion(predictedId, "eeg");
  }
}

function scheduleRefresh(delay) {
  if (state.refreshTimer) {
    window.clearTimeout(state.refreshTimer);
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
    renderBackendState(payload);
    scheduleRefresh(payload.refresh_interval_ms || 1400);
  } catch (error) {
    dom.backendPill.textContent = "接口异常";
    dom.backendNote.textContent = `EEG 接口刷新失败：${error.message}`;
    setViewerStatus(`脑模型接口异常：${error.message}`, true);
    scheduleRefresh(2200);
  } finally {
    state.refreshInFlight = false;
  }
}

function updateSceneGlow(labelId) {
  const color = colorForEmotion(labelId);
  dom.brainStageGlow.style.background = `
    radial-gradient(circle at 34% 42%, color-mix(in srgb, #3d64bf 68%, transparent), transparent 26%),
    radial-gradient(circle at 66% 55%, color-mix(in srgb, #f2a05d 62%, transparent), transparent 25%),
    radial-gradient(circle at 54% 74%, color-mix(in srgb, #da6c43 30%, transparent), transparent 42%),
    radial-gradient(circle at 50% 46%, color-mix(in srgb, ${color} 24%, transparent), transparent 44%)
  `;
}

async function setActiveEmotion(labelId, source) {
  const nextId = Number(labelId);
  const emotion = emotionById(nextId);
  const sourceLabel = source === "camera" ? "摄像头驱动" : source === "manual" ? "手动预览" : "EEG 模型";

  state.activeEmotionId = nextId;
  state.activeSource = source;

  dom.brainActiveEmotionCn.textContent = emotion.cn;
  dom.brainActiveEmotionEn.textContent = emotion.en;
  dom.brainDriveSource.textContent = sourceLabel;
  dom.pipelineDriveMode.textContent = sourceLabel;
  dom.brainLivePill.textContent = `${sourceLabel}中`;
  dom.pipelineMappedEmotion.textContent = `${emotion.cn} / #${nextId}`;
  dom.pipelineMappedText.textContent = `已映射到 ${emotion.en} 标签，驱动脑模型强度切换。`;

  highlightEmotionPalette(nextId);
  updateSceneGlow(nextId);
  renderProjectedOverlays();
  renderFocusPanel();

  try {
    await applyEmotionIntensity(nextId);
  } catch (error) {
    setViewerStatus(`情绪强度加载失败：${error.message}`, true);
  }
}

function drawFaceDetection(detection) {
  const ctx = dom.cameraCanvas.getContext("2d");
  const video = dom.cameraVideo;
  dom.cameraCanvas.width = video.videoWidth || 640;
  dom.cameraCanvas.height = video.videoHeight || 480;
  ctx.clearRect(0, 0, dom.cameraCanvas.width, dom.cameraCanvas.height);

  if (!detection?.detection?.box) {
    return;
  }

  const { box } = detection.detection;
  ctx.strokeStyle = "#f7e3c1";
  ctx.lineWidth = 3;
  ctx.strokeRect(box.x, box.y, box.width, box.height);

  const expressions = detection.expressions || detection.detection.expressions;
  if (!expressions) {
    return;
  }

  const sorted = Object.entries(expressions).sort((a, b) => b[1] - a[1]);
  const [topKey, topValue] = sorted[0];
  const text = `${topKey} ${Math.round(topValue * 100)}%`;
  ctx.font = "bold 14px Bahnschrift, sans-serif";
  const width = ctx.measureText(text).width + 18;
  ctx.fillStyle = "rgba(10, 15, 26, 0.86)";
  ctx.fillRect(box.x, Math.max(0, box.y - 30), width, 24);
  ctx.fillStyle = "#f8fafc";
  ctx.fillText(text, box.x + 9, Math.max(16, box.y - 12));
}

async function loadFaceApi() {
  if (state.faceApiLoaded) {
    return;
  }

  dom.cameraStatus.textContent = "正在加载摄像头情绪模型...";

  if (!window.faceapi) {
    await new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = "/face-api-models/face-api.min.js";
      script.onload = resolve;
      script.onerror = () => reject(new Error("face-api.js 加载失败"));
      document.head.appendChild(script);
    });
  }

  await faceapi.nets.tinyFaceDetector.loadFromUri("/face-api-models/");
  await faceapi.nets.faceExpressionNet.loadFromUri("/face-api-models/");
  state.faceApiLoaded = true;
}

function updateCameraState(detection) {
  const expressions = detection?.expressions || detection?.detection?.expressions;
  if (!expressions) {
    state.cameraEmotion = null;
    dom.cameraPrimaryEmotion.textContent = "未检测";
    dom.cameraConfidence.textContent = "-";
    dom.pipelineCurrentCamera.textContent = "未识别到清晰面部";
    renderProbabilityList(dom.cameraProbabilityList, []);
    return;
  }

  const sorted = Object.entries(expressions)
    .map(([key, probability]) => ({ key, probability: Number(probability) }))
    .sort((a, b) => b.probability - a.probability);

  const top = sorted[0];
  const labelId = FACE_API_TO_LABEL[top.key];
  const meta = emotionById(labelId);
  state.cameraEmotion = { key: top.key, labelId, probability: top.probability };

  dom.cameraPrimaryEmotion.textContent = `${meta.cn} (${top.key})`;
  dom.cameraConfidence.textContent = formatPercent(top.probability);
  dom.pipelineCurrentCamera.textContent = `检测到 ${meta.cn}，准备映射到 EEG 标签`;
  renderProbabilityList(dom.cameraProbabilityList, sorted.slice(0, 4));

  if (labelId !== undefined) {
    setActiveEmotion(labelId, "camera");
  }
}

async function detectLoop() {
  if (!state.cameraActive) {
    return;
  }

  try {
    const detection = await faceapi
      .detectSingleFace(dom.cameraVideo, new faceapi.TinyFaceDetectorOptions())
      .withFaceExpressions();

    drawFaceDetection(detection);
    updateCameraState(detection);
    if (detection) {
      dom.cameraStatus.textContent = "正在实时识别人脸情绪";
      dom.cameraOverlay.style.display = "none";
    } else {
      dom.cameraStatus.textContent = "未检测到清晰面部";
      dom.cameraOverlay.style.display = "";
    }
  } catch (error) {
    dom.cameraStatus.textContent = `识别中断：${error.message}`;
  }

  state.cameraLoopHandle = window.setTimeout(detectLoop, 360);
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    dom.cameraStatus.textContent = "当前浏览器不支持摄像头";
    return;
  }

  try {
    await loadFaceApi();
  } catch (error) {
    dom.cameraStatus.textContent = `模型加载失败：${error.message}`;
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    dom.cameraVideo.srcObject = stream;
    await dom.cameraVideo.play();
    state.cameraActive = true;
    dom.cameraStatus.textContent = "摄像头已开启";
    dom.cameraOverlay.style.display = "none";
    detectLoop();
  } catch (error) {
    dom.cameraStatus.textContent = `摄像头开启失败：${error.message}`;
  }
}

function stopCamera() {
  state.cameraActive = false;
  if (state.cameraLoopHandle) {
    window.clearTimeout(state.cameraLoopHandle);
    state.cameraLoopHandle = null;
  }
  const stream = dom.cameraVideo.srcObject;
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    dom.cameraVideo.srcObject = null;
  }
  state.cameraEmotion = null;
  dom.cameraStatus.textContent = "摄像头已停止";
  dom.cameraOverlay.style.display = "";
  const ctx = dom.cameraCanvas.getContext("2d");
  ctx.clearRect(0, 0, dom.cameraCanvas.width, dom.cameraCanvas.height);
  updateCameraState(null);

  if (state.brainState) {
    setActiveEmotion(Number(state.brainState.predicted_label_id), "eeg");
  }
}

function handleVisibilityChange() {
  if (document.hidden) {
    if (state.refreshTimer) {
      window.clearTimeout(state.refreshTimer);
      state.refreshTimer = null;
    }
    return;
  }
  refreshBrainState().catch(() => {});
}

function init() {
  renderEmotionPalette();
  renderElectrodeTags();
  renderFocusPanel();
  updateSceneGlow(state.activeEmotionId);

  dom.startCameraBtn.addEventListener("click", startCamera);
  dom.stopCameraBtn.addEventListener("click", stopCamera);
  document.addEventListener("visibilitychange", handleVisibilityChange);

  initViewer().catch((error) => {
    setViewerStatus(`脑模型初始化失败：${error.message}`, true);
  });
  refreshBrainState().catch(() => {});
}

init();













