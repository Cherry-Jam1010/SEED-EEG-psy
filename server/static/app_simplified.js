const state = {
  brainState: null,
  selectedRegionId: null,
  refreshTimer: null,
  refreshInFlight: false,
};

const EMOTION_META = {
  0: {
    cn: "愤怒",
    en: "Anger",
    color: "#d1495b",
    note: "右前额和中线区域更容易出现更强着色，用来强调警觉和行动准备。",
  },
  1: {
    cn: "厌恶",
    en: "Disgust",
    color: "#c97a2b",
    note: "前额区域会更突出，适合展示厌恶相关的控制和回避倾向。",
  },
  2: {
    cn: "恐惧",
    en: "Fear",
    color: "#5f6ad4",
    note: "双侧前额和顶叶常被一起强调，用来表现警觉和威胁监测。",
  },
  3: {
    cn: "高兴",
    en: "Happy",
    color: "#f3b83d",
    note: "左前额和中线区域的亮度通常更明显，用来表现积极情绪参与。",
  },
  4: {
    cn: "中性",
    en: "Neutral",
    color: "#6aaed6",
    note: "中性状态更强调均衡分布，适合作为课堂展示中的参照底色。",
  },
  5: {
    cn: "悲伤",
    en: "Sad",
    color: "#55758f",
    note: "右前额和后部区域会偏冷静，体现负向体验下的整体收敛趋势。",
  },
  6: {
    cn: "惊讶",
    en: "Surprise",
    color: "#f08a4b",
    note: "全脑会更亮一些，适合表现突发刺激带来的整体唤醒。",
  },
};

const REGION_META = {
  left_frontal: {
    name: "左前额叶",
    why: "常用于解释积极情绪调节、趋近动机和额叶控制。",
  },
  mid_frontal: {
    name: "中前额区",
    why: "更适合用来说明情绪整合、认知控制和中线参与。",
  },
  right_frontal: {
    name: "右前额叶",
    why: "常被用于说明警觉、抑制和负向体验相关活动。",
  },
  central: {
    name: "中央区",
    why: "代表更广泛的全脑参与程度，用来说明当前情绪不是局部变化。",
  },
  parietal: {
    name: "顶叶区",
    why: "常与注意、整合和空间相关加工联系在一起。",
  },
  occipital: {
    name: "枕叶区",
    why: "适合展示后部视觉相关区域在当前情绪中的着色变化。",
  },
};

const dom = {
  currentEmotionCn: document.getElementById("currentEmotionCn"),
  currentEmotionEn: document.getElementById("currentEmotionEn"),
  backendPill: document.getElementById("backendPill"),
  refreshPill: document.getElementById("refreshPill"),
  viewerStatus: document.getElementById("viewerStatus"),
  emotionHeadline: document.getElementById("emotionHeadline"),
  emotionNote: document.getElementById("emotionNote"),
  brainAura: document.getElementById("brainAura"),
  hotspotLayer: document.getElementById("hotspotLayer"),
  regionCard: document.getElementById("regionCard"),
  regionState: document.getElementById("regionState"),
  regionTitle: document.getElementById("regionTitle"),
  regionNameText: document.getElementById("regionNameText"),
  regionActivation: document.getElementById("regionActivation"),
  regionSummary: document.getElementById("regionSummary"),
  regionWhy: document.getElementById("regionWhy"),
  closeCardBtn: document.getElementById("closeCardBtn"),
  emotionGrid: document.getElementById("emotionGrid"),
};

const regionElements = new Map(
  Array.from(document.querySelectorAll(".brain-region")).map((element) => [
    element.dataset.regionId,
    element,
  ])
);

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
}

function getEmotionMeta(labelId) {
  return EMOTION_META[labelId] || {
    cn: `情绪 ${labelId}`,
    en: `Emotion ${labelId}`,
    color: "#cb6145",
    note: "当前情绪数据已更新。",
  };
}

function deriveRegionState(activation) {
  if (activation >= 0.68) {
    return "高激活";
  }
  if (activation >= 0.5) {
    return "中等激活";
  }
  return "相对平稳";
}

function backendLabel(backend) {
  const labels = {
    cnn: "CNN 推理",
    prototype: "原型匹配",
    demo: "教学演示",
  };
  return labels[backend] || backend;
}

function hexToRgba(hex, alpha) {
  const value = (hex || "").replace("#", "");
  const normalized = value.length === 3
    ? value.split("").map((char) => char + char).join("")
    : value;
  const intValue = parseInt(normalized || "cb6145", 16);
  const r = (intValue >> 16) & 255;
  const g = (intValue >> 8) & 255;
  const b = intValue & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function findRegion(regionId) {
  return state.brainState?.regions?.find((region) => region.region_id === regionId) || null;
}

function regionContent(region, labelId) {
  const emotion = getEmotionMeta(labelId);
  const meta = REGION_META[region.region_id] || {
    name: region.title || region.region_id,
    why: "该区域用于展示当前情绪下的空间分布差异。",
  };
  const activationPercent = Math.round((region.activation || 0) * 100);
  const stateText = deriveRegionState(region.activation || 0);
  return {
    name: meta.name,
    state: stateText,
    activationPercent,
    summary: `${meta.name}目前呈现${stateText}，说明它在“${emotion.cn}”情绪图式中的参与度约为 ${activationPercent}%。`,
    why: `${meta.why} 当前界面用 ${emotion.cn} 的主色来强调这块区域，方便后续直接映射 CNN 的实时输出。`,
  };
}

function renderCard() {
  if (!state.selectedRegionId || !state.brainState) {
    dom.regionCard.hidden = true;
    return;
  }

  const region = findRegion(state.selectedRegionId);
  if (!region) {
    dom.regionCard.hidden = true;
    return;
  }

  const content = regionContent(region, state.brainState.predicted_label_id);
  const color = getEmotionMeta(state.brainState.predicted_label_id).color;

  dom.regionCard.hidden = false;
  dom.regionCard.style.setProperty("--accent", color);
  dom.regionState.textContent = content.state;
  dom.regionTitle.textContent = content.name;
  dom.regionNameText.textContent = content.name;
  dom.regionActivation.textContent = `${content.activationPercent}%`;
  dom.regionSummary.textContent = content.summary;
  dom.regionWhy.textContent = content.why;
}

function toggleRegion(regionId) {
  state.selectedRegionId = state.selectedRegionId === regionId ? null : regionId;
  renderHotspots();
  renderBrainRegions();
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
    button.style.setProperty("--accent", getEmotionMeta(state.brainState.predicted_label_id).color);
    button.setAttribute("aria-label", regionContent(region, state.brainState.predicted_label_id).name);
    button.title = `查看 ${regionContent(region, state.brainState.predicted_label_id).name}`;
    button.addEventListener("click", () => toggleRegion(region.region_id));
    dom.hotspotLayer.appendChild(button);
  });
}

function renderBrainRegions() {
  const regions = state.brainState?.regions || [];
  const regionMap = new Map(regions.map((region) => [region.region_id, region]));
  const color = state.brainState ? getEmotionMeta(state.brainState.predicted_label_id).color : "#cb6145";

  regionElements.forEach((element, regionId) => {
    const region = regionMap.get(regionId);
    if (!region) {
      element.style.fill = hexToRgba(color, 0.08);
      element.style.stroke = hexToRgba(color, 0.15);
      element.classList.remove("is-active");
      return;
    }
    const activation = Math.max(0, Math.min(1, region.activation || 0));
    const fillAlpha = 0.12 + activation * 0.72;
    const strokeAlpha = 0.18 + activation * 0.42;
    element.style.fill = hexToRgba(color, fillAlpha);
    element.style.stroke = hexToRgba(color, strokeAlpha);
    element.classList.toggle("is-active", regionId === state.selectedRegionId);
  });
}

function highlightEmotionLabel(labelId) {
  const items = dom.emotionGrid.querySelectorAll(".emotion-item");
  items.forEach((item) => {
    const id = parseInt(item.dataset.emotionId, 10);
    item.classList.toggle("is-active", id === labelId);
  });
}

function updateAura(color) {
  dom.brainAura.style.background = `
    radial-gradient(circle at 50% 44%, ${hexToRgba(color, 0.28)} 0%, ${hexToRgba(color, 0.1)} 26%, transparent 58%),
    radial-gradient(circle at 50% 82%, ${hexToRgba(color, 0.14)} 0%, transparent 34%)
  `;
  document.documentElement.style.setProperty("--active-emotion", color);
}

function renderBrainState(payload) {
  state.brainState = payload;

  const emotion = getEmotionMeta(payload.predicted_label_id);
  const topProbability = Array.isArray(payload.probabilities) && payload.probabilities.length
    ? payload.probabilities[0].probability
    : null;

  dom.currentEmotionCn.textContent = emotion.cn;
  dom.currentEmotionEn.textContent = emotion.en;
  dom.backendPill.textContent = backendLabel(payload.backend);
  dom.refreshPill.textContent = `${(payload.refresh_interval_ms / 1000).toFixed(1)}s`;
  dom.emotionHeadline.textContent = `${emotion.cn} · 脑区状态`;
  dom.emotionNote.textContent = topProbability !== null
    ? `${emotion.note} 当前预测置信度约为 ${(topProbability * 100).toFixed(1)}%，页面只做轻量刷新，方便后续接入新的 CNN。`
    : `${emotion.note} 页面只做轻量刷新，方便后续接入新的 CNN。`;

  updateAura(emotion.color);
  highlightEmotionLabel(payload.predicted_label_id);
  renderHotspots();
  renderBrainRegions();
  renderCard();
  setViewerStatus("脑区状态已同步");
}

function scheduleNextRefresh(delayMs) {
  if (state.refreshTimer) {
    clearTimeout(state.refreshTimer);
  }
  state.refreshTimer = window.setTimeout(() => {
    refreshBrainState().catch(() => {});
  }, delayMs);
}

async function refreshBrainState() {
  if (state.refreshInFlight) {
    return;
  }

  state.refreshInFlight = true;
  try {
    const payload = await api("/api/brain_state");
    renderBrainState(payload);
    scheduleNextRefresh(payload.refresh_interval_ms || 1200);
  } catch (error) {
    setViewerStatus(`脑区状态刷新失败：${error.message}`, true);
    scheduleNextRefresh(2000);
  } finally {
    state.refreshInFlight = false;
  }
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
  dom.closeCardBtn.addEventListener("click", () => {
    state.selectedRegionId = null;
    renderHotspots();
    renderBrainRegions();
    renderCard();
  });

  document.addEventListener("visibilitychange", handleVisibilityChange);
  refreshBrainState().catch(() => {});
}

init();
