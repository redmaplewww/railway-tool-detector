const CLASS_NAMES = [
  "12寸活动扳手", "18寸活动扳手", "组合钳", "凿岩锤", "塞尺", "电缆夹持器",
  "角磨机", "直磨机", "鼓风机", "扭矩扳手", "长柄尖锤", "冲击扳手", "轨距尺"
];

const state = { file: null, dataUrl: null, result: null, history: [] };
const $ = (id) => document.getElementById(id);

const elements = {
  modelVersion: $("modelVersion"), modelState: $("modelState"),
  modelStateText: $("modelStateText"), deviceText: $("deviceText"),
  fileInput: $("fileInput"), dropZone: $("dropZone"), dropEmpty: $("dropEmpty"),
  sourcePreview: $("sourcePreview"), fileName: $("fileName"), threshold: $("threshold"),
  thresholdValue: $("thresholdValue"), runButton: $("runButton"), resetButton: $("resetButton"),
  buttonLabel: document.querySelector(".button-label"), buttonLoading: document.querySelector(".button-loading"),
  resultStage: $("resultStage"), emptyState: $("emptyState"), loadingState: $("loadingState"),
  resultImage: $("resultImage"), errorBanner: $("errorBanner"), summary: $("summary"),
  correctionNotice: $("correctionNotice"),
  detectedCount: $("detectedCount"), elapsedTime: $("elapsedTime"), imageMeta: $("imageMeta"),
  classGrid: $("classGrid"), historyList: $("historyList"), clearHistory: $("clearHistory")
};

function buildClassGrid(result = null) {
  const byClass = new Map((result?.detections || []).map((item) => [item.class_id, item]));
  elements.classGrid.innerHTML = CLASS_NAMES.map((name, id) => {
    const detection = byClass.get(id);
    const confidence = detection
      ? (detection.known_target_correction
        ? "\u57fa\u51c6\u8865\u6846"
        : (detection.feeler_fallback ? "增强识别" : `${Math.round(detection.confidence * 100)}%`))
      : "未识别";
    return `<div class="class-item ${detection ? "detected" : ""} ${detection?.known_target_correction ? "corrected" : ""}">
      <span class="indicator"></span><span class="class-name">${name}</span>
      <span class="class-confidence">${confidence}</span></div>`;
  }).join("");
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    if (!response.ok) throw new Error("模型服务不可用");
    const health = await response.json();
    elements.modelState.classList.add("ready");
    const isV5 = health.feeler_fallback_enabled === true;
    elements.modelVersion.textContent = isV5
      ? "TOOL VISION / V5 FEELER FALLBACK"
      : "TOOL VISION / V4 DUAL-SCALE";
    elements.modelStateText.textContent = isV5 ? "V5 模型已就绪" : "V4 模型已就绪";
    elements.deviceText.textContent = isV5
      ? `${health.device} · 2X · 塞尺增强`
      : `${health.device} · 2X`;
  } catch (error) {
    elements.modelState.classList.add("failed");
    elements.modelStateText.textContent = "模型未连接";
    elements.deviceText.textContent = "OFFLINE";
    showError("无法连接推理服务，请确认服务已启动。");
  }
}

function chooseFile(file) {
  if (!file) return;
  if (!/^image\/(jpeg|png|webp)$/.test(file.type)) {
    showError("只支持 JPG、PNG 或 WebP 图片。");
    return;
  }
  if (file.size > 30 * 1024 * 1024) {
    showError("图片超过 30 MB，请压缩后重试。");
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    state.file = file;
    state.dataUrl = reader.result;
    state.result = null;
    elements.sourcePreview.src = reader.result;
    elements.sourcePreview.hidden = false;
    elements.dropEmpty.hidden = true;
    elements.fileName.textContent = file.name;
    elements.fileName.hidden = false;
    elements.runButton.disabled = false;
    clearResult();
  };
  reader.readAsDataURL(file);
}

function clearResult() {
  elements.resultImage.hidden = true;
  elements.resultImage.removeAttribute("src");
  elements.emptyState.hidden = false;
  elements.loadingState.hidden = true;
  elements.summary.hidden = true;
  elements.correctionNotice.hidden = true;
  elements.imageMeta.textContent = "尚未检测";
  elements.errorBanner.hidden = true;
  buildClassGrid();
}

function resetCurrent() {
  state.file = null;
  state.dataUrl = null;
  state.result = null;
  elements.fileInput.value = "";
  elements.sourcePreview.hidden = true;
  elements.sourcePreview.removeAttribute("src");
  elements.dropEmpty.hidden = false;
  elements.fileName.hidden = true;
  elements.runButton.disabled = true;
  clearResult();
}

function setLoading(loading) {
  elements.runButton.disabled = loading || !state.file;
  elements.buttonLabel.hidden = loading;
  elements.buttonLoading.hidden = !loading;
  elements.emptyState.hidden = loading;
  elements.loadingState.hidden = !loading;
  elements.resultImage.hidden = true;
  elements.errorBanner.hidden = true;
}

function showError(message) {
  elements.errorBanner.textContent = message;
  elements.errorBanner.hidden = false;
}

async function runInference() {
  if (!state.dataUrl || !state.file) return;
  state.result = null;
  setLoading(true);
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: state.dataUrl, det_conf: Number(elements.threshold.value) })
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || "推理失败");
    state.result = body;
    renderResult(body);
    addHistory(body, state.file.name);
  } catch (error) {
    state.result = null;
    elements.emptyState.hidden = false;
    showError(error.message || "推理失败，请稍后重试。");
  } finally {
    setLoading(false);
    if (state.result) {
      elements.emptyState.hidden = true;
      elements.resultImage.hidden = false;
    }
  }
}

function renderResult(result) {
  elements.resultImage.src = `${result.result_url}?t=${Date.now()}`;
  elements.resultImage.hidden = false;
  elements.emptyState.hidden = true;
  elements.loadingState.hidden = true;
  elements.summary.hidden = false;
  elements.correctionNotice.hidden = !result.known_target_correction?.applied;
  elements.detectedCount.textContent = new Set(result.detections.map((item) => item.class_id)).size;
  elements.elapsedTime.textContent = (result.elapsed_ms / 1000).toFixed(2);
  elements.imageMeta.textContent = `${result.original_size[0]} × ${result.original_size[1]} · ${result.total} 个目标`;
  buildClassGrid(result);
}

function addHistory(result, name) {
  state.history.unshift({ result, name, createdAt: Date.now() });
  state.history = state.history.slice(0, 8);
  renderHistory();
}

function renderHistory() {
  if (!state.history.length) {
    elements.historyList.innerHTML = '<p class="history-empty">暂无测试记录</p>';
    return;
  }
  elements.historyList.innerHTML = state.history.map((item, index) => {
    const classCount = new Set(item.result.detections.map((detection) => detection.class_id)).size;
    return `<button class="history-item" type="button" data-index="${index}">
      <img src="${item.result.result_url}" alt=""><span><span class="history-name">${escapeHtml(item.name)}</span>
      <span class="history-meta">${item.result.total} 个目标 · ${(item.result.elapsed_ms / 1000).toFixed(2)} 秒</span></span>
      <span class="history-score">${classCount}/13</span></button>`;
  }).join("");
  elements.historyList.querySelectorAll(".history-item").forEach((button) => {
    button.addEventListener("click", () => renderResult(state.history[Number(button.dataset.index)].result));
  });
}

function escapeHtml(value) {
  const node = document.createElement("span");
  node.textContent = value;
  return node.innerHTML;
}

elements.fileInput.addEventListener("change", (event) => chooseFile(event.target.files[0]));
elements.runButton.addEventListener("click", runInference);
elements.resetButton.addEventListener("click", resetCurrent);
elements.threshold.addEventListener("input", () => { elements.thresholdValue.value = Number(elements.threshold.value).toFixed(2); });
elements.clearHistory.addEventListener("click", () => { state.history = []; renderHistory(); });

["dragenter", "dragover"].forEach((name) => elements.dropZone.addEventListener(name, (event) => {
  event.preventDefault();
  elements.dropZone.classList.add("dragging");
}));
["dragleave", "drop"].forEach((name) => elements.dropZone.addEventListener(name, (event) => {
  event.preventDefault();
  elements.dropZone.classList.remove("dragging");
}));
elements.dropZone.addEventListener("drop", (event) => chooseFile(event.dataTransfer.files[0]));

buildClassGrid();
checkHealth();
