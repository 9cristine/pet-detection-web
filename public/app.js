const MODEL_CONFIG = {
  cat: { path: "/models/cat.onnx", label: "cat" },
  dog: { path: "/models/dog.onnx", label: "dog" },
  bird: { path: "/models/bird.onnx", label: "bird" }
};

const INPUT_SIZE = 416;
const IOU_THRESHOLD = 0.45;

const VIEW_META = {
  dashboard: {
    title: "Dashboard",
    subtitle: "Lab-kit telemetry — YOLO11 ONNX models (416x416) & Supabase logs"
  },
  studio: {
    title: "Detection Studio",
    subtitle: "Upload an image or stream from your webcam with live threshold control"
  },
  history: {
    title: "History & Reports",
    subtitle: "Recent detection logs stored in Supabase"
  },
  analytics: {
    title: "Detection Analytics",
    subtitle: "Class counts, source breakdown, and confidence trend"
  },
  performance: {
    title: "Model Performance",
    subtitle: "Runtime configuration for cat.onnx, dog.onnx, and bird.onnx"
  },
  models: {
    title: "Model Information",
    subtitle: "Architecture and class specifications"
  }
};

const dom = {
  navItems: () => Array.from(document.querySelectorAll(".nav-item[data-view]")),
  views: () => Array.from(document.querySelectorAll(".view")),
  pageTitle: document.getElementById("pageTitle"),
  pageSubtitle: document.getElementById("pageSubtitle"),
  modelSelect: document.getElementById("modelSelect"),
  thresholdSlider: document.getElementById("thresholdSlider"),
  thresholdValue: document.getElementById("thresholdValue"),
  webcamBtn: document.getElementById("webcamBtn"),
  detectBtn: document.getElementById("detectBtn"),
  imageUpload: document.getElementById("imageUpload"),
  statusEl: document.getElementById("status"),
  videoEl: document.getElementById("webcam"),
  canvasEl: document.getElementById("canvas"),
  resultsEl: document.getElementById("currentResults"),
  refreshDashboardBtn: document.getElementById("refreshDashboardBtn"),
  refreshHistoryBtn: document.getElementById("refreshHistoryBtn"),
  dashboardHistoryBody: document.getElementById("dashboardHistoryBody"),
  historyBody: document.getElementById("historyBody"),
  kpiTotal: document.getElementById("kpiTotal"),
  kpiAvgConf: document.getElementById("kpiAvgConf"),
  kpiTopClass: document.getElementById("kpiTopClass")
};

const ctx = dom.canvasEl ? dom.canvasEl.getContext("2d") : null;
const sessions = {};
let activeStream = null;
let loadedImage = null;
let historyRows = [];
let charts = {};

function setStatus(message) {
  if (dom.statusEl) {
    dom.statusEl.textContent = message;
  }
}

function stopWebcam() {
  if (activeStream) {
    activeStream.getTracks().forEach((track) => track.stop());
    activeStream = null;
  }
  if (dom.videoEl) {
    dom.videoEl.style.display = "none";
    dom.videoEl.srcObject = null;
  }
  if (dom.webcamBtn) {
    dom.webcamBtn.textContent = "Start Webcam";
  }
}

function switchView(viewName) {
  const targetView = VIEW_META[viewName] ? viewName : "dashboard";
  if (targetView !== "studio") {
    stopWebcam();
  }

  dom.navItems().forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === targetView);
  });

  dom.views().forEach((section) => {
    section.classList.toggle("active", section.id === `view-${targetView}`);
  });

  const meta = VIEW_META[targetView];
  if (dom.pageTitle) dom.pageTitle.textContent = meta.title;
  if (dom.pageSubtitle) dom.pageSubtitle.textContent = meta.subtitle;

  if (targetView === "analytics") {
    renderCharts(historyRows);
  }
}

function bindNavigation() {
  document.addEventListener("click", (event) => {
    const btn = event.target.closest(".nav-item[data-view]");
    if (!btn) return;
    event.preventDefault();
    switchView(btn.dataset.view);
  });
}

async function getSession(modelKey) {
  if (sessions[modelKey]) return sessions[modelKey];
  if (typeof ort === "undefined" || !ort.InferenceSession) {
    throw new Error("ONNX Runtime Web did not load.");
  }
  setStatus(`Loading ${modelKey}.onnx...`);
  const session = await ort.InferenceSession.create(MODEL_CONFIG[modelKey].path, {
    executionProviders: ["wasm"]
  });
  sessions[modelKey] = session;
  return session;
}

function preprocess(sourceCanvas) {
  const tmp = document.createElement("canvas");
  tmp.width = INPUT_SIZE;
  tmp.height = INPUT_SIZE;
  const tctx = tmp.getContext("2d");
  tctx.drawImage(sourceCanvas, 0, 0, INPUT_SIZE, INPUT_SIZE);
  const { data } = tctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);

  const floatData = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  const planeSize = INPUT_SIZE * INPUT_SIZE;

  for (let i = 0; i < planeSize; i++) {
    floatData[i] = data[i * 4] / 255;
    floatData[planeSize + i] = data[i * 4 + 1] / 255;
    floatData[planeSize * 2 + i] = data[i * 4 + 2] / 255;
  }

  return new ort.Tensor("float32", floatData, [1, 3, INPUT_SIZE, INPUT_SIZE]);
}

function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / (areaA + areaB - inter + 1e-6);
}

function nms(boxes) {
  boxes.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of boxes) {
    if (kept.every((k) => iou(k, box) < IOU_THRESHOLD)) {
      kept.push(box);
    }
  }
  return kept;
}

function postprocess(output, confThreshold, width, height, label) {
  const dims = output.dims;
  const data = output.data;
  const boxes = [];

  if (dims.length === 3) {
    const channels = dims[1];
    const numBoxes = dims[2];
    const scaleX = width / INPUT_SIZE;
    const scaleY = height / INPUT_SIZE;

    for (let i = 0; i < numBoxes; i++) {
      const cx = data[i];
      const cy = data[numBoxes + i];
      const w = data[numBoxes * 2 + i];
      const h = data[numBoxes * 3 + i];

      let maxScore = 0;
      for (let c = 4; c < channels; c++) {
        const s = data[c * numBoxes + i];
        if (s > maxScore) maxScore = s;
      }

      if (maxScore >= confThreshold) {
        boxes.push({
          x1: (cx - w / 2) * scaleX,
          y1: (cy - h / 2) * scaleY,
          x2: (cx + w / 2) * scaleX,
          y2: (cy + h / 2) * scaleY,
          score: maxScore,
          label
        });
      }
    }
  }
  return nms(boxes);
}

function drawDetections(boxes) {
  if (!ctx || !dom.canvasEl) return;
  ctx.lineWidth = Math.max(2, Math.round(dom.canvasEl.width / 220));
  ctx.font = `${Math.max(14, Math.round(dom.canvasEl.width / 45))}px sans-serif`;

  for (const box of boxes) {
    const w = box.x2 - box.x1;
    const h = box.y2 - box.y1;
    ctx.strokeStyle = "#ec4899";
    ctx.strokeRect(box.x1, box.y1, w, h);

    const text = `${box.label} ${(box.score * 100).toFixed(1)}%`;
    const textW = ctx.measureText(text).width + 10;
    ctx.fillStyle = "#ec4899";
    ctx.fillRect(box.x1, Math.max(0, box.y1 - 24), textW, 24);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(text, box.x1 + 5, Math.max(17, box.y1 - 6));
  }
}

async function saveDetection(payload) {
  try {
    const res = await fetch("/api/detections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    if (res.ok) {
      await loadHistory();
    }
  } catch (err) {
    console.error("Failed to log detection:", err);
  }
}

function formatRows(rows) {
  if (!rows.length) {
    return `<tr><td colspan="5">No detection records yet.</td></tr>`;
  }
  return rows
    .map((r) => {
      const time = r.created_at ? new Date(r.created_at).toLocaleString() : "-";
      const conf =
        r.confidence !== undefined && r.confidence !== null
          ? `${Number(r.confidence).toFixed(1)}%`
          : "-";
      return `<tr>
        <td>${time}</td>
        <td>${r.model || "-"}</td>
        <td>${r.label || "-"}</td>
        <td>${conf}</td>
        <td>${r.source || "-"}</td>
      </tr>`;
    })
    .join("");
}

function renderTables(rows) {
  if (dom.dashboardHistoryBody) {
    dom.dashboardHistoryBody.innerHTML = formatRows(rows.slice(0, 10));
  }
  if (dom.historyBody) {
    dom.historyBody.innerHTML = formatRows(rows);
  }
}

function renderKPIs(rows) {
  if (dom.kpiTotal) dom.kpiTotal.textContent = String(rows.length);

  if (!rows.length) {
    if (dom.kpiAvgConf) dom.kpiAvgConf.textContent = "0.0%";
    if (dom.kpiTopClass) dom.kpiTopClass.textContent = "-";
    return;
  }

  const sum = rows.reduce((acc, r) => acc + (Number(r.confidence) || 0), 0);
  if (dom.kpiAvgConf) dom.kpiAvgConf.textContent = `${(sum / rows.length).toFixed(1)}%`;

  const counts = {};
  for (const r of rows) {
    const key = r.label || "unknown";
    counts[key] = (counts[key] || 0) + 1;
  }
  const top = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
  if (dom.kpiTopClass) dom.kpiTopClass.textContent = top ? `${top[0]} (${top[1]})` : "-";
}

function upsertChart(key, canvasId, config) {
  if (typeof Chart === "undefined") return;
  if (charts[key]) charts[key].destroy();
  const el = document.getElementById(canvasId);
  if (!el) return;
  charts[key] = new Chart(el, config);
}

function renderCharts(rows) {
  const classCounts = {};
  const sourceCounts = {};
  for (const r of rows) {
    const lbl = r.label || "unknown";
    const src = r.source || "unknown";
    classCounts[lbl] = (classCounts[lbl] || 0) + 1;
    sourceCounts[src] = (sourceCounts[src] || 0) + 1;
  }

  upsertChart("class", "classChart", {
    type: "bar",
    data: {
      labels: Object.keys(classCounts),
      datasets: [{ label: "Detections", data: Object.values(classCounts) }]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });

  upsertChart("source", "sourceChart", {
    type: "doughnut",
    data: {
      labels: Object.keys(sourceCounts),
      datasets: [{ data: Object.values(sourceCounts) }]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });

  const latest = rows.slice(0, 20).reverse();
  upsertChart("confidence", "confidenceChart", {
    type: "line",
    data: {
      labels: latest.map((_, i) => `#${i + 1}`),
      datasets: [
        {
          label: "Confidence (%)",
          data: latest.map((r) => Number(r.confidence) || 0),
          tension: 0.25
        }
      ]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });
}

async function loadHistory() {
  try {
    const res = await fetch("/api/detections");
    if (!res.ok) return;
    const rows = await res.json();
    historyRows = Array.isArray(rows) ? rows : [];
    renderTables(historyRows);
    renderKPIs(historyRows);
    const analyticsView = document.getElementById("view-analytics");
    if (analyticsView && analyticsView.classList.contains("active")) {
      renderCharts(historyRows);
    }
  } catch (err) {
    console.error("Failed to load history:", err);
  }
}

if (dom.thresholdSlider && dom.thresholdValue) {
  dom.thresholdSlider.addEventListener("input", () => {
    dom.thresholdValue.textContent = `${dom.thresholdSlider.value}%`;
  });
}

if (dom.webcamBtn && dom.videoEl && dom.canvasEl && ctx) {
  dom.webcamBtn.addEventListener("click", async () => {
    if (activeStream) {
      stopWebcam();
      setStatus("Webcam stopped.");
      return;
    }
    try {
      activeStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false
      });
      dom.videoEl.srcObject = activeStream;
      dom.videoEl.style.display = "block";
      await dom.videoEl.play();
      dom.canvasEl.width = dom.videoEl.videoWidth || 640;
      dom.canvasEl.height = dom.videoEl.videoHeight || 480;
      ctx.drawImage(dom.videoEl, 0, 0, dom.canvasEl.width, dom.canvasEl.height);
      dom.webcamBtn.textContent = "Stop Webcam";
      setStatus("Webcam active. Click Run Detection.");
    } catch (err) {
      setStatus(`Webcam error: ${err.message}`);
    }
  });
}

if (dom.imageUpload && dom.canvasEl && ctx) {
  dom.imageUpload.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    stopWebcam();
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        loadedImage = img;
        dom.canvasEl.width = img.naturalWidth;
        dom.canvasEl.height = img.naturalHeight;
        ctx.drawImage(img, 0, 0);
        setStatus(`Loaded ${file.name}. Click Run Detection.`);
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });
}

if (dom.detectBtn && dom.canvasEl && ctx && dom.modelSelect && dom.thresholdSlider) {
  dom.detectBtn.addEventListener("click", async () => {
    const isWebcam = Boolean(activeStream && dom.videoEl);
    if (isWebcam) {
      dom.canvasEl.width = dom.videoEl.videoWidth || 640;
      dom.canvasEl.height = dom.videoEl.videoHeight || 480;
      ctx.drawImage(dom.videoEl, 0, 0, dom.canvasEl.width, dom.canvasEl.height);
    } else if (loadedImage) {
      dom.canvasEl.width = loadedImage.naturalWidth;
      dom.canvasEl.height = loadedImage.naturalHeight;
      ctx.drawImage(loadedImage, 0, 0);
    } else {
      setStatus("Upload an image or start the webcam first.");
      return;
    }

    const modelKey = dom.modelSelect.value;
    const confThreshold = Number(dom.thresholdSlider.value) / 100;

    try {
      const session = await getSession(modelKey);
      setStatus("Running inference...");
      const inputName = session.inputNames[0];
      const tensor = preprocess(dom.canvasEl);
      const outputs = await session.run({ [inputName]: tensor });
      const firstOutput = outputs[session.outputNames[0]];
      const boxes = postprocess(
        firstOutput,
        confThreshold,
        dom.canvasEl.width,
        dom.canvasEl.height,
        MODEL_CONFIG[modelKey].label
      );

      drawDetections(boxes);

      if (!boxes.length) {
        if (dom.resultsEl) dom.resultsEl.textContent = "No detections above the current threshold.";
        setStatus("Done. 0 detections.");
        return;
      }

      if (dom.resultsEl) {
        dom.resultsEl.innerHTML = boxes
          .map(
            (b) =>
              `<div class="result-item"><strong>${b.label}</strong> — ${(b.score * 100).toFixed(1)}%</div>`
          )
          .join("");
      }
      setStatus(`Done. ${boxes.length} detection(s) found.`);

      const top = boxes[0];
      await saveDetection({
        model: `${modelKey}.onnx`,
        label: top.label,
        confidence: Number((top.score * 100).toFixed(2)),
        source: isWebcam ? "webcam" : "upload"
      });
    } catch (err) {
      setStatus(`Inference error: ${err.message}`);
    }
  });
}

if (dom.refreshDashboardBtn) {
  dom.refreshDashboardBtn.addEventListener("click", loadHistory);
}
if (dom.refreshHistoryBtn) {
  dom.refreshHistoryBtn.addEventListener("click", loadHistory);
}

bindNavigation();
switchView("dashboard");
loadHistory();
