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

const sessions = {};
let activeStream = null;
let loadedImage = null;
let historyRows = [];
let charts = {};

function byId(id) {
  return document.getElementById(id);
}

function setStatus(message) {
  const el = byId("status");
  if (el) el.textContent = message;
}

function stopWebcam() {
  if (activeStream) {
    activeStream.getTracks().forEach((t) => t.stop());
    activeStream = null;
  }
  const videoEl = byId("webcam");
  const webcamBtn = byId("webcamBtn");
  if (videoEl) {
    videoEl.style.display = "none";
    videoEl.srcObject = null;
  }
  if (webcamBtn) webcamBtn.textContent = "Start Webcam";
}

function switchView(viewName) {
  const target = VIEW_META[viewName] ? viewName : "dashboard";
  if (target !== "studio") stopWebcam();

  const buttons = document.querySelectorAll(".nav-item[data-view]");
  buttons.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === target);
  });

  const sections = document.querySelectorAll(".view");
  sections.forEach((sec) => {
    const isMatch = sec.id === `view-${target}`;
    sec.classList.toggle("active", isMatch);
    sec.style.display = isMatch ? "block" : "none";
  });

  const meta = VIEW_META[target];
  const titleEl = byId("pageTitle");
  const subEl = byId("pageSubtitle");
  if (titleEl) titleEl.textContent = meta.title;
  if (subEl) subEl.textContent = meta.subtitle;

  if (target === "analytics") renderCharts(historyRows);
}

function wireNavButtons() {
  const buttons = document.querySelectorAll(".nav-item[data-view]");
  buttons.forEach((btn) => {
    btn.onclick = (e) => {
      e.preventDefault();
      e.stopPropagation();
      switchView(btn.dataset.view);
    };
  });

  document.addEventListener(
    "click",
    (e) => {
      const btn = e.target.closest(".nav-item[data-view]");
      if (!btn) return;
      e.preventDefault();
      switchView(btn.dataset.view);
    },
    true
  );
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
    if (kept.every((k) => iou(k, box) < IOU_THRESHOLD)) kept.push(box);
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

function drawDetections(canvasEl, boxes) {
  if (!canvasEl) return;
  const ctx = canvasEl.getContext("2d");
  if (!ctx) return;

  ctx.lineWidth = Math.max(2, Math.round(canvasEl.width / 220));
  ctx.font = `${Math.max(14, Math.round(canvasEl.width / 45))}px sans-serif`;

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
    if (res.ok) await loadHistory();
  } catch (err) {
    console.error("Failed to log detection:", err);
  }
}

function formatRows(rows) {
  if (!rows.length) return `<tr><td colspan="5">No detection records yet.</td></tr>`;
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
  const dashBody = byId("dashboardHistoryBody");
  const histBody = byId("historyBody");
  if (dashBody) dashBody.innerHTML = formatRows(rows.slice(0, 10));
  if (histBody) histBody.innerHTML = formatRows(rows);
}

function renderKPIs(rows) {
  const totalEl = byId("kpiTotal");
  const avgEl = byId("kpiAvgConf");
  const topEl = byId("kpiTopClass");

  if (totalEl) totalEl.textContent = String(rows.length);
  if (!rows.length) {
    if (avgEl) avgEl.textContent = "0.0%";
    if (topEl) topEl.textContent = "-";
    return;
  }

  const sum = rows.reduce((acc, r) => acc + (Number(r.confidence) || 0), 0);
  if (avgEl) avgEl.textContent = `${(sum / rows.length).toFixed(1)}%`;

  const counts = {};
  for (const r of rows) {
    const key = r.label || "unknown";
    counts[key] = (counts[key] || 0) + 1;
  }
  const top = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
  if (topEl) topEl.textContent = top ? `${top[0]} (${top[1]})` : "-";
}

function upsertChart(key, canvasId, config) {
  if (typeof Chart === "undefined") return;
  if (charts[key]) charts[key].destroy();
  const el = byId(canvasId);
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
    const analyticsView = byId("view-analytics");
    if (analyticsView && analyticsView.classList.contains("active")) {
      renderCharts(historyRows);
    }
  } catch (err) {
    console.error("Failed to load history:", err);
  }
}

function wireControls() {
  const thresholdSlider = byId("thresholdSlider");
  const thresholdValue = byId("thresholdValue");
  const webcamBtn = byId("webcamBtn");
  const imageUpload = byId("imageUpload");
  const detectBtn = byId("detectBtn");
  const videoEl = byId("webcam");
  const canvasEl = byId("canvas");
  const ctx = canvasEl ? canvasEl.getContext("2d") : null;

  if (thresholdSlider && thresholdValue) {
    thresholdSlider.addEventListener("input", () => {
      thresholdValue.textContent = `${thresholdSlider.value}%`;
    });
  }

  if (webcamBtn && videoEl && canvasEl && ctx) {
    webcamBtn.addEventListener("click", async () => {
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
        videoEl.srcObject = activeStream;
        videoEl.style.display = "block";
        await videoEl.play();
        canvasEl.width = videoEl.videoWidth || 640;
        canvasEl.height = videoEl.videoHeight || 480;
        ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
        webcamBtn.textContent = "Stop Webcam";
        setStatus("Webcam active. Click Run Detection.");
      } catch (err) {
        setStatus(`Webcam error: ${err.message}`);
      }
    });
  }

  if (imageUpload && canvasEl && ctx) {
    imageUpload.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      stopWebcam();
      const reader = new FileReader();
      reader.onload = () => {
        const img = new Image();
        img.onload = () => {
          loadedImage = img;
          canvasEl.width = img.naturalWidth;
          canvasEl.height = img.naturalHeight;
          ctx.drawImage(img, 0, 0);
          setStatus(`Loaded ${file.name}. Click Run Detection.`);
        };
        img.src = reader.result;
      };
      reader.readAsDataURL(file);
    });
  }

  if (detectBtn && canvasEl && ctx) {
    detectBtn.addEventListener("click", async () => {
      const isWebcam = Boolean(activeStream && videoEl);
      if (isWebcam) {
        canvasEl.width = videoEl.videoWidth || 640;
        canvasEl.height = videoEl.videoHeight || 480;
        ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
      } else if (loadedImage) {
        canvasEl.width = loadedImage.naturalWidth;
        canvasEl.height = loadedImage.naturalHeight;
        ctx.drawImage(loadedImage, 0, 0);
      } else {
        setStatus("Upload an image or start the webcam first.");
        return;
      }

      const modelSelect = byId("modelSelect");
      const slider = byId("thresholdSlider");
      const resultsEl = byId("currentResults");
      const modelKey = modelSelect ? modelSelect.value : "cat";
      const confThreshold = slider ? Number(slider.value) / 100 : 0.45;

      try {
        const session = await getSession(modelKey);
        setStatus("Running inference...");
        const inputName = session.inputNames[0];
        const tensor = preprocess(canvasEl);
        const outputs = await session.run({ [inputName]: tensor });
        const firstOutput = outputs[session.outputNames[0]];
        const boxes = postprocess(
          firstOutput,
          confThreshold,
          canvasEl.width,
          canvasEl.height,
          MODEL_CONFIG[modelKey].label
        );

        drawDetections(canvasEl, boxes);

        if (!boxes.length) {
          if (resultsEl) resultsEl.textContent = "No detections above the current threshold.";
          setStatus("Done. 0 detections.");
          return;
        }

        if (resultsEl) {
          resultsEl.innerHTML = boxes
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

  const refreshDashboardBtn = byId("refreshDashboardBtn");
  const refreshHistoryBtn = byId("refreshHistoryBtn");
  if (refreshDashboardBtn) refreshDashboardBtn.addEventListener("click", loadHistory);
  if (refreshHistoryBtn) refreshHistoryBtn.addEventListener("click", loadHistory);
}

document.addEventListener("DOMContentLoaded", () => {
  wireNavButtons();
  wireControls();
  switchView("dashboard");
  loadHistory();
});
