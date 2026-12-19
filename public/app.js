const MODEL_INPUT_SIZE = 416;
const CONF_THRESHOLD = 0.4;
const IOU_THRESHOLD = 0.45;

const modelSelect = document.getElementById("modelSelect");
const imageUpload = document.getElementById("imageUpload");
const webcamBtn = document.getElementById("webcamBtn");
const detectBtn = document.getElementById("detectBtn");
const refreshHistoryBtn = document.getElementById("refreshHistoryBtn");
const statusEl = document.getElementById("status");
const webcam = document.getElementById("webcam");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const currentResults = document.getElementById("currentResults");
const historyBody = document.getElementById("historyBody");

const sessions = {};
let activeSource = null;
let webcamStream = null;
let loadedImage = null;

async function getSession(modelName) {
  if (!sessions[modelName]) {
    statusEl.textContent = `Loading ${modelName}.onnx...`;
    sessions[modelName] = await ort.InferenceSession.create(
      `/models/${modelName}.onnx`,
      { executionProviders: ["wasm"] }
    );
  }
  return sessions[modelName];
}

imageUpload.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  stopWebcam();
  const img = new Image();
  img.onload = () => {
    loadedImage = img;
    activeSource = "image";
    canvas.width = img.width;
    canvas.height = img.height;
    ctx.drawImage(img, 0, 0);
    statusEl.textContent = `Image loaded (${img.width}x${img.height}). Click Run Detection.`;
  };
  img.src = URL.createObjectURL(file);
});

webcamBtn.addEventListener("click", async () => {
  if (webcamStream) {
    stopWebcam();
    return;
  }
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
    webcam.srcObject = webcamStream;
    await webcam.play();
    activeSource = "webcam";
    webcamBtn.textContent = "Stop Webcam";
    statusEl.textContent = "Webcam running. Click Run Detection to capture and detect.";
  } catch (err) {
    statusEl.textContent = `Webcam error: ${err.message}`;
  }
});

function stopWebcam() {
  if (webcamStream) {
    webcamStream.getTracks().forEach((track) => track.stop());
    webcamStream = null;
  }
  webcamBtn.textContent = "Start Webcam";
}

function preprocess(source, width, height) {
  const offscreen = document.createElement("canvas");
  offscreen.width = MODEL_INPUT_SIZE;
  offscreen.height = MODEL_INPUT_SIZE;
  const octx = offscreen.getContext("2d");
  octx.drawImage(source, 0, 0, width, height, 0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  const imageData = octx.getImageData(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE).data;

  const red = [];
  const green = [];
  const blue = [];
  for (let i = 0; i < imageData.length; i += 4) {
    red.push(imageData[i] / 255);
    green.push(imageData[i + 1] / 255);
    blue.push(imageData[i + 2] / 255);
  }
  const input = Float32Array.from([...red, ...green, ...blue]);
  return new ort.Tensor("float32", input, [1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE]);
}

function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / (areaA + areaB - inter || 1);
}

function nms(boxes) {
  boxes.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const box of boxes) {
    if (keep.every((k) => iou(k, box) < IOU_THRESHOLD)) {
      keep.push(box);
    }
  }
  return keep;
}

detectBtn.addEventListener("click", async () => {
  if (!activeSource) {
    statusEl.textContent = "Please upload an image or start the webcam first.";
    return;
  }

  const modelName = modelSelect.value;
  let sourceEl = loadedImage;
  let srcW = loadedImage ? loadedImage.width : 0;
  let srcH = loadedImage ? loadedImage.height : 0;

  if (activeSource === "webcam" && webcamStream) {
    sourceEl = webcam;
    srcW = webcam.videoWidth;
    srcH = webcam.videoHeight;
  }

  canvas.width = srcW;
  canvas.height = srcH;
  ctx.drawImage(sourceEl, 0, 0, srcW, srcH);

  try {
    const session = await getSession(modelName);
    statusEl.textContent = `Running ${modelName} detection...`;

    const tensor = preprocess(sourceEl, srcW, srcH);
    const inputName = session.inputNames[0];
    const results = await session.run({ [inputName]: tensor });
    const output = results[session.outputNames[0]];
    const data = output.data;
    const [, numAttrs, numAnchors] = output.dims;

    const boxes = [];
    const scaleX = srcW / MODEL_INPUT_SIZE;
    const scaleY = srcH / MODEL_INPUT_SIZE;

    for (let i = 0; i < numAnchors; i++) {
      let bestScore = 0;
      for (let c = 4; c < numAttrs; c++) {
        const score = data[c * numAnchors + i];
        if (score > bestScore) {
          bestScore = score;
        }
      }
      if (bestScore >= CONF_THRESHOLD) {
        const cx = data[0 * numAnchors + i];
        const cy = data[1 * numAnchors + i];
        const w = data[2 * numAnchors + i];
        const h = data[3 * numAnchors + i];
        boxes.push({
          x1: (cx - w / 2) * scaleX,
          y1: (cy - h / 2) * scaleY,
          x2: (cx + w / 2) * scaleX,
          y2: (cy + h / 2) * scaleY,
          score: bestScore,
          label: modelName,
        });
      }
    }

    const finalBoxes = nms(boxes);
    currentResults.innerHTML = "";

    for (const box of finalBoxes) {
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 3;
      ctx.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);

      const text = `${box.label} ${(box.score * 100).toFixed(1)}%`;
      ctx.fillStyle = "#22c55e";
      ctx.fillRect(box.x1, Math.max(0, box.y1 - 24), ctx.measureText(text).width + 12, 22);
      ctx.fillStyle = "#020617";
      ctx.font = "bold 14px sans-serif";
      ctx.fillText(text, box.x1 + 6, Math.max(15, box.y1 - 8));

      const li = document.createElement("li");
      li.textContent = text;
      currentResults.appendChild(li);

      await saveDetection({
        model_used: modelName,
        detected_label: box.label,
        confidence: Number(box.score.toFixed(4)),
        source_type: activeSource,
      });
    }

    statusEl.textContent = `Done! Found ${finalBoxes.length} ${modelName}(s).`;
    loadHistory();
  } catch (err) {
    statusEl.textContent = `Detection error: ${err.message}`;
  }
});

async function saveDetection(payload) {
  try {
    await fetch("/api/detections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch (err) {
    console.error("Failed to save detection:", err);
  }
}

async function loadHistory() {
  try {
    const res = await fetch("/api/detections");
    const rows = await res.json();
    if (!Array.isArray(rows)) return;
    historyBody.innerHTML = "";
    for (const row of rows) {
      const tr = document.createElement("tr");
      const time = new Date(row.created_at).toLocaleString();
      tr.innerHTML = `
        <td>${time}</td>
        <td>${row.model_used}</td>
        <td>${row.detected_label}</td>
        <td>${(row.confidence * 100).toFixed(1)}%</td>
        <td>${row.source_type}</td>
      `;
      historyBody.appendChild(tr);
    }
  } catch (err) {
    console.error("Failed to load history:", err);
  }
}

refreshHistoryBtn.addEventListener("click", loadHistory);
loadHistory();

const themeToggle = document.getElementById("themeToggle");
const savedTheme = localStorage.getItem("theme");

if (savedTheme === "light") {
  document.body.classList.add("light-mode");
  if (themeToggle) themeToggle.textContent = "Dark Mode";
}

if (themeToggle) {
  themeToggle.addEventListener("click", () => {
    const isLight = document.body.classList.toggle("light-mode");
    themeToggle.textContent = isLight ? "Dark Mode" : "Light Mode";
    localStorage.setItem("theme", isLight ? "light" : "dark");
  });
}