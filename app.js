console.log("[PetDetection] app.js loaded");

document.addEventListener("DOMContentLoaded", () => {
  const MODEL_INPUT_SIZE = 640;
  const CONF_THRESHOLD = 0.45;
  const IOU_THRESHOLD = 0.45;

  const modelSelect = document.getElementById("modelSelect");
  const imageUpload = document.getElementById("imageUpload");
  const fileNameEl = document.getElementById("fileName");
  const webcamBtn = document.getElementById("webcamBtn");
  const detectBtn = document.getElementById("detectBtn");
  const refreshHistoryBtn = document.getElementById("refreshHistoryBtn");
  const statusEl = document.getElementById("status");
  const webcam = document.getElementById("webcam");
  const canvas = document.getElementById("canvas");
  const currentResults = document.getElementById("currentResults");
  const historyBody = document.getElementById("historyBody");

  if (!canvas || !webcam || !webcamBtn || !detectBtn || !modelSelect || !statusEl) {
    console.error("Missing required DOM elements in index.html");
    return;
  }

  const ctx = canvas.getContext("2d");
  const sessions = {};
  let activeSource = null;
  let webcamStream = null;
  let loadedImage = null;

  function setStatus(message) {
    statusEl.textContent = message;
    console.log("[PetDetection]", message);
  }

  async function getSession(modelName) {
    if (!sessions[modelName]) {
      setStatus(`Loading ${modelName}.onnx...`);
      if (typeof ort === "undefined") {
        throw new Error("ONNX Runtime Web (ort) failed to load.");
      }
      sessions[modelName] = await ort.InferenceSession.create(
        `/models/${modelName}.onnx`,
        { executionProviders: ["wasm"] }
      );
    }
    return sessions[modelName];
  }

  function stopWebcam() {
    if (webcamStream) {
      webcamStream.getTracks().forEach((track) => track.stop());
      webcamStream = null;
    }
    webcam.srcObject = null;
    webcam.style.display = "none";
    webcamBtn.textContent = "Start Webcam";
  }

  if (imageUpload) {
    imageUpload.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      if (fileNameEl) fileNameEl.textContent = file.name;
      stopWebcam();
      const img = new Image();
      img.onload = () => {
        loadedImage = img;
        activeSource = "upload";
        canvas.width = img.width;
        canvas.height = img.height;
        ctx.drawImage(img, 0, 0);
        setStatus(`Image loaded (${file.name}). Click Run Detection.`);
      };
      img.onerror = () => setStatus("Could not read that file as an image.");
      img.src = URL.createObjectURL(file);
    });
  }

  webcamBtn.addEventListener("click", async () => {
    if (webcamStream) {
      stopWebcam();
      setStatus("Webcam stopped.");
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("Webcam API not supported in this browser.");
      return;
    }
    try {
      setStatus("Requesting webcam access...");
      webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
      webcam.srcObject = webcamStream;
      await webcam.play();
      webcam.style.display = "block";
      activeSource = "webcam";
      loadedImage = null;
      webcamBtn.textContent = "Stop Webcam";
      setStatus("Webcam active. Click Run Detection.");
    } catch (err) {
      webcamStream = null;
      setStatus(`Webcam error: ${err.message}`);
      console.error(err);
    }
  });

  function preprocess(source) {
    const offscreen = document.createElement("canvas");
    offscreen.width = MODEL_INPUT_SIZE;
    offscreen.height = MODEL_INPUT_SIZE;
    const octx = offscreen.getContext("2d");
    octx.drawImage(source, 0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
    const { data } = octx.getImageData(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
    const float32Data = new Float32Array(3 * MODEL_INPUT_SIZE * MODEL_INPUT_SIZE);
    for (let i = 0; i < MODEL_INPUT_SIZE * MODEL_INPUT_SIZE; i++) {
      float32Data[i] = data[i * 4] / 255.0;
      float32Data[i + MODEL_INPUT_SIZE * MODEL_INPUT_SIZE] = data[i * 4 + 1] / 255.0;
      float32Data[i + 2 * MODEL_INPUT_SIZE * MODEL_INPUT_SIZE] = data[i * 4 + 2] / 255.0;
    }
    return new ort.Tensor("float32", float32Data, [1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE]);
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
      if (kept.every((k) => iou(box, k) < IOU_THRESHOLD)) {
        kept.push(box);
      }
    }
    return kept;
  }

  // Expects a one-class YOLO output of shape [1, 5, N]:
  // rows are center x, center y, width, height, class score.
  function parseOutput(output, width, height, label) {
    const data = output.data;
    const numAnchors = output.dims[2];
    const boxes = [];
    for (let i = 0; i < numAnchors; i++) {
      const cx = data[i];
      const cy = data[numAnchors + i];
      const w = data[2 * numAnchors + i];
      const h = data[3 * numAnchors + i];
      const score = data[4 * numAnchors + i];
      if (score >= CONF_THRESHOLD) {
        const scaleX = width / MODEL_INPUT_SIZE;
        const scaleY = height / MODEL_INPUT_SIZE;
        boxes.push({
          x1: (cx - w / 2) * scaleX,
          y1: (cy - h / 2) * scaleY,
          x2: (cx + w / 2) * scaleX,
          y2: (cy + h / 2) * scaleY,
          score,
          label
        });
      }
    }
    return nms(boxes);
  }

  async function saveDetection(entry) {
    try {
      await fetch("/api/detections", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(entry)
      });
    } catch (err) {
      console.error("Failed to save detection:", err);
    }
  }

  async function loadHistory() {
    if (!historyBody) return;
    try {
      const res = await fetch("/api/detections");
      if (!res.ok) return;
      const rows = await res.json();
      historyBody.innerHTML = rows
        .map(
          (r) => `
        <tr>
          <td>${new Date(r.created_at || Date.now()).toLocaleString()}</td>
          <td>${r.model || "-"}</td>
          <td>${r.label || "-"}</td>
          <td>${r.confidence ? (Number(r.confidence) * 100).toFixed(1) + "%" : "-"}</td>
          <td>${r.source || "-"}</td>
        </tr>`
        )
        .join("");
    } catch (err) {
      console.error("Failed to load history:", err);
    }
  }

  detectBtn.addEventListener("click", async () => {
    const source = activeSource === "webcam" ? webcam : loadedImage;
    if (!source) {
      setStatus("Please upload an image or start the webcam first.");
      return;
    }
    const modelName = modelSelect.value;
    try {
      const session = await getSession(modelName);
      const width = activeSource === "webcam" ? webcam.videoWidth : loadedImage.width;
      const height = activeSource === "webcam" ? webcam.videoHeight : loadedImage.height;
      if (!width || !height) {
        setStatus("Video or image is not ready yet. Wait a second and try again.");
        return;
      }
      canvas.width = width;
      canvas.height = height;
      ctx.drawImage(source, 0, 0, width, height);

      setStatus("Running detection...");
      const inputTensor = preprocess(source);
      const inputName = session.inputNames[0];
      const results = await session.run({ [inputName]: inputTensor });
      const output = results[session.outputNames[0]];
      const detections = parseOutput(output, width, height, modelName);

      ctx.lineWidth = 3;
      ctx.font = "16px sans-serif";
      detections.forEach((d) => {
        ctx.strokeStyle = "#a855f7";
        ctx.fillStyle = "#a855f7";
        ctx.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);
        const text = `${d.label} ${(d.score * 100).toFixed(1)}%`;
        ctx.fillText(text, d.x1 + 4, Math.max(18, d.y1 - 6));
      });

      if (detections.length === 0) {
        if (currentResults) currentResults.textContent = `No ${modelName} detected.`;
        setStatus("Detection complete. No objects found.");
      } else {
        if (currentResults) {
          currentResults.innerHTML = detections
            .map((d) => `<p>${d.label}: ${(d.score * 100).toFixed(1)}%</p>`)
            .join("");
        }
        setStatus(`Detected ${detections.length} ${modelName}(s).`);
        await saveDetection({
          model: modelName,
          label: detections[0].label,
          confidence: detections[0].score,
          source: activeSource
        });
        loadHistory();
      }
    } catch (err) {
      setStatus(`Detection error: ${err.message}`);
      console.error(err);
    }
  });

  if (refreshHistoryBtn) {
    refreshHistoryBtn.addEventListener("click", loadHistory);
  }

  setStatus("Ready. Select a model and upload an image or start the webcam.");
  loadHistory();
});
