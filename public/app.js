document.addEventListener("DOMContentLoaded", () => {
  const MODEL_INPUT_SIZE = 416;
  const IOU_THRESHOLD = 0.45;
  const SESSION_KEY = "petdetect_session";

  const ACCOUNTS = {
    admin: { password: "admin123", role: "admin", displayName: "Cristine Joy Calumbiran" },
    user: { password: "user123", role: "user", displayName: "Student User" }
  };

  const authScreen = document.getElementById("authScreen");
  const appShell = document.getElementById("appShell");
  const loginForm = document.getElementById("loginForm");
  const usernameInput = document.getElementById("usernameInput");
  const passwordInput = document.getElementById("passwordInput");
  const loginError = document.getElementById("loginError");
  const logoutBtn = document.getElementById("logoutBtn");
  const sessionUser = document.getElementById("sessionUser");
  const sessionRole = document.getElementById("sessionRole");

  const navItems = document.querySelectorAll(".nav-item");
  const views = document.querySelectorAll(".view");
  const pageTitle = document.getElementById("pageTitle");
  const pageSubtitle = document.getElementById("pageSubtitle");

  const modelSelect = document.getElementById("modelSelect");
  const thresholdSlider = document.getElementById("thresholdSlider");
  const thresholdValue = document.getElementById("thresholdValue");
  const imageUpload = document.getElementById("imageUpload");
  const webcamBtn = document.getElementById("webcamBtn");
  const detectBtn = document.getElementById("detectBtn");
  const refreshHistoryBtn = document.getElementById("refreshHistoryBtn");
  const refreshDashboardBtn = document.getElementById("refreshDashboardBtn");
  const statusEl = document.getElementById("status");
  const webcam = document.getElementById("webcam");
  const canvas = document.getElementById("canvas");
  const currentResults = document.getElementById("currentResults");
  const historyBody = document.getElementById("historyBody");
  const dashboardHistoryBody = document.getElementById("dashboardHistoryBody");

  const kpiTotal = document.getElementById("kpiTotal");
  const kpiAvgConf = document.getElementById("kpiAvgConf");
  const kpiTopClass = document.getElementById("kpiTopClass");

  const ctx = canvas.getContext("2d");
  const sessions = {};
  let currentUser = null;
  let activeSource = null;
  let webcamStream = null;
  let loadedImage = null;
  let historyRows = [];
  let classChart = null;
  let sourceChart = null;
  let confidenceChart = null;

  const ADMIN_ONLY_VIEWS = new Set(["history", "analytics"]);

  const viewMeta = {
    dashboard: ["Dashboard", "Overview of logged detections and active models"],
    studio: ["Detection Studio", "Run real-time cat, bird, and dog inference in the browser"],
    history: ["History & Reports", "Complete log of detections saved in Supabase"],
    analytics: ["Detection Analytics", "Class breakdown, source split, and confidence trends"],
    performance: ["Model Performance", "Runtime configuration and live slider threshold"],
    models: ["Model Information", "YOLO11n ONNX models — 416×416 inference"]
  };

  function switchView(target) {
    if (ADMIN_ONLY_VIEWS.has(target) && currentUser?.role !== "admin") {
      target = "dashboard";
    }
    navItems.forEach((b) => b.classList.toggle("active", b.dataset.view === target));
    views.forEach((v) => v.classList.toggle("active", v.id === `view-${target}`));
    if (viewMeta[target]) {
      pageTitle.textContent = viewMeta[target][0];
      pageSubtitle.textContent = viewMeta[target][1];
    }
    if (target === "analytics" && currentUser?.role === "admin") {
      renderCharts(historyRows);
    }
  }

  function applySession(userObj) {
    currentUser = userObj;
    if (!currentUser) {
      stopWebcam();
      authScreen.style.display = "grid";
      appShell.style.display = "none";
      return;
    }

    authScreen.style.display = "none";
    appShell.style.display = "flex";
    sessionUser.textContent = currentUser.displayName;
    sessionRole.textContent = currentUser.role.toUpperCase();

    const isAdmin = currentUser.role === "admin";
    document.querySelectorAll(".admin-only").forEach((el) => {
      el.style.display = isAdmin ? "" : "none";
    });

    switchView("dashboard");
    loadHistory();
  }

  loginForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const u = usernameInput.value.trim().toLowerCase();
    const p = passwordInput.value;
    const account = ACCOUNTS[u];
    if (!account || account.password !== p) {
      loginError.textContent = "Invalid username or password.";
      loginError.style.display = "block";
      return;
    }
    loginError.style.display = "none";
    const sessionData = { username: u, role: account.role, displayName: account.displayName };
    sessionStorage.setItem(SESSION_KEY, JSON.stringify(sessionData));
    passwordInput.value = "";
    applySession(sessionData);
  });

  logoutBtn.addEventListener("click", () => {
    sessionStorage.removeItem(SESSION_KEY);
    applySession(null);
  });

  thresholdSlider.addEventListener("input", () => {
    thresholdValue.textContent = `${thresholdSlider.value}%`;
  });

  navItems.forEach((btn) => {
    btn.addEventListener("click", () => {
      switchView(btn.dataset.view);
    });
  });

  function setStatus(message) {
    statusEl.textContent = message;
    console.log("[PetDetection]", message);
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

  imageUpload.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    stopWebcam();
    const img = new Image();
    img.onload = () => {
      loadedImage = img;
      activeSource = "upload";
      canvas.width = img.width;
      canvas.height = img.height;
      ctx.drawImage(img, 0, 0);
      setStatus(`Image loaded: ${file.name}. Click Run Detection.`);
    };
    img.src = URL.createObjectURL(file);
  });

  webcamBtn.addEventListener("click", async () => {
    if (webcamStream) {
      stopWebcam();
      setStatus("Webcam stopped.");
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
      setStatus(`Webcam error: ${err.message}`);
    }
  });

  async function getSession(modelName) {
    if (!sessions[modelName]) {
      setStatus(`Loading ${modelName}.onnx...`);
      sessions[modelName] = await ort.InferenceSession.create(
        `/models/${modelName}.onnx`,
        { executionProviders: ["wasm"] }
      );
    }
    return sessions[modelName];
  }

  function preprocess(source) {
    const offscreen = document.createElement("canvas");
    offscreen.width = MODEL_INPUT_SIZE;
    offscreen.height = MODEL_INPUT_SIZE;
    const octx = offscreen.getContext("2d");
    octx.drawImage(source, 0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
    const { data } = octx.getImageData(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
    const float32Data = new Float32Array(3 * MODEL_INPUT_SIZE * MODEL_INPUT_SIZE);
    const plane = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE;
    for (let i = 0; i < plane; i++) {
      float32Data[i] = data[i * 4] / 255.0;
      float32Data[i + plane] = data[i * 4 + 1] / 255.0;
      float32Data[i + 2 * plane] = data[i * 4 + 2] / 255.0;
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

  function parseOutput(output, width, height, label) {
    const data = output.data;
    const numAnchors = output.dims[2];
    const threshold = Number(thresholdSlider.value) / 100;
    const boxes = [];
    let maxScore = 0;

    for (let i = 0; i < numAnchors; i++) {
      const cx = data[i];
      const cy = data[numAnchors + i];
      const w = data[2 * numAnchors + i];
      const h = data[3 * numAnchors + i];
      const score = data[4 * numAnchors + i];
      if (score > maxScore) maxScore = score;
      if (score >= threshold) {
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
    console.log(`[PetDetection] ${label} max raw score: ${(maxScore * 100).toFixed(1)}% (slider: ${thresholdSlider.value}%)`);
    return nms(boxes);
  }

  function renderTables(rows) {
    const html = rows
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
    const empty = `<tr><td colspan="5">No detections logged yet.</td></tr>`;
    historyBody.innerHTML = rows.length ? html : empty;
    dashboardHistoryBody.innerHTML = rows.length
      ? rows
          .slice(0, 8)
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
          .join("")
      : empty;
  }

  function renderKPIs(rows) {
    kpiTotal.textContent = rows.length;
    if (!rows.length) {
      kpiAvgConf.textContent = "0.0%";
      kpiTopClass.textContent = "-";
      return;
    }
    const avg = rows.reduce((sum, r) => sum + Number(r.confidence || 0), 0) / rows.length;
    kpiAvgConf.textContent = `${(avg * 100).toFixed(1)}%`;

    const counts = {};
    rows.forEach((r) => {
      const key = r.label || r.model || "unknown";
      counts[key] = (counts[key] || 0) + 1;
    });
    const top = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
    kpiTopClass.textContent = top ? top[0] : "-";
  }

  function renderCharts(rows) {
    if (typeof Chart === "undefined" || currentUser?.role !== "admin") return;

    const classCounts = { cat: 0, dog: 0, bird: 0 };
    const sourceCounts = { webcam: 0, upload: 0 };

    rows.forEach((r) => {
      const lbl = (r.label || r.model || "").toLowerCase();
      if (classCounts[lbl] !== undefined) classCounts[lbl]++;
      const src = (r.source || "").toLowerCase();
      if (sourceCounts[src] !== undefined) sourceCounts[src]++;
    });

    const recent = rows.slice(0, 20).reverse();
    const commonTicks = { color: "#8aa0bd" };
    const commonGrid = { color: "rgba(138, 160, 189, 0.12)" };

    const classCanvas = document.getElementById("classChart");
    if (classCanvas) {
      if (classChart) classChart.destroy();
      classChart = new Chart(classCanvas, {
        type: "bar",
        data: {
          labels: ["Cat", "Dog", "Bird"],
          datasets: [{
            label: "Detections",
            data: [classCounts.cat, classCounts.dog, classCounts.bird],
            backgroundColor: ["#f472b6", "#ec4899", "#f9a8d4"],
            borderRadius: 6
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { ticks: commonTicks, grid: { display: false } },
            y: { beginAtZero: true, ticks: { ...commonTicks, precision: 0 }, grid: commonGrid }
          }
        }
      });
    }

    const sourceCanvas = document.getElementById("sourceChart");
    if (sourceCanvas) {
      if (sourceChart) sourceChart.destroy();
      sourceChart = new Chart(sourceCanvas, {
        type: "doughnut",
        data: {
          labels: ["Webcam", "Upload"],
          datasets: [{
            data: [sourceCounts.webcam, sourceCounts.upload],
            backgroundColor: ["#f472b6", "#38bdf8"],
            borderWidth: 0
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { position: "bottom", labels: { color: "#e6eef8" } }
          }
        }
      });
    }

    const confCanvas = document.getElementById("confidenceChart");
    if (confCanvas) {
      if (confidenceChart) confidenceChart.destroy();
      confidenceChart = new Chart(confCanvas, {
        type: "line",
        data: {
          labels: recent.map((r) => new Date(r.created_at || Date.now()).toLocaleTimeString()),
          datasets: [{
            label: "Confidence (%)",
            data: recent.map((r) => (Number(r.confidence || 0) * 100).toFixed(1)),
            borderColor: "#f472b6",
            backgroundColor: "rgba(244, 114, 182, 0.15)",
            fill: true,
            tension: 0.35
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { labels: { color: "#e6eef8" } } },
          scales: {
            x: { ticks: commonTicks, grid: { display: false } },
            y: { min: 0, max: 100, ticks: commonTicks, grid: commonGrid }
          }
        }
      });
    }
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
    try {
      const res = await fetch("/api/detections");
      if (!res.ok) return;
      const rows = await res.json();
      historyRows = Array.isArray(rows) ? rows : [];
      renderTables(historyRows);
      renderKPIs(historyRows);
      renderCharts(historyRows);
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
        ctx.strokeStyle = "#f472b6";
        ctx.fillStyle = "#f472b6";
        ctx.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);
        const text = `${d.label} ${(d.score * 100).toFixed(1)}%`;
        ctx.fillText(text, d.x1 + 4, Math.max(18, d.y1 - 6));
      });

      if (detections.length === 0) {
        currentResults.textContent = `No ${modelName} detected at ${thresholdSlider.value}% threshold.`;
        setStatus("Detection complete. No objects found.");
      } else {
        currentResults.innerHTML = detections
          .map((d) => `<p>${d.label}: ${(d.score * 100).toFixed(1)}%</p>`)
          .join("");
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
    }
  });

  refreshHistoryBtn.addEventListener("click", loadHistory);
  refreshDashboardBtn.addEventListener("click", loadHistory);

  setStatus("Ready. Select a model and upload an image or start the webcam.");

  let savedSession = null;
  try {
    savedSession = JSON.parse(sessionStorage.getItem(SESSION_KEY) || "null");
  } catch {
    savedSession = null;
  }
  applySession(savedSession);
});
