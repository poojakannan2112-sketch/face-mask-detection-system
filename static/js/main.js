(() => {
  "use strict";

  // DOM refs
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const browseBtn = document.getElementById("browseBtn");
  const previewArea = document.getElementById("previewArea");
  const previewImage = document.getElementById("previewImage");
  const clearBtn = document.getElementById("clearBtn");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const resultEmpty = document.getElementById("resultEmpty");
  const resultContent = document.getElementById("resultContent");
  const resultIcon = document.getElementById("resultIcon");
  const resultLabel = document.getElementById("resultLabel");
  const resultDesc = document.getElementById("resultDesc");
  const confidenceValue = document.getElementById("confidenceValue");
  const confidenceFill = document.getElementById("confidenceFill");
  const probabilityValue = document.getElementById("probabilityValue");
  const statusValue = document.getElementById("statusValue");
  const modelStatus = document.getElementById("modelStatus");
  const toastContainer = document.getElementById("toastContainer");

  const webcamVideo = document.getElementById("webcamVideo");
  const webcamCanvas = document.getElementById("webcamCanvas");
  const webcamOverlay = document.getElementById("webcamOverlay");
  const startCamBtn = document.getElementById("startCamBtn");
  const captureBtn = document.getElementById("captureBtn");

  let selectedFile = null;
  let webcamStream = null;
  let activeTab = "upload";

  // --- Tabs ---
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.tab;
      activeTab = target;

      document.querySelectorAll(".tab").forEach((t) => {
        t.classList.toggle("active", t.dataset.tab === target);
        t.setAttribute("aria-selected", t.dataset.tab === target);
      });

      document.querySelectorAll(".tab-content").forEach((c) => {
        c.classList.toggle("active", c.id === `tab-${target}`);
      });

      if (target === "upload") {
        stopWebcam();
      }
    });
  });

  // --- Model status ---
  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      const ready = data.model_ready;

      modelStatus.classList.toggle("ready", ready);
      modelStatus.classList.toggle("error", !ready);
      modelStatus.querySelector(".status-text").textContent = ready
        ? "Model Ready"
        : "Model Missing";

      if (!ready) {
        showToast("Model not loaded. Run bootstrap_model.py first.", "error");
      }
    } catch {
      modelStatus.classList.add("error");
      modelStatus.querySelector(".status-text").textContent = "Server Offline";
    }
  }

  // --- Upload ---
  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  dropzone.addEventListener("click", () => fileInput.click());

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) {
      setSelectedFile(file);
    } else {
      showToast("Please drop a valid image file.", "error");
    }
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    if (file) setSelectedFile(file);
  });

  function setSelectedFile(file) {
    selectedFile = file;
    const url = URL.createObjectURL(file);
    previewImage.src = url;
    previewArea.hidden = false;
    analyzeBtn.disabled = false;
    resetResults();
  }

  clearBtn.addEventListener("click", () => {
    selectedFile = null;
    fileInput.value = "";
    previewArea.hidden = true;
    previewImage.src = "";
    analyzeBtn.disabled = true;
    resetResults();
  });

  // --- Webcam ---
  startCamBtn.addEventListener("click", async () => {
    if (webcamStream) {
      stopWebcam();
      return;
    }

    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      webcamVideo.srcObject = webcamStream;
      webcamVideo.parentElement.classList.add("active");
      startCamBtn.innerHTML = `
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="18" height="18">
          <path d="M18 6L6 18M6 6l12 12"/>
        </svg>
        Stop Camera
      `;
      captureBtn.disabled = false;
    } catch {
      showToast("Camera access denied or unavailable.", "error");
    }
  });

  function stopWebcam() {
    if (webcamStream) {
      webcamStream.getTracks().forEach((t) => t.stop());
      webcamStream = null;
    }
    webcamVideo.srcObject = null;
    webcamVideo.parentElement.classList.remove("active");
    startCamBtn.innerHTML = `
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" width="18" height="18">
        <path d="M15 10l4.553-2.069A1 1 0 0121 8.845v6.31a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z"/>
      </svg>
      Start Camera
    `;
    captureBtn.disabled = true;
  }

  captureBtn.addEventListener("click", async () => {
    if (!webcamStream) return;

    const ctx = webcamCanvas.getContext("2d");
    webcamCanvas.width = webcamVideo.videoWidth;
    webcamCanvas.height = webcamVideo.videoHeight;
    ctx.drawImage(webcamVideo, 0, 0);

    const dataUrl = webcamCanvas.toDataURL("image/jpeg", 0.92);
    previewImage.src = dataUrl;
    previewArea.hidden = false;
    selectedFile = null;

    await analyzeFromBase64(dataUrl);
  });

  // --- Analyze ---
  analyzeBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    await analyzeFromFile(selectedFile);
  });

  async function analyzeFromFile(file) {
    setLoading(true);
    const formData = new FormData();
    formData.append("image", file);

    try {
      const res = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction failed");
      displayResult(data);
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  async function analyzeFromBase64(dataUrl) {
    setLoading(true);
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrl }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction failed");
      displayResult(data);
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setLoading(false);
    }
  }

  function setLoading(loading) {
    analyzeBtn.disabled = loading || (!selectedFile && activeTab === "upload");
    analyzeBtn.querySelector(".btn-text").hidden = loading;
    analyzeBtn.querySelector(".btn-loader").hidden = !loading;
  }

  function displayResult(data) {
    const isMask = data.label === "Mask";

    resultEmpty.hidden = true;
    resultContent.hidden = false;

    resultIcon.className = `result-icon ${isMask ? "mask" : "no-mask"}`;
    resultIcon.textContent = isMask ? "😷" : "🙂";

    resultLabel.textContent = data.label;
    resultLabel.style.color = isMask ? "var(--success)" : "var(--danger)";

    resultDesc.textContent = isMask
      ? "A face mask was detected in this image."
      : "No face mask was detected in this image.";

    confidenceValue.textContent = `${data.confidence}%`;
    confidenceFill.style.width = `${data.confidence}%`;
    confidenceFill.className = "confidence-fill";
    if (data.confidence >= 80) confidenceFill.classList.add("high");
    else if (data.confidence < 60) confidenceFill.classList.add("low");

    probabilityValue.textContent = data.probability;
    statusValue.textContent = isMask ? "Compliant" : "Not Compliant";
    statusValue.style.color = isMask ? "var(--success)" : "var(--danger)";
  }

  function resetResults() {
    resultEmpty.hidden = false;
    resultContent.hidden = true;
    confidenceFill.style.width = "0%";
  }

  function showToast(message, type = "") {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    toastContainer.appendChild(toast);
    setTimeout(() => toast.remove(), 4500);
  }

  checkHealth();
})();
