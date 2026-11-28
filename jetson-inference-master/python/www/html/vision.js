(() => {
  "use strict";

  const TFJS_URL = "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js";
  const COCO_URL = "https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js";
  const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
  const CAPTION_MODEL = "Xenova/vit-gpt2-image-captioning";
  const INFERENCE_INTERVAL_MS = 300;
  const CAPTION_INTERVAL_MS = 3500;
  const MIN_CONFIDENCE = 0.4;

  const elements = {
    shell: document.querySelector(".app-shell"),
    intro: document.getElementById("intro"),
    startView: document.getElementById("start-view"),
    analysisView: document.getElementById("analysis-view"),
    dropZone: document.getElementById("drop-zone"),
    mediaInput: document.getElementById("media-input"),
    chooseFile: document.getElementById("choose-file"),
    startCamera: document.getElementById("start-camera"),
    stopCamera: document.getElementById("stop-camera"),
    changeMedia: document.getElementById("change-media"),
    retryModel: document.getElementById("retry-model"),
    modelIndicator: document.getElementById("model-indicator"),
    modelStatus: document.getElementById("model-status"),
    runState: document.getElementById("run-state"),
    runStateText: document.getElementById("run-state-text"),
    mediaKindLabel: document.getElementById("media-kind-label"),
    mediaName: document.getElementById("media-name"),
    mediaDimensions: document.getElementById("media-dimensions"),
    image: document.getElementById("image-preview"),
    video: document.getElementById("video-preview"),
    canvas: document.getElementById("detection-overlay"),
    stage: document.getElementById("preview-stage"),
    placeholder: document.getElementById("stage-placeholder"),
    frameStatus: document.getElementById("frame-status"),
    detectionCount: document.getElementById("detection-count"),
    detectionList: document.getElementById("detection-list"),
    resultsCaption: document.getElementById("results-caption"),
    sceneDescription: document.getElementById("scene-description"),
    captionLimit: document.getElementById("caption-limit"),
    captionStatus: document.getElementById("caption-status"),
    captionLoader: document.getElementById("caption-loader"),
    speakDescription: document.getElementById("speak-description"),
    narrateToggle: document.getElementById("narrate-toggle"),
    retryCaption: document.getElementById("retry-caption"),
    inferenceTime: document.getElementById("inference-time"),
    analysisMessage: document.getElementById("analysis-message"),
    messageText: document.getElementById("message-text"),
    startMessage: document.getElementById("start-message"),
    startMessageText: document.getElementById("start-message-text")
  };

  let model = null;
  let modelPromise = null;
  let captionModel = null;
  let captionModelPromise = null;
  let captionBusy = false;
  let captionFailureGeneration = null;
  let lastCaptionAt = 0;
  let lastSpokenCaption = "";
  let liveNarration = false;
  let sourceKind = null;
  let objectUrl = null;
  let cameraStream = null;
  let frameHandle = null;
  let lastInferenceAt = 0;
  let isDetecting = false;
  let generation = 0;
  let lastDetections = [];
  let lastFrameSize = null;

  function setModelState(state, label) {
    elements.modelIndicator.classList.remove("is-loading", "is-ready", "is-error");
    if (state) elements.modelIndicator.classList.add(`is-${state}`);
    elements.modelStatus.textContent = label;
  }

  function setRunState(state, label) {
    elements.runState.classList.remove("is-live", "is-loading", "is-error");
    if (state) elements.runState.classList.add(`is-${state}`);
    elements.runStateText.textContent = label;
  }

  function showAnalysis() {
    elements.shell.classList.add("has-analysis");
    elements.startView.hidden = true;
    elements.analysisView.hidden = false;
    elements.analysisMessage.hidden = true;
    elements.retryModel.hidden = true;
    elements.startMessage.hidden = true;
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function showAnalysisMessage(message, retry = false) {
    elements.messageText.textContent = message;
    elements.analysisMessage.hidden = false;
    elements.retryModel.hidden = !retry;
    setRunState("is-error", "NEEDS ATTENTION");
  }

  function showStartMessage(message) {
    elements.startMessageText.textContent = message;
    elements.startMessage.hidden = false;
    elements.startMessage.focus?.();
  }

  function clearCanvas() {
    const context = elements.canvas.getContext("2d");
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, elements.canvas.width, elements.canvas.height);
    lastDetections = [];
  }

  function speakDescription(text = elements.sceneDescription.textContent) {
    const sentence = String(text || "").trim();
    if (!sentence || !("speechSynthesis" in window) || !("SpeechSynthesisUtterance" in window)) {
      setCaptionStatus("Speech output is not available in this browser.");
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(sentence);
    utterance.lang = document.documentElement.lang || "en-US";
    utterance.rate = 1;
    window.speechSynthesis.speak(utterance);
  }

  function setCaptionStatus(message, loading = false) {
    elements.captionStatus.textContent = message;
    elements.captionLoader.hidden = !loading;
  }

  async function ensureCaptionModel() {
    if (captionModel) return captionModel;
    if (captionModelPromise) return captionModelPromise;

    captionModelPromise = (async () => {
      setCaptionStatus("Loading the scene caption model. The first download may take a few minutes.", true);
      const { pipeline } = await import(TRANSFORMERS_URL);
      const options = { dtype: "q8", progress_callback: (progress) => {
        if (progress && progress.status === "progress" && Number.isFinite(progress.progress)) {
          setCaptionStatus(`Downloading caption model: ${Math.round(progress.progress)}%.`, true);
        }
      } };
      if (navigator.gpu) {
        try {
          captionModel = await pipeline("image-to-text", CAPTION_MODEL, { ...options, device: "webgpu" });
        } catch (error) {
          console.warn("WebGPU caption model unavailable; retrying with WebAssembly.", error);
          setCaptionStatus("GPU inference is unavailable; starting the compatible CPU model.", true);
          captionModel = await pipeline("image-to-text", CAPTION_MODEL, { ...options, device: "wasm" });
        }
      } else {
        captionModel = await pipeline("image-to-text", CAPTION_MODEL, { ...options, device: "wasm" });
      }
      return captionModel;
    })().catch((error) => {
      captionModelPromise = null;
      throw error;
    });
    return captionModelPromise;
  }

  async function captionCurrentFrame(media, token) {
    if (captionBusy || !sourceKind || token !== generation || captionFailureGeneration === token) return;
    const now = performance.now();
    if (sourceKind !== "image" && now - lastCaptionAt < CAPTION_INTERVAL_MS) return;
    captionBusy = true;
    lastCaptionAt = now;
    setCaptionStatus("Reading a frame and preparing its scene description…", true);
    try {
      const captioner = await ensureCaptionModel();
      if (token !== generation) return;
      const size = getMediaSize();
      if (!size.width || !size.height) return;
      const scale = Math.min(1, 960 / Math.max(size.width, size.height));
      const frame = document.createElement("canvas");
      frame.width = Math.max(1, Math.round(size.width * scale));
      frame.height = Math.max(1, Math.round(size.height * scale));
      frame.getContext("2d", { alpha: false }).drawImage(media, 0, 0, frame.width, frame.height);
      const result = await captioner(frame, { max_new_tokens: 48 });
      if (token !== generation) return;
      const caption = Array.isArray(result) ? result[0]?.generated_text : result?.generated_text;
      if (!caption || !String(caption).trim()) throw new Error("The caption model returned an empty description.");
      const cleanCaption = String(caption).trim();
      elements.sceneDescription.textContent = cleanCaption;
      elements.speakDescription.disabled = false;
      elements.retryCaption.hidden = true;
      setCaptionStatus(sourceKind === "image"
        ? "Still image caption ready. It may be wrong."
        : "Sampled frame caption ready. It may be wrong.");
      if (liveNarration && cleanCaption !== lastSpokenCaption) {
        lastSpokenCaption = cleanCaption;
        speakDescription(cleanCaption);
      }
    } catch (error) {
      if (token !== generation) return;
      console.error("Scene captioning failed:", error);
      setCaptionStatus("Scene description could not load. Check your connection to jsDelivr and Hugging Face, then select the media again.");
      captionFailureGeneration = token;
      elements.retryCaption.hidden = false;
    } finally {
      captionBusy = false;
      if (token !== generation && sourceKind) {
        const activeMedia = sourceKind === "image" ? elements.image : elements.video;
        window.setTimeout(() => captionCurrentFrame(activeMedia, generation), 0);
      }
    }
  }

  function cancelFrameLoop() {
    if (frameHandle !== null) {
      cancelAnimationFrame(frameHandle);
      frameHandle = null;
    }
  }

  function releaseCurrentSource() {
    generation += 1;
    cancelFrameLoop();
    isDetecting = false;
    lastInferenceAt = 0;
    lastCaptionAt = 0;
    captionFailureGeneration = null;
    liveNarration = false;
    lastSpokenCaption = "";
    elements.narrateToggle.hidden = true;
    elements.narrateToggle.setAttribute("aria-pressed", "false");
    elements.narrateToggle.textContent = "Turn on live narration";
    elements.speakDescription.disabled = true;
    elements.retryCaption.hidden = true;
    elements.sceneDescription.textContent = "Choose an image or video to describe the scene.";
    elements.captionLimit.hidden = true;
    setCaptionStatus("The caption model loads the first time you analyze media.");
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    clearCanvas();

    if (cameraStream) {
      cameraStream.getTracks().forEach((track) => track.stop());
      cameraStream = null;
    }
    elements.video.pause();
    elements.video.srcObject = null;
    elements.video.removeAttribute("src");
    elements.video.load();
    elements.image.removeAttribute("src");
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
    elements.image.hidden = true;
    elements.video.hidden = true;
    elements.stopCamera.hidden = true;
    elements.placeholder.hidden = false;
    sourceKind = null;
    lastFrameSize = null;
  }

  function getMediaSize() {
    if (sourceKind === "image") return { width: elements.image.naturalWidth, height: elements.image.naturalHeight };
    if (sourceKind === "video" || sourceKind === "camera") return { width: elements.video.videoWidth, height: elements.video.videoHeight };
    return { width: 0, height: 0 };
  }

  function updateMediaSize() {
    const size = getMediaSize();
    if (!size.width || !size.height) return;
    lastFrameSize = size;
    elements.mediaDimensions.textContent = `${size.width} × ${size.height}`;
    elements.frameStatus.textContent = `${size.width} × ${size.height} / FRAME`;
  }

  function drawDetections(detections = lastDetections) {
    const rect = elements.stage.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const ratio = window.devicePixelRatio || 1;
    const pixelWidth = Math.round(rect.width * ratio);
    const pixelHeight = Math.round(rect.height * ratio);
    if (elements.canvas.width !== pixelWidth || elements.canvas.height !== pixelHeight) {
      elements.canvas.width = pixelWidth;
      elements.canvas.height = pixelHeight;
    }
    const context = elements.canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, rect.width, rect.height);
    if (!lastFrameSize || !lastFrameSize.width || !lastFrameSize.height) return;

    const scale = Math.min(rect.width / lastFrameSize.width, rect.height / lastFrameSize.height);
    const offsetX = (rect.width - lastFrameSize.width * scale) / 2;
    const offsetY = (rect.height - lastFrameSize.height * scale) / 2;
    const fontSize = Math.max(11, Math.min(14, rect.width * 0.012));
    context.font = `600 ${fontSize}px "IBM Plex Mono", Consolas, monospace`;
    context.textBaseline = "middle";

    detections.forEach((prediction, index) => {
      const [x, y, width, height] = prediction.bbox;
      const boxX = offsetX + x * scale;
      const boxY = offsetY + y * scale;
      const boxWidth = width * scale;
      const boxHeight = height * scale;
      const color = index % 2 === 0 ? "#c8ff4d" : "#55d9e8";
      const label = `${prediction.class.toUpperCase()}  ${Math.round(prediction.score * 100)}%`;
      const labelWidth = context.measureText(label).width + 14;
      const labelY = Math.max(offsetY, boxY - 23);
      context.strokeStyle = color;
      context.lineWidth = 2;
      context.shadowColor = color;
      context.shadowBlur = 9;
      context.strokeRect(boxX, boxY, boxWidth, boxHeight);
      context.shadowBlur = 0;
      context.fillStyle = color;
      context.fillRect(boxX, labelY, labelWidth, 21);
      context.fillStyle = "#071019";
      context.fillText(label, boxX + 7, labelY + 10.5);
    });
  }

  function renderDetections(predictions, elapsed) {
    lastDetections = predictions;
    elements.detectionCount.textContent = String(predictions.length);
    elements.inferenceTime.textContent = `${Math.round(elapsed)} MS`;
    elements.detectionList.replaceChildren();

    if (!predictions.length) {
      elements.resultsCaption.textContent = "No objects above 40% confidence in this frame.";
      const item = document.createElement("li");
      item.className = "empty-result";
      item.innerHTML = '<span class="empty-result-mark">✓</span><span>Clear frame. Nothing matched the confidence threshold.</span>';
      elements.detectionList.append(item);
    } else {
      elements.resultsCaption.textContent = `${predictions.length} object${predictions.length === 1 ? "" : "s"} in the current frame.`;
      predictions.forEach((prediction) => {
        const row = document.createElement("li");
        row.className = "detection-row";
        const label = document.createElement("span");
        label.className = "detection-label";
        label.textContent = prediction.class;
        const confidence = document.createElement("span");
        confidence.className = "detection-confidence";
        confidence.textContent = `${Math.round(prediction.score * 100)}%`;
        const track = document.createElement("span");
        track.className = "confidence-track";
        const fill = document.createElement("span");
        fill.className = "confidence-fill";
        fill.style.width = `${Math.max(0, Math.min(100, prediction.score * 100))}%`;
        track.append(fill);
        row.append(label, confidence, track);
        elements.detectionList.append(row);
      });
    }
    drawDetections(predictions);
    elements.placeholder.hidden = true;
    setRunState("is-live", sourceKind === "video" || sourceKind === "camera" ? "LIVE ANALYSIS" : "ANALYSIS READY");
    elements.frameStatus.textContent = sourceKind === "image" ? "IMAGE / ANALYZED" : "FRAME / ANALYZED";
  }

  function reportInferenceFailure(error, token) {
    if (token !== generation) return;
    console.error("Object detection failed:", error);
    cancelFrameLoop();
    showAnalysisMessage("The model could not analyze this frame. Check that the CDN and model files are reachable, then try again.", true);
      setModelState("error", "DETECTOR ERROR");
  }

  function videoPlaybackError(video) {
    const code = video.error && video.error.code;
    if (code === MediaError.MEDIA_ERR_SRC_NOT_SUPPORTED) {
      return "This browser cannot decode this video’s codec. MP4 and MOV are containers, not codecs; OpenCV mp4v is often unsupported. Re-export as H.264/AVC MP4 (yuv420p), or use a WebM codec supported by this browser.";
    }
    if (code === MediaError.MEDIA_ERR_DECODE) {
      return "The browser started this video but could not decode its frames. Try re-exporting as H.264/AVC MP4 (yuv420p) or another browser-supported codec.";
    }
    if (code === MediaError.MEDIA_ERR_NETWORK) {
      return "The video could not be read completely. Check that the file is intact, then select it again.";
    }
    return "This video could not be opened. Check that it is intact and encoded with a codec supported by this browser.";
  }

  async function ensureModel() {
    if (model) return model;
    if (modelPromise) return modelPromise;

    modelPromise = (async () => {
      setModelState("loading", "LOADING DETECTOR");
      setRunState("is-loading", "LOADING MODEL");
      await loadScript(TFJS_URL, () => Boolean(window.tf));
      await loadScript(COCO_URL, () => Boolean(window.cocoSsd));
      if (!window.tf || !window.cocoSsd) throw new Error("The TensorFlow.js model libraries did not initialize.");
      model = await window.cocoSsd.load({ base: "mobilenet_v2" });
      setModelState("ready", "DETECTOR READY");
      return model;
    })().catch((error) => {
      modelPromise = null;
      setModelState("error", "DETECTOR UNAVAILABLE");
      throw error;
    });
    return modelPromise;
  }

  function loadScript(src, isReady) {
    if (isReady()) return Promise.resolve();
    const existing = document.querySelector(`script[data-vision-src="${src}"]`);
    if (existing) existing.remove();

    return new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = src;
      script.async = true;
      script.dataset.visionSrc = src;
      const timer = window.setTimeout(() => {
        script.remove();
        reject(new Error("Timed out while downloading a model library."));
      }, 30000);
      script.onload = () => {
        window.clearTimeout(timer);
        if (isReady()) resolve();
        else reject(new Error("A model library loaded but did not expose its API."));
      };
      script.onerror = () => {
        window.clearTimeout(timer);
        script.remove();
        reject(new Error("A model library could not be downloaded."));
      };
      document.head.append(script);
    });
  }

  async function analyzeCurrentFrame(token = generation) {
    if (isDetecting || !sourceKind || token !== generation) return;
    const media = sourceKind === "image" ? elements.image : elements.video;
    if (!media || (sourceKind !== "image" && media.readyState < HTMLMediaElement.HAVE_CURRENT_DATA)) return;
    isDetecting = true;
    try {
      void captionCurrentFrame(media, token);
      const detector = await ensureModel();
      if (token !== generation) return;
      const started = performance.now();
      const results = await detector.detect(media, 20, MIN_CONFIDENCE);
      if (token !== generation) return;
      updateMediaSize();
      renderDetections(results, performance.now() - started);
    } catch (error) {
      reportInferenceFailure(error, token);
    } finally {
      isDetecting = false;
    }
  }

  function runVideoLoop(token) {
    cancelFrameLoop();
    const tick = (time) => {
      if (token !== generation || (sourceKind !== "video" && sourceKind !== "camera")) return;
      if (elements.video.paused || elements.video.ended) {
        frameHandle = null;
        return;
      }
      frameHandle = requestAnimationFrame(tick);
      if (isDetecting || time - lastInferenceAt < INFERENCE_INTERVAL_MS) return;
      lastInferenceAt = time;
      analyzeCurrentFrame(token);
    };
    frameHandle = requestAnimationFrame(tick);
  }

  function kindForFile(file) {
    const type = (file.type || "").toLowerCase();
    const name = file.name.toLowerCase();
    if (type.startsWith("image/") || /\.(jpe?g|png|webp)$/.test(name)) {
      if (/image\/(jpeg|png|webp)/.test(type) || /\.(jpe?g|png|webp)$/.test(name)) return "image";
    }
    if (type.startsWith("video/") || /\.(mp4|webm|mov)$/.test(name)) {
      if (/video\/(mp4|webm|quicktime)/.test(type) || /\.(mp4|webm|mov)$/.test(name)) return "video";
    }
    return null;
  }

  function beginMedia(kind, name) {
    releaseCurrentSource();
    sourceKind = kind;
    showAnalysis();
    elements.mediaKindLabel.textContent = kind === "image" ? "IMAGE" : kind === "video" ? "VIDEO" : "WEBCAM";
    elements.mediaName.textContent = name;
    elements.mediaDimensions.textContent = "READING FRAME…";
    elements.frameStatus.textContent = "WAITING FOR FRAME";
    elements.detectionCount.textContent = "0";
    elements.inferenceTime.textContent = "— MS";
    elements.resultsCaption.textContent = "Preparing the local detection model.";
    elements.sceneDescription.textContent = "Preparing an AI description of the scene…";
    elements.captionLimit.hidden = kind === "image";
    elements.speakDescription.disabled = true;
    elements.narrateToggle.hidden = kind === "image";
    setCaptionStatus(kind === "image"
      ? "The caption model runs in your browser. Its first download may be large."
      : "The caption model runs in your browser; video captions use sampled frames, not continuous action recognition.");
    elements.detectionList.innerHTML = '<li class="empty-result"><span class="empty-result-mark">…</span><span>Loading COCO-SSD in your browser.</span></li>';
    elements.placeholder.hidden = false;
    elements.analysisMessage.hidden = true;
    elements.retryModel.hidden = true;
    setRunState("is-loading", "PREPARING");
    return generation;
  }

  function handleFile(file) {
    if (!file) return;
    const kind = kindForFile(file);
    if (!kind) {
      const message = "That file type is not supported. Choose a JPG, PNG, WEBP, MP4, WEBM, or MOV file.";
      if (elements.analysisView.hidden) showStartMessage(message);
      else showAnalysisMessage(message);
      return;
    }
    const token = beginMedia(kind, file.name);
    objectUrl = URL.createObjectURL(file);
    if (kind === "image") {
      elements.image.hidden = false;
      elements.image.onload = () => {
        if (token !== generation) return;
        updateMediaSize();
        elements.placeholder.hidden = true;
        analyzeCurrentFrame(token);
      };
      elements.image.onerror = () => {
        if (token !== generation) return;
        showAnalysisMessage("This image could not be opened by the browser. Try a different supported image file.");
        elements.placeholder.hidden = false;
      };
      elements.image.src = objectUrl;
    } else {
      elements.video.hidden = false;
      elements.video.controls = true;
      elements.video.loop = true;
      elements.video.onloadedmetadata = () => {
        if (token !== generation) return;
        elements.analysisMessage.hidden = true;
        elements.retryModel.hidden = true;
        updateMediaSize();
        elements.placeholder.hidden = true;
        elements.video.play().then(() => runVideoLoop(token)).catch(() => {
          setRunState("", "PAUSED");
          showAnalysisMessage("Press play on the video controls to begin frame analysis.");
        });
        analyzeCurrentFrame(token);
      };
      elements.video.onerror = () => {
        if (token !== generation) return;
        showAnalysisMessage(videoPlaybackError(elements.video));
      };
      elements.video.src = objectUrl;
      elements.video.load();
    }
  }

  function cameraErrorMessage(error) {
    if (error && (error.name === "NotAllowedError" || error.name === "PermissionDeniedError")) {
      return "Camera permission was denied. Allow camera access in your browser settings, then try again.";
    }
    if (error && (error.name === "NotFoundError" || error.name === "DevicesNotFoundError")) {
      return "No camera was found. Connect a webcam or choose a media file instead.";
    }
    if (error && error.name === "NotReadableError") {
      return "The camera is already in use by another application. Close that app and try again.";
    }
    if (error && (error.name === "SecurityError" || error.name === "TypeError")) {
      return "Camera access requires localhost or a secure HTTPS page. Open this demo on localhost, or use HTTPS.";
    }
    return "The browser could not start the camera. Check browser permissions and camera availability.";
  }

  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showStartMessage("This browser does not support camera capture. Use localhost or HTTPS with a recent browser.");
      return;
    }
    elements.startCamera.disabled = true;
    elements.startCamera.textContent = "Requesting camera…";
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: "environment" } } });
      const token = beginMedia("camera", "LIVE CAMERA");
      cameraStream = stream;
      elements.video.hidden = false;
      elements.video.controls = false;
      elements.video.loop = false;
      elements.video.srcObject = stream;
      elements.stopCamera.hidden = false;
      elements.video.onloadedmetadata = () => {
        if (token !== generation) return;
        updateMediaSize();
        elements.placeholder.hidden = true;
        elements.video.play().then(() => runVideoLoop(token)).catch((error) => {
          showAnalysisMessage(cameraErrorMessage(error));
        });
        analyzeCurrentFrame(token);
      };
    } catch (error) {
      if (cameraStream) {
        cameraStream.getTracks().forEach((track) => track.stop());
        cameraStream = null;
      }
      showStartMessage(cameraErrorMessage(error));
    } finally {
      elements.startCamera.disabled = false;
      elements.startCamera.innerHTML = '<span class="camera-button-icon" aria-hidden="true"></span> Start webcam';
    }
  }

  function stopCamera() {
    if (sourceKind !== "camera") return;
    releaseCurrentSource();
    elements.analysisView.hidden = true;
    elements.shell.classList.remove("has-analysis");
    elements.startView.hidden = false;
    elements.analysisMessage.hidden = true;
    setRunState("", "PREPARING");
    setModelState(model ? "ready" : "", model ? "DETECTOR READY" : "MODEL IDLE");
  }

  elements.chooseFile.addEventListener("click", (event) => {
    event.stopPropagation();
    elements.mediaInput.click();
  });
  elements.dropZone.addEventListener("click", (event) => {
    if (!event.target.closest("button")) elements.mediaInput.click();
  });
  elements.dropZone.addEventListener("keydown", (event) => {
    if (event.target !== elements.dropZone) return;
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      elements.mediaInput.click();
    }
  });
  elements.mediaInput.addEventListener("change", (event) => {
    handleFile(event.target.files && event.target.files[0]);
    event.target.value = "";
  });

  ["dragenter", "dragover"].forEach((eventName) => {
    elements.dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      elements.dropZone.classList.add("is-dragging");
    });
  });
  ["dragleave", "drop"].forEach((eventName) => {
    elements.dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      elements.dropZone.classList.remove("is-dragging");
    });
  });
  elements.dropZone.addEventListener("drop", (event) => {
    const file = event.dataTransfer && event.dataTransfer.files[0];
    handleFile(file);
  });

  elements.startCamera.addEventListener("click", startCamera);
  elements.stopCamera.addEventListener("click", stopCamera);
  elements.changeMedia.addEventListener("click", () => elements.mediaInput.click());
  elements.retryModel.addEventListener("click", () => {
    model = null;
    modelPromise = null;
    elements.analysisMessage.hidden = true;
    setModelState("", "MODEL IDLE");
    if (sourceKind === "video" || sourceKind === "camera") {
      lastInferenceAt = 0;
      runVideoLoop(generation);
    } else {
      analyzeCurrentFrame(generation);
    }
  });
  elements.speakDescription.addEventListener("click", () => speakDescription());
  elements.retryCaption.addEventListener("click", () => {
    captionModel = null;
    captionModelPromise = null;
    captionFailureGeneration = null;
    elements.retryCaption.hidden = true;
    lastCaptionAt = 0;
    const media = sourceKind === "image" ? elements.image : elements.video;
    void captionCurrentFrame(media, generation);
  });
  elements.narrateToggle.addEventListener("click", () => {
    liveNarration = !liveNarration;
    elements.narrateToggle.setAttribute("aria-pressed", String(liveNarration));
    elements.narrateToggle.textContent = liveNarration ? "Turn off live narration" : "Turn on live narration";
    if (!liveNarration && "speechSynthesis" in window) window.speechSynthesis.cancel();
    if (liveNarration && elements.sceneDescription.textContent && !elements.speakDescription.disabled) {
      lastSpokenCaption = elements.sceneDescription.textContent;
      speakDescription();
    }
  });
  elements.video.addEventListener("play", () => {
    if (sourceKind === "video" || sourceKind === "camera") runVideoLoop(generation);
  });
  elements.video.addEventListener("pause", () => {
    if (sourceKind === "video" && elements.video.paused) cancelFrameLoop();
  });
  elements.video.addEventListener("seeked", () => analyzeCurrentFrame(generation));
  window.addEventListener("resize", () => drawDetections());
  window.addEventListener("beforeunload", releaseCurrentSource);
})();
