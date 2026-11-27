const video = document.getElementById("video");
const canvas = document.getElementById("c1");
const context = canvas.getContext("2d");
const statusPill = document.getElementById("statusPill");
const statusText = document.getElementById("statusText");
const stageMessage = document.getElementById("stageMessage");
const toggleButton = document.getElementById("toggleDetection");
const toggleLabel = document.getElementById("toggleLabel");
const retryCameraButton = document.getElementById("retryCamera");
const fpsInput = document.getElementById("fps");
const fpsValue = document.getElementById("fpsValue");
const confidenceInput = document.getElementById("confidence");
const confidenceValue = document.getElementById("confidenceValue");
const objectCount = document.getElementById("objectCount");
const modelReadyIndicator = document.querySelector(".model-ready");
const liveBadge = document.getElementById("liveBadge");
const modelName = document.getElementById("modelName");
const modelDescription = document.getElementById("modelDescription");

const TARGET_CLASSES = ["Mobile phone", "Bottle", "Book", "Watch"];
const MODEL_INPUT_SIZE = 640;
let objectDetector;
let onnxSession;
let detectorMode = "";
let modelOutputClassCount = TARGET_CLASSES.length;
let modelTargetClassIds = [0, 1, 2, 3];
let modelFineTuned = false;
let cameraStream;
let cameraReady = false;
let cameraStarting = false;
let cameraError = "";
let modelReady = false;
let modelLoading = true;
let modelError = "";
let detectionError = "";
let modelNotice = "";
let detectionEnabled = false;
let inferenceInProgress = false;
let lastInferenceAt = 0;
let rawResults = [];
let latestResults = [];

function setStatus(message, state) {
  statusText.textContent = message;
  statusPill.dataset.state = state;
  stageMessage.dataset.state = state;
  stageMessage.querySelector("p").textContent = message;
  stageMessage.hidden = cameraReady;
}

function updateModelCard(name, description) {
  modelName.textContent = name;
  modelDescription.textContent = description;
}

function updateStatus() {
  toggleButton.disabled = !(cameraReady && modelReady) || Boolean(modelError);
  toggleButton.classList.toggle("is-active", detectionEnabled);
  toggleLabel.textContent = detectionEnabled ? "Stop detection" : "Start detection";
  retryCameraButton.hidden = cameraReady || cameraStarting || !cameraError;
  modelReadyIndicator.dataset.ready = String(modelReady);
  liveBadge.hidden = !cameraReady;

  if (modelError) {
    setStatus(modelError, "error");
  } else if (detectionError) {
    setStatus(detectionError, "error");
  } else if (cameraError) {
    setStatus(cameraError, "error");
  } else if (!cameraReady) {
    setStatus(cameraStarting ? "Requesting camera access..." : "Waiting for camera access...", "loading");
  } else if (modelLoading || !modelReady) {
    setStatus("Loading detection model...", "loading");
  } else if (detectionEnabled) {
    setStatus("Detection is running", "live");
  } else {
    setStatus("Ready to detect objects", "ready");
  }
}

function cameraErrorMessage(error) {
  if (error.name === "NotAllowedError" || error.name === "PermissionDeniedError") {
    return "Camera access was denied. Allow camera permission and try again.";
  }
  if (error.name === "NotFoundError" || error.name === "DevicesNotFoundError") {
    return "No camera was found. Connect a camera and try again.";
  }
  if (error.name === "NotReadableError" || error.name === "TrackStartError") {
    return "The camera is already in use by another application.";
  }
  return "Could not start the camera. Check browser permissions and try again.";
}

function startCamera() {
  if (cameraReady || cameraStarting) {
    return;
  }

  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
    cameraError = "Camera access requires localhost or a secure HTTPS connection.";
    updateStatus();
    return;
  }

  cameraError = "";
  cameraStarting = true;
  updateStatus();

  navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: { ideal: "environment" } }
  }).then(function (stream) {
    video.srcObject = stream;
    return video.play().then(function () {
      return stream;
    }).catch(function (error) {
      stream.getTracks().forEach(function (track) {
        track.stop();
      });
      video.srcObject = null;
      throw error;
    });
  }).then(function (stream) {
    cameraStream = stream;
    cameraReady = true;
    cameraStarting = false;
    updateStatus();
    requestAnimationFrame(renderFrame);
  }).catch(function (error) {
    cameraStarting = false;
    cameraError = cameraErrorMessage(error);
    updateStatus();
  });
}

function updateObjectCount(count) {
  objectCount.textContent = count + (count === 1 ? " object detected" : " objects detected");
}

function drawDetections() {
  const scale = canvas.width / 640;
  context.lineWidth = Math.max(2, 2 * scale);
  context.font = "600 " + Math.max(12, 13 * scale) + "px system-ui, sans-serif";
  context.textBaseline = "top";

  latestResults.forEach(function (item) {
    const label = item.label + "  " + Math.round(item.confidence * 100) + "%";
    const textWidth = context.measureText(label).width;
    const labelHeight = Math.max(22, 24 * scale);
    const labelTop = Math.max(0, item.y - labelHeight);

    context.strokeStyle = "#9af2d1";
    context.fillStyle = "rgba(154, 242, 209, 0.08)";
    context.fillRect(item.x, item.y, item.width, item.height);
    context.strokeRect(item.x, item.y, item.width, item.height);
    context.fillStyle = "#9af2d1";
    context.fillRect(item.x, labelTop, textWidth + 16 * scale, labelHeight);
    context.fillStyle = "#0b1020";
    context.fillText(label, item.x + 8 * scale, labelTop + 4 * scale);
  });
}

function applyConfidenceFilter(results) {
  rawResults = results;
  const threshold = Number(confidenceInput.value) / 100;
  latestResults = rawResults.filter(function (item) {
    return item.confidence >= threshold;
  });
  updateObjectCount(latestResults.length);
}

function handleDetection(error, results) {
  inferenceInProgress = false;

  if (!detectionEnabled) {
    return;
  }

  if (error) {
    detectionEnabled = false;
    detectionError = "Detection failed. Try starting detection again.";
    console.error("Object detection failed:", error);
    updateStatus();
    return;
  }

  let detections = Array.isArray(results) ? results : [];
  if (detectorMode === "coco") {
    const fallbackLabels = {
      "cell phone": "Mobile phone",
      bottle: "Bottle",
      book: "Book"
    };
    detections = detections.reduce(function (matched, item) {
      const label = fallbackLabels[item.label.toLowerCase()];
      if (label) {
        matched.push(Object.assign({}, item, { label: label }));
      }
      return matched;
    }, []);
  }
  applyConfidenceFilter(detections);
}

function renderFrame() {
  if (!cameraReady || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
    if (cameraReady) {
      requestAnimationFrame(renderFrame);
    }
    return;
  }

  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }

  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  drawDetections();

  const now = performance.now();
  const interval = 1000 / Number(fpsInput.value);
  if (detectionEnabled && modelReady && !inferenceInProgress && now - lastInferenceAt >= interval) {
    inferenceInProgress = true;
    lastInferenceAt = now;
    if (detectorMode === "onnx") {
      runOnnxDetection(canvas)
        .then(function (results) {
          handleDetection(null, results);
        })
        .catch(function (error) {
          handleDetection(error);
        });
    } else {
      try {
        objectDetector.detect(canvas, handleDetection);
      } catch (error) {
        handleDetection(error);
      }
    }
  }

  requestAnimationFrame(renderFrame);
}

function boxIntersectionOverUnion(first, second) {
  const left = Math.max(first.x, second.x);
  const top = Math.max(first.y, second.y);
  const right = Math.min(first.x + first.width, second.x + second.width);
  const bottom = Math.min(first.y + first.height, second.y + second.height);
  const intersection = Math.max(0, right - left) * Math.max(0, bottom - top);
  const union = first.width * first.height + second.width * second.height - intersection;
  return union > 0 ? intersection / union : 0;
}

function preprocessImage(source) {
  const scale = Math.min(
    MODEL_INPUT_SIZE / source.width,
    MODEL_INPUT_SIZE / source.height
  );
  const width = Math.round(source.width * scale);
  const height = Math.round(source.height * scale);
  const left = Math.floor((MODEL_INPUT_SIZE - width) / 2);
  const top = Math.floor((MODEL_INPUT_SIZE - height) / 2);
  const inputCanvas = document.createElement("canvas");
  inputCanvas.width = MODEL_INPUT_SIZE;
  inputCanvas.height = MODEL_INPUT_SIZE;

  const inputContext = inputCanvas.getContext("2d", { willReadFrequently: true });
  inputContext.fillStyle = "rgb(114, 114, 114)";
  inputContext.fillRect(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
  inputContext.drawImage(source, left, top, width, height);

  const pixels = inputContext.getImageData(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE).data;
  const planeSize = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE;
  const tensorData = new Float32Array(planeSize * 3);
  for (let pixel = 0; pixel < planeSize; pixel++) {
    tensorData[pixel] = pixels[pixel * 4] / 255;
    tensorData[planeSize + pixel] = pixels[pixel * 4 + 1] / 255;
    tensorData[planeSize * 2 + pixel] = pixels[pixel * 4 + 2] / 255;
  }

  return {
    tensor: new window.ort.Tensor(
      "float32",
      tensorData,
      [1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE]
    ),
    scale: scale,
    left: left,
    top: top
  };
}

function decodeOnnxOutput(output, transform, source) {
  const dimensions = output.dims;
  const values = output.data;
  const expectedAttributes = modelOutputClassCount + 4;
  if (dimensions.length !== 3 || dimensions[0] !== 1) {
    throw new Error("Unexpected output tensor shape: " + dimensions.join("x"));
  }

  const channelsFirst = dimensions[1] === expectedAttributes;
  const attributes = channelsFirst ? dimensions[1] : dimensions[2];
  const candidates = channelsFirst ? dimensions[2] : dimensions[1];
  if (attributes !== expectedAttributes) {
    throw new Error("The ONNX model does not have the expected four target classes.");
  }

  function value(candidate, attribute) {
    return channelsFirst
      ? values[attribute * candidates + candidate]
      : values[candidate * attributes + attribute];
  }

  const threshold = Number(confidenceInput.value) / 100;
  const detections = [];
  for (let candidate = 0; candidate < candidates; candidate++) {
    let confidence = 0;
    let classIndex = -1;
    for (let classId = 0; classId < TARGET_CLASSES.length; classId++) {
      const score = value(candidate, modelTargetClassIds[classId] + 4);
      if (score > confidence) {
        confidence = score;
        classIndex = classId;
      }
    }

    if (confidence < threshold || classIndex < 0) {
      continue;
    }

    const centerX = value(candidate, 0);
    const centerY = value(candidate, 1);
    const width = value(candidate, 2);
    const height = value(candidate, 3);
    const x = Math.max(0, (centerX - width / 2 - transform.left) / transform.scale);
    const y = Math.max(0, (centerY - height / 2 - transform.top) / transform.scale);
    const right = Math.min(source.width, (centerX + width / 2 - transform.left) / transform.scale);
    const bottom = Math.min(source.height, (centerY + height / 2 - transform.top) / transform.scale);
    if (right <= x || bottom <= y) {
      continue;
    }

    detections.push({
      label: TARGET_CLASSES[classIndex],
      confidence: confidence,
      x: x,
      y: y,
      width: right - x,
      height: bottom - y
    });
  }

  detections.sort(function (first, second) {
    return second.confidence - first.confidence;
  });

  const selected = [];
  detections.forEach(function (candidate) {
    const overlaps = selected.some(function (prior) {
      return prior.label === candidate.label && boxIntersectionOverUnion(prior, candidate) > 0.45;
    });
    if (!overlaps) {
      selected.push(candidate);
    }
  });
  return selected;
}

async function runOnnxDetection(source) {
  const prepared = preprocessImage(source);
  const feeds = {};
  feeds[onnxSession.inputNames[0]] = prepared.tensor;
  const outputs = await onnxSession.run(feeds);
  return decodeOnnxOutput(outputs[onnxSession.outputNames[0]], prepared, source);
}

async function loadFallbackModel() {
  if (!window.ml5 || typeof window.ml5.objectDetector !== "function") {
    throw new Error("Neither the trained detector nor the COCO-SSD fallback could be loaded.");
  }

  updateModelCard(
    "COCO-SSD fallback",
    modelNotice || "Phone · Bottle · Book only · Watch needs training"
  );
  objectDetector = window.ml5.objectDetector("cocossd", {}, function (error) {
    modelLoading = false;
    if (error) {
      modelError = "The object detection model could not be loaded. Refresh to try again.";
      console.error("COCO-SSD model failed to load:", error);
    } else {
      detectorMode = "coco";
      modelReady = true;
    }
    updateStatus();
  });
}

async function loadDetector() {
  try {
    const configResponse = await fetch("models/model-config.json");
    if (!configResponse.ok) {
      throw new Error("Could not read the detector configuration.");
    }

    const config = await configResponse.json();
    if (!config.ready) {
      modelNotice = "Run train_detector.py to build the four-class model";
      await loadFallbackModel();
      return;
    }

    if (!window.ort) {
      modelNotice = "ONNX Runtime Web unavailable · using fallback";
      await loadFallbackModel();
      return;
    }

    if (JSON.stringify(config.classes) !== JSON.stringify(TARGET_CLASSES)
      || !Number.isInteger(config.outputClassCount)
      || config.outputClassCount < 1
      || !Array.isArray(config.targetClassIds)
      || config.targetClassIds.length !== TARGET_CLASSES.length
      || config.targetClassIds.some(function (classId) {
        return !Number.isInteger(classId) || classId < 0 || classId >= config.outputClassCount;
      })) {
      throw new Error("The configured model classes do not match the app.");
    }

    modelOutputClassCount = config.outputClassCount;
    modelTargetClassIds = config.targetClassIds;
    modelFineTuned = config.fineTuned === true;
    onnxSession = await window.ort.InferenceSession.create(
      "models/" + config.model,
      { executionProviders: navigator.gpu ? ["webgpu", "wasm"] : ["wasm"] }
    );
    detectorMode = "onnx";
    modelLoading = false;
    modelReady = true;
    updateModelCard(
      modelFineTuned ? "Open Images · fine-tuned" : "Open Images V7 · pretrained",
      "Mobile phone · Bottle · Book · Watch"
    );
    updateStatus();
  } catch (error) {
    modelNotice = "Custom model unavailable · COCO-SSD fallback";
    console.error("Custom detector could not be loaded:", error);
    try {
      await loadFallbackModel();
    } catch (fallbackError) {
      modelLoading = false;
      modelError = fallbackError.message;
      console.error("No object detector could be loaded:", fallbackError);
      updateStatus();
    }
  }
}

toggleButton.addEventListener("click", function () {
  if (!cameraReady || !modelReady) {
    return;
  }

  detectionEnabled = !detectionEnabled;
  detectionError = "";
  rawResults = [];
  latestResults = [];
  updateObjectCount(0);
  updateStatus();
});

retryCameraButton.addEventListener("click", startCamera);

fpsInput.addEventListener("input", function () {
  fpsValue.value = fpsInput.value + " FPS";
  fpsValue.textContent = fpsValue.value;
});

confidenceInput.addEventListener("input", function () {
  confidenceValue.value = confidenceInput.value + "%";
  confidenceValue.textContent = confidenceValue.value;
  applyConfidenceFilter(rawResults);
});

window.addEventListener("beforeunload", function () {
  if (cameraStream) {
    cameraStream.getTracks().forEach(function (track) {
      track.stop();
    });
  }
});

fpsValue.value = fpsInput.value + " FPS";
fpsValue.textContent = fpsValue.value;
confidenceValue.value = confidenceInput.value + "%";
confidenceValue.textContent = confidenceValue.value;
updateStatus();
startCamera();
loadDetector();
