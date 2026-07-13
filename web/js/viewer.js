const VIEWER_DATA_ROOTS = ["../dataset/viewer_data", "sample_viewer_data"];
const COLUMNS = {
  x: 0,
  y: 1,
  timestamp: 2,
  relativeTimeMs: 3,
  state: 4,
  azimuth: 5,
  altitude: 6,
  pressure: 7,
  velocity: 8,
  xNorm: 9,
  yNorm: 10,
  velocityNorm: 11,
  pressureNorm: 12,
  azimuthNorm: 13,
  altitudeNorm: 14,
};

const state = {
  index: null,
  subject: null,
  taskViews: [],
  viewerDataRoot: "",
  playing: false,
  speed: 1,
  elapsedMs: 0,
  startedAt: 0,
  maxDurationMs: 0,
  animationFrame: 0,
};

const elements = {
  subjectSelect: document.querySelector("#subject-select"),
  metadataGrid: document.querySelector("#metadata-grid"),
  tasksGrid: document.querySelector("#tasks-grid"),
  status: document.querySelector("#status"),
  playButton: document.querySelector("#play-button"),
  pauseButton: document.querySelector("#pause-button"),
  resetButton: document.querySelector("#reset-button"),
  timeLabel: document.querySelector("#time-label"),
  timeline: document.querySelector("#timeline"),
  taskTemplate: document.querySelector("#task-template"),
};

document.addEventListener("DOMContentLoaded", init);

async function init() {
  bindControls();
  try {
    await loadIndex();
  } catch (error) {
    populateSubjectSelect([]);
    showError(error);
  }
}

function bindControls() {
  elements.subjectSelect.addEventListener("change", () => {
    const subjectId = elements.subjectSelect.value;
    if (subjectId) {
      loadSubject(subjectId).catch((error) => showError(error));
    }
  });

  elements.playButton.addEventListener("click", play);
  elements.pauseButton.addEventListener("click", pause);
  elements.resetButton.addEventListener("click", reset);

  document.querySelectorAll("input[name='speed']").forEach((input) => {
    input.addEventListener("change", () => {
      if (input.checked) {
        setSpeed(Number(input.value));
      }
    });
  });
}

async function loadIndex() {
  setStatus("Loading viewer index...");
  const loadedIndex = await fetchFirstViewerIndex();
  state.viewerDataRoot = loadedIndex.root;
  state.index = loadedIndex.payload;
  const subjects = state.index.subjects || [];
  populateSubjectSelect(subjects);
  if (subjects.length === 0) {
    setStatus(`Viewer index loaded, but it contains no subjects. ${viewerDataHelp()}`);
    return;
  }
  const sampleLabel = state.index.sample ? " sample" : "";
  setStatus(`Loaded ${state.index.subjects_count || subjects.length}${sampleLabel} subjects.`);
}

async function fetchFirstViewerIndex() {
  const errors = [];
  for (const root of VIEWER_DATA_ROOTS) {
    const indexPath = `${root}/index.json`;
    try {
      const response = await fetch(indexPath);
      if (!response.ok) {
        errors.push(`${indexPath}: ${response.status}`);
        continue;
      }
      return {
        root,
        payload: await response.json(),
      };
    } catch (error) {
      const message = error && error.message ? error.message : String(error);
      errors.push(`${indexPath}: ${message}`);
    }
  }
  throw new Error(`Could not load viewer index. Tried ${errors.join("; ")}`);
}

function populateSubjectSelect(subjects) {
  elements.subjectSelect.innerHTML = "";
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = "Select a subject";
  elements.subjectSelect.appendChild(placeholder);

  subjects.forEach((subject) => {
    const option = document.createElement("option");
    option.value = subject.subject_id;
    option.textContent = `${subject.subject_id} (${subject.disease || "unknown"})`;
    elements.subjectSelect.appendChild(option);
  });

  elements.subjectSelect.disabled = subjects.length === 0;
}

async function loadSubject(subjectId) {
  pause();
  resetPlaybackState();
  setStatus(`Loading subject ${subjectId}...`);

  const subjectEntry = state.index.subjects.find((item) => item.subject_id === subjectId);
  if (!subjectEntry) {
    throw new Error(`Subject ${subjectId} is not listed in index.json.`);
  }

  const response = await fetch(`${state.viewerDataRoot}/${subjectEntry.json_path}`);
  if (!response.ok) {
    throw new Error(`Could not load subject ${subjectId}: ${response.status}`);
  }

  state.subject = await response.json();
  renderMetadata(state.subject.subject);
  renderTasks(state.subject.tasks);
  drawAllTasks(0);
  setStatus(`Subject ${subjectId} ready.`);
}

function renderMetadata(subject) {
  const fields = [
    ["Subject", subject.subject_id],
    ["Disease", subject.disease],
    ["Sex", subject.sex],
    ["Age", subject.age],
    ["Dominant hand", subject.dominant_hand],
    ["PD status", subject.pd_status],
    ["UPDRS V", subject.updrs_v],
    ["LED", subject.led],
    ["Length of PD", subject.length_of_pd],
  ];

  elements.metadataGrid.innerHTML = "";
  fields.forEach(([label, value]) => {
    const wrapper = document.createElement("div");
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = label;
    detail.textContent = value === null || value === undefined || value === "" ? "N/A" : value;
    wrapper.append(term, detail);
    elements.metadataGrid.appendChild(wrapper);
  });
}

function renderTasks(tasks) {
  elements.tasksGrid.innerHTML = "";
  state.taskViews = [];
  state.maxDurationMs = 0;

  Object.values(tasks)
    .sort((left, right) => left.task_id - right.task_id)
    .forEach((task) => {
      if (!task.available) {
        return;
      }

      const fragment = elements.taskTemplate.content.cloneNode(true);
      const article = fragment.querySelector(".task-card");
      const title = fragment.querySelector("h2");
      const meta = fragment.querySelector(".task-meta");
      const canvas = fragment.querySelector(".task-canvas");
      const penCanvas = fragment.querySelector(".pen-canvas");

      title.textContent = `Task ${task.task_id}`;
      meta.textContent = `${task.point_count} points, ${(task.duration_ms / 1000).toFixed(2)}s`;
      elements.tasksGrid.appendChild(fragment);

      const taskView = createTaskView(task, article, canvas, penCanvas);
      state.taskViews.push(taskView);
      state.maxDurationMs = Math.max(state.maxDurationMs, task.duration_ms || 0);
    });

  elements.timeline.max = Math.max(state.maxDurationMs, 1);
}

function createTaskView(task, article, canvas, penCanvas) {
  const context = prepareCanvas(canvas);
  const penContext = prepareCanvas(penCanvas);
  return {
    task,
    article,
    canvas,
    context,
    penCanvas,
    penContext,
    drawnIndex: 0,
    currentIndex: 0,
  };
}

function prepareCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const cssWidth = rect.width || canvas.width;
  const cssHeight = rect.height || canvas.height;
  const width = Math.max(Math.round(cssWidth * ratio), 1);
  const height = Math.max(Math.round(cssHeight * ratio), 1);
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.scale(ratio, ratio);
  canvas.dataset.cssWidth = String(cssWidth);
  canvas.dataset.cssHeight = String(cssHeight);
  return context;
}

function play() {
  if (!state.subject || state.playing) {
    return;
  }
  state.playing = true;
  state.startedAt = performance.now();
  state.animationFrame = requestAnimationFrame(tick);
}

function pause() {
  if (!state.playing) {
    return;
  }
  state.elapsedMs = currentElapsedMs();
  state.playing = false;
  cancelAnimationFrame(state.animationFrame);
}

function reset() {
  pause();
  resetPlaybackState();
  drawAllTasks(0);
}

function resetPlaybackState() {
  state.elapsedMs = 0;
  state.startedAt = 0;
  state.taskViews.forEach((taskView) => {
    taskView.drawnIndex = 0;
    taskView.currentIndex = 0;
  });
  updateTimeline(0);
}

function setSpeed(speed) {
  if (state.playing) {
    state.elapsedMs = currentElapsedMs();
    state.startedAt = performance.now();
  }
  state.speed = speed;
}

function tick() {
  const elapsedMs = currentElapsedMs();
  drawAllTasks(elapsedMs);
  updateTimeline(elapsedMs);

  if (elapsedMs >= state.maxDurationMs) {
    state.playing = false;
    state.elapsedMs = state.maxDurationMs;
    return;
  }

  state.animationFrame = requestAnimationFrame(tick);
}

function currentElapsedMs() {
  if (!state.playing) {
    return state.elapsedMs;
  }
  return Math.min(
    state.elapsedMs + (performance.now() - state.startedAt) * state.speed,
    state.maxDurationMs
  );
}

function drawAllTasks(elapsedMs) {
  state.taskViews.forEach((taskView) => drawTaskToElapsed(taskView, elapsedMs));
}

function drawTaskToElapsed(taskView, elapsedMs) {
  if (elapsedMs === 0) {
    clearTask(taskView);
  }

  const points = taskView.task.points || [];
  if (points.length < 2) {
    return;
  }

  while (
    taskView.drawnIndex < points.length - 1 &&
    points[taskView.drawnIndex + 1][COLUMNS.relativeTimeMs] <= elapsedMs
  ) {
    drawSegment(taskView, points[taskView.drawnIndex], points[taskView.drawnIndex + 1]);
    taskView.currentIndex = taskView.drawnIndex + 1;
    taskView.drawnIndex += 1;
  }

  drawPenProjection(taskView, points[taskView.currentIndex]);
}

function clearTask(taskView) {
  const { context, canvas, penContext, penCanvas } = taskView;
  const width = Number(canvas.dataset.cssWidth);
  const height = Number(canvas.dataset.cssHeight);
  const penWidth = Number(penCanvas.dataset.cssWidth);
  const penHeight = Number(penCanvas.dataset.cssHeight);

  context.clearRect(0, 0, width, height);
  context.fillStyle = "#ffffff";
  context.fillRect(0, 0, width, height);

  penContext.clearRect(0, 0, penWidth, penHeight);
  penContext.fillStyle = "#ffffff";
  penContext.fillRect(0, 0, penWidth, penHeight);

  taskView.drawnIndex = 0;
  taskView.currentIndex = 0;
}

function drawSegment(taskView, previousPoint, currentPoint) {
  const context = taskView.context;
  const start = canvasPoint(taskView, previousPoint);
  const end = canvasPoint(taskView, currentPoint);
  const isSurface = previousPoint[COLUMNS.state] > 0 && currentPoint[COLUMNS.state] > 0;

  context.save();
  context.lineCap = "round";
  context.lineJoin = "round";

  if (isSurface) {
    context.setLineDash([]);
    context.strokeStyle = rgbFromPoint(currentPoint);
    context.lineWidth = pressureWidth(currentPoint[COLUMNS.pressureNorm]);
  } else {
    context.setLineDash([4, 4]);
    context.strokeStyle = "rgb(225,225,225)";
    context.lineWidth = 1;
  }

  context.beginPath();
  context.moveTo(start.x, start.y);
  context.lineTo(end.x, end.y);
  context.stroke();
  context.restore();
}

function canvasPoint(taskView, point) {
  const width = Number(taskView.canvas.dataset.cssWidth);
  const height = Number(taskView.canvas.dataset.cssHeight);
  const margin = 16;
  return {
    x: margin + point[COLUMNS.xNorm] * (width - margin * 2),
    y: margin + point[COLUMNS.yNorm] * (height - margin * 2),
  };
}

function rgbFromPoint(point) {
  const red = visibleChannel(point[COLUMNS.velocityNorm]);
  const green = visibleChannel(point[COLUMNS.altitudeNorm]);
  const blue = visibleChannel(point[COLUMNS.azimuthNorm]);
  return `rgb(${red},${green},${blue})`;
}

function visibleChannel(value) {
  const clipped = Math.min(Math.max(Number(value), 0), 1);
  return Math.round(30 + 190 * clipped);
}

function pressureWidth(value) {
  const clipped = Math.min(Math.max(Number(value), 0), 1);
  return 0.8 + 5.2 * clipped;
}

function drawPenProjection(taskView, point) {
  const context = taskView.penContext;
  const width = Number(taskView.penCanvas.dataset.cssWidth);
  const height = Number(taskView.penCanvas.dataset.cssHeight);
  const centerX = width / 2;
  const centerY = height / 2;
  const angle = Number(point[COLUMNS.azimuthNorm]) * Math.PI * 2;
  const length = 14 + Number(point[COLUMNS.altitudeNorm]) * 24;
  const endX = centerX + Math.cos(angle) * length;
  const endY = centerY + Math.sin(angle) * length;

  context.clearRect(0, 0, width, height);
  context.fillStyle = "#ffffff";
  context.fillRect(0, 0, width, height);
  context.strokeStyle = "#d9e0e4";
  context.strokeRect(0.5, 0.5, width - 1, height - 1);

  context.strokeStyle = "#172026";
  context.fillStyle = "#172026";
  context.lineWidth = 2;
  context.beginPath();
  context.moveTo(centerX, centerY);
  context.lineTo(endX, endY);
  context.stroke();

  context.beginPath();
  context.arc(centerX, centerY, 3, 0, Math.PI * 2);
  context.fill();
}

function updateTimeline(elapsedMs) {
  elements.timeline.value = Math.min(elapsedMs, state.maxDurationMs || 1);
  elements.timeLabel.textContent = `${(elapsedMs / 1000).toFixed(2)}s`;
}

function setStatus(message) {
  elements.status.textContent = message;
}

function showError(error) {
  console.error(error);
  setStatus(describeViewerError(error));
}

function describeViewerError(error) {
  const message = error && error.message ? error.message : String(error);
  if (
    message.includes("Failed to fetch") ||
    message.includes("Could not load viewer index") ||
    message.includes("viewer_data")
  ) {
    return `${message}. ${viewerDataHelp()}`;
  }
  return message;
}

function viewerDataHelp() {
  const protocolHelp =
    window.location.protocol === "file:"
      ? "Open this page through a local HTTP server; browsers block viewer data fetches from file://."
      : "If the full local JSON files are missing, the viewer falls back to the published sample when available.";
  return `${protocolHelp} To generate full local data from the repository root, run: python scripts/create_viewer_data.py --dataset-root dataset/PaHaW --output-dir dataset/viewer_data --overwrite. Then run: python -m http.server 8000 and open http://localhost:8000/web/viewer.html.`;
}
