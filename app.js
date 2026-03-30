/**
 * RoadVision AI — Frontend Application
 * Road Recognition for Autonomous Vehicles
 * Polygon Segmentation Visualization
 */

const API = window.location.origin;  // Same-origin Flask server

// ── Class definitions (mirrors Python) ──
const CLASSES = [
  { id: 0, name: "sky",          color: [70,  130, 180], emoji: "🌤" },
  { id: 1, name: "road",         color: [128, 64,  128], emoji: "🛣" },
  { id: 2, name: "sidewalk",     color: [244, 35,  232], emoji: "🚶" },
  { id: 3, name: "vegetation",   color: [107, 142,  35], emoji: "🌿" },
  { id: 4, name: "vehicle",      color: [0,   0,   142], emoji: "🚗" },
  { id: 5, name: "lane_marking", color: [220, 220,   0], emoji: "〰" },
];

// ── State ──
let state = {
  currentResult: null,
  currentView: "overlay",
  inferenceCount: 0,
  totalTime: 0,
  images: { overlay: null, original: null, mask: null },
};

// ── DOM ──
const $  = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);

const canvas    = $("#display-canvas");
const ctx       = canvas.getContext("2d");
const svg       = $("#polygon-svg");
const dropzone  = $("#dropzone");
const fileInput = $("#file-input");
const loading   = $("#loading");


// ─────────────────────────────────────────────
//  INIT
// ─────────────────────────────────────────────
async function init() {
  initClassList();
  initDragDrop();
  await fetchStatus();
  setInterval(fetchStatus, 10000);
}

async function fetchStatus() {
  try {
    const r = await fetch(`${API}/api/status`);
    const d = await r.json();
    const loaded = d.model_loaded;
    $("#status-text").textContent = loaded ? "MODEL READY" : "UNTRAINED";
    $("#model-device").textContent = d.device.toUpperCase();
    $("#model-classes").textContent = d.num_classes;
    $("#infer-count").textContent = d.inference_count;
  } catch {
    $("#status-text").textContent = "OFFLINE";
  }
}

function initClassList() {
  const el = $("#class-list");
  el.innerHTML = CLASSES.map(c => `
    <div class="class-item" id="ci-${c.id}">
      <div class="class-swatch" style="background:rgb(${c.color});box-shadow:0 0 6px rgba(${c.color},.6)"></div>
      <div style="flex:1">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <span class="class-name">${c.emoji} ${c.name.replace("_"," ")}</span>
          <span class="class-pct" id="cpct-${c.id}">—%</span>
        </div>
        <div class="class-bar-wrap">
          <div class="class-bar" id="cbar-${c.id}" style="width:0%;background:rgb(${c.color})"></div>
        </div>
      </div>
    </div>
  `).join("");
}

function initDragDrop() {
  dropzone.addEventListener("dragover", e => { e.preventDefault(); dropzone.classList.add("drag-over"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
  dropzone.addEventListener("drop", e => {
    e.preventDefault(); dropzone.classList.remove("drag-over");
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith("image/")) processFile(file);
  });
  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", e => {
    if (e.target.files[0]) processFile(e.target.files[0]);
  });
}


// ─────────────────────────────────────────────
//  INFERENCE
// ─────────────────────────────────────────────
async function processFile(file) {
  const form = new FormData();
  form.append("image", file);
  showLoading(true);
  try {
    const r = await fetch(`${API}/api/segment`, { method: "POST", body: form });
    const data = await r.json();
    if (data.error) throw new Error(data.error);
    handleResult(data);
  } catch (e) {
    showToast(`Error: ${e.message}`, "error");
  } finally {
    showLoading(false);
  }
}

async function runDemo() {
  showLoading(true);
  try {
    const r = await fetch(`${API}/api/demo`);
    const data = await r.json();
    if (data.error) throw new Error(data.error);
    handleResult(data);
    showToast("Demo scene segmented successfully!");
  } catch (e) {
    showToast(`Error: ${e.message}`, "error");
  } finally {
    showLoading(false);
  }
}


// ─────────────────────────────────────────────
//  HANDLE RESULT
// ─────────────────────────────────────────────
function handleResult(data) {
  state.currentResult = data;
  state.inferenceCount++;
  state.totalTime += data.inference_ms;

  // Store images
  state.images.overlay  = `data:image/jpeg;base64,${data.overlay_image}`;
  state.images.original = `data:image/jpeg;base64,${data.original_image}`;
  state.images.mask     = `data:image/png;base64,${data.mask_image}`;

  // Show result area
  dropzone.classList.add("hidden");
  $("#result-area").style.display = "block";

  // Draw initial view
  switchView(state.currentView);

  // Update chips
  const [w, h] = data.image_size;
  $("#chip-size").textContent     = `${w}×${h}px`;
  $("#chip-time").textContent     = `${data.inference_ms}ms`;
  $("#img-size-badge").textContent = `${w}×${h}`;

  const classKeys = Object.keys(data.classes);
  const totalPolys = classKeys.reduce((s, k) => s + data.classes[k].polygons.length, 0);
  $("#chip-classes").textContent  = `${classKeys.length} / ${CLASSES.length}`;
  $("#chip-polys").textContent    = totalPolys;

  // Update stats
  $("#stat-inferences").textContent = state.inferenceCount;
  $("#stat-avg-time").textContent   = Math.round(state.totalTime / state.inferenceCount);
  $("#infer-count").textContent     = state.inferenceCount;

  const roadData = data.classes["road"];
  $("#stat-road-pct").textContent = roadData ? `${roadData.coverage_pct.toFixed(0)}%` : "—";
  $("#stat-polys").textContent    = totalPolys;

  // Update class coverage bars
  updateClassCoverage(data.classes);

  // Update polygon registry
  updatePolyList(data.classes);

  // Update badge
  $("#class-badge").textContent = `${classKeys.length} ACTIVE`;
  $("#poly-badge").textContent  = `${totalPolys} POLYS`;
}


// ─────────────────────────────────────────────
//  VIEW SWITCHING
// ─────────────────────────────────────────────
function switchView(view) {
  state.currentView = view;
  $$(".tab-btn").forEach((b, i) => {
    const views = ["overlay", "original", "mask", "polygons"];
    b.classList.toggle("active", views[i] === view);
  });

  svg.innerHTML = "";

  if (view === "polygons") {
    // Draw original + polygon outlines
    drawImage(state.images.original, () => {
      if (state.currentResult) drawPolygons(state.currentResult);
    });
  } else {
    const src = view === "overlay" ? state.images.overlay
              : view === "original" ? state.images.original
              : state.images.mask;
    drawImage(src);
  }
}

function drawImage(src, callback) {
  const img = new Image();
  img.onload = () => {
    canvas.width  = img.width;
    canvas.height = img.height;
    svg.setAttribute("viewBox", `0 0 ${img.width} ${img.height}`);
    ctx.drawImage(img, 0, 0);
    if (callback) callback();
  };
  img.src = src;
}

function drawPolygons(data) {
  let polyCount = 0;
  const svgNS = "http://www.w3.org/2000/svg";

  CLASSES.forEach(cls => {
    const info = data.classes[cls.name];
    if (!info) return;
    const [r, g, b] = cls.color;

    info.polygons.forEach(poly => {
      const pts = poly.points.map(p => p.join(",")).join(" ");
      const polygon = document.createElementNS(svgNS, "polygon");
      polygon.setAttribute("points", pts);
      polygon.setAttribute("fill", `rgba(${r},${g},${b},0.25)`);
      polygon.setAttribute("stroke", `rgb(${r},${g},${b})`);
      polygon.setAttribute("stroke-width", "1.5");
      polygon.setAttribute("stroke-linejoin", "round");

      // Hover effect
      polygon.addEventListener("mouseenter", () => {
        polygon.setAttribute("fill", `rgba(${r},${g},${b},0.5)`);
        showToast(`${cls.emoji} ${cls.name} — ${poly.area.toFixed(0)}px²`);
      });
      polygon.addEventListener("mouseleave", () => {
        polygon.setAttribute("fill", `rgba(${r},${g},${b},0.25)`);
      });

      svg.appendChild(polygon);
      polyCount++;
    });
  });
}


// ─────────────────────────────────────────────
//  COVERAGE BARS
// ─────────────────────────────────────────────
function updateClassCoverage(classes) {
  CLASSES.forEach(cls => {
    const info = classes[cls.name];
    const pct  = info ? info.coverage_pct : 0;
    const pctEl = $(`#cpct-${cls.id}`);
    const barEl = $(`#cbar-${cls.id}`);
    if (pctEl) pctEl.textContent = `${pct.toFixed(1)}%`;
    if (barEl) {
      setTimeout(() => { barEl.style.width = `${Math.min(pct, 100)}%`; }, 100);
    }
  });
}


// ─────────────────────────────────────────────
//  POLYGON LIST
// ─────────────────────────────────────────────
function updatePolyList(classes) {
  const el = $("#poly-list");
  const rows = [];
  CLASSES.forEach(cls => {
    const info = classes[cls.name];
    if (!info) return;
    info.polygons.forEach((poly, i) => {
      rows.push(`
        <div class="poly-item">
          <div>
            <span style="color:rgb(${cls.color})">${cls.emoji}</span>
            ${cls.name} #${i + 1}
          </div>
          <span>${poly.area.toFixed(0)} px² · ${poly.points.length} pts</span>
        </div>
      `);
    });
  });
  el.innerHTML = rows.length ? rows.join("") : `
    <div style="color:var(--dim);font-size:.78rem;text-align:center;padding:20px;font-family:'Share Tech Mono',monospace;">
      No polygons detected
    </div>
  `;
}


// ─────────────────────────────────────────────
//  EXPORT
// ─────────────────────────────────────────────
function downloadResult() {
  if (!state.images.mask) return showToast("No result to export");
  const a = document.createElement("a");
  a.href = state.images.mask;
  a.download = `road_mask_${Date.now()}.png`;
  a.click();
  showToast("Mask exported!");
}


// ─────────────────────────────────────────────
//  UI HELPERS
// ─────────────────────────────────────────────
function showLoading(show) {
  loading.classList.toggle("show", show);
}

let toastTimer;
function showToast(msg) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2800);
}


// ── BOOT ──
init();
