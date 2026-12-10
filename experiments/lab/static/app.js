// TraceID Lab: pick people in a video, run the pipeline, and inspect every decision.
// Plain JS, no build step. Talks to experiments/lab/server.py.

const PERSON_COLORS = ["#f07c5a", "#c792ea", "#5fd4c4", "#f3c969", "#e86aa6", "#9cd36b", "#7fb2ff", "#ff9e64"];
const CUE_COLORS = { appearance: "#8fb8ff", color: "#d79cf0", time: "#b8b2a5", motion: "#7fd3d0" };
const CUE_NAMES = { appearance: "Appearance", color: "Colour", time: "Time gap", motion: "Movement" };
const STAGES = ["detection", "tracking", "describe", "link"];

const WEIGHT_SLIDERS = [
  { key: "appearance_weight", label: "Appearance", min: 0, max: 1, step: 0.05, value: 0.5, help: "OSNet fingerprint of the person's look" },
  { key: "color_weight", label: "Clothing colour", min: 0, max: 1, step: 0.05, value: 0.15, help: "Upper and lower body colours" },
  { key: "temporal_weight", label: "Time gap", min: 0, max: 1, step: 0.05, value: 0.15, help: "Longer gaps are less likely to be the same person" },
  { key: "motion_weight", label: "Movement", min: 0, max: 1, step: 0.05, value: 0.2, help: "Could they have walked from where they left to where they reappear?" },
];
const LIMIT_SLIDERS = [
  { key: "link_threshold", label: "Link threshold", min: 0.1, max: 0.9, step: 0.01, value: 0.45, help: "A link is made only when the combined cost is below this" },
  { key: "max_appearance_distance", label: "Most different look allowed", min: 0.1, max: 1, step: 0.01, value: 0.5, help: "Candidates that look more different than this are rejected outright" },
  { key: "max_gap_seconds", label: "Longest gap", min: 5, max: 1200, step: 5, value: 600, unit: "s", help: "Gaps longer than this are never bridged" },
  { key: "max_speed_bh", label: "Fastest walking speed", min: 0.5, max: 4, step: 0.1, value: 1.5, unit: "bh/s", help: "In body heights per second; sets how far someone can get during a gap" },
  { key: "time_scale_s", label: "Time scale", min: 1, max: 60, step: 1, value: 10, unit: "s", help: "A gap this long already costs 63% of the full time cost (rising cost only)" },
];
// Separation histograms: grey area for "different person", two line styles for "same person"
const SEP_SERIES = {
  different: { label: "Different person (on screen together)", color: "#8d897f" },
  same_split: { label: "Same person, early vs late crops of one tracklet", color: "#7fb2ff", dash: "5 4" },
  same_labels: { label: "Same person, across gaps (your labels)", color: "#ff9e64" },
};

const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");

const state = {
  videos: [],
  video: null,
  runs: [],
  mode: "select",   // "select" | "results"
  tab: "people",
  targets: [],      // people being drawn: {name, color, frame, box, thumb}
  run: null,
  result: null,
  owner: new Map(), // track id -> {target, index, member}
  focus: 0,         // target shown in the Links tab
  evaluation: null, // scores of the open run against the labels
  scores: [],       // every finished run of this video with its scores
  separation: null, // cue separation of the open run
  labeling: null,   // {index, tids: Set, personId} while ticking a person's tracklets
  tidSegments: {},  // track id -> [[start, end], ...] for the open run
  frame: 0,
  drag: null,
  poll: null,
};

// ------------------------------------------------------------------ helpers

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch { /* not json */ }
    throw new Error(msg);
  }
  return res.json();
}

function setStatus(text, error = false) {
  const el = $("status");
  el.textContent = text;
  el.title = text;
  el.classList.toggle("error", error);
}

const fps = () => state.video?.fps || 30;
const lastFrame = () => Math.max((state.video?.frames || 1) - 1, 0);
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const pct = (v) => `${Math.round(v * 100)}%`;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const confColor = (c) => (c >= 0.66 ? "var(--good)" : c >= 0.33 ? "var(--mid)" : "var(--low)");

function fmtTime(sec) {
  sec = Math.max(0, sec || 0);
  const m = Math.floor(sec / 60);
  return `${String(m).padStart(2, "0")}:${(sec - m * 60).toFixed(1).padStart(4, "0")}`;
}
const frameTime = (f) => fmtTime(f / fps());
const jump = (f, text) => `<span class="link" data-frame="${f}">${esc(text ?? frameTime(f))}</span>`;

function fmtDate(iso) {
  return new Date(iso).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

function bindJumps(root) {
  root.querySelectorAll("[data-frame]").forEach((el) => {
    el.addEventListener("click", (e) => { e.stopPropagation(); seekFrame(+el.dataset.frame); });
  });
}

// Sorted frame numbers -> [[start, end], ...], bridging gaps of up to 2 frames.
function frameSegments(frames) {
  const out = [];
  for (const f of frames) {
    const last = out[out.length - 1];
    if (last && f - last[1] <= 2) last[1] = f;
    else out.push([f, f]);
  }
  return out;
}

function buildTidSegments(result) {
  const frames = {};
  for (const [f, rows] of Object.entries(result.tracks)) {
    for (const [tid] of rows) (frames[tid] ||= []).push(+f);
  }
  const out = {};
  for (const [tid, fs] of Object.entries(frames)) out[tid] = frameSegments(fs.sort((a, b) => a - b));
  return out;
}

function score(v) {
  return v == null ? "–" : v.toFixed(2);
}

function meter(c) {
  return `<span class="meter" title="Identity confidence"><span class="meter-track"><div style="width:${pct(c)};--q:${confColor(c)}"></div></span>${pct(c)}</span>`;
}

function swatches(colors) {
  if (!colors?.length) return `<p class="note">Not enough good crops to tell.</p>`;
  const total = colors.reduce((s, c) => s + c.frac, 0) || 1;
  const bar = colors.map((c) => `<span style="width:${(c.frac / total) * 100}%;background:${c.hex}" title="${esc(c.name)} ${pct(c.frac)}"></span>`).join("");
  const names = colors.map((c) => `${esc(c.name)} ${pct(c.frac)}`).join(", ");
  return `<div class="swatches">${bar}</div><p class="swatch-names">${names}</p>`;
}

// ------------------------------------------------------------------ videos

async function loadVideos() {
  state.videos = await api("/api/videos");
  renderVideos();
}

function renderVideos() {
  const list = $("videoList");
  if (!state.videos.length) {
    list.innerHTML = `<li class="empty-note">No videos yet. Upload one to start.</li>`;
    return;
  }
  list.innerHTML = "";
  for (const v of state.videos) {
    const li = document.createElement("li");
    li.className = state.video?.id === v.id ? "on" : "";
    li.innerHTML = `
      <div class="row"><span class="title">${esc(v.name)}</span>
        <button class="btn ghost" title="Delete this video and its runs" aria-label="Delete video">✕</button></div>
      <div class="sub">${fmtTime(v.duration)}, ${v.width}×${v.height}, ${v.fps.toFixed(0)} fps</div>`;
    li.onclick = () => selectVideo(v);
    li.querySelector("button").onclick = async (e) => {
      e.stopPropagation();
      if (!confirm(`Delete "${v.name}" and all its runs?`)) return;
      await api(`/api/videos/${v.id}`, { method: "DELETE" });
      if (state.video?.id === v.id) location.reload();
      else loadVideos();
    };
    list.appendChild(li);
  }
}

async function selectVideo(v) {
  stopPolling();
  Object.assign(state, {
    video: v, targets: [], run: null, result: null, owner: new Map(), focus: 0,
    evaluation: null, scores: [], separation: null, labeling: null, tidSegments: {},
  });
  $("resultsTab").disabled = true;
  $("emptyState").hidden = true;
  $("videoTitle").textContent = v.name;
  $("videoMeta").textContent = `${v.frames} frames, ${fmtTime(v.duration)}`;
  $("scrubber").max = lastFrame();
  video.src = `/api/videos/${v.id}/file`;
  renderPipelineStrip(null);
  setMode("select");
  renderVideos();
  await loadRuns();
}

$("uploadInput").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  setStatus(`Uploading and converting ${file.name}…`);
  try {
    const info = await api("/api/videos", { method: "POST", body: form });
    await loadVideos();
    await selectVideo(info);
    setStatus("Ready. Pause on a frame and drag a box around a person.");
  } catch (err) {
    setStatus(`Upload failed: ${err.message}`, true);
  }
  e.target.value = "";
};

// ------------------------------------------------------------------ frames and playback

function seekFrame(f) {
  if (!state.video) return;
  f = clamp(Math.round(f), 0, lastFrame());
  video.pause();
  video.currentTime = (f + 0.5) / fps(); // middle of the frame, so the browser shows frame f
  state.frame = f;
  updateFrameUI();
}

function updateFrameUI() {
  $("scrubber").value = state.frame;
  $("tc").textContent = frameTime(state.frame);
  $("frameNo").textContent = `frame ${state.frame} of ${lastFrame()}`;
  const head = document.querySelector(".tl-head");
  if (head) head.style.left = `calc(var(--label-w) + (100% - var(--label-w)) * ${state.frame / Math.max(lastFrame(), 1)})`;
}

function syncFrame(f) {
  state.frame = f;
  updateFrameUI();
  draw();
}

video.addEventListener("loadedmetadata", () => { resizeCanvas(); seekFrame(state.result ? state.frame : 0); });
video.addEventListener("seeked", () => {
  if (video.paused) syncFrame(Math.floor(video.currentTime * fps() + 1e-6));
});
video.addEventListener("pause", () => {
  $("playPause").classList.remove("playing");
  syncFrame(Math.floor(video.currentTime * fps() + 1e-6));
  renderHint();
});
video.addEventListener("play", () => {
  $("playPause").classList.add("playing");
  renderHint();
  if ("requestVideoFrameCallback" in video) video.requestVideoFrameCallback(onVideoFrame);
  else requestAnimationFrame(onAnimationFrame);
});

function onVideoFrame(_now, meta) {
  if (video.paused) return;
  syncFrame(Math.round(meta.mediaTime * fps()));
  video.requestVideoFrameCallback(onVideoFrame);
}

function onAnimationFrame() {
  if (video.paused) return;
  syncFrame(Math.floor(video.currentTime * fps()));
  requestAnimationFrame(onAnimationFrame);
}

$("playPause").onclick = () => state.video && (video.paused ? video.play() : video.pause());
$("prevFrame").onclick = () => seekFrame(state.frame - 1);
$("nextFrame").onclick = () => seekFrame(state.frame + 1);
$("scrubber").oninput = (e) => seekFrame(+e.target.value);

document.addEventListener("keydown", (e) => {
  if (!state.video || ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  const step = e.shiftKey ? 10 : 1;
  if (e.key === "ArrowLeft") { seekFrame(state.frame - step); e.preventDefault(); }
  if (e.key === "ArrowRight") { seekFrame(state.frame + step); e.preventDefault(); }
  if (e.key === " ") { video.paused ? video.play() : video.pause(); e.preventDefault(); }
});

// ------------------------------------------------------------------ canvas geometry

function resizeCanvas() {
  const r = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(r.width * dpr);
  canvas.height = Math.round(r.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}
new ResizeObserver(resizeCanvas).observe($("player"));

// Where the video image sits inside the canvas (object-fit: contain).
function view() {
  const r = canvas.getBoundingClientRect();
  const s = Math.min(r.width / state.video.width, r.height / state.video.height);
  return { s, ox: (r.width - state.video.width * s) / 2, oy: (r.height - state.video.height * s) / 2, rect: r };
}

function toVideoXY(e) {
  const v = view();
  return [
    clamp((e.clientX - v.rect.left - v.ox) / v.s, 0, state.video.width),
    clamp((e.clientY - v.rect.top - v.oy) / v.s, 0, state.video.height),
  ];
}

// ------------------------------------------------------------------ picking people (draw boxes)

canvas.addEventListener("mousedown", (e) => {
  if (state.labeling && state.mode === "results") {
    // the smallest box under the cursor, so a person in front of another can be picked
    const [x, y] = toVideoXY(e);
    const hits = (state.result.tracks[state.frame] || [])
      .filter(([, x1, y1, x2, y2]) => x >= x1 && x <= x2 && y >= y1 && y <= y2)
      .sort((a, b) => (a[3] - a[1]) * (a[4] - a[2]) - (b[3] - b[1]) * (b[4] - b[2]));
    if (hits.length) toggleLabel(hits[0][0]);
    return;
  }
  if (!state.video || state.mode !== "select") return;
  if (!video.paused) { video.pause(); return; }
  const [x, y] = toVideoXY(e);
  state.drag = { x0: x, y0: y, x1: x, y1: y };
});

window.addEventListener("mousemove", (e) => {
  if (!state.drag) return;
  [state.drag.x1, state.drag.y1] = toVideoXY(e);
  draw();
});

window.addEventListener("mouseup", () => {
  const d = state.drag;
  state.drag = null;
  if (!d) return;
  const box = [Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.max(d.x0, d.x1), Math.max(d.y0, d.y1)];
  if (box[2] - box[0] < 8 || box[3] - box[1] < 8) { draw(); return; }
  const i = state.targets.length;
  state.targets.push({
    name: `Person ${i + 1}`,
    color: PERSON_COLORS[i % PERSON_COLORS.length],
    frame: state.frame,
    box: box.map((v) => Math.round(v * 10) / 10),
    thumb: cropThumb(box),
  });
  renderPeople();
  renderTimeline();
  draw();
});

function cropThumb([x1, y1, x2, y2]) {
  const c = document.createElement("canvas");
  c.width = 96;
  c.height = Math.max(1, Math.round((96 * (y2 - y1)) / (x2 - x1)));
  c.getContext("2d").drawImage(video, x1, y1, x2 - x1, y2 - y1, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.85);
}

// ------------------------------------------------------------------ drawing on the video

function toScreen([x1, y1, x2, y2], v) {
  return [v.ox + x1 * v.s, v.oy + y1 * v.s, (x2 - x1) * v.s, (y2 - y1) * v.s];
}

function label(x, y, text, bg, fg = "#15171b") {
  ctx.font = "600 12px 'IBM Plex Sans', system-ui, sans-serif";
  const w = ctx.measureText(text).width + 10;
  const ly = y - 19 < 0 ? y + 1 : y - 19;
  ctx.fillStyle = bg;
  ctx.fillRect(x, ly, w, 18);
  ctx.fillStyle = fg;
  ctx.fillText(text, x + 5, ly + 13);
}

function drawBox(box, color, text, v, { width = 2, dashed = false, alpha = 1 } = {}) {
  const [x, y, w, h] = toScreen(box, v);
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dashed ? [6, 4] : []);
  ctx.strokeRect(x, y, w, h);
  if (text) label(x - width / 2, y, text, color);
  ctx.restore();
}

function draw() {
  const r = canvas.getBoundingClientRect();
  ctx.clearRect(0, 0, r.width, r.height);
  if (!state.video) return;
  const v = view();

  if (state.mode === "select") {
    for (const t of state.targets) {
      if (t.frame === state.frame) drawBox(t.box, t.color, t.name, v, { width: 3 });
    }
    if (state.drag) {
      const d = state.drag;
      drawBox([Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.max(d.x0, d.x1), Math.max(d.y0, d.y1)], "#8fb8ff", null, v, { dashed: true });
    }
    return;
  }

  const res = state.result;
  if (!res) return;
  if ($("showDoors").checked) drawDoors(v);

  const rows = res.tracks[state.frame] || [];
  if (state.labeling) {
    const color = res.targets[state.labeling.index].color;
    for (const [tid, x1, y1, x2, y2] of rows) {
      const on = state.labeling.tids.has(tid);
      drawBox([x1, y1, x2, y2], on ? color : "#a09c91", on ? `✓ #${tid}` : `#${tid}`, v,
        { width: on ? 3 : 1, alpha: on ? 1 : 0.9 });
    }
    return;
  }
  const visible = new Set();
  for (const [tid, x1, y1, x2, y2] of rows) {
    const own = state.owner.get(tid);
    if (own) {
      visible.add(own.index);
      drawBox([x1, y1, x2, y2], own.target.color, `${own.target.name}  #${tid}  ${pct(own.member.confidence)}`, v, { width: 3 });
    } else if ($("showAll").checked) {
      drawBox([x1, y1, x2, y2], "#a09c91", `#${tid}`, v, { width: 1, alpha: 0.85 });
    }
  }
  if ($("showReach").checked) {
    res.targets.forEach((t, i) => { if (!visible.has(i)) drawReach(t, v); });
  }
}

// Cue 6, made visible: while a person is unseen, where could they be by now?
function drawReach(t, v) {
  const id = t.identity;
  if (!id) return;
  const f = state.frame;
  const before = id.members.filter((m) => m.end_frame < f).sort((a, b) => b.end_frame - a.end_frame)[0];
  if (!before) return;
  const after = id.members.filter((m) => m.start_frame > f).sort((a, b) => a.start_frame - b.start_frame)[0];
  const unseen = (f - before.end_frame) / fps();
  if (!after && unseen > 15) return; // after the last sighting, stop once the circle is huge
  const tr = state.result.tracklets[before.track_id];
  const p = state.result.stats.link.params;
  const radius = (p.max_speed_bh * unseen + p.reach_slack_bh) * tr.mean_height * v.s;
  const [fx, fy] = [v.ox + tr.exit_feet[0] * v.s, v.oy + tr.exit_feet[1] * v.s];

  ctx.save();
  drawBox(tr.exit_box, t.color, null, v, { dashed: true, alpha: 0.55 });
  ctx.beginPath();
  ctx.ellipse(fx, fy, radius, radius * 0.45, 0, 0, Math.PI * 2); // flattened: the ground recedes
  ctx.fillStyle = t.color;
  ctx.globalAlpha = 0.08;
  ctx.fill();
  ctx.globalAlpha = 0.7;
  ctx.strokeStyle = t.color;
  ctx.setLineDash([4, 5]);
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.globalAlpha = 1;
  const [bx, by] = toScreen(tr.exit_box, v);
  label(bx, by, `${t.name} unseen ${unseen.toFixed(1)} s`, t.color);
  if (after) {
    const nt = state.result.tracklets[after.track_id];
    const [nx, ny] = [v.ox + nt.entry_feet[0] * v.s, v.oy + nt.entry_feet[1] * v.s];
    ctx.beginPath();
    ctx.arc(nx, ny, 7, 0, Math.PI * 2);
    ctx.strokeStyle = t.color;
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.font = "12px 'IBM Plex Sans', system-ui, sans-serif";
    ctx.fillStyle = t.color;
    const text = `reappears in ${((after.start_frame - f) / fps()).toFixed(1)} s`;
    const right = v.ox + state.video.width * v.s;
    const tw = ctx.measureText(text).width;
    // keep the label inside the picture: flip it left of the marker near the right edge
    ctx.fillText(text, nx + 11 + tw > right ? nx - 11 - tw : nx + 11, ny + 4);
  }
  ctx.restore();
}

// Where tracklets begin (green) and end (red): doors, frame edges and occlusion spots show up.
function drawDoors(v) {
  ctx.save();
  for (const tr of Object.values(state.result.tracklets)) {
    const [ex, ey] = [v.ox + tr.entry_feet[0] * v.s, v.oy + tr.entry_feet[1] * v.s];
    const [xx, xy] = [v.ox + tr.exit_feet[0] * v.s, v.oy + tr.exit_feet[1] * v.s];
    ctx.fillStyle = "rgba(116,198,157,.85)";
    ctx.beginPath(); ctx.arc(ex, ey, 3.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "rgba(229,103,95,.9)";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(xx - 4, xy - 4); ctx.lineTo(xx + 4, xy + 4); ctx.moveTo(xx + 4, xy - 4); ctx.lineTo(xx - 4, xy + 4); ctx.stroke();
  }
  ctx.restore();
}

["showAll", "showReach", "showDoors"].forEach((id) => ($(id).onchange = draw));

// ------------------------------------------------------------------ People tab

function renderHint() {
  let text = "Upload or choose a video.";
  if (state.video && state.mode === "select") {
    text = video.paused
      ? "Drag a box around each person you want to follow. You can add people on any frame. Arrow keys step one frame, Shift+arrow ten."
      : "Pause the video to draw boxes.";
  } else if (state.labeling) {
    text = "Tick every tracklet that is this person, in the list or by clicking their box on the video. Ticked boxes are drawn in the person's colour.";
  } else if (state.mode === "results") {
    text = "Each person below was followed by linking tracklets. The Links tab shows why each link was made.";
  }
  $("hint").textContent = text;
}

function renderPeople() {
  const list = $("targetList");
  list.innerHTML = "";
  $("player").classList.toggle("labeling", !!state.labeling);
  if (state.labeling && state.result) {
    renderLabeling(list);
    renderHint();
    renderRunButton();
    return;
  }
  const review = state.mode === "results" && state.result;
  const items = review ? state.result.targets : state.targets;

  items.forEach((t, i) => {
    const li = document.createElement("li");
    li.className = "person";
    li.style.setProperty("--c", t.color);
    li.innerHTML = review ? personResult(t, i) : personDraft(t);
    if (!review) {
      li.querySelector("input").oninput = (e) => { t.name = e.target.value; draw(); renderTimeline(); };
      li.querySelector("[data-remove]").onclick = () => { state.targets.splice(i, 1); renderPeople(); renderTimeline(); draw(); };
    } else {
      li.querySelector("[data-explain]")?.addEventListener("click", () => { state.focus = i; setTab("links"); });
      li.querySelector("[data-label]")?.addEventListener("click", () => startLabeling(i));
      li.querySelectorAll("img[data-strip]").forEach((img) => (img.onerror = () => img.closest("figure").remove()));
    }
    bindJumps(li);
    list.appendChild(li);
  });
  renderHint();
  renderRunButton();
}

function personDraft(t) {
  const [x1, y1, x2, y2] = t.box;
  return `
    <div class="person-head">
      <img src="${t.thumb}" alt="">
      <div><input value="${esc(t.name)}" aria-label="Name">
        <div class="sub">Drawn on frame ${jump(t.frame, t.frame)}, ${Math.round(x2 - x1)}×${Math.round(y2 - y1)} px</div></div>
      <button class="btn ghost" data-remove title="Remove" aria-label="Remove">✕</button>
    </div>`;
}

function personResult(t, i) {
  const id = t.identity;
  const m = t.match;
  let matchText = `No person found under this box near frame ${t.frame}.`;
  if (m) {
    matchText = m.method === "overlap"
      ? `Your box matched track #${m.track_id} (overlap ${m.iou.toFixed(2)})`
      : `Your box sits inside track #${m.track_id} (${pct(m.inside)} inside)`;
  }
  const head = `
    <div class="person-head">
      <img src="${t.thumb}" alt="">
      <div><input value="${esc(t.name)}" disabled aria-label="Name"><div class="sub">${matchText}</div></div>
      ${id ? meter(id.min_confidence) : ""}
    </div>`;
  if (!id) {
    return `${head}<div class="person-body"><p class="problem">The detector only finds people, so a box around an object, or around empty space, cannot be followed. Draw the box around the whole person, or at least inside them.</p>${truthHtml(i)}</div>`;
  }
  const acc = Object.entries(id.accessories);
  const accText = acc.length
    ? acc.map(([name, a]) => `${esc(name)} (seen in ${pct(a.max_fraction)} of its best crops)`).join(", ")
    : "Nothing detected";
  const gallery = id.members.map((mm) => `
    <figure><figcaption>#${mm.track_id}</figcaption>
      <img data-strip src="/api/runs/${state.run.id}/strip/${mm.track_id}" alt="Best crops of tracklet ${mm.track_id}"></figure>`).join("");
  return `${head}
    <div class="person-body">
      ${t.note ? `<p class="note">${esc(t.note)}</p>` : ""}
      <dl class="facts">
        <dt>On screen</dt><dd>${id.seconds_on_screen} s</dd>
        <dt>Seen</dt><dd>${jump(id.first_frame)} to ${jump(id.last_frame)}</dd>
        <dt>Built from</dt><dd>${id.members.length} tracklet${id.members.length > 1 ? "s" : ""}, ${id.links.length} link${id.links.length === 1 ? "" : "s"}</dd>
        <dt>Weakest link</dt><dd>${pct(id.min_confidence)} confidence</dd>
      </dl>
      <div class="facet"><h3>Upper body</h3>${swatches(id.upper_colors)}</div>
      <div class="facet"><h3>Lower body</h3>${swatches(id.lower_colors)}</div>
      <div class="facet"><h3>Carrying</h3><p class="swatch-names">${accText}</p></div>
      ${truthHtml(i)}
      <div class="facet"><h3>Views used for appearance</h3><div class="gallery">${gallery}</div></div>
      <button class="btn small" data-explain>Explain the links</button>
    </div>`;
}

// How the run did against the labels, or an invitation to label.
function truthHtml(i) {
  const e = state.evaluation?.targets?.[i];
  if (!state.evaluation) return "";
  if (!e?.scores) {
    return `<div class="truth-box">
      <h3>Ground truth</h3>
      <p class="note">Not labelled yet. Label this person once (tick their tracklets), and every run on this video is scored against it.</p>
      <button class="btn small" data-label>Label this person</button></div>`;
  }
  const s = e.scores;
  const wrong = s.wrong_tracklets.length
    ? `<p class="problem">Wrongly linked: ${s.wrong_tracklets.map((t) => `#${t}`).join(", ")} (${s.wrong_seconds} s of someone else)</p>` : "";
  const missed = s.missed_segments.filter(([a, b]) => b - a >= 5);
  const missedText = missed.length
    ? `<p class="note">Missed: ${missed.slice(0, 6).map(([a, b]) => `${jump(a)} to ${jump(b)}`).join(", ")}${missed.length > 6 ? ", …" : ""}</p>` : "";
  return `<div class="truth-box">
    <h3>Against your labels</h3>
    <div class="metrics">
      <div><strong>${score(s.idf1)}</strong><span>IDF1</span></div>
      <div><strong>${pct(s.precision)}</strong><span>of shown frames right</span></div>
      <div><strong>${pct(s.coverage)}</strong><span>of the person found</span></div>
      <div><strong>${s.wrong_tracklets.length}</strong><span>wrong tracklets</span></div>
    </div>
    ${wrong}${missedText}
    <button class="btn small" data-label>Edit labels</button></div>`;
}

// ------------------------------------------------------------------ labelling (ground truth)

function startLabeling(i) {
  const res = state.result;
  const e = state.evaluation?.targets?.[i];
  const t = res.targets[i];
  // start from your earlier labels if there are any, otherwise from what the run linked
  const start = e?.truth_tracklets?.length ? e.truth_tracklets
    : (t.identity?.members.map((m) => m.track_id) ?? (t.match ? [t.match.track_id] : []));
  state.labeling = { index: i, tids: new Set(start), personId: e?.person_id ?? null, hideOverlap: true };
  $("showAll").checked = true;
  setTab("people");
  renderAll();
}

function toggleLabel(tid) {
  const l = state.labeling;
  if (l.tids.has(tid)) l.tids.delete(tid);
  else l.tids.add(tid);
  renderPeople();
  renderTimeline();
  draw();
}

function overlapsTicked(tid) {
  const tr = state.result.tracklets;
  const a = tr[tid];
  for (const other of state.labeling.tids) {
    if (other === tid) continue;
    const b = tr[other];
    if (b && a.start_frame <= b.end_frame && b.start_frame <= a.end_frame) return true;
  }
  return false;
}

function renderLabeling(list) {
  const l = state.labeling;
  const t = state.result.targets[l.index];
  const all = Object.entries(state.result.tracklets)
    .map(([tid, tr]) => ({ tid: +tid, ...tr }))
    .sort((a, b) => a.start_frame - b.start_frame);
  const shown = all.filter((tr) => l.tids.has(tr.tid) || !l.hideOverlap || !overlapsTicked(tr.tid));
  const li = document.createElement("li");
  li.className = "labeling";
  li.style.setProperty("--c", t.color);
  li.innerHTML = `
    <div class="labeling-head">
      <div><strong>Labelling ${esc(t.name)}</strong><div class="sub">${l.tids.size} tracklet${l.tids.size === 1 ? "" : "s"} ticked</div></div>
      <div class="labeling-actions"><button class="btn small" data-cancel>Cancel</button><button class="btn small primary-small" data-save>Save labels</button></div>
    </div>
    <label class="check"><input type="checkbox" data-hide ${l.hideOverlap ? "checked" : ""}> Hide tracklets on screen at the same time as a ticked one (they cannot be the same person)</label>
    <ul class="tracklet-list">${shown.map((tr) => `
      <li class="${l.tids.has(tr.tid) ? "on" : ""}" data-tid="${tr.tid}">
        <input type="checkbox" ${l.tids.has(tr.tid) ? "checked" : ""} aria-label="Tracklet ${tr.tid} is this person">
        <img src="/api/runs/${state.run.id}/strip/${tr.tid}" alt="" loading="lazy">
        <span class="tl-meta"><b>#${tr.tid}</b>${jump(tr.start_frame)} to ${jump(tr.end_frame)}</span>
      </li>`).join("")}</ul>`;
  li.querySelector("[data-cancel]").onclick = () => { state.labeling = null; renderAll(); };
  li.querySelector("[data-save]").onclick = saveLabels;
  li.querySelector("[data-hide]").onchange = (e) => { l.hideOverlap = e.target.checked; renderPeople(); };
  li.querySelectorAll(".tracklet-list li").forEach((row) => {
    row.onclick = (e) => {
      if (e.target.closest("[data-frame]")) return;
      toggleLabel(+row.dataset.tid);
    };
    row.querySelector("img").onerror = (e) => e.target.remove();
  });
  bindJumps(li);
  list.appendChild(li);
}

async function saveLabels() {
  const l = state.labeling;
  try {
    await postJSON(`/api/videos/${state.video.id}/labels`, {
      run_id: state.run.id, target_index: l.index, track_ids: [...l.tids], person_id: l.personId,
    });
    state.labeling = null;
    await loadEvaluation();
    setStatus("Labels saved. Every run on this video is now scored against them.");
  } catch (err) {
    setStatus(`Could not save labels: ${err.message}`, true);
  }
}

async function loadEvaluation() {
  if (!state.run || !state.result) return;
  try {
    state.evaluation = await api(`/api/runs/${state.run.id}/eval`);
  } catch {
    state.evaluation = null;
  }
  state.separation = null; // labels changed: recompute when the Scores tab opens
  await loadScores();
  renderAll();
}

async function loadScores() {
  if (!state.video) return;
  try {
    state.scores = await api(`/api/videos/${state.video.id}/scores`);
  } catch {
    state.scores = [];
  }
  renderRuns();
}

// ------------------------------------------------------------------ Links tab

function renderLinks() {
  const pane = $("pane-links");
  const res = state.result;
  if (!res || state.mode !== "results") {
    pane.innerHTML = `<p class="hint">Run tracking, then open the run, to see how each person's identity was built link by link.</p>`;
    return;
  }
  const withId = res.targets.map((t, i) => [t, i]).filter(([t]) => t.identity);
  if (!withId.length) {
    pane.innerHTML = `<p class="hint">None of the boxes matched a person, so there is nothing to link.</p>`;
    return;
  }
  if (!res.targets[state.focus]?.identity) state.focus = withId[0][1];
  const t = res.targets[state.focus];
  const id = t.identity;
  const p = res.stats.link.params;

  const picker = withId.map(([tt, i]) => `<button style="--c:${tt.color}" class="${i === state.focus ? "on" : ""}" data-focus="${i}">${esc(tt.name)}</button>`).join("");

  const chain = [];
  id.members.forEach((m, k) => {
    if (k > 0) {
      const prev = id.members[k - 1];
      const lk = id.links.find((l) => l.from_track === prev.track_id && l.to_track === m.track_id);
      if (lk) chain.push(jointHtml(lk, p));
    }
    chain.push(`
      <li class="member" style="--c:${t.color}">
        <b>#${m.track_id}</b>
        <span class="sub">${jump(m.start_frame)} to ${jump(m.end_frame)}</span>
        ${m.side === "anchor" ? `<span class="tag">you picked this</span>` : ""}
        ${meter(m.confidence)}
      </li>`);
  });

  const steps = id.steps.map(stepHtml).join("");
  const how = {
    greedy: `Starting from the tracklet your box matched, the best next tracklet is added in each direction while its cost stays under ${p.link_threshold.toFixed(2)}.`,
    greedy_fill: `Starting from the tracklet your box matched, the best next tracklet is added in each direction while its cost stays under ${p.link_threshold.toFixed(2)}. Then tracklets that fit inside a gap and link well to both sides are filled in.`,
    global: `Every tracklet in the video was given at most one successor at once, choosing the links with the lowest total cost (each under ${p.link_threshold.toFixed(2)}). This person is the chain through the tracklet your box matched.`,
  }[p.solver || "greedy"];
  pane.innerHTML = `
    <div class="picker">${picker}</div>
    <p class="note">${how} A person's confidence is their weakest link back to the tracklet you picked.</p>
    <ol class="chain">${chain.join("")}</ol>
    <h2>Search steps</h2>
    <div class="steps">${steps}</div>`;
  pane.querySelectorAll("[data-focus]").forEach((b) => (b.onclick = () => { state.focus = +b.dataset.focus; renderLinks(); }));
  pane.querySelectorAll("tr[data-frame]").forEach((tr) => (tr.onclick = () => seekFrame(+tr.dataset.frame)));
  bindJumps(pane);
}

function cueRows(contrib, values, p) {
  const scale = p.link_threshold * 1.25; // bars are drawn against the threshold
  const rows = Object.entries(contrib).map(([k, c]) => `
    <span class="name">${CUE_NAMES[k]}</span>
    <span class="cue-bar"><div style="width:${Math.min((c / scale) * 100, 100)}%;background:${CUE_COLORS[k]}"></div></span>
    <span class="val" title="raw value ${values[k].toFixed(2)}, adds ${c.toFixed(3)}">${values[k].toFixed(2)}</span>`).join("");
  const total = Object.values(contrib).reduce((a, b) => a + b, 0);
  return `${rows}
    <span class="name total">Total cost</span>
    <span class="cue-bar"><div style="width:${Math.min((total / scale) * 100, 100)}%;background:var(--paper)"></div><i class="limit" style="left:80%" title="threshold ${p.link_threshold}"></i></span>
    <span class="val">${total.toFixed(2)}</span>`;
}

function jointHtml(lk, p) {
  const values = { appearance: lk.d_app, color: lk.d_color, time: lk.c_time, motion: lk.c_motion };
  let why = `Moved ${lk.distance_bh} body heights during the gap; up to ${lk.reach_bh} was possible.`;
  if (lk.edge_reentry) why = "Left and came back at the edge of the frame, so the walking distance is not held against them.";
  else if (lk.surprise_bh != null) {
    why = `Reappeared ${lk.surprise_bh} body heights from where they were heading. After a ${lk.gap_s.toFixed(1)} s gap, about ${lk.sigma_bh} is normal.`;
  }
  const filled = lk.direction === "fill" ? `<span class="tag">filled in a gap</span>` : "";
  return `
    <li class="joint">
      <div class="joint-head"><span>Gap of ${lk.gap_s.toFixed(1)} s ${filled}</span><strong>Link confidence ${pct(lk.confidence)}</strong></div>
      <div class="cues">${cueRows(lk.contributions, values, p)}</div>
      <p class="why">${why}</p>
    </li>`;
}

function stepHtml(s) {
  const where = {
    forward: `Looking for what comes after #${s.from_track}`,
    backward: `Looking for what came before #${s.from_track}`,
    fill: s.from_track != null ? `Filling the gap between #${s.from_track} and #${s.to_track}` : "Filling the gaps",
  }[s.direction];
  const outcome = s.chosen != null
    ? `<p class="outcome">Linked #${s.chosen}</p>`
    : `<p class="outcome stop">Stopped: ${esc(s.stop)}</p>`;
  const reasons = Object.entries(s.reasons || {}).map(([r, n]) => `${n} ${esc(r)}`).join(", ");
  const counts = `<p class="counts">${s.considered} tracklet${s.considered === 1 ? "" : "s"} considered${reasons ? `: ${reasons}` : ""}</p>`;
  let table = "";
  if (s.candidates?.length) {
    const rows = s.candidates.map((c) => `
      <tr data-frame="${c.start_frame}" class="${c.status === "linked" ? "linked" : ""}" title="Jump to where #${c.track_id} starts">
        <td>#${c.track_id}</td><td>${c.gap_s.toFixed(1)}</td><td>${c.d_app.toFixed(2)}</td><td>${c.d_color.toFixed(2)}</td>
        <td>${c.c_motion.toFixed(2)}</td><td>${c.cost.toFixed(2)}</td>
        <td class="out">${c.status === "linked" ? "linked" : c.status === "ok" ? "possible" : esc(c.reason)}</td></tr>`).join("");
    table = `<details><summary>Best ${s.candidates.length} candidates</summary>
      <table class="cands"><thead><tr><th>Track</th><th>Gap s</th><th>Look</th><th>Colour</th><th>Move</th><th>Cost</th><th>Outcome</th></tr></thead>
      <tbody>${rows}</tbody></table></details>`;
  }
  return `<div class="step"><strong>${where}</strong>${outcome}${counts}${table}</div>`;
}

// ------------------------------------------------------------------ Pipeline tab

function renderPipeline() {
  const pane = $("pane-pipeline");
  const res = state.mode === "results" ? state.result : null;
  const st = res?.stats;
  const when = (name) => {
    const s = res?.stages?.[name];
    if (!s) return "not run yet";
    return s.cached ? "reused from cache" : `ran in ${s.seconds} s`;
  };
  const facts = (pairs) => `<dl class="facts">${pairs.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
  const w = st?.link.weights;
  const weightBar = w ? `<div class="weights">${Object.entries(w).map(([k, v]) => `<span style="width:${v * 100}%;background:${CUE_COLORS[k]}" title="${CUE_NAMES[k]} ${pct(v)}"></span>`).join("")}</div>
    <div class="legend">${Object.entries(w).map(([k, v]) => `<span><i style="background:${CUE_COLORS[k]}"></i>${CUE_NAMES[k]} ${pct(v)}</span>`).join("")}</div>` : "";

  pane.innerHTML = `
    <p class="hint">What happens to a video, stage by stage. The first three stages are saved per video and settings, so they only run again when their settings change.</p>
    <ol class="stages">
      <li class="stage">
        <div class="stage-head"><h3>Detect people</h3><span class="when">${when("detection")}</span></div>
        <p>YOLO looks at every frame and draws a box around each person, with a confidence score. It knows nothing about who is who.</p>
        ${st ? facts([["Model", `${st.detection.model} at ${st.detection.imgsz} px`], ["Boxes", `${st.detection.boxes.toLocaleString()} (${st.detection.per_frame} per frame)`], ["Speed", `${st.detection.fps} frames/s`], ["Cache key", st.detection.key]]) : ""}
      </li>
      <li class="stage">
        <div class="stage-head"><h3>Track</h3><span class="when">${when("tracking")}</span></div>
        <p>The tracker joins boxes frame to frame using position and overlap (BoT-SORT + OSNet also compares how people look). Each unbroken run is a tracklet. A tracklet ends whenever the tracker loses the person, for example behind someone else. Fewer, longer tracklets leave less for linking to get wrong.</p>
        ${st ? facts([["Tracker", st.tracking.tracker], ["Tracklets", st.tracking.tracklets], ["Typical length", `${st.tracking.median_seconds} s`], ["Lost-track buffer", `${st.tracking.track_buffer} frames`],
          ...(st.tracking.min_iou != null ? [["Smallest overlap", st.tracking.min_iou], ["Weigh by score", st.tracking.fuse_score ? "yes" : "no"]] : []),
          ["Cut at holes over", st.tracking.split_gap_s ? `${st.tracking.split_gap_s} s` : "never"], ["Cache key", st.tracking.key]]) : ""}
        ${cutsHtml(st?.tracking)}
      </li>
      <li class="stage">
        <div class="stage-head"><h3>Describe each tracklet</h3><span class="when">${when("describe")}</span></div>
        <p>The clearest crops of each tracklet go through OSNet, which turns a person's look into 512 numbers. The same crops give upper and lower body colours, and a second detector pass looks for bags and backpacks.</p>
        ${st ? facts([["Appearance model", st.describe.model], ["Crops described", st.describe.crops.toLocaleString()], ["Views kept per tracklet", st.describe.gallery], ["Carrying something", `${st.describe.with_accessories} of ${st.describe.tracklets} tracklets`], ["Cache key", st.describe.key]]) : ""}
      </li>
      <li class="stage">
        <div class="stage-head"><h3>Link tracklets into people</h3><span class="when">${when("link")}</span></div>
        <p>Tracklets are joined into one person per box you drew. Cost mixes four cues; hard rules reject anyone who overlaps in time, could not have walked there, or looks too different. Short gaps are cheap, long ones expensive; where someone reappears is judged against where they were heading.</p>
        ${weightBar}
        ${st ? facts([["Solver", st.link.solver], ["Link threshold", st.link.params.link_threshold], ["Links made", st.link.links], ["Candidates checked", st.link.evaluated]]) : ""}
      </li>
    </ol>
    <h2>Reading the timeline</h2>
    <dl class="readme">
      <dt>Coloured blocks</dt><dd>Tracklets that belong to a person. Paler means lower confidence.</dd>
      <dt>Dotted bridges</dt><dd>A link across a gap, with its confidence.</dd>
      <dt>White marker</dt><dd>The frame where you drew the box.</dd>
      <dt>Empty track</dt><dd>The person was not found there: off screen, hidden, or a link that was not made.</dd>
      <dt>Thin band underneath</dt><dd>Where the person really is, from your labels. Band without a block above it: missed. Block without band: shown as them, but it is not.</dd>
      <dt>Red outline</dt><dd>A tracklet of someone else that was linked in.</dd>
    </dl>`;
}

// Where tracklets were cut because the tracker had lost them for too long (E007).
function cutsHtml(tr) {
  if (!tr || !tr.split_gap_s) return "";
  const cuts = tr.cuts || [];
  if (!cuts.length) return `<p class="note">No tracklet was lost for longer than ${tr.split_gap_s} s, so nothing was cut.</p>`;
  const rows = cuts.map((c) => `<li><b>#${c.track_id}</b> was lost from frame ${c.last_frame} to ${c.next_frame} (${((c.next_frame - c.last_frame) / fps()).toFixed(1)} s); the part after is now <b>#${c.new_id}</b>.</li>`).join("");
  return `<details class="cuts"><summary>${cuts.length} tracklet${cuts.length === 1 ? "" : "s"} cut: ${tr.tracklets_before_split} from the tracker became ${tr.tracklets}</summary>
    <p class="note">Each cut is a place where the tracker re-found a lost track by position alone. Linking now decides whether both parts are the same person.</p>
    <ul>${rows}</ul></details>`;
}

// Header strip: which stage is running, done, or reused.
function renderPipelineStrip(run) {
  document.querySelectorAll("#pipeline li").forEach((li) => {
    const name = li.dataset.stage;
    const s = run?.stages?.[name];
    li.className = "";
    li.querySelector("small").textContent = "";
    if (!run) return;
    if (run.status === "running" && run.stage === name) li.classList.add("running");
    else if (s) {
      li.classList.add(s.cached ? "cached" : "done");
      li.querySelector("small").textContent = s.cached ? "cached" : `${s.seconds}s`;
    }
  });
}

// ------------------------------------------------------------------ Scores tab

// The settings that differ between experiments, in words.
function settingsSummary(s) {
  const st = s.stitching || {};
  const parts = [`${s.model} ${s.imgsz}px`, { bytetrack: "ByteTrack", botsort: "BoT-SORT", botsort_reid: "BoT-SORT+OSNet" }[s.tracker || "bytetrack"]];
  if (s.fuse_score === false) parts.push("no score weighting");
  if (s.match_thresh != null && Math.abs(s.match_thresh - 0.8) > 1e-6) parts.push(`min IoU ${(1 - s.match_thresh).toFixed(2)}`);
  parts.push(s.split_gap_s ? `cut at ${s.split_gap_s} s holes` : "no cutting");
  parts.push({ greedy: "greedy", greedy_fill: "greedy+fill", global: "global" }[st.solver || "greedy"]);
  if (st.time_cost === "linear" || !st.time_cost) parts.push("linear time");
  if (st.motion_cost === "reach" || !st.motion_cost) parts.push("reach motion");
  if (st.appearance_centering === false || st.appearance_centering == null) parts.push("raw appearance");
  if (st.link_threshold != null && st.link_threshold !== 0.45) parts.push(`threshold ${st.link_threshold}`);
  return parts.join(", ");
}

function renderScores() {
  const pane = $("pane-scores");
  if (!state.video) { pane.innerHTML = `<p class="hint">Open a video to compare its runs.</p>`; return; }
  const rows = state.scores.filter((r) => r.summary);
  const labelled = state.scores.some((r) => r.summary);
  let table = `<p class="note">No labels for this video yet. Open a run, go to People, and press "Label this person" on someone. Then every run of this video gets scored here.</p>`;
  if (labelled) {
    const best = Math.max(...rows.map((r) => r.summary.idf1));
    table = `
      <table class="scores">
        <thead><tr><th>Run</th><th title="Identity F1 over frames, averaged over labelled people">IDF1</th><th title="Of the frames shown as the person, how many were right">Right</th><th title="Of the person's true frames, how many were found">Found</th><th title="Tracklets of someone else linked in">Wrong</th></tr></thead>
        <tbody>${rows.map((r) => `
          <tr data-run="${r.id}" class="${r.id === state.run?.id ? "current" : ""}">
            <td><span class="when">${fmtDate(r.created)}</span><span class="what">${esc(settingsSummary(r.settings))}</span></td>
            <td class="num ${r.summary.idf1 === best ? "best" : ""}">${score(r.summary.idf1)}</td>
            <td class="num">${pct(r.summary.precision)}</td>
            <td class="num">${pct(r.summary.coverage)}</td>
            <td class="num">${r.summary.wrong_tracklets}</td>
          </tr>`).join("")}</tbody>
      </table>
      <p class="note">Each row is one run, scored against your labels. Change one setting at a time and re-run, so each row differs from the one before by one thing. That is an ablation; write the winners into the journal.</p>`;
  }

  let sep = `<p class="note">Open a finished run to see how well each cue tells people apart in this video.</p>`;
  if (state.mode === "results" && state.run) {
    if (!state.separation || state.separation.loading) {
      sep = `<p class="note">Measuring…</p>`;
      if (!state.separation) {
        state.separation = { loading: true };
        loadSeparation();
      }
    } else if (state.separation.error) {
      sep = `<p class="problem">${esc(state.separation.error)}</p>`;
    } else {
      sep = separationHtml(state.separation);
    }
  }
  pane.innerHTML = `
    <h2>Runs on this video</h2>${table}
    <h2>Can each cue tell people apart?</h2>${sep}`;
  pane.querySelectorAll("tr[data-run]").forEach((tr) => {
    tr.onclick = () => {
      const run = state.runs.find((r) => r.id === tr.dataset.run);
      if (run) openRun(run);
    };
  });
  pane.querySelectorAll(".hist").forEach(bindHistogram);
}

async function loadSeparation() {
  const rid = state.run?.id;
  try {
    const sep = await api(`/api/runs/${rid}/separation`);
    if (state.run?.id === rid) state.separation = sep;
  } catch (err) {
    if (state.run?.id === rid) state.separation = { error: `Could not measure: ${err.message}` };
  }
  if (state.tab === "scores") renderScores();
}

function separationHtml(sep) {
  const c = sep.counts;
  const intro = `<p class="note">Distances for pairs of tracklets: ${c.different} pairs on screen together (certainly different people), ${c.same_split} tracklets split into early and late crops, and ${c.same_labels} pairs from your labels. A cue is useful when the coloured lines sit left of the grey area. AUC is the chance that a same-person pair is closer than a different-person pair: 0.5 is a coin toss, 1 is perfect.</p>`;
  if (!c.same_split && !c.same_labels) {
    return `${intro}<p class="problem">No same-person pairs: this run's describe stage is from before the gallery kept crop times. Re-run to rebuild it.</p>`;
  }
  const params = state.result?.stats?.link?.params || {};
  const blocks = Object.entries(sep.cues).map(([key, cue]) => {
    const now = key.startsWith("appearance")
      ? `Current limit for "looks too different": ${params.max_appearance_distance ?? "–"}${(key === "appearance_centered") === !!params.appearance_centering ? " (this run uses this version)" : ""}.`
      : "";
    const verdict = cue.auc == null ? "Not enough pairs yet."
      : `AUC ${cue.auc.toFixed(2)}. The best cut is ${cue.threshold}: it keeps ${pct(cue.tpr)} of same-person pairs and lets in ${pct(cue.fpr)} of different-person pairs. ${now}`;
    return `<figure class="sep">
      <figcaption><strong>${esc(cue.label)}</strong><span>${verdict}</span></figcaption>
      ${histogramSvg(sep.bins, cue)}
    </figure>`;
  }).join("");
  const legend = Object.entries(SEP_SERIES)
    .filter(([g]) => c[g])
    .map(([, s]) => `<span><svg width="22" height="10" aria-hidden="true">${s.dash
      ? `<line x1="1" y1="5" x2="21" y2="5" stroke="${s.color}" stroke-width="2" stroke-dasharray="${s.dash}"/>`
      : `<line x1="1" y1="5" x2="21" y2="5" stroke="${s.color}" stroke-width="2"/>`}</svg>${esc(s.label)}</span>`).join("");
  return `${intro}<div class="sep-legend">${legend}</div>${blocks}`;
}

// Step histograms on a shared 0..1 distance axis. Grey area = different people.
function histogramSvg(bins, cue) {
  const W = 340, H = 120, L = 6, R = 6, T = 8, B = 20;
  const n = bins.length - 1;
  const x = (v) => L + v * (W - L - R);
  const groups = Object.keys(SEP_SERIES).filter((g) => cue.hist[g] && cue.hist[g].some((v) => v > 0));
  const top = Math.max(0.05, ...groups.flatMap((g) => cue.hist[g]));
  const y = (v) => T + (1 - v / top) * (H - T - B);
  const step = (h) => h.map((v, i) => `L${x(bins[i]).toFixed(1)},${y(v).toFixed(1)} L${x(bins[i + 1]).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  let paths = "";
  for (const g of groups) {
    const s = SEP_SERIES[g];
    const d = `M${x(0)},${y(0)} ${step(cue.hist[g])} L${x(1)},${y(0)}`;
    paths += g === "different"
      ? `<path d="${d} Z" fill="${s.color}" fill-opacity="0.35" stroke="${s.color}" stroke-width="1.5"/>`
      : `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>`;
  }
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((v) => `<text x="${x(v)}" y="${H - 5}" text-anchor="middle">${v}</text>`).join("");
  const cut = cue.threshold != null ? `<line x1="${x(cue.threshold)}" x2="${x(cue.threshold)}" y1="${T - 4}" y2="${H - B}" class="cut"/><text x="${x(cue.threshold) + 4}" y="${T + 6}" class="cut-label">best cut</text>` : "";
  const hits = Array.from({ length: n }, (_, i) => `<rect x="${x(bins[i])}" y="${T}" width="${x(bins[i + 1]) - x(bins[i])}" height="${H - T - B}" data-i="${i}"/>`).join("");
  return `<div class="hist" data-cue='${esc(JSON.stringify({ bins, hist: cue.hist, groups }))}'>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(cue.label)} distance histograms">
      <line x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}" class="axis"/>
      ${paths}${cut}${ticks}<g class="hits">${hits}</g>
    </svg><div class="tip" hidden></div></div>`;
}

function bindHistogram(el) {
  const data = JSON.parse(el.dataset.cue);
  const tip = el.querySelector(".tip");
  el.querySelectorAll(".hits rect").forEach((r) => {
    r.addEventListener("mouseenter", () => {
      const i = +r.dataset.i;
      el.querySelectorAll(".hits rect").forEach((o) => o.classList.toggle("on", o === r));
      tip.innerHTML = `<b>distance ${data.bins[i]} to ${data.bins[i + 1]}</b>${data.groups.map((g) => `<span>${esc(SEP_SERIES[g].label)}: ${pct(data.hist[g][i])}</span>`).join("")}`;
      tip.hidden = false;
    });
  });
  el.addEventListener("mouseleave", () => {
    tip.hidden = true;
    el.querySelectorAll(".hits rect").forEach((o) => o.classList.remove("on"));
  });
}

// ------------------------------------------------------------------ Settings tab

function buildSliders() {
  const make = (def) => `
    <label class="slider">${def.label}<output id="out-${def.key}"></output>
      <input type="range" id="s-${def.key}" min="${def.min}" max="${def.max}" step="${def.step}" value="${def.value}">
      <small>${def.help}</small></label>`;
  $("weightSliders").innerHTML = WEIGHT_SLIDERS.map(make).join("");
  $("limitSliders").innerHTML = LIMIT_SLIDERS.map(make).join("");
  [...WEIGHT_SLIDERS, ...LIMIT_SLIDERS].forEach((d) => ($(`s-${d.key}`).oninput = updateSliderLabels));
  updateSliderLabels();
}

function updateSliderLabels() {
  const total = WEIGHT_SLIDERS.reduce((s, d) => s + +$(`s-${d.key}`).value, 0) || 1;
  WEIGHT_SLIDERS.forEach((d) => ($(`out-${d.key}`).textContent = pct(+$(`s-${d.key}`).value / total)));
  LIMIT_SLIDERS.forEach((d) => {
    const v = +$(`s-${d.key}`).value;
    $(`out-${d.key}`).textContent = d.unit ? `${v} ${d.unit}` : v.toFixed(2);
  });
}

function currentSettings() {
  const stitching = {};
  [...WEIGHT_SLIDERS, ...LIMIT_SLIDERS].forEach((d) => (stitching[d.key] = +$(`s-${d.key}`).value));
  Object.assign(stitching, {
    solver: $("solver").value,
    time_cost: $("timeCost").value,
    motion_cost: $("motionCost").value,
    appearance_centering: $("centering").checked,
  });
  return {
    model: $("model").value,
    imgsz: +$("imgsz").value,
    tracker: $("tracker").value,
    track_buffer: +$("trackBuffer").value,
    match_thresh: Math.round((1 - +$("minIou").value) * 1000) / 1000,
    fuse_score: $("fuseScore").checked,
    proximity_thresh: +$("proximity").value,
    split_gap_s: +$("splitGap").value,
    reid_model: $("reidModel").value,
    accessories: $("accessories").checked,
    stitching,
  };
}

function syncTrackerFields() {
  $("proximityField").hidden = $("tracker").value !== "botsort_reid";
}
$("tracker").onchange = syncTrackerFields;
$("resetSettings").onclick = () => {
  $("settingsForm").reset(); // back to the defaults written in the HTML
  syncTrackerFields();
  updateSliderLabels();
};

function applySettings(s) {
  if (!s) return;
  $("model").value = s.model ?? $("model").value;
  $("imgsz").value = String(s.imgsz ?? $("imgsz").value);
  $("trackBuffer").value = s.track_buffer ?? $("trackBuffer").value;
  if (s.reid_model) $("reidModel").value = s.reid_model;
  if (s.accessories != null) $("accessories").checked = s.accessories;
  // runs made before a setting existed used the first version of it
  $("tracker").value = s.tracker || "bytetrack";
  $("minIou").value = s.match_thresh != null ? Math.round((1 - s.match_thresh) * 100) / 100 : 0.2;
  $("fuseScore").checked = s.fuse_score ?? true;
  $("proximity").value = s.proximity_thresh ?? 0.5;
  $("splitGap").value = s.split_gap_s ?? 0;
  const st = s.stitching || {};
  $("solver").value = st.solver || "greedy";
  $("timeCost").value = st.time_cost || "linear";
  $("motionCost").value = st.motion_cost || "reach";
  $("centering").checked = st.appearance_centering ?? false;
  for (const d of [...WEIGHT_SLIDERS, ...LIMIT_SLIDERS]) {
    if (st[d.key] != null) $(`s-${d.key}`).value = st[d.key];
  }
  syncTrackerFields();
  updateSliderLabels();
}

// ------------------------------------------------------------------ timeline

function tickStep(duration) {
  return [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1200].find((s) => duration / s <= 9) || 1800;
}

function renderTimeline() {
  const el = $("timeline");
  if (!state.video) { el.innerHTML = `<p class="tl-empty">The timeline appears once a video is open.</p>`; return; }
  const n = Math.max(lastFrame(), 1);
  const at = (f) => `${(f / n) * 100}%`;
  const duration = n / fps();
  const step = tickStep(duration);
  let ticks = "";
  for (let s = 0; s <= duration; s += step) ticks += `<span class="tl-tick" style="left:${(s / duration) * 100}%">${fmtTime(s).replace(/\.0$/, "")}</span>`;

  let lanes = "";
  const review = state.mode === "results" && state.result;
  if (review) {
    state.result.targets.forEach((t, i) => {
      const id = t.identity;
      const ev = state.evaluation?.targets?.[i];
      const wrong = new Set(ev?.scores?.wrong_tracklets || []);
      let inner = `<span class="pin" style="left:${at(t.frame)}" title="You drew the box here"></span>`;
      // ground truth: what you ticked (while labelling) or your saved labels
      let truth = null;
      if (state.labeling?.index === i) {
        truth = [...state.labeling.tids].flatMap((tid) => state.tidSegments[tid] || []);
      } else if (ev?.scores) {
        truth = ev.scores.truth_segments;
      }
      for (const [s, e] of truth || []) {
        inner += `<span class="truth" style="left:${at(s)};width:${Math.max(((e - s + 1) / n) * 100, 0.2)}%" title="Labelled as ${esc(t.name)}, ${frameTime(s)} to ${frameTime(e)}"></span>`;
      }
      if (id) {
        for (const [s, e, tid, c] of t.segments) {
          const anchor = (tid === id.anchor ? " anchor" : "") + (wrong.has(tid) ? " wrong" : "");
          inner += `<span class="clip${anchor}" style="--c:${t.color};left:${at(s)};width:${Math.max(((e - s + 1) / n) * 100, 0.25)}%;background:color-mix(in srgb, ${t.color} ${Math.round(35 + c * 65)}%, #25292f);color:${c >= 0.5 ? "#15171b" : "#ebe7dd"}" title="Tracklet #${tid}, ${frameTime(s)} to ${frameTime(e)}, confidence ${pct(c)}">#${tid}</span>`;
        }
        for (const lk of id.links) {
          const a = id.members.find((m) => m.track_id === lk.from_track);
          const b = id.members.find((m) => m.track_id === lk.to_track);
          if (!a || !b) continue;
          inner += `<span class="bridge" style="--c:${t.color};left:${at(a.end_frame)};width:${((b.start_frame - a.end_frame) / n) * 100}%" title="Link #${lk.from_track} to #${lk.to_track}, gap ${lk.gap_s.toFixed(1)} s, confidence ${pct(lk.confidence)}"><span>${pct(lk.confidence)}</span></span>`;
        }
      }
      const tag = ev?.scores ? `IDF1 ${score(ev.scores.idf1)}` : id ? pct(id.min_confidence) : "no match";
      const tagTitle = ev?.scores ? "Identity F1 against your labels" : "Weakest link confidence";
      lanes += `<div class="tl-lane${truth ? " has-truth" : ""}"><div class="tl-label"><b style="--c:${t.color}"></b><span>${esc(t.name)}</span><em title="${tagTitle}">${tag}</em></div><div class="tl-track">${inner}</div></div>`;
    });
  } else {
    for (const t of state.targets) {
      lanes += `<div class="tl-lane"><div class="tl-label"><b style="--c:${t.color}"></b><span>${esc(t.name)}</span></div><div class="tl-track"><span class="pin" style="left:${at(t.frame)}" title="Drawn here"></span></div></div>`;
    }
    if (!state.targets.length) lanes = `<p class="tl-empty">People you draw appear here as lanes. After a run, each lane shows where that person was found.</p>`;
  }

  el.innerHTML = `<div class="tl-body"><div class="tl-ruler"><span></span><div class="tl-ticks">${ticks}</div></div>${lanes}<div class="tl-head"></div></div>`;
  el.querySelectorAll(".tl-track, .tl-ticks").forEach((track) => {
    track.onclick = (e) => {
      const r = track.getBoundingClientRect();
      seekFrame(((e.clientX - r.left) / r.width) * n);
    };
  });
  updateFrameUI();
}

// ------------------------------------------------------------------ modes and tabs

function setMode(mode) {
  state.mode = mode;
  if (mode !== "results") state.labeling = null;
  document.querySelectorAll(".segmented button").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  $("player").classList.toggle("review", mode === "results");
  document.querySelector(".modebar").classList.toggle("select", mode !== "results");
  renderAll();
  refreshExport();
}

// ------------------------------------------------------------------ video export
// The lab draws boxes live over the one shared video; this writes them into an mp4 file.
// "Other tracks" decides whether everyone else's grey boxes go in too (a separate file).

let exportTimer = null;
const exportOthers = () => $("showAll").checked;

async function refreshExport() {
  clearTimeout(exportTimer);
  const run = state.run;
  if (!run || state.mode !== "results" || !state.result) return showExport({ status: "none" });
  let s;
  try { s = await api(`/api/runs/${run.id}/render?others=${exportOthers()}`); } catch { s = { status: "none" }; }
  if (state.run?.id === run.id) showExport(s); // ignore answers for a run no longer open
}

function showExport(s) {
  const btn = $("exportBtn");
  const link = $("exportLink");
  const others = exportOthers() ? ", other tracks included" : "";
  btn.hidden = s.status === "done";
  link.hidden = s.status !== "done";
  btn.disabled = s.status === "running" || !state.result;
  btn.textContent = s.status === "running" ? `Rendering ${pct(s.progress || 0)}`
    : s.status === "failed" ? "Export failed: try again" : "Export video";
  btn.title = s.status === "failed" ? s.error || "" : `Write this run as an mp4 with the boxes, names and confidence burned in${others}`;
  if (s.status === "done") {
    link.href = s.url;
    link.textContent = `Download video (${s.size_mb} MB)`;
    link.title = `This run as an mp4${others}`;
  }
  if (s.status === "running") exportTimer = setTimeout(refreshExport, 800);
}

$("exportBtn").onclick = async () => {
  if (!state.run) return;
  try {
    showExport(await api(`/api/runs/${state.run.id}/render?others=${exportOthers()}`, { method: "POST" }));
  } catch (err) {
    setStatus(`Could not export the video: ${err.message}`, true);
  }
};
$("showAll").addEventListener("change", refreshExport);

function setTab(tab) {
  state.tab = tab;
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === tab));
  ["people", "links", "pipeline", "scores", "settings"].forEach((t) => ($(`pane-${t}`).hidden = t !== tab));
  if (tab === "links") renderLinks();
  if (tab === "pipeline") renderPipeline();
  if (tab === "scores") renderScores();
}

function renderAll() {
  renderPeople();
  renderLinks();
  renderPipeline();
  if (state.tab === "scores") renderScores();
  renderTimeline();
  draw();
}

function renderRunButton() {
  const btn = $("runBtn");
  const review = state.mode === "results" && state.run;
  btn.textContent = review ? "Re-run with these settings" : "Run on this video";
  btn.disabled = !!state.poll || !!state.labeling || !state.video || (review ? false : !state.targets.length);
}

document.querySelectorAll(".segmented button").forEach((b) => (b.onclick = () => !b.disabled && setMode(b.dataset.mode)));
document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => setTab(b.dataset.tab)));

// ------------------------------------------------------------------ runs

async function loadRuns() {
  if (!state.video) return;
  state.runs = await api(`/api/runs?video_id=${state.video.id}`);
  renderRuns();
  loadScores(); // IDF1 per run, once there are labels
}

function renderRuns() {
  const list = $("runList");
  $("runCount").textContent = state.runs.length || "";
  if (!state.runs.length) {
    list.innerHTML = `<li class="empty-note">No runs yet. Draw boxes on the video, then run.</li>`;
    return;
  }
  list.innerHTML = "";
  for (const run of state.runs) {
    const s = run.settings;
    const counts = new Map((run.summary || []).map((x) => [x.name, x.track_ids.length]));
    const chips = run.targets.map((t) => {
      const n = counts.get(t.name);
      return `<span class="chip" style="--c:${t.color}" title="${n != null ? `${n} tracklets linked` : ""}">${esc(t.name)}</span>`;
    }).join("");
    const li = document.createElement("li");
    li.className = state.run?.id === run.id ? "on" : "";
    const summary = state.scores.find((r) => r.id === run.id)?.summary;
    const badge = summary
      ? `<span class="badge idf1" title="Identity F1 against your labels">IDF1 ${score(summary.idf1)}</span>`
      : `<span class="badge ${run.status}">${run.status}</span>`;
    li.innerHTML = `
      <div class="row"><span class="title">${fmtDate(run.created)}</span>${badge}</div>
      <div class="sub">${esc(settingsSummary(s))}${run.seconds ? `, ${run.seconds} s` : ""}</div>
      <div class="chips">${chips}</div>
      <div class="run-actions">
        <button class="btn small" data-act="rerun" title="Same people, current settings">Re-run</button>
        <button class="btn ghost" data-act="delete" title="Delete run" aria-label="Delete run">✕</button>
      </div>`;
    li.onclick = () => openRun(run);
    li.querySelector('[data-act="rerun"]').onclick = (e) => { e.stopPropagation(); rerun(run); };
    li.querySelector('[data-act="delete"]').onclick = async (e) => {
      e.stopPropagation();
      await api(`/api/runs/${run.id}`, { method: "DELETE" });
      if (state.run?.id === run.id) {
        Object.assign(state, { run: null, result: null, owner: new Map(), evaluation: null, separation: null, labeling: null });
        $("resultsTab").disabled = true;
        renderPipelineStrip(null);
        setMode("select");
      }
      loadRuns();
    };
    list.appendChild(li);
  }
}

async function openRun(run) {
  Object.assign(state, { run, evaluation: null, separation: null, labeling: null });
  state.targets = run.targets.map((t) => ({ ...t })); // editable copy for "Pick people"
  applySettings(run.settings);
  renderRuns();
  renderPipelineStrip(run);
  if (run.status === "failed") {
    setStatus(`Run failed: ${(run.error || "").split("\n")[0]}`, true);
    console.error(run.error);
    setMode("select");
    return;
  }
  if (run.status !== "done") { startPolling(run.id); return; }
  const result = await api(`/api/runs/${run.id}/result`);
  if (!result.stats) {
    setStatus("This run was made by an older version of the lab. Re-run it to see the new results.", true);
    setMode("select");
    return;
  }
  state.result = result;
  state.tidSegments = buildTidSegments(result);
  state.owner = new Map();
  result.targets.forEach((t, index) => t.identity?.members.forEach((member) => state.owner.set(member.track_id, { target: t, index, member })));
  state.focus = 0;
  $("resultsTab").disabled = false;
  setMode("results");
  seekFrame(result.targets[0]?.frame ?? 0);
  setStatus(`Showing run from ${fmtDate(run.created)}`);
  loadEvaluation(); // scores against the labels, if there are any
}

async function postJSON(path, body) {
  return api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}

$("runBtn").onclick = async () => {
  try {
    if (state.mode === "results" && state.run) return rerun(state.run);
    const run = await postJSON("/api/runs", {
      video_id: state.video.id,
      targets: state.targets.map(({ name, color, frame, box, thumb }) => ({ name, color, frame, box, thumb })),
      ...currentSettings(),
    });
    startPolling(run.id);
  } catch (err) {
    setStatus(`Could not start the run: ${err.message}`, true);
  }
};

async function rerun(run) {
  try {
    const next = await postJSON(`/api/runs/${run.id}/rerun`, currentSettings());
    startPolling(next.id);
  } catch (err) {
    setStatus(`Could not re-run: ${err.message}`, true);
  }
}

function startPolling(runId) {
  stopPolling();
  $("progress").hidden = false;
  loadRuns();
  const tick = async () => {
    try {
      const run = await api(`/api/runs/${runId}`);
      $("progressFill").style.width = pct(run.progress);
      $("progressText").textContent = `${run.stage}, ${pct(run.progress)}`;
      renderPipelineStrip(run);
      setStatus(`Running: ${run.stage}`);
      if (run.status === "done" || run.status === "failed") {
        stopPolling();
        await loadRuns();
        await openRun(run);
        if (run.status === "done") setStatus(`Run finished in ${run.seconds} s`);
      }
    } catch (err) {
      stopPolling();
      setStatus(`Lost contact with the server: ${err.message}`, true);
    }
  };
  state.poll = setInterval(tick, 700);
  tick();
  renderRunButton();
}

function stopPolling() {
  if (state.poll) clearInterval(state.poll);
  state.poll = null;
  $("progress").hidden = true;
  renderRunButton();
}

// ------------------------------------------------------------------ start

buildSliders();
syncTrackerFields();
setTab("people");
renderAll();
(async () => {
  try {
    await loadVideos();
    if (state.videos.length) await selectVideo(state.videos[0]);
    else setStatus("Upload a video to begin.");
  } catch (err) {
    setStatus(`Server not reachable: ${err.message}`, true);
  }
})();
