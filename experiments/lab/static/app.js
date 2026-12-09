// TraceID Lab: upload a video, draw boxes on people, run tracking, review runs.
// Plain JS, no build step. Talks to experiments/lab/server.py.

const COLORS = ["#2dd4bf", "#f59e0b", "#f472b6", "#a78bfa", "#38bdf8", "#a3e635", "#fb7185", "#facc15"];
const $ = (id) => document.getElementById(id);
const video = $("video");
const canvas = $("overlay");
const ctx = canvas.getContext("2d");

const state = {
  videos: [],
  video: null,      // info of the selected video
  runs: [],
  mode: "select",   // "select" | "results"
  targets: [],      // targets being drawn: {name, color, frame, box:[x1,y1,x2,y2], thumb}
  run: null,        // opened run
  result: null,     // its result.json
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
  el.classList.toggle("error", error);
}

const fps = () => state.video?.fps || 30;
const lastFrame = () => Math.max((state.video?.frames || 1) - 1, 0);
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function fmtTime(sec) {
  const m = Math.floor(sec / 60);
  const s = (sec - m * 60).toFixed(1).padStart(4, "0");
  return `${String(m).padStart(2, "0")}:${s}`;
}

function fmtDate(iso) {
  return new Date(iso).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

// ------------------------------------------------------------------ videos

async function loadVideos() {
  state.videos = await api("/api/videos");
  renderVideos();
}

function renderVideos() {
  const list = $("videoList");
  list.innerHTML = "";
  if (!state.videos.length) {
    list.innerHTML = `<p class="muted small">No videos yet.</p>`;
    return;
  }
  for (const v of state.videos) {
    const li = document.createElement("li");
    li.className = state.video?.id === v.id ? "active" : "";
    li.innerHTML = `
      <div class="row"><span class="title">${esc(v.name)}</span>
        <button class="btn btn-ghost" title="Delete video and its runs">×</button></div>
      <div class="meta">${v.width}×${v.height} · ${v.fps.toFixed(1)} fps · ${fmtTime(v.duration)}</div>`;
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
  state.video = v;
  state.targets = [];
  state.run = null;
  state.result = null;
  $("resultsTab").disabled = true;
  $("emptyState").hidden = true;
  $("videoTitle").textContent = `${v.name}  ·  ${v.frames} frames`;
  $("scrubber").max = lastFrame();
  video.src = `/api/videos/${v.id}/file`;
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
  // Land in the middle of the frame so the browser shows exactly frame f.
  video.currentTime = (f + 0.5) / fps();
  state.frame = f;
  updateFrameUI();
}

function updateFrameUI() {
  $("scrubber").value = state.frame;
  $("frameLabel").textContent = `frame ${state.frame} / ${lastFrame()} · ${fmtTime(state.frame / fps())}`;
  const pct = (state.frame / Math.max(lastFrame(), 1)) * 100;
  document.querySelectorAll(".tl-head").forEach((el) => (el.style.left = `${pct}%`));
  renderHint();
}

video.addEventListener("loadedmetadata", () => { resizeCanvas(); seekFrame(0); });
video.addEventListener("seeked", () => {
  if (video.paused) state.frame = Math.floor(video.currentTime * fps() + 1e-6);
  updateFrameUI();
  draw();
});
video.addEventListener("pause", () => {
  $("playPause").textContent = "▶";
  state.frame = Math.floor(video.currentTime * fps() + 1e-6);
  updateFrameUI();
  draw();
});
video.addEventListener("play", () => {
  $("playPause").textContent = "⏸";
  if ("requestVideoFrameCallback" in video) video.requestVideoFrameCallback(onVideoFrame);
  else requestAnimationFrame(onAnimationFrame);
});

function onVideoFrame(_now, meta) {
  if (video.paused) return;
  state.frame = Math.round(meta.mediaTime * fps());
  updateFrameUI();
  draw();
  video.requestVideoFrameCallback(onVideoFrame);
}

function onAnimationFrame() {
  if (video.paused) return;
  state.frame = Math.floor(video.currentTime * fps());
  updateFrameUI();
  draw();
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
  const vw = state.video.width;
  const vh = state.video.height;
  const s = Math.min(r.width / vw, r.height / vh);
  return { s, ox: (r.width - vw * s) / 2, oy: (r.height - vh * s) / 2, rect: r };
}

function toVideoXY(e) {
  const v = view();
  const x = (e.clientX - v.rect.left - v.ox) / v.s;
  const y = (e.clientY - v.rect.top - v.oy) / v.s;
  return [clamp(x, 0, state.video.width), clamp(y, 0, state.video.height)];
}

// ------------------------------------------------------------------ drawing boxes

canvas.addEventListener("mousedown", (e) => {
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
  addTarget(box);
});

function addTarget(box) {
  const i = state.targets.length;
  state.targets.push({
    name: `Person ${i + 1}`,
    color: COLORS[i % COLORS.length],
    frame: state.frame,
    box: box.map((v) => Math.round(v * 10) / 10),
    thumb: cropThumb(box),
  });
  renderTargets();
  draw();
}

function cropThumb([x1, y1, x2, y2]) {
  const w = x2 - x1;
  const h = y2 - y1;
  const c = document.createElement("canvas");
  c.width = 96;
  c.height = Math.max(1, Math.round((96 * h) / w));
  c.getContext("2d").drawImage(video, x1, y1, w, h, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.85);
}

function drawBox(box, color, label, v, { width = 2, dashed = false, alpha = 1 } = {}) {
  const [x1, y1, x2, y2] = box;
  const x = v.ox + x1 * v.s;
  const y = v.oy + y1 * v.s;
  const w = (x2 - x1) * v.s;
  const h = (y2 - y1) * v.s;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dashed ? [6, 4] : []);
  ctx.strokeRect(x, y, w, h);
  if (label) {
    ctx.font = "600 12px system-ui, sans-serif";
    const tw = ctx.measureText(label).width + 10;
    const ly = y - 18 < 0 ? y + 1 : y - 18;
    ctx.fillStyle = color;
    ctx.fillRect(x - width / 2, ly, tw, 17);
    ctx.fillStyle = "#0d1117";
    ctx.fillText(label, x + 5 - width / 2, ly + 13);
  }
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
      drawBox([Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.max(d.x0, d.x1), Math.max(d.y0, d.y1)],
        "#2dd4bf", null, v, { dashed: true });
    }
    return;
  }

  if (!state.result) return;
  const rows = state.result.tracks[state.frame] || [];
  const owner = new Map();
  state.result.targets.forEach((t) => t.track_ids.forEach((id) => owner.set(id, t)));
  const showAll = $("showAll").checked;
  for (const [tid, x1, y1, x2, y2] of rows) {
    const t = owner.get(tid);
    if (t) drawBox([x1, y1, x2, y2], t.color, `${t.name} · #${tid}`, v, { width: 3 });
    else if (showAll) drawBox([x1, y1, x2, y2], "#8b9bb0", `#${tid}`, v, { width: 1, alpha: 0.8 });
  }
}

$("showAll").onchange = draw;

// ------------------------------------------------------------------ targets panel

function renderHint() {
  let text = "Upload or choose a video.";
  if (state.video && state.mode === "select") {
    text = video.paused
      ? "Drag a box around a person. Add as many as you like, on any frame. ←/→ step frames."
      : "Pause the video to draw boxes.";
  } else if (state.mode === "results") {
    text = "Each target follows one ByteTrack ID (baseline). When the ID is lost, so is the target.";
  }
  $("hint").textContent = text;
}

function renderTargets() {
  const results = state.mode === "results" && state.result;
  const items = results ? state.result.targets : state.targets;
  const list = $("targetList");
  list.innerHTML = "";
  $("targetCount").textContent = items.length ? `${items.length} target${items.length > 1 ? "s" : ""}` : "";

  items.forEach((t, i) => {
    const li = document.createElement("li");
    li.className = "target";
    li.style.borderLeftColor = t.color;
    let meta;
    if (!results) {
      const [x1, y1, x2, y2] = t.box;
      meta = `<div class="meta">frame <span class="link" data-frame="${t.frame}">${t.frame}</span>
              · ${Math.round(x2 - x1)}×${Math.round(y2 - y1)} px</div>`;
    } else if (!t.track_ids.length) {
      meta = `<div class="meta nomatch">No track overlaps this box (IoU &lt; 0.3) near frame ${t.frame}.</div>`;
    } else {
      const secs = t.frames_tracked / fps();
      const ended = t.last < lastFrame() - 2;
      meta = `
        <div class="meta">track <b>#${t.track_ids.join(", #")}</b> · IoU ${t.match_iou.toFixed(2)}</div>
        <div class="meta">seen <span class="link" data-frame="${t.first}">${fmtTime(t.first / fps())}</span>
          → <span class="link" data-frame="${t.last}">${fmtTime(t.last / fps())}</span> · ${secs.toFixed(1)}s tracked</div>
        ${t.segments.length > 1 ? `<div class="meta">${t.segments.length - 1} short gap(s) bridged</div>` : ""}
        ${ended ? `<div class="meta lost">track ended at frame <span class="link" data-frame="${t.last}">${t.last}</span>: left the scene or ID lost?</div>` : ""}`;
    }
    li.innerHTML = `
      <img src="${t.thumb}" alt="">
      <div><input value="${esc(t.name)}" ${results ? "disabled" : ""}>${meta}</div>
      ${results ? "" : `<button class="btn btn-ghost" title="Remove">×</button>`}`;
    li.querySelectorAll(".link").forEach((a) => (a.onclick = () => seekFrame(+a.dataset.frame)));
    if (!results) {
      li.querySelector("input").oninput = (e) => { t.name = e.target.value; draw(); };
      li.querySelector("button").onclick = () => { state.targets.splice(i, 1); renderTargets(); draw(); };
    }
    list.appendChild(li);
  });

  $("runBtn").disabled = !(state.video && state.targets.length && state.mode === "select" && !state.poll);
  renderHint();
}

// ------------------------------------------------------------------ timeline

function renderTimeline() {
  const el = $("timeline");
  if (state.mode !== "results" || !state.result) {
    el.innerHTML = `<p class="muted small">The timeline of each target appears here after a run.</p>`;
    return;
  }
  const n = Math.max(lastFrame(), 1);
  el.innerHTML = "";
  for (const t of state.result.targets) {
    const row = document.createElement("div");
    row.className = "tl-row";
    const segs = t.segments.map(([s, e]) =>
      `<div class="tl-seg" style="left:${(s / n) * 100}%;width:${Math.max(((e - s + 1) / n) * 100, 0.3)}%;background:${t.color}"></div>`).join("");
    row.innerHTML = `
      <span class="tl-name" style="color:${t.color}">${esc(t.name)}</span>
      <div class="tl-bar" title="Click to jump">${segs}
        <div class="tl-mark" style="left:${(t.frame / n) * 100}%;background:#e6edf3;opacity:.5" title="Box drawn here"></div>
        <div class="tl-head"></div>
      </div>`;
    row.querySelector(".tl-bar").onclick = (e) => {
      const r = e.currentTarget.getBoundingClientRect();
      seekFrame(((e.clientX - r.left) / r.width) * n);
    };
    el.appendChild(row);
  }
  updateFrameUI();
}

// ------------------------------------------------------------------ modes

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.mode === mode));
  $("player").classList.toggle("results", mode === "results");
  $("showAllWrap").style.visibility = mode === "results" ? "visible" : "hidden";
  renderTargets();
  renderTimeline();
  draw();
}

document.querySelectorAll(".tab").forEach((tab) => {
  tab.onclick = () => !tab.disabled && setMode(tab.dataset.mode);
});

// ------------------------------------------------------------------ runs

async function loadRuns() {
  if (!state.video) return;
  state.runs = await api(`/api/runs?video_id=${state.video.id}`);
  renderRuns();
}

function renderRuns() {
  const list = $("runList");
  list.innerHTML = "";
  $("runCount").textContent = state.runs.length ? `${state.runs.length}` : "";
  if (!state.runs.length) {
    list.innerHTML = `<p class="muted small">No runs for this video yet.</p>`;
    return;
  }
  for (const run of state.runs) {
    const s = run.settings;
    const ids = new Map((run.summary || []).map((x) => [x.name, x.track_ids]));
    const chips = run.targets.map((t) => {
      const tid = ids.get(t.name);
      return `<span class="chip" style="color:${t.color}">${esc(t.name)}${tid?.length ? ` #${tid.join(",")}` : ""}</span>`;
    }).join("");
    const li = document.createElement("li");
    li.className = state.run?.id === run.id ? "active" : "";
    li.innerHTML = `
      <div class="row"><span class="title">${fmtDate(run.created)}</span><span class="badge ${run.status}">${run.status}</span></div>
      <div class="meta">${s.model} · ${s.imgsz}px · buffer ${s.track_buffer}${run.seconds ? ` · ${run.seconds}s` : ""}</div>
      <div class="chips">${chips}</div>
      <div class="row" style="margin-top:6px">
        <button class="btn btn-small" data-act="rerun" title="Same targets, current settings">Re-run</button>
        <button class="btn btn-ghost" data-act="delete" title="Delete run">×</button>
      </div>`;
    li.onclick = () => openRun(run);
    li.querySelector('[data-act="rerun"]').onclick = (e) => { e.stopPropagation(); rerun(run); };
    li.querySelector('[data-act="delete"]').onclick = async (e) => {
      e.stopPropagation();
      await api(`/api/runs/${run.id}`, { method: "DELETE" });
      if (state.run?.id === run.id) { state.run = null; state.result = null; $("resultsTab").disabled = true; setMode("select"); }
      loadRuns();
    };
    list.appendChild(li);
  }
}

async function openRun(run) {
  state.run = run;
  // Copy the run's targets so you can tweak them in "Select" and run again.
  state.targets = run.targets.map((t) => ({ ...t }));
  renderRuns();
  if (run.status === "failed") {
    setStatus(`Run failed: ${(run.error || "").split("\n")[0]}`, true);
    console.error(run.error);
    setMode("select");
    return;
  }
  if (run.status !== "done") { startPolling(run.id); return; }
  state.result = await api(`/api/runs/${run.id}/result`);
  $("resultsTab").disabled = false;
  setMode("results");
  seekFrame(state.result.targets[0]?.frame ?? 0);
  setStatus(`Opened run ${run.id}`);
}

function currentSettings() {
  return { model: $("model").value, imgsz: +$("imgsz").value, track_buffer: +$("trackBuffer").value };
}

$("runBtn").onclick = async () => {
  try {
    const run = await api("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_id: state.video.id,
        targets: state.targets.map(({ name, color, frame, box, thumb }) => ({ name, color, frame, box, thumb })),
        ...currentSettings(),
      }),
    });
    startPolling(run.id);
  } catch (err) {
    setStatus(`Could not start run: ${err.message}`, true);
  }
};

async function rerun(run) {
  try {
    const next = await api(`/api/runs/${run.id}/rerun`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(currentSettings()),
    });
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
      $("progressFill").style.width = `${Math.round(run.progress * 100)}%`;
      $("progressText").textContent = `${run.stage} · ${Math.round(run.progress * 100)}%`;
      setStatus(`Running: ${run.stage}…`);
      if (run.status === "done" || run.status === "failed") {
        stopPolling();
        await loadRuns();
        await openRun(run);
        if (run.status === "done") setStatus(`Run finished in ${run.seconds}s`);
      }
    } catch (err) {
      stopPolling();
      setStatus(`Lost contact with the server: ${err.message}`, true);
    }
  };
  state.poll = setInterval(tick, 700);
  tick();
  renderTargets();
}

function stopPolling() {
  if (state.poll) clearInterval(state.poll);
  state.poll = null;
  $("progress").hidden = true;
  renderTargets();
}

// ------------------------------------------------------------------ start

(async () => {
  try {
    await loadVideos();
    if (state.videos.length) await selectVideo(state.videos[0]);
    else setStatus("Upload a video to begin.");
  } catch (err) {
    setStatus(`Server not reachable: ${err.message}`, true);
  }
})();
