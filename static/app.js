"use strict";

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, txt) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (txt != null) e.textContent = txt;
  return e;
};

const state = {
  source: null,
  sources: [],
  task: null,
  episodes: [],
  episode: null,
  facts: {},        // episode -> { timestamp, status } for the browse list labels
  detail: null,
  overviewTasks: [], // per-task rows from /overview (counts + collection span)
  taskSort: "episodes",  // Tasks-card sort: episodes | collected | name
  taskWho: "all",        // Tasks-card filter: all | teachers (robot teachers only)
  taskTeachers: null,    // { supported, building, tasks: {task: {teacher: {...}}}, robot_teachers }
  hoursInputs: null,     // last /stats pass, so a re-sort can refill the hours cells
  eye: "left",
  tiles: [],        // { camera, video, onReady } for each grid cell with video
  master: null,     // the video element that drives the shared timeline
  duration: 0,      // seconds; max across tiles (falls back to robot duration)
  robotDuration: 0, // seconds from robot_data (for cursor mapping)
  plots: [],        // { cursor, ctx, W, H } overlay canvases to animate
  playing: false,
  raf: null,
  eeTraceOn: true,   // show the end-effector future-trace overlay
  filter: null,      // { records, coverage, active:{field->constraint}, scanning }
};

/* ---------------- Theme ---------------- */
// Dark/light palette tokens live in style.css; the canvases read them here so charts follow the theme.
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem("rv_theme", t); } catch (_) {}
  document.querySelectorAll("#theme-seg button").forEach((b) => b.classList.toggle("active", b.dataset.theme === t));
  // canvases paint their colours at draw time: redraw whatever is on screen
  if (state.catalog && !state.source) drawCatalogBars(state.catMetric || "episodes", false);   // resize: no animation
  if (state.contrib && !state.source) drawContrib(state.contribMetric || "bytes");
  if (state.teachers && !state.source) drawTeachers(state.teacherMetric || "episodes");
  if (state.source && !state.episode && state.overviewEps) { drawHistogram(state.overviewEps); drawScatter(state.overviewEps, state.overviewColors || {}); }
  if (state.detail && state.episode) renderPlots(state.detail.robot);
}
function initTheme() {
  applyTheme(document.documentElement.dataset.theme || "dark");
  $("#theme-seg").onclick = (ev) => { const b = ev.target.closest("button"); if (b) applyTheme(b.dataset.theme); };
}

/* ---------------- Feature set (dev / prod) ---------------- */
// Dev shows every panel; Prod is the lean set (no fleet activity panels, calibration, Preview, Filter or
// recorded-time chart — CSS keys off html[data-env]). The segment toggles the mode on THIS site (user, 2026-10-31:
// "dev and prod toggle between the features"); it is remembered in localStorage. Default: the hosted prod site
// starts in prod, everything else in dev. `?env=` overrides for tests.
const HOSTED = "yam-data-visualizer.robotics-apps.tri.global";
// The hosted prod site is always the lean Prod set and has no Dev / Prod segment (user, 2026-10-31).
const ON_PROD_HOST = location.hostname === HOSTED;
const ENV = new URLSearchParams(location.search).get("env")
  || (ON_PROD_HOST ? "prod" : (localStorage.getItem("rv_env") || "dev"));
function initEnv() {
  document.documentElement.dataset.env = ENV;
  const seg = $("#env-seg");
  if (ON_PROD_HOST) { seg.hidden = true; return; }
  seg.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.env === ENV));
  seg.onclick = (ev) => {
    const b = ev.target.closest("button");
    if (!b || b.dataset.env === ENV) return;
    localStorage.setItem("rv_env", b.dataset.env);
    location.reload();   // the catalog's activity fetches and the CSS both read the mode at load
  };
}

// ---- loading overlay (user, 2026-11-01: "show the word Loading in the middle, with the circle, and a time estimate") ----
// Tracked requests (catalog, a source's overview, an episode detail) record their durations per kind in localStorage;
// a request still running after 250 ms shows the overlay over the main pane with "usually ~N s" (median of the last 8),
// switching to a live elapsed count once it runs past the estimate. Previous content stays visible beneath it.
const LOAD_HISTORY_KEY = "rv_load_ms", LOAD_HISTORY_N = 8, LOAD_SHOW_AFTER_MS = 250;
const DECODES_ON_DEMAND = new Set(["raiden", "raiden_rollouts", "yam", "webbed"]);   // first load may transcode
function loadKind(path) {
  if (path === "/api/catalog") return "catalog";
  if (path.endsWith("/overview")) return `overview:${state.source}`;
  if (/\/episodes\/[^/?]+$/.test(path)) return `detail:${sourceKind()}`;
  return null;
}
function loadHistory() { try { return JSON.parse(localStorage.getItem(LOAD_HISTORY_KEY)) || {}; } catch (_) { return {}; } }
function loadEstimateMs(kind) {
  const xs = (loadHistory()[kind] || []).slice().sort((a, b) => a - b);
  return xs.length ? xs[Math.floor(xs.length / 2)] : null;
}
function recordLoad(kind, ms) {
  const h = loadHistory(); h[kind] = [...(h[kind] || []), ms].slice(-LOAD_HISTORY_N);
  try { localStorage.setItem(LOAD_HISTORY_KEY, JSON.stringify(h)); } catch (_) {}
}
// Formatting used everywhere a number is shown: counts with thousands separators, durations as "12.3 s",
// hours as "1.2 h" (or minutes under an hour), verdicts as the two words success / failure.
const fmtN = (n) => (n == null ? "—" : Number(n).toLocaleString());
const fmtDur = (sec) => (sec == null ? "—" : `${Number(sec).toFixed(1)} s`);
const fmtHours = (h, est = false) => (h == null ? "—" : (est ? "~" : "") + (h >= 10 ? Math.round(h).toLocaleString() : h >= 1 ? h.toFixed(1) : `${Math.round(h * 60)} min`.replace(/^0 min$/, "<1 min")) + (h >= 1 ? " h" : ""));
const VERDICT = { success: "success", succeeded: "success", pass: "success", passed: "success", failure: "failure", fail: "failure", failed: "failure" };
const verdictLabel = (v) => (v == null || v === "" ? null : VERDICT[String(v).toLowerCase()] || String(v).toLowerCase());
const fmtS = (ms) => (ms < 10000 ? (ms / 1000).toFixed(1) : String(Math.round(ms / 1000))) + " s";
const loadOverlay = { active: 0, timer: null, tick: null, t0: 0, kind: null,
  start(kind) {
    this.active++;
    if (this.active > 1) return;                      // the first tracked request owns the overlay
    this.kind = kind; this.t0 = performance.now();
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.show(), LOAD_SHOW_AFTER_MS);
  },
  show() {
    const el = $("#load-overlay"); if (!el) return;
    el.classList.remove("hidden", "out");
    const est = loadEstimateMs(this.kind), line = $("#lo-est");
    const paint = () => {
      const elapsed = performance.now() - this.t0;
      if (est == null) line.textContent = DECODES_ON_DEMAND.has(sourceKind()) || this.kind === "catalog" ? "first load may take a while" : "";
      else if (elapsed <= est * 1.25) line.textContent = `usually ~${fmtS(est)}`;
      else line.textContent = `${Math.max(1, Math.round(elapsed / 1000))} s…`;
    };
    paint(); clearInterval(this.tick); this.tick = setInterval(paint, 500);
  },
  end(kind, ms) {
    recordLoad(kind, ms);
    if (--this.active > 0) return;
    clearTimeout(this.timer); clearInterval(this.tick);
    const el = $("#load-overlay");
    if (el && !el.classList.contains("hidden")) { el.classList.add("out"); setTimeout(() => el.classList.add("hidden"), 150); }
  },
};

// Requests in flight: html.busy (the small spinner after the wordmark) for all; the overlay for tracked kinds.
// Every GET is memoised for the session (the promise, so concurrent callers share one request and a prefetch is
// joined, not repeated); a body that is still building / computing is dropped from the cache so polls refetch.
// `silent` (hover prefetch) skips the busy spinner and the overlay.
let _inflight = 0;
const GET_CACHE = new Map();
function api(path, { silent = false } = {}) {
  let pr = GET_CACHE.get(path);
  if (!pr) {
    pr = fetchJson(path).then((body) => {
      if (body && (body.building || body.computing || (body.aggregate && body.aggregate.building) || /\/scan(\?|$)/.test(path))) GET_CACHE.delete(path);
      return body;
    }, (e) => { GET_CACHE.delete(path); throw e; });
    pr.settled = false; pr.then(() => { pr.settled = true; }, () => { pr.settled = true; });
    GET_CACHE.set(path, pr);
  }
  return silent || pr.settled ? pr : tracked(path, pr);
}
const prefetch = (path) => api(path, { silent: true }).catch(() => {});
// busy spinner + overlay for as long as THIS caller waits (a prefetch it joins may already be half done)
async function tracked(path, pr) {
  _inflight++; document.documentElement.classList.add("busy");
  const kind = loadKind(path), t0 = performance.now();
  if (kind) loadOverlay.start(kind);
  try { return await pr; }
  finally {
    if (--_inflight === 0) document.documentElement.classList.remove("busy");
    if (kind) loadOverlay.end(kind, performance.now() - t0);
  }
}
async function fetchJson(path) {
  const r = await fetch(path);
  if (!r.ok) {
    // FastAPI puts the reason in `detail` (a string, or a list for validation errors); only a string is shown
    let msg = r.status >= 500 ? `server error (${r.status})` : `request failed (${r.status})`;
    try { const b = await r.json(); const d = b.error || b.detail; if (typeof d === "string" && d) msg = d; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}

// All dataset endpoints are scoped to the active source.
function apiBase() {
  return `/api/sources/${encodeURIComponent(state.source)}`;
}

function toast(msg) {
  const t = el("div", "toast", msg);
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 4000);
}

/* ---------------- Sidebar: tasks + episodes ---------------- */

async function init() {
  initTheme();
  initEnv();   // before any await: the Dev / Prod segment must not flash on the hosted site while a deep link loads
  try {
    // everything the landing page needs starts now, in parallel with the sources list
    const [h0, h1, h2] = decodeURIComponent(location.hash.slice(1)).split("/");
    if (!h0) prefetch("/api/catalog");
    else {
      const b = `/api/sources/${encodeURIComponent(h0)}`;
      [`${b}/tasks`, `${b}/overview`, `${b}/stats`].forEach(prefetch);
      if (h1) prefetch(`${b}/tasks/${encodeURIComponent(h1)}/episodes`);
      if (h1 && h2) prefetch(`${b}/tasks/${encodeURIComponent(h1)}/episodes/${encodeURIComponent(h2)}`);
    }
    const { sources } = await api("/api/sources");
    state.sources = sources;
    // Source selector in the sidebar.
    const ssel = $("#source-select");
    ssel.innerHTML = "";
    sources.forEach((s) => ssel.appendChild(new Option(s.label, s.id)));
    ssel.onchange = () => selectSource(ssel.value);

    // Hash is #source/task/episode for shareable links. With no (or empty) hash,
    // land on the catalog gallery instead of jumping into a source.
    const [hSrc, hTask, hEp] = decodeURIComponent(location.hash.slice(1)).split("/");
    if (hSrc && sources.some((s) => s.id === hSrc)) {
      await selectSource(hSrc, hTask || null, hEp || null);
    } else {
      showCatalog();
    }
  } catch (e) {
    toast("Failed to load sources: " + e.message);
  }
  $("#task-select").onchange = (ev) => selectTask(ev.target.value);
  $("#episode-search").addEventListener("input", renderEpisodeList);
  $("#eye-toggle").addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    state.eye = b.dataset.eye;
    document.querySelectorAll("#eye-toggle button").forEach((x) => x.classList.toggle("active", x === b));
    if (state.detail) buildCameraGrid(state.detail.cameras || []);  // reload all tiles
  });
  $("#calib-head").addEventListener("click", () => $(".calib-card").classList.toggle("collapsed"));
  $("#brand-home").addEventListener("click", showCatalog);
  document.querySelectorAll(".crumb.link").forEach((c) => c.addEventListener("click", () => (c.dataset.go === "catalog" ? showCatalog() : showOverview())));
  // Catalog comparison-chart metric toggle (Episodes / Hours / Tasks).
  $("#cat-metric-toggle").addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    document.querySelectorAll("#cat-metric-toggle button").forEach((x) => x.classList.toggle("active", x === b));
    drawCatalogBars(b.dataset.metric);
  });
  // Upload contribution-calendar metric toggle (Data / Episodes / Files).
  $("#contrib-metric-toggle").addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    document.querySelectorAll("#contrib-metric-toggle button").forEach((x) => x.classList.toggle("active", x === b));
    drawContrib(b.dataset.metric);
  });
  // Raiden teleop-per-day: teacher picker + metric (episodes / minutes) toggle.
  $("#teacher-select").addEventListener("change", (ev) => {
    state.teacherFilter = ev.target.value;
    drawTeachers(state.teacherMetric || "episodes");
  });
  $("#teacher-metric-toggle").addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    document.querySelectorAll("#teacher-metric-toggle button").forEach((x) => x.classList.toggle("active", x === b));
    drawTeachers(b.dataset.metric);
  });
  // Tasks-card sort (Episodes / Collected / Name) — re-sorts the loaded rows, no refetch.
  $("#ov-task-sort").addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    document.querySelectorAll("#ov-task-sort button").forEach((x) => x.classList.toggle("active", x === b));
    state.taskSort = b.dataset.sort;
    renderTaskList();
  });
  // Tasks-card scope (All / Robot teachers) — same loaded rows, narrowed.
  $("#ov-task-who").addEventListener("click", (ev) => {
    const b = ev.target.closest("button");
    if (!b) return;
    document.querySelectorAll("#ov-task-who button").forEach((x) => x.classList.toggle("active", x === b));
    state.taskWho = b.dataset.who;
    renderTaskList();
  });
  // Episode navigation: prev/next buttons, slider scrub, and ←/→ arrow keys.
  $("#ep-prev").addEventListener("click", () => stepEpisode(-1));
  $("#ep-next").addEventListener("click", () => stepEpisode(1));
  let epSliderTimer = null;
  $("#ep-slider").addEventListener("input", (ev) => {
    const ep = state.episodes[parseInt(ev.target.value, 10)];
    clearTimeout(epSliderTimer);
    epSliderTimer = setTimeout(() => { if (ep && ep !== state.episode) selectEpisode(ep); }, 150);
  });
  document.addEventListener("keydown", (ev) => {
    // Only when viewing an episode, and not while typing in the search/filter inputs.
    if (state.episode == null) return;
    const t = ev.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT")) return;
    if (ev.key === "ArrowLeft") { ev.preventDefault(); stepEpisode(-1); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); stepEpisode(1); }
  });
  $("#play-btn").addEventListener("click", togglePlay);
  // playback speed (user, 2026-10-31): applies to every camera video; the clock reads the master video so it follows
  $("#speed-seg").addEventListener("click", (ev) => {
    const b = ev.target.closest("button"); if (!b) return;
    state.rate = Number(b.dataset.rate) || 1;
    document.querySelectorAll("#speed-seg button").forEach((x) => x.classList.toggle("active", x === b));
    state.tiles.forEach((t) => { t.video.playbackRate = state.rate; });
  });
  $("#scrubber").addEventListener("input", onScrub);
  $("#trace-toggle").addEventListener("click", (ev) => {
    state.eeTraceOn = !state.eeTraceOn;
    ev.target.classList.toggle("active", state.eeTraceOn);
    drawAllTraces(currentTime());  // redraw (or clear) immediately
  });
}

/* ---------------- Source + overview ---------------- */

async function selectSource(sid, autoTask = null, autoEpisode = null) {
  state.source = sid;
  state.episode = null;
  state.hoursInputs = null;   // the previous dataset's per-task hours don't apply here
  state.taskTeachers = null;  // nor its task→teacher rollup
  clearTimeout(state._catTimer);   // stop catalog polling once we enter a source
  clearTimeout(state._taskTeacherTimer);
  document.body.classList.remove("catalog-mode");  // reveal the episode-browser sidebar
  // the catalog stays on screen until showOverview() swaps it for the ready overview (no blank main pane)
  $("#source-select").value = sid;
  try {
    // the overview renders as soon as its own data lands; the task list and the first task's episode list (slow on
    // big datasets) fill the sidebar when they arrive rather than gating the page
    state.task = null; state.episodes = []; state.episodesTotal = 0;
    if (!autoEpisode) { prefetch(`${apiBase()}/stats`); showOverview(); }
    else if (autoTask) { state.task = autoTask; selectEpisode(autoEpisode); }   // a deep-linked episode opens now; the lists catch up
    const { tasks } = await api(`${apiBase()}/tasks`);
    const sel = $("#task-select");
    sel.innerHTML = "";
    tasks.forEach((t) => sel.appendChild(new Option(t, t)));
    const startTask = tasks.includes(autoTask) ? autoTask : tasks[0];
    if (startTask) await selectTask(startTask, autoEpisode);
    if (!autoEpisode) updateHash();   // now with the task
  } catch (e) {
    toast("Failed to load source: " + e.message);
  }
}

function updateHash() {
  const parts = [state.source, state.task, state.episode].filter(Boolean);
  location.hash = parts.map(encodeURIComponent).join("/");
}

function showOverview() {
  stopPlayback();
  state.episode = null;
  updateHash();
  renderEpisodeList();
  $("#catalog-view").classList.add("hidden");
  $("#episode-view").classList.add("hidden");
  $("#side-meta").classList.add("hidden");   // metadata belongs to an open episode only
  $("#overview-view").classList.remove("hidden");
  setPreviewPlaying(true);
  renderOverview();
}

/* ---------------- Catalog (landing gallery) ---------------- */

function showCatalog() {
  stopPlayback();
  state.source = null;
  $("#task-head").classList.add("hidden");
  state.episode = null;
  location.hash = "";
  // Catalog mode: the sidebar's episode-browsing controls (dataset/task/episode
  // pickers) are meaningless here, so collapse them (CSS keys off this class).
  document.body.classList.add("catalog-mode");
  $("#overview-view").classList.add("hidden");
  $("#episode-view").classList.add("hidden");
  $("#side-meta").classList.add("hidden");
  $("#catalog-view").classList.remove("hidden");
  renderCatalog();
}

// where a dataset comes from (config.SOURCES[].origin): shown as a chip on the card and the dataset page
const ORIGIN_LABEL = { tri: "TRI", open: "Open source", purchased: "Purchased" };
// robots in the set (config.SOURCES[].embodiments, else derived from LeRobot robot_type by the stats pass)
const embodimentPills = (list) => (list || []).map((e) => `<span class="cat-fmt cat-embod">${esc(e)}</span>`).join("");
const ARMS_LABEL = {1: "Single arm", 2: "Bimanual"};
const armsPill = (n) => ARMS_LABEL[n] ? `<span class="cat-fmt cat-arms">${ARMS_LABEL[n]}</span>` : "";
const CAT_KIND_LABEL = {
  raiden: "ZED .svo2", raiden_rollouts: "ZED .svo2", yam: "MCAP", lerobot: "LeRobot v3.0",
  lerobot_single: "LeRobot v3.0", webbed: "LeRobot shards", vibe_history: "History mp4 + record.json",
};

// Minimal HTML escape — card templates go through innerHTML, and a card's error
// string is server-supplied text (an S3 /botocore message), not markup.
function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, (ch) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]
  ));
}

// A card whose deep build threw. Without this the card is indistinguishable from a
// slow one: both render blank metrics, so a real failure looks like patience.
function failBadge(msg) {
  const short = String(msg ?? "build failed");
  return `<span class="cat-fmt cat-ann failed" title="${esc(short)}">build failed</span>`;
}

// Clip readiness polling. A warmed clip (derived-tier hit) answers in well under a
// second, so poll fast at first; a real decode runs minutes, so back off after that.
const CLIP_POLL_MS = 1500;
const CLIP_POLL_FAST_MS = 400;
const CLIP_POLL_FAST_N = 8;      // ~3 s of fast polls before backing off
const CLIP_LOADING_GRACE_N = 3;  // ~1.2 s: say "Loading…" before admitting "Decoding…"

function sourceKind() {
  const s = (state.sources || []).find((x) => x.id === state.source);
  return s ? s.kind : null;
}

// Why a first load can take a while, for the tile's sub-caption. Only the MCAP
// sources transcode .svo2; everything else just says it is preparing the clip.
function decodeHint() {
  const k = sourceKind();
  if (k === "raiden" || k === "yam") return "first load transcodes .svo2 → mp4";
  if (k === "webbed") return "first load decodes the episode's shards";
  return "";
}

// One overlay for every video tile: thin spinner + a short state word. States:
// "Loading" (resolving), "Preparing…" (the server is really decoding),
// "Unavailable" (+ reason). set() swaps text in place, so nothing flashes.
// Quiet while a clip loads or decodes: just the spinner, no words (user, 2026-11-01). Text only on failure.
function tileOverlay(initial = "") {
  const overlay = el("div", "cam-overlay");
  const spin = el("div", "spinner");
  const msg = el("div", "cam-msg", initial);
  const sub = el("div", "cam-sub", "");
  overlay.appendChild(spin);
  overlay.appendChild(msg);
  overlay.appendChild(sub);
  return {
    el: overlay,
    set(text, subText = "") { msg.textContent = text; sub.textContent = subText; },
    preparing() { this.set("", ""); },   // decodeHint() kept for the tooltip only
    fail(reason) {
      overlay.classList.add("err");
      spin.remove();
      this.set("Unavailable", reason || "");
    },
    hide() { overlay.classList.add("hidden"); },
  };
}

// LeRobot sources publish a first-frame JPEG per clip; showing it as the poster
// fills the tile instantly while the video itself loads. Other sources: none.
function posterUrl(base, query) {
  const k = sourceKind();
  return (k === "lerobot" || k === "lerobot_single") ? `${base}/video/poster?${query}` : null;
}

// A dataset preview: a poster <img> that loads when the box scrolls into view (one
// request: 302 to S3) and swaps to the small pre-rendered 5 s clip while hovered
// (tap on touch). preload="none" until hover; the poster stays until the clip has
// data; only the hovered box ever plays; fixed aspect => no layout shift.
// `pv` is the persisted entry {task, episode, camera, cameras, poster_name,
// clip_name, poster_names, clip_names} chosen at index-build time — nothing here
// asks the API for episodes, details or clip status.
const PV_OBSERVER = ("IntersectionObserver" in window)
  ? new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (!e.isIntersecting) return;
        const img = e.target;
        PV_OBSERVER.unobserve(img);
        if (img.dataset.src) { img.src = img.dataset.src; delete img.dataset.src; }
      });
    }, { rootMargin: "200px" })
  : null;

function previewAssetUrls(sid, pv) {
  const pName = pv.poster_name || (pv.poster_names && pv.poster_names[pv.camera]);
  const cName = pv.clip_name || (pv.clip_names && pv.clip_names[pv.camera]);
  const base = `/api/sources/${encodeURIComponent(sid)}/tasks/${encodeURIComponent(pv.task)}` +
               `/episodes/${encodeURIComponent(pv.episode)}`;
  const q = `camera=${encodeURIComponent(pv.camera)}&eye=left`;
  return {
    poster: pName ? `/api/artifact/${encodeURIComponent(pName)}` : `${base}/video/poster?${q}`,
    clip: cName ? `/api/artifact/${encodeURIComponent(cName)}` : `${base}/video?${q}`,
  };
}

function previewBox(sid, pv, { label = true } = {}) {
  const box = el("div", "pv-box");
  if (!pv || !pv.episode || !pv.camera) { box.classList.add("empty"); return box; }
  const urls = previewAssetUrls(sid, pv);
  const img = document.createElement("img");
  img.decoding = "async";
  img.alt = "";
  img.onload = () => img.classList.add("loaded");
  img.onerror = () => { img.remove(); box.classList.add("empty"); };
  if (PV_OBSERVER) { img.dataset.src = urls.poster; PV_OBSERVER.observe(img); }
  else { img.loading = "lazy"; img.src = urls.poster; }
  box.appendChild(img);
  // camera name on the card preview hidden (user, 2026-10-31: "we don't need the camera thing in the preview")
  // if (label) box.appendChild(el("div", "pv-cam", prettyCam(pv.camera)));
  let video = null;
  const play = () => {
    if (video || box.classList.contains("empty")) return;
    video = document.createElement("video");
    video.muted = true; video.loop = true; video.playsInline = true;
    video.preload = "none";
    video.src = urls.clip;
    video.onloadeddata = () => video.classList.add("ready");   // poster shows until then
    video.onerror = () => stop();
    box.appendChild(video);
    video.play().catch(() => {});
  };
  const stop = () => { if (!video) return; video.pause(); video.removeAttribute("src"); video.load(); video.remove(); video = null; };
  box.addEventListener("pointerenter", (ev) => { if (ev.pointerType !== "touch") play(); });
  box.addEventListener("pointerleave", stop);
  // Touch: a tap toggles the clip instead of navigating; a second tap (or a tap
  // elsewhere on the card) navigates as usual.
  box.addEventListener("pointerdown", (ev) => { if (ev.pointerType === "touch" && !video) { box._tapped = true; } });
  box.addEventListener("click", (ev) => {
    if (box._tapped) { box._tapped = false; ev.stopPropagation(); play(); }
  });
  return box;
}

function previewStrip(sid, pv) {
  const strip = el("div", "cat-strip");
  (pv.cameras || []).slice(0, 4).forEach((cam) => {
    const sub = { ...pv, camera: cam, poster_name: null, clip_name: null };   // per-camera names via *_names
    strip.appendChild(previewBox(sid, sub, { label: false }));
  });
  return strip;
}

// One-line facts for a task from the persisted index (LeRobot sources).
function factsLine(f) {
  if (!f) return "";
  const parts = [];
  if (f.episodes != null) parts.push(`${f.episodes.toLocaleString()} episodes`);
  if (f.cameras && f.cameras.length) parts.push(`${f.cameras.length} cams`);
  if (f.fps) parts.push(`${f.fps} Hz`);
  if (f.duration_median_s != null) parts.push(`median ${f.duration_median_s.toFixed(1)} s`);
  const sc = f.status_counts || {};
  const st = Object.keys(sc).filter((k) => k !== "unknown").map((k) => `${sc[k]} ${k}`);
  if (st.length) parts.push(st.join(", "));
  return parts.join(" · ");
}

// Keep a tile's box at the clip's real aspect once known (sim cams are square,
// station cams 16:9); until then the CSS default applies.
function fitTileAspect(tile, video) {
  if (video.videoWidth && video.videoHeight) {
    tile.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
  }
}

// Poll /video/status until the clip is decoded. Resolves {ok: true}, {ok: false, msg}
// on a server-side failure, or null when `stale()` says the caller navigated away.
// `onDecoding` fires once, only if the clip is still cooking after the grace polls —
// a cache hit never gets labelled "Decoding…".
async function waitForClip(statusUrl, { stale = () => false, onDecoding = () => {} } = {}) {
  let told = false;
  for (let n = 0; ; n++) {
    if (stale()) return null;
    let r;
    try {
      r = await fetch(statusUrl);
    } catch (_) {
      return { ok: false, msg: "Could not reach the server" };
    }
    if (!r.ok) {
      // The server distinguishes a missing camera (404) from a stub file with no
      // video in it (422), so show what it said rather than a generic failure.
      let msg = `Could not decode this stream (${r.status})`;
      try { msg = (await r.json()).detail || msg; } catch (_) {}
      return { ok: false, msg };
    }
    const st = await r.json();
    if (st.ready) return { ok: true };
    if (st.decoding && !told && n >= CLIP_LOADING_GRACE_N) { told = true; onDecoding(); }
    await new Promise((done) => setTimeout(done, n < CLIP_POLL_FAST_N ? CLIP_POLL_FAST_MS : CLIP_POLL_MS));
  }
}

async function renderCatalog() {
  const grid = $("#cat-grid");
  const agg = $("#cat-agg");
  if (!grid.dataset.init) {
    grid.innerHTML = `<div class="cat-section">${'<div class="cat-card skeleton"><div class="sk sk-title"></div><div class="sk sk-pills"></div><div class="sk sk-pv"></div><div class="sk sk-metrics"></div></div>'.repeat(6)}</div>`;
    agg.innerHTML = '<div class="cat-stat skeleton"><div class="sk sk-num"></div><div class="sk sk-lbl"></div></div>'.repeat(4);
    grid.dataset.init = "1";
  }
  let data;
  try { data = await api("/api/catalog"); }
  catch (e) { agg.innerHTML = ""; notAvailable(grid, `Could not load the datasets (${e.message}).`); return; }
  if (state.source) return;  // user navigated away while awaiting
  if (ENV === "prod") data.datasets = data.datasets.filter((c) => c.prod !== false);   // dev-only datasets (e.g. yam_sim) leave Prod entirely

  const a = data.aggregate;
  // One filtered view (user, 2026-11-01): the filter strip drives the tiles, the Compare chart and the sections.
  const ORIGINS = [["", "All"], ["tri", "TRI"], ["open", "Open source"], ["purchased", "Purchased"]];
  const embs = [...new Set(data.datasets.flatMap((c) => c.embodiments || []))].sort();
  state.embFilter = state.embFilter ?? (localStorage.getItem("rv_emb") || "");
  state.originFilter = state.originFilter ?? (localStorage.getItem("rv_origin") || "");
  if (state.embFilter && !embs.includes(state.embFilter)) state.embFilter = "";
  const ARMS = [["", "All"], ["1", "Single arm"], ["2", "Bimanual"]];
  state.armsFilter = state.armsFilter ?? (localStorage.getItem("rv_arms") || "");
  const shownNow = () => data.datasets.filter((c) =>
    (!state.embFilter || (c.embodiments || []).includes(state.embFilter)) && (!state.originFilter || c.origin === state.originFilter)
    && (!state.armsFilter || String(c.arms) === state.armsFilter));
  const pills = (box, label, options, current, onPick) => {
    const row = el("div", "cat-filter");
    row.appendChild(el("span", "cat-filter-k", label));
    options.forEach(([val, text]) => {
      const b = el("button", "cat-pill" + (current === val ? " active" : ""), text);
      b.type = "button"; b.onclick = () => onPick(val);
      row.appendChild(b);
    });
    box.appendChild(row);
  };
  function draw(animateBars) {
    const shown = shownNow();
    const bar = $("#cat-filterbar"); bar.innerHTML = "";
    pills(bar, "Embodiment", [["", "All"], ...embs.map((e) => [e, e])], state.embFilter,
      (v) => { state.embFilter = v; localStorage.setItem("rv_emb", v); draw(true); });
    pills(bar, "Origin", ORIGINS, state.originFilter,
      (v) => { state.originFilter = v; localStorage.setItem("rv_origin", v); draw(true); });
    pills(bar, "Arms", ARMS, state.armsFilter,
      (v) => { state.armsFilter = v; localStorage.setItem("rv_arms", v); draw(true); });
    // tiles from the FILTERED datasets; hours are an estimate as soon as one included set is sampled
    const sum = (k) => shown.reduce((s, c) => s + (c[k] || 0), 0);
    const hours = sum("total_hours");
    agg.innerHTML = [
      ["Datasets", shown.length],
      ["Episodes", sum("num_episodes").toLocaleString()],
      ["Tasks", sum("num_tasks").toLocaleString()],
      ["Hours", hours ? `${shown.some((d) => d.sampled) ? "~" : ""}${Math.round(hours).toLocaleString()}` : "—"],
    ].map(([k, v]) => `<div class="cat-stat"><div class="cat-stat-v">${v}</div><div class="cat-stat-k">${k}</div></div>`).join("");
    // chart: filtered rows, axis rescaled to the selection
    state.catalogShown = shown;
    drawCatalogBars(state.catMetric || "episodes", animateBars);
    $("#cat-hint").textContent = a.building ? `${a.building} computing…` : `${shown.length} of ${data.datasets.length} datasets`;
    grid.innerHTML = "";
    // sections (user, 2026-10-31): datasets collected at TRI, then the open-source / purchased ones; an Origin pick leaves one
    const sections = [["TRI", (c) => c.origin === "tri"], ["Open source / Purchased", (c) => c.origin !== "tri"]];
    sections.forEach(([title, pick]) => {
      const items = shown.filter(pick);
      if (!items.length) return;
      // collapsible section (user, 2026-11-01); the open/closed state is remembered per browser
      const key = `rv_sec_${title.replace(/\W+/g, "_")}`;
      const h = el("div", "cat-section-title", "");
      const chev = el("span", "chev", "▾"); h.appendChild(chev);
      h.appendChild(el("span", "ttl", title));
      h.appendChild(el("span", "n", `${items.length} dataset${items.length === 1 ? "" : "s"}`));
      grid.appendChild(h);
      const sec = el("div", "cat-section"); grid.appendChild(sec);
      const apply = (open) => { sec.classList.toggle("hidden", !open); h.classList.toggle("closed", !open); chev.textContent = open ? "▾" : "▸"; };
      apply(localStorage.getItem(key) !== "closed");
      h.onclick = () => { const open = sec.classList.contains("hidden"); localStorage.setItem(key, open ? "open" : "closed"); apply(open); };
      items.forEach((c) => renderCard(c, sec));
    });
  }
  state.catalog = data.datasets;   // the full list (card lookups, axis max); state.catalogShown is the filtered view
  draw(!state._barsDrawn);   // bars grow once per page load, not on every poll
  state._barsDrawn = true;
  function renderCard(c, grid) {
    const card = document.createElement("div");
    card.className = "cat-card";
    if (c.prod === false) card.classList.add("dev-only");   // hidden in the Prod feature set (config "prod": False)
    const fmt = CAT_KIND_LABEL[c.kind] || c.kind || "";
    const building = c.building;
    const failed = c.built_ok === false;
    // A sampled source's hours are EXTRAPOLATED from the sampled mean, not summed,
    // so prefix them. Presenting an estimate as a measurement is the one thing the
    // sampling trade-off must not do.
    const hours = c.total_hours != null
      ? fmtHours(c.total_hours, c.sampled)
      : (building ? "…" : "—");
    const hoursTitle = c.sampled
      ? ` title="Estimated: mean of ${(c.scanned || 0).toLocaleString()} sampled episodes, scaled to ${(c.num_episodes || 0).toLocaleString()}"`
      : "";
    const cams = (c.cameras && c.cameras.length) ? c.cameras.join(", ") : (building ? "…" : "—");
    card.innerHTML = `
      <div class="cat-card-head">
        <div class="cat-card-title">${c.label}</div>
        <div class="cat-pills"><span class="cat-fmt">${fmt}</span>${c.origin !== "tri" && ORIGIN_LABEL[c.origin] ? `<span class="cat-fmt cat-origin ${c.origin}">${ORIGIN_LABEL[c.origin]}</span>` : ""}${embodimentPills(c.embodiments)}${armsPill(c.arms)}</div>
      </div>
      <div class="cat-metrics">
        <div><b>${fmtN(c.num_episodes)}</b><span>episodes</span></div>
        <div><b>${fmtN(c.num_tasks)}</b><span>tasks</span></div>
        <div${hoursTitle}><b>${hours}</b><span>duration</span></div>
      </div>
      `;   // annotation state lives in the pills row now (user, 2026-10-31: no extra line); only noteworthy states show
    const annPill = building ? '<span class="cat-fmt cat-ann building">computing…</span>'
      : failed ? failBadge(c.error)
      : c.annotations === "yes" || (c.annotated_frac || 0) > 0
        ? `<span class="cat-fmt cat-ann ann-yes">Annotated${c.annotated_frac != null && c.annotated_frac < 0.995 ? ` ${Math.round(c.annotated_frac * 100)} %` : ""}</span>` : "";
    if (annPill) card.querySelector(".cat-pills").insertAdjacentHTML("beforeend", annPill);
    if ((c.argus_frac || 0) > 0) {   // Zheyuan's Argus sub-task labels (model-written), share of episodes covered
      const pct = Math.round(c.argus_frac * 100);
      card.querySelector(".cat-pills").insertAdjacentHTML("beforeend", `<span class="cat-fmt cat-ann argus">Argus${pct < 99.5 ? ` ${pct} %` : ""}</span>`);
    }   // camera list + s3 path hidden on the card (user, 2026-10-31); `cams` kept for the title below
    card.title = `${cams}${c.bucket ? ` · s3://${c.bucket}/${c.prefix ?? ""}` : ""}`;
    // Preview chosen at build time (stored on the card): poster now, clip on hover.
    const head = card.querySelector(".cat-card-head");
    // compact preview (user, 2026-10-31: the big main camera made every card tall): multi-camera sets show one
    // row of equal small tiles; single-camera sets a short wide box
    head.insertAdjacentElement("afterend", previewBox(c.id, c.preview));
    if (c.preview && c.preview.cameras && c.preview.cameras.length > 1) {
      card.querySelector(".pv-box").insertAdjacentElement("afterend", previewStrip(c.id, c.preview));
    }
    card.addEventListener("click", () => selectSource(c.id));
    const b = `/api/sources/${encodeURIComponent(c.id)}`;
    card.addEventListener("pointerenter", () => [`${b}/tasks`, `${b}/overview`, `${b}/stats`].forEach(prefetch), { once: true });
    grid.appendChild(card);
  }

  if (ENV === "dev") {   // the activity panels belong to the dev feature set (see initEnv)
    loadContrib();   // upload-activity calendar (independent /api/contrib scan)
    loadTeachers();  // raiden teleop-per-day-by-teacher bars (/api/raiden_teachers)
  }

  // Poll while any dataset's deep summary is still building.
  if (a.building > 0 && !state.source) {
    clearTimeout(state._catTimer);
    state._catTimer = setTimeout(() => { if (!state.source) renderCatalog(); }, 4000);
  }
}

// Horizontal bar chart comparing datasets by a chosen metric. Matches the app's
// existing canvas charts (setupCanvas/niceTicks, #6ea8fe bars, mono tick labels).
const CAT_METRICS = {
  episodes: { key: "num_episodes", label: "episodes", fmt: (v) => v.toLocaleString() },
  hours: { key: "total_hours", label: "hours", fmt: (v) => (v >= 100 ? Math.round(v) : v.toFixed(1)) },
  tasks: { key: "num_tasks", label: "tasks", fmt: (v) => String(v) },
};

// The one deliberate animation on the page (user, 2026-11-01): on first render and on a metric toggle the bars grow
// from zero (ease-out, ~550 ms) and the value labels fade in at the end. Resize redraws pass animate=false; reduced
// motion and hidden tabs paint the final frame at once.
function drawCatalogBars(metric, animate = true) {
  state.catMetric = metric;
  const canvas = $("#cat-bar-canvas");
  if (!canvas || !state.catalog) return;
  cancelAnimationFrame(state._barAnim);
  const m = CAT_METRICS[metric] || CAT_METRICS.episodes;
  // Rows for datasets that have this metric (skip still-building/absent values).
  const rowsOf = (list) => list
    .map((c) => ({ label: c.label, v: c[m.key] }))
    .filter((r) => typeof r.v === "number" && r.v > 0)
    .sort((a, b) => b.v - a.v);
  const rows = rowsOf(state.catalogShown || state.catalog);
  // Size the canvas: fixed row height so the card grows with dataset count.
  const rowH = 30, padTop = 8, padBot = 26;
  canvas.style.height = (rows.length * rowH + padTop + padBot) + "px";
  const { ctx, W, H } = setupCanvas("cat-bar-canvas");
  if (!rows.length) {
    ctx.fillStyle = cssVar("--text-faint"); ctx.font = "13px 'Inter', sans-serif"; ctx.textAlign = "left";
    ctx.fillText("computing…", 8, 20);
    return;
  }
  const maxV = Math.max(...rows.map((r) => r.v));   // axis follows the filtered rows (user, 2026-11-01: rescale), ticks re-nice
  const labelW = 168, valW = 92;
  const x0 = labelW, plotW = W - labelW - valW;
  // x gridlines + axis ticks. IMPORTANT: the axis max must be >= maxV, else the
  // largest bar (scaled by v/tickMax) overshoots past the plot area. niceTicks
  // stops at the last tick <= maxV, so extend it by one step to a nice ceiling.
  ctx.font = "11px 'JetBrains Mono', monospace";
  let ticks = niceTicks(0, maxV, 4);
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : (maxV || 1);
  let tickMax = ticks[ticks.length - 1] || maxV;
  while (tickMax < maxV) { tickMax += step; ticks.push(tickMax); }
  ticks.forEach((v) => {
    const x = x0 + plotW * (v / tickMax);
    ctx.strokeStyle = cssVar("--grid-line");
    ctx.beginPath(); ctx.moveTo(x, padTop); ctx.lineTo(x, H - padBot + 4); ctx.stroke();
    ctx.fillStyle = cssVar("--text-faint"); ctx.textAlign = "center";
    ctx.fillText(m.fmt(v), x, H - padBot + 18);
  });
  // bars + labels; p in [0, 1] is the animation progress (bar length), labels fade in over the last 30 %
  const paint = (p) => {
    ctx.clearRect(x0 - 1, 0, W - x0 + 1, H - padBot);   // bars + values only; axis, ticks and names stay
    rows.forEach((r, i) => {
      const y = padTop + i * rowH;
      const bh = rowH - 10;
      const bw = Math.max(2, plotW * (r.v / tickMax) * p);
      ctx.fillStyle = cssVar("--accent");
      roundRect(ctx, x0, y + 2, bw, bh, 3); ctx.fill();
      ctx.globalAlpha = Math.max(0, (p - 0.7) / 0.3);
      ctx.fillStyle = cssVar("--text-dim"); ctx.font = "12px 'JetBrains Mono', monospace"; ctx.textAlign = "left";
      ctx.fillText(m.fmt(r.v), x0 + bw + 6, y + bh / 2 + 4);
      ctx.globalAlpha = 1;
    });
  };
  rows.forEach((r, i) => {   // dataset names (right-aligned, truncated) are static
    const y = padTop + i * rowH, bh = rowH - 10;
    ctx.fillStyle = cssVar("--text"); ctx.font = "13px 'Inter', sans-serif"; ctx.textAlign = "right";
    ctx.fillText(r.label.length > 24 ? r.label.slice(0, 23) + "…" : r.label, labelW - 12, y + bh / 2 + 4);
  });
  const still = !animate || document.hidden || matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (still) { paint(1); return; }
  const t0 = performance.now(), dur = 550;
  const frame = (now) => {
    const t = Math.min(1, (now - t0) / dur);
    paint(1 - Math.pow(1 - t, 3));   // ease-out cubic
    if (t < 1) state._barAnim = requestAnimationFrame(frame);
  };
  state._barAnim = requestAnimationFrame(frame);
}

function roundRect(ctx, x, y, w, h, r) {
  r = Math.min(r, h / 2, w / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

/* ---------------- Upload contribution calendar (GitHub-style) ---------------- */
// Human-readable bytes for the "Data" metric + tooltips.
function fmtBytes(n) {
  if (!n) return "0 B";
  const u = ["B", "KB", "MB", "GB", "TB", "PB"];
  let i = 0, v = n;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return `${v >= 100 || i === 0 ? Math.round(v) : v.toFixed(1)} ${u[i]}`;
}

const CONTRIB_METRICS = {
  bytes: { key: "bytes", label: "uploaded", fmt: fmtBytes },
  episodes: { key: "episodes", label: "episodes", fmt: (v) => v.toLocaleString() },
  files: { key: "files", label: "files", fmt: (v) => v.toLocaleString() },
};

// Fetch the merged upload calendar and (re)draw. Polls while any source is still
// scanning, mirroring the catalog's building/poll pattern.
async function loadContrib() {
  let data;
  try { data = await api("/api/contrib"); }
  catch (e) { return; }               // calendar is non-critical; leave silent on error
  if (state.source) return;           // navigated into a source meanwhile
  state.contrib = data;
  renderContribFilter();
  drawContrib(state.contribMetric || "bytes");
  if (data.building > 0 && !state.source) {
    clearTimeout(state._contribTimer);
    state._contribTimer = setTimeout(() => { if (!state.source) loadContrib(); }, 4000);
  }
}

// Dataset-subset chips above the calendar: "All" + one per built dataset. Clicking
// one scopes the graph to that dataset's uploads (re-merged client-side, no fetch).
function renderContribFilter() {
  const host = $("#contrib-filter");
  const data = state.contrib;
  if (!host || !data) return;
  const built = (data.datasets || []).filter((d) => !d.building && d.built_ok !== false);
  // "All" + each dataset, with an upload-day count as a hint.
  const cur = state.contribFilter || "all";
  const chips = [{ id: "all", label: "All datasets", n: (data.totals || {}).days_active }]
    .concat(built.map((d) => ({ id: d.id, label: d.label, n: Object.keys(d.days || {}).length })));
  host.innerHTML = chips.map((c) =>
    `<button class="contrib-chip ${c.id === cur ? "active" : ""}" data-cid="${c.id}">` +
    `${c.label}<span class="cc-n">${c.n != null ? c.n + "d" : ""}</span></button>`
  ).join("");
  // Bind once; delegate clicks.
  if (!host.dataset.bound) {
    host.dataset.bound = "1";
    host.addEventListener("click", (ev) => {
      const b = ev.target.closest(".contrib-chip");
      if (!b) return;
      state.contribFilter = b.dataset.cid;
      renderContribFilter();
      drawContrib(state.contribMetric || "bytes");
    });
  }
}

// Resolve the calendar view for the current dataset-subset filter: returns the
// day-rollup + span + totals for either everything (merged, filter="all") or one
// dataset. Keeps drawContrib agnostic to whether it's showing all or a subset.
function contribView() {
  const data = state.contrib || {};
  const f = state.contribFilter || "all";
  if (f === "all") {
    return { days: data.days || {}, span: data.span || {}, totals: data.totals || {},
             counts_episodes: true, building: data.building || 0, label: "all datasets" };
  }
  const ds = (data.datasets || []).find((d) => d.id === f);
  if (!ds || ds.building) return { days: {}, span: {}, totals: {}, counts_episodes: true, building: 1, label: f };
  const dk = Object.keys(ds.days || {}).sort();
  return {
    days: ds.days || {}, span: ds.span || {},
    totals: { ...(ds.totals || {}), days_active: dk.length },
    counts_episodes: ds.counts_episodes !== false, building: 0, label: ds.label,
  };
}

// Render the year-of-weeks heatmap into #contrib-cal for a chosen metric.
function drawContrib(metric) {
  state.contribMetric = metric;
  const host = $("#contrib-cal");
  if (!host || !state.contrib) return;
  const view = contribView();       // all-datasets or a single-dataset subset
  const m = CONTRIB_METRICS[metric] || CONTRIB_METRICS.bytes;

  const first = view.span && view.span.first, last = view.span && view.span.last;
  if (!first || !last) {
    host.innerHTML = `<div class="contrib-empty">${view.building ? "Scanning uploads…" : "No dated uploads found."}</div>`;
    $("#contrib-summary").textContent = view.building ? `${view.building} scanning…` : "";
    return;
  }

  // Build the day grid from the Sunday on/before `first` to the Saturday on/after
  // `last`, laid out as columns of weeks (GitHub style). Dates are handled in UTC
  // to match S3's LastModified day bucketing (avoids TZ off-by-one at week edges).
  const val = (day) => { const d = view.days[day]; return d ? (d[m.key] || 0) : 0; };
  const parse = (s) => new Date(s + "T00:00:00Z");
  const iso = (dt) => dt.toISOString().slice(0, 10);
  const start = parse(first); start.setUTCDate(start.getUTCDate() - start.getUTCDay());  // back to Sunday
  const end = parse(last); end.setUTCDate(end.getUTCDate() + (6 - end.getUTCDay()));      // fwd to Saturday

  // Intensity thresholds: quartiles of the NONZERO daily values so a few big days
  // don't wash everything into bucket 1 (linear scaling would).
  const nz = [];
  for (let dt = new Date(start); dt <= end; dt.setUTCDate(dt.getUTCDate() + 1)) {
    const v = val(iso(dt)); if (v > 0) nz.push(v);
  }
  nz.sort((a, b) => a - b);
  const q = (p) => nz.length ? nz[Math.min(nz.length - 1, Math.floor(p * nz.length))] : 0;
  const th = [q(0.25), q(0.5), q(0.75), q(0.9)];
  const bucket = (v) => {
    if (v <= 0) return 0;
    if (v <= th[0]) return 1;
    if (v <= th[1]) return 2;
    if (v <= th[2]) return 3;
    return 4;
  };

  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const weeks = [];       // array of {days:[{iso,v,inRange}], month:label|null}
  let cur = new Date(start), lastMonth = -1;
  while (cur <= end) {
    const wk = { days: [], month: null };
    for (let d = 0; d < 7; d++) {
      const key = iso(cur);
      const inRange = key >= first && key <= last;
      wk.days.push({ iso: key, v: val(key), inRange });
      cur.setUTCDate(cur.getUTCDate() + 1);
    }
    // Month label above a week when its first day starts a new month.
    const mo = parse(wk.days[0].iso).getUTCMonth();
    if (mo !== lastMonth) { wk.month = MONTHS[mo]; lastMonth = mo; }
    weeks.push(wk);
  }

  // Build DOM: month row + [day-of-week gutter | week columns].
  const monthRow = weeks.map((w) => `<span style="width:15px">${w.month || ""}</span>`).join("");
  const dow = ["", "Mon", "", "Wed", "", "Fri", ""].map((d) => `<span>${d}</span>`).join("");
  const cells = weeks.map((w) => {
    const col = w.days.map((d) => {
      if (!d.inRange) return `<i class="contrib-cell empty"></i>`;
      const lv = bucket(d.v);
      const title = d.v > 0 ? `${d.iso}: ${m.fmt(d.v)} ${m.label}` : `${d.iso}: no uploads`;
      return `<i class="contrib-cell contrib-day l${lv}" title="${title}"></i>`;
    }).join("");
    return `<div class="contrib-week">${col}</div>`;
  }).join("");

  host.innerHTML =
    `<div class="contrib-months">${monthRow}</div>` +
    `<div class="contrib-body"><div class="contrib-dow">${dow}</div><div class="contrib-weeks">${cells}</div></div>`;

  const t = view.totals || {};
  const totalForMetric = m.key === "bytes" ? fmtBytes(t.bytes) :
    (m.key === "episodes" ? (t.episodes || 0).toLocaleString() : (t.files || 0).toLocaleString());
  // Episode-count caveat: for "all", count packed datasets that aren't episode-
  // counted; for a single dataset, flag it directly if it's a packed format.
  const f = state.contribFilter || "all";
  let notEpNote = "";
  if (m.key === "episodes") {
    if (f === "all") {
      const n = (state.contrib.datasets || [])
        .filter((d) => d.built_ok !== false && d.counts_episodes === false).length;
      if (n) notEpNote = ` · ${n} packed dataset(s) not episode-counted`;
    } else if (!view.counts_episodes) {
      notEpNote = ` · packed format — episodes not counted (see Data/Files)`;
    }
  }
  const scope = f === "all" ? "" : ` — ${view.label}`;
  $("#contrib-summary").textContent =
    `${totalForMetric} ${m.label}${scope} across ${t.days_active || 0} active days` +
    (view.building ? ` · scanning…` : "") + notEpNote;
}

/* -------- Raiden teleop-per-day, toggled by teacher (bar chart) -------- */
// Fetch the teacher-by-day rollup and (re)draw. Polls while raiden sources scan.
async function loadTeachers() {
  let data;
  try { data = await api("/api/raiden_teachers"); }
  catch (e) { return; }
  if (state.source) return;
  state.teachers = data;
  // Populate the teacher <select> (All + each teacher, episode-sorted) once we
  // have data; preserve the current selection across polls.
  const sel = $("#teacher-select");
  if (sel) {
    const cur = state.teacherFilter || "all";
    const tot = data.totals_by_teacher || {};
    const opts = [`<option value="all">All teachers</option>`].concat(
      (data.teachers || []).map((t) =>
        `<option value="${t}">${t} (${(tot[t] || {}).episodes || 0})</option>`));
    sel.innerHTML = opts.join("");
    sel.value = (data.teachers || []).includes(cur) || cur === "all" ? cur : "all";
    state.teacherFilter = sel.value;
  }
  drawTeachers(state.teacherMetric || "episodes");
  if (data.building > 0 && !state.source) {
    clearTimeout(state._teacherTimer);
    state._teacherTimer = setTimeout(() => { if (!state.source) loadTeachers(); }, 4000);
  }
}

const TEACHER_METRICS = {
  episodes: { label: "episodes", fmt: (v) => v.toLocaleString(),
              pick: (rec) => rec.episodes || 0 },
  minutes: { label: "minutes", fmt: (v) => (v >= 100 ? Math.round(v) : v.toFixed(1)),
             pick: (rec) => (rec.seconds || 0) / 60 },
};

// Vertical per-day bars of raiden teleop volume, for the selected teacher (or all).
function drawTeachers(metric) {
  state.teacherMetric = metric;
  const data = state.teachers;
  const canvas = $("#teacher-canvas");
  if (!canvas || !data) return;
  const m = TEACHER_METRICS[metric] || TEACHER_METRICS.episodes;
  const who = state.teacherFilter || "all";

  const first = data.span && data.span.first, last = data.span && data.span.last;
  const summary = $("#teacher-summary");
  const { ctx, W, H } = setupCanvas("teacher-canvas");
  if (!first || !last) {
    ctx.fillStyle = cssVar("--text-faint"); ctx.font = "13px 'Inter', sans-serif"; ctx.textAlign = "left";
    ctx.fillText(data.building ? "Scanning raiden metadata…" : "No raiden teleop found.", 8, 22);
    if (summary) summary.textContent = data.building ? `${data.building} scanning…` : "";
    return;
  }

  // Build a continuous daily series first..last (gaps = 0), summing the chosen
  // metric for the selected teacher (or across all teachers).
  const parse = (s) => new Date(s + "T00:00:00Z");
  const iso = (dt) => dt.toISOString().slice(0, 10);
  const dayVal = (day) => {
    const per = data.days[day]; if (!per) return 0;
    if (who === "all") return Object.values(per).reduce((s, r) => s + m.pick(r), 0);
    return per[who] ? m.pick(per[who]) : 0;
  };
  const days = [];
  for (let dt = parse(first); dt <= parse(last); dt.setUTCDate(dt.getUTCDate() + 1)) {
    const k = iso(dt); days.push({ day: k, v: dayVal(k) });
  }
  const maxV = Math.max(1, ...days.map((d) => d.v));
  const total = days.reduce((s, d) => s + d.v, 0);
  const active = days.filter((d) => d.v > 0).length;

  // Plot: y-axis ticks on the left, one bar per day left→right.
  const padL = 40, padR = 8, padTop = 10, padBot = 26;
  const plotW = W - padL - padR, plotH = H - padTop - padBot;
  ctx.font = "11px 'JetBrains Mono', monospace";
  let ticks = niceTicks(0, maxV, 4);
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : (maxV || 1);
  let tickMax = ticks[ticks.length - 1] || maxV;
  while (tickMax < maxV) { tickMax += step; ticks.push(tickMax); }
  ticks.forEach((v) => {
    const y = padTop + plotH * (1 - v / tickMax);
    ctx.strokeStyle = cssVar("--grid-line");
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillStyle = cssVar("--text-faint"); ctx.textAlign = "right";
    ctx.fillText(m.fmt(v), padL - 6, y + 3);
  });
  // bars
  const n = days.length;
  const slot = plotW / n, bw = Math.max(1, Math.min(18, slot - 2));
  days.forEach((d, i) => {
    if (d.v <= 0) return;
    const x = padL + i * slot + (slot - bw) / 2;
    const bh = plotH * (d.v / tickMax);
    const y = padTop + plotH - bh;
    ctx.fillStyle = cssVar("--accent");
    roundRect(ctx, x, y, bw, bh, 2); ctx.fill();
  });
  // sparse x date labels (first, last, and mid) to avoid clutter
  ctx.fillStyle = cssVar("--text-faint"); ctx.font = "10.5px 'JetBrains Mono', monospace"; ctx.textAlign = "center";
  const idxs = n <= 1 ? [0] : [0, Math.floor((n - 1) / 2), n - 1];
  [...new Set(idxs)].forEach((i) => {
    const x = padL + i * slot + slot / 2;
    ctx.fillText(days[i].day.slice(5), x, H - padBot + 16);  // MM-DD
  });

  if (summary) {
    const label = who === "all" ? "all teachers" : who;
    summary.textContent = `${m.fmt(total)} ${m.label} — ${label} across ${active} active days` +
      (data.building ? ` · scanning…` : "");
  }
}

async function renderOverview() {
  // header first, from the sources list we already hold; the previous dataset's cards stay until the data lands
  const src = (state.sources || []).find((x) => x.id === state.source);
  $("#ov-title").textContent = src ? src.label : state.source;   // the dataset name is the page title
  const chip = $("#ov-origin");
  chip.textContent = ORIGIN_LABEL[src && src.origin] || "";
  chip.hidden = !chip.textContent;
  $("#ov-embod").innerHTML = embodimentPills(src && src.embodiments) + armsPill(src && src.arms);   // the derived list lands with the stats
  try {
    const ov = await api(`${apiBase()}/overview`);
    // the raw-data path lives in the sidebar foot (user, 2026-10-31); the overview Source card stays hidden
    $("#s3-root").textContent = `s3://${ov.bucket}/${ov.prefix}`;
    $("#s3-root").title = `s3://${ov.bucket}/${ov.prefix} · region ${ov.region}`;
    $("#ov-path").innerHTML = "";
    $("#ov-path").closest(".ov-path-card").hidden = true;

    // Tiles: exact counts from the overview now; the rest from the persisted stats summary (renderAnalytics →
    // fillSummaryTiles), never computed on request.
    const stats = $("#ov-stats");
    stats.innerHTML = "";
    const tile = (id, num, lbl) => {
      const c = el("div", "ov-stat");
      const n = el("div", "num", num); if (id) n.id = id;
      c.appendChild(n); c.appendChild(el("div", "lbl", lbl));
      stats.appendChild(c);
      return c;
    };
    tile(null, fmtN(ov.num_tasks), "Tasks");
    tile(null, fmtN(ov.num_episodes), "Episodes");
    tile("ov-hours-num", "…", "Hours").querySelector(".lbl").id = "ov-hours-lbl";
    tile("ov-median-num", "…", "Median length");
    tile("ov-eptask-num", "…", "Episodes / task");
    tile("ov-annot-num", "…", "Annotated episodes").id = "ov-annot-tile";
    tile("ov-argus-num", "…", "Argus labels").id = "ov-argus-tile";

    state.overviewTasks = ov.tasks;  // per-task totals, for extrapolating hours
    if (state.task) renderTaskHead(state.task);   // deep link landed before the overview
    state.numTasks = ov.num_tasks;
    renderTaskList();
    loadTaskTeachers();   // reveals the robot-teacher filter when its scan is ready
    renderConvention(ov.state_convention);
    renderAnalytics(ov.tasks.map((t) => t.task));
  } catch (e) {
    toast("Failed to load overview: " + e.message);
  }
}

// "State convention" card: one line, expandable to frame / action / rate / where it is documented.
function renderConvention(c) {
  const card = $("#ov-convention");
  if (!c) { card.hidden = true; return; }
  card.hidden = false;
  const view = $("#conv-view");
  view.innerHTML = "";
  view.appendChild(conventionView(c, { groups: c.axis_groups || [], expanded: false }));
}

// One renderer for the dataset's state convention: a plain sentence, a key/value grid, then the axis tables
// grouped per arm and quantity — collapsed behind "Show the N axes" on the overview, open in the episode ? popover.
const CONV_FIELDS = [["State", "state"], ["Action", "action"], ["Frame", "frame"], ["Rotation", "rotation"], ["Gripper", "gripper"], ["Rate", "rate"]];
function conventionView(c, { groups = [], expanded = false } = {}) {
  const box = el("div", "conv");
  box.appendChild(el("p", "conv-sentence", c.sentence || "The state convention of this dataset is not documented."));
  const dl = el("dl", "conv-grid");
  CONV_FIELDS.forEach(([k, f]) => {
    dl.appendChild(el("dt", null, k));
    dl.appendChild(el("dd", c[f] ? null : "nd", c[f] || "not documented"));
  });
  box.appendChild(dl);
  const n = groups.reduce((s, g) => s + g.axes.length, 0);
  if (n) {
    const det = document.createElement("details");
    det.className = "conv-axes";
    det.open = expanded;
    det.appendChild(el("summary", null, `Show the ${n} axes`));
    groups.forEach((g) => {
      det.appendChild(el("h4", null, g.title));
      const tb = el("table");
      g.axes.forEach((a) => {
        const tr = el("tr");
        tr.appendChild(el("td", "i", String(a.i)));
        tr.appendChild(el("td", "n", a.name));
        const nd = /not documented/i.test(a.meaning);
        tr.appendChild(el("td", nd ? "nd" : null, nd ? "not documented" : a.meaning));   // description + unit only, no ranges (user, 2026-11-01)
        tr.appendChild(el("td", "u", a.unit || ""));
        tb.appendChild(tr);
      });
      det.appendChild(tb);
    });
    box.appendChild(det);
  }
  if (c.docs && c.docs.length) box.appendChild(el("div", "conv-docs", "Documented in: " + c.docs.join(" · ")));
  return box;
}

/* ---------------- Overview: per-task breakdown ---------------- */

// Sort comparators for the Tasks card. "collected" is newest-collected first (the
// useful direction: what was recorded most recently); tasks whose format carries no
// timestamp sort last so they never displace dated ones.
const TASK_SORTS = {
  episodes: (a, b) => b.episodes - a.episodes,
  name: (a, b) => a.task.localeCompare(b.task),
  collected: (a, b) => {
    const av = a.collected_end || "", bv = b.collected_end || "";
    if (!av && !bv) return b.episodes - a.episodes;
    if (!av) return 1;
    if (!bv) return -1;
    return bv.localeCompare(av);   // ISO8601 sorts lexicographically
  },
};

// Tag chips above the Tasks list (sources whose tasks carry tags, e.g. webbed): one click narrows the list.
function renderTagFilter(list, tags) {
  let box = $("#ov-tag-filter");
  // the tag chip row (webbed: bimanual / real / robotics / success / tabletop / yam) is gone (user, 2026-11-01)
  tags = [];
  if (!tags.length) { if (box) box.remove(); state.taskTag = null; return; }
  if (!box) { box = el("div", "tag-filter"); box.id = "ov-tag-filter"; list.parentNode.insertBefore(box, list); }
  box.innerHTML = "";
  ["all", ...tags].forEach((tag) => {
    const chip = el("button", "facet-chip" + ((state.taskTag || "all") === tag ? " on" : ""), tag);
    chip.onclick = () => { state.taskTag = tag === "all" ? null : tag; renderTaskList(); };
    box.appendChild(chip);
  });
}
function renderTaskList() {
  const all = state.overviewTasks || [];
  const list = $("#ov-task-list");
  list.innerHTML = "";
  const mode = state.taskSort || "episodes";
  // Hide the Collected sort where the format has no capture timestamps (LeRobot):
  // offering a sort that can't order anything would just look broken.
  const anyDated = all.some((t) => t.collected_end);
  $("#ov-task-sort").classList.toggle("hidden", !anyDated);
  // Same for the robot-teacher filter: only shown once the teacher scan for a
  // teacher-recording source has landed.
  const tt = state.taskTeachers;
  const canFilterByTeacher = !!(tt && tt.supported && !tt.building && Object.keys(tt.tasks).length);
  $("#ov-task-who").classList.toggle("hidden", !canFilterByTeacher);
  const teacherOnly = canFilterByTeacher && state.taskWho === "teachers";
  const tasks = teacherOnly ? all.filter((t) => taskTeacherNames(t.task).robot.length) : all;

  const allTags = [...new Set(all.flatMap((t) => t.tags || []))].sort();
  renderTagFilter(list, allTags);
  const tagged = state.taskTag ? tasks.filter((t) => (t.tags || []).includes(state.taskTag)) : tasks;
  const sorted = tagged.slice().sort(TASK_SORTS[mode] || TASK_SORTS.episodes);
  $("#ov-task-hint").textContent = teacherOnly
    ? `${fmtN(tasks.length)} of ${fmtN(state.numTasks ?? all.length)}`
    : `${fmtN(state.numTasks ?? all.length)} total`;
  // Bar scale stays on the unfiltered max, so a task's bar means the same thing in
  // either view instead of rescaling when you toggle.
  const maxEp = Math.max(1, ...all.map((t) => t.episodes));
  sorted.forEach((t) => {
    const row = el("div", "ov-task-row");
    // first grid column is always present so the name / bar / count columns line up across rows
    row.appendChild(t.preview ? previewBox(state.source, { task: t.task, ...t.preview }, { label: false }) : el("div", "t-nopv"));
    const name = el("div", "t-name", t.task);
    // the per-task language prompt line (webbed) is not shown in the Tasks list (user, 2026-11-01)
    // per-task tag pills (webbed: bc / dagger / seg48 …) hidden — noise in the Tasks list (user, 2026-11-01)
    row.appendChild(name);
    const bar = el("div", "t-bar");
    const fill = el("i");
    fill.style.width = `${(t.episodes / maxEp) * 100}%`;
    bar.appendChild(fill);
    row.appendChild(bar);
    row.appendChild(el("div", "t-count", `${fmtN(t.episodes)} ep`));   // plain episode count (user, 2026-10-31: no "5 of N")
    row.appendChild(el("div", "t-ann", t.annotated != null ? `${fmtN(t.annotated)} ann` : ""));   // exact label-sidecar count when known
    // Per-task hours — filled in by fillSummaryTiles once /api/stats loads.
    const hrs = el("div", "t-hours", "…");
    hrs.dataset.task = t.task;
    row.appendChild(hrs);
    // date column removed (user, 2026-10-31); taskWhenCell stays for the Collected sort tooltip code paths
    if (canFilterByTeacher) {
      const who = taskTeacherNames(t.task);
      if (who.all.length) row.title = `teleoperated by ${who.all.join(", ")}`;
    }
    row.onclick = () => selectTask(t.task);
    list.appendChild(row);
  });
  if (teacherOnly && !sorted.length) {
    list.appendChild(el("div", "subtle empty-note",
      "No tasks recorded by the robot teachers in this dataset."));
  }
  // Rows were rebuilt, so their hours cells are back to "…" — refill from the last
  // stats pass if it already landed (a re-sort must not lose them).
  const h = state.hoursInputs;
  if (h) updatePerTaskHours(h.eps, h.stats, h.estimated);
}

// Who teleoperated a task: every teacher with episodes in it (most episodes first),
// and which of them are robot teachers. "unknown" (episodes with no teacher_name
// recorded) is reported but never counts as a robot teacher.
function taskTeacherNames(task) {
  const tt = state.taskTeachers;
  const per = (tt && tt.tasks && tt.tasks[task]) || {};
  const roster = new Set((tt?.robot_teachers || []).map((t) => t.toLowerCase()));
  const names = Object.keys(per).sort((a, b) => per[b].episodes - per[a].episodes);
  return {
    all: names.map((n) => `${n} (${per[n].episodes})`),
    robot: names.filter((n) => roster.has(n.toLowerCase())),
  };
}

// Which tasks each teacher worked on — an exact rollup off the same scan that feeds
// the per-day teacher chart, so it isn't limited to the sampled stats pass. Polls
// while that scan is building; never fatal (the filter just stays hidden).
async function loadTaskTeachers() {
  const forSource = state.source;
  try {
    const r = await api(`${apiBase()}/task-teachers`);
    if (forSource !== state.source) return;   // switched away; drop stale result
    state.taskTeachers = r;
    renderTaskList();
    if (r.supported && r.building) {
      clearTimeout(state._taskTeacherTimer);
      state._taskTeacherTimer = setTimeout(() => {
        if (state.source === forSource) loadTaskTeachers();
      }, 5000);
    }
  } catch (_) { /* filter stays hidden */ }
}

// The date cell: the collection span from the backend (start–end, or a single date
// for a one-day task), falling back to the date parsed out of the latest episode's
// name for formats that report no timestamps.
function taskWhenCell(t) {
  const start = t.collected_start ? t.collected_start.slice(0, 10) : null;
  const end = t.collected_end ? t.collected_end.slice(0, 10) : null;
  if (!start && !end) {
    const parsed = t.latest ? parseEpisodeName(t.latest).when : null;
    return el("div", "t-latest", parsed ? parsed.split(" · ")[0] : "");
  }
  // Show a range only when both ends are known AND differ; a single known bound (or a
  // same-day task) shows one date rather than a half-empty arrow.
  const text = (start && end && start !== end) ? `${start} → ${end}` : (end || start);
  const cell = el("div", "t-latest", text);
  cell.title = `collected ${t.collected_start || "unknown"} → ${t.collected_end || "unknown"}`;
  return cell;
}

/* ---------------- Overview analytics charts ---------------- */

// Stable per-task color for the scatter, keyed by task order.
function taskColors(tasks) {
  const map = {};
  tasks.forEach((t, i) => { map[t] = PALETTE[i % PALETTE.length]; });
  return map;
}

async function renderAnalytics(taskOrder) {
  // Charts load after a separate stats fetch (can be slower on huge datasets).
  $("#hist-hint").textContent = "loading…";
  $("#scatter-hint").textContent = "loading…";
  const forSource = state.source;
  let stats;
  try {
    stats = await api(`${apiBase()}/stats`);
  } catch (e) {
    $("#hist-hint").textContent = "";
    $("#scatter-hint").textContent = "";
    toast("Failed to load stats: " + e.message);
    return;
  }
  if (forSource !== state.source) return;  // user switched away; drop stale result
  // the persisted summary is loading / being built in the background: poll instead of leaving "not computed yet"
  if (stats.computing) {
    clearTimeout(state._statsTimer);
    state._statsTimer = setTimeout(() => { if (state.source === forSource) renderAnalytics(taskOrder); }, 4000);
  }
  const eps = (stats.episodes || []).filter((e) => e.duration_s != null);
  const colors = taskColors(taskOrder || []);

  fillSummaryTiles(stats);
  state.overviewEps = eps; drawHistogram(eps);
  state.overviewColors = colors; drawScatter(eps, colors);
  renderPreview(stats.episodes || [], taskOrder || []);   // two looping episodes per dataset

  // Seed the episode filter from the same records the charts use. On small
  // sources this sample IS every episode; on large ones it's a sample until the
  // user runs a full scan (the "Scan all" button).
  initFilter(stats.episodes || [], {
    total: stats.total_episodes, scanned: stats.scanned ?? (stats.episodes || []).length,
    sampled: !!stats.sampled, full: false,
  });

  // Honestly label sampling: if the source subsampled, say so.
  const suffix = stats.sampled ? ` (sampled of ${fmtN(stats.total_episodes)})` : "";
  $("#hist-hint").textContent = `${fmtN(eps.length)} episodes${suffix}`;
  const withTime = eps.filter((e) => e.timestamp).length;
  $("#scatter-hint").textContent = withTime ? `${fmtN(withTime)} episodes${suffix}` : "no timestamps";

  // Legend for the scatter (one chip per task).
  const legend = $("#scatter-legend");
  legend.innerHTML = "";
  (taskOrder || []).forEach((t) => {
    const s = el("span");
    const i = el("i");
    i.style.background = colors[t];
    s.appendChild(i);
    s.appendChild(el("span", null, t));
    legend.appendChild(s);
  });
}

/* ---------------- Overview: two-episode video preview, per dataset ---------------- */

// Under the charts: a dataset (task) selector and two of its episodes as tiny muted
// loops — the first and the middle one, so the picks are stable across reloads.
// Same /video/status → /video flow as the player, so tiles are cache hits after
// their first view. Episodes come from the stats sample when it covers the task,
// else from that task's /episodes list.
function renderPreview(records, taskOrder) {
  const hint = $("#preview-hint"), sel = $("#preview-task"), btn = $("#preview-sample");
  clearPreview();
  hint.textContent = "";
  sel.innerHTML = "";
  state.previewRecords = (records || []).filter((e) => e.task && e.episode);
  state.previewEpisodes = {};     // task -> full episode list, fetched on demand
  state.previewPair = [];
  const tasks = taskOrder.length ? taskOrder : [...new Set(state.previewRecords.map((e) => e.task))];
  if (!tasks.length) {
    hint.textContent = "no episodes";
    sel.classList.add("hidden");
    btn.classList.add("hidden");
    return;
  }
  sel.classList.remove("hidden");
  btn.classList.remove("hidden");
  tasks.forEach((t) => sel.appendChild(new Option(t, t)));
  sel.onchange = () => showPreviewTask(sel.value);
  btn.onclick = () => showPreviewTask(sel.value, true);
  showPreviewTask(tasks[0]);
}

function clearPreview() {
  const body = $("#preview-body");
  body.querySelectorAll("video").forEach((v) => { v.pause(); v.removeAttribute("src"); v.load(); });
  body.innerHTML = "";
}

// The task's episode ids, from the stats sample when it covers the task, else from
// /episodes (fetched once per task per overview visit).
async function previewEpisodeList(task, wantAll) {
  if (state.previewEpisodes[task]) return state.previewEpisodes[task];
  if (state.task === task && state.episodes && state.episodes.length) {
    return (state.previewEpisodes[task] = state.episodes);   // browse list already loaded
  }
  let eps = state.previewRecords.filter((e) => e.task === task).map((e) => e.episode);
  if (wantAll || eps.length < 2) {
    eps = (await api(`${apiBase()}/tasks/${encodeURIComponent(task)}/episodes?all=1`)).episodes || [];
    state.previewEpisodes[task] = eps;
  }
  return eps;
}

// Default picks are deterministic (first + middle); "Sample random" draws two new
// episodes from the task's full list, never repeating the pair on screen.
function pickPreviewEpisodes(eps, random) {
  if (eps.length <= 2) return eps.slice();
  if (!random) {
    const mid = eps[Math.floor(eps.length / 2)];
    return mid === eps[0] ? [eps[0]] : [eps[0], mid];
  }
  const current = new Set(state.previewPair || []);
  const pool = eps.filter((e) => !current.has(e));
  const out = [];
  while (out.length < 2 && pool.length) {
    out.push(pool.splice(Math.floor(Math.random() * pool.length), 1)[0]);
  }
  return out;
}

async function showPreviewTask(task, random = false) {
  const body = $("#preview-body"), hint = $("#preview-hint");
  clearPreview();
  hint.textContent = "loading…";
  const forSource = state.source;
  const gen = (state.previewGen = (state.previewGen || 0) + 1);
  state.previewTask = task;
  const stale = () => state.source !== forSource || state.previewGen !== gen;
  let eps;
  try {
    eps = await previewEpisodeList(task, random);
  } catch (e) {
    if (!stale()) hint.textContent = "preview unavailable";
    return;
  }
  if (stale()) return;
  if (!eps.length) { hint.textContent = "no episodes"; return; }
  const picks = pickPreviewEpisodes(eps, random);
  state.previewPair = picks;
  hint.textContent = `${picks.join(", ")} · ${eps.length.toLocaleString()} episodes`;
  let cameras;
  try {
    cameras = await previewCameras({ task, episode: picks[0] });
  } catch (e) {
    if (!stale()) hint.textContent = "preview unavailable";
    return;
  }
  if (stale()) return;
  picks.forEach((ep) => body.appendChild(previewRow({ task, episode: ep }, cameras, stale)));
}

// Camera names for the tiles: from the catalog when it's already built (no extra
// request), else from the first pick's episode detail.
async function previewCameras(rec) {
  if (!state.catalog) {
    try { state.catalog = (await api("/api/catalog")).datasets; } catch (_) {}
  }
  const cat = (state.catalog || []).find((c) => c.id === state.source);
  if (cat && cat.cameras && cat.cameras.length) return cat.cameras;
  const detail = await api(
    `${apiBase()}/tasks/${encodeURIComponent(rec.task)}/episodes/${encodeURIComponent(rec.episode)}`);
  return (detail.cameras || []).filter((c) => c.has_video !== false).map((c) => c.name);
}

function previewRow(rec, cameras, stale) {
  const row = el("div", "pv-row");
  const link = el("a", "pv-link mono", rec.episode);
  link.href = "#" + [state.source, rec.task, rec.episode].map(encodeURIComponent).join("/");
  link.onclick = (ev) => { ev.preventDefault(); selectTask(rec.task, rec.episode); };
  row.appendChild(link);
  const tiles = el("div", "pv-tiles");
  row.appendChild(tiles);
  const base = `${apiBase()}/tasks/${encodeURIComponent(rec.task)}/episodes/${encodeURIComponent(rec.episode)}`;
  cameras.forEach((cam) => {
    const tile = el("div", "pv-tile");
    const video = document.createElement("video");
    video.muted = true;
    video.loop = true;
    video.autoplay = true;
    video.playsInline = true;
    video.preload = "auto";
    const ov = tileOverlay();
    tile.appendChild(video);
    tile.appendChild(ov.el);
    tiles.appendChild(tile);
    const q = `camera=${encodeURIComponent(cam)}&eye=left`;
    const poster = posterUrl(base, q);
    if (poster) video.poster = poster;
    waitForClip(`${base}/video/status?${q}`, { stale, onDecoding: () => ov.preparing() }).then((res) => {
      if (!res) return;
      if (!res.ok) { ov.fail(res.msg); return; }
      video.onloadeddata = () => { fitTileAspect(tile, video); ov.hide(); };
      video.onerror = () => ov.fail("could not play this clip");
      video.src = `${base}/video?${q}`;
      video.play().catch(() => {});
    });
  });
  return row;
}

// The preview keeps looping in the hidden overview otherwise.
function setPreviewPlaying(on) {
  document.querySelectorAll("#preview-body video").forEach((v) => {
    if (on) v.play().catch(() => {}); else v.pause();
  });
}

// Fill the summary tiles from the persisted stats pass (stats.summary). Nothing is computed here: while the
// warm / background build has not run yet the tiles say "not computed yet" (user, 2026-10-31).
function fillSummaryTiles(stats) {
  const numEl = $("#ov-hours-num");
  if (!numEl) return;
  const s = stats.summary;
  const set = (id, v) => { const n = $(id); if (n) n.textContent = v; };
  const src = (state.sources || []).find((x) => x.id === state.source);
  if (s && !(src && src.embodiments) && s.embodiments && s.embodiments.length) $("#ov-embod").innerHTML = embodimentPills(s.embodiments) + armsPill(src && src.arms);
  if (!s) {
    ["#ov-hours-num", "#ov-median-num", "#ov-eptask-num", "#ov-annot-num"].forEach((id) => set(id, "—"));
    $("#ov-hours-lbl").textContent = stats.computing ? "Hours · not computed yet" : "Hours";
    $("#ov-annot-tile").hidden = true;
    return;
  }
  const est = s.estimated;
  set("#ov-hours-num", s.hours == null ? "—" : (est ? "~" : "") + (s.hours >= 10 ? Math.round(s.hours).toLocaleString() : s.hours.toFixed(1)));
  $("#ov-hours-lbl").textContent = "Hours";   // the ~ prefix marks an estimate, as on the catalog cards
  numEl.title = est ? `Estimated from ${stats.scanned} sampled episodes × ${(stats.total_episodes || 0).toLocaleString()} episodes` : "";
  set("#ov-median-num", fmtDur(s.median_duration_s));
  set("#ov-eptask-num", s.episodes_per_task_median == null ? "—" : fmtN(Math.round(s.episodes_per_task_median)));
  $("#ov-argus-tile").hidden = s.argus_episodes == null;
  set("#ov-argus-num", s.argus_episodes == null ? "—" : s.argus_episodes.toLocaleString());
  $("#ov-annot-tile").hidden = s.annotated_episodes == null;
  set("#ov-annot-num", s.annotated_episodes == null ? "—" : (s.annotated_exact || !est ? "" : "~") + s.annotated_episodes.toLocaleString());
  const eps = (stats.episodes || []).filter((e) => e.duration_s != null);
  updatePerTaskHours(eps, stats, est);
}

function updatePerTaskHours(eps, stats, estimated) {
  // Stashed so re-sorting the Tasks card (which rebuilds the rows) can refill the
  // cells without refetching stats.
  state.hoursInputs = { eps, stats, estimated };
  const byTask = {};  // task -> {sum, n}
  eps.forEach((e) => {
    const b = byTask[e.task] || (byTask[e.task] = { sum: 0, n: 0 });
    b.sum += e.duration_s; b.n += 1;
  });
  // Total episode count per task (for extrapolation) from the overview payload.
  const totalByTask = {};
  (state.overviewTasks || []).forEach((t) => { totalByTask[t.task] = t.episodes; });

  document.querySelectorAll(".t-hours").forEach((cell) => {
    const task = cell.dataset.task;
    const b = byTask[task];
    if (!b || !b.n) { cell.textContent = "—"; return; }
    let secs = b.sum;
    if (estimated && totalByTask[task]) secs = (b.sum / b.n) * totalByTask[task];
    cell.textContent = fmtHours(secs / 3600, estimated);
  });
}

/* ---------------- Episode filter ---------------- */

// Filterable attributes, in display order. Each facet declares its kind and how to
// read its value from an episode stat record. A facet only appears if at least one
// scanned episode carries a non-null value for it — otherwise it renders disabled
// as "not available for this dataset" (consistent with the metadata empty states).
// No Task facet: a chip per task ran to 90 chips on the bigger datasets, dwarfing
// every other facet. Pick a task from the Tasks card or the sidebar instead — each
// result row still names its task.
const FILTER_FACETS = [
  { field: "duration_s", label: "Duration (s)", kind: "range", get: (e) => e.duration_s },
  { field: "status", label: "Status", kind: "enum", get: (e) => e.status },
  { field: "station", label: "Station", kind: "enum", get: (e) => e.station },
  { field: "teacher", label: "Robot teacher", kind: "enum", get: (e) => e.teacher },
  { field: "control", label: "Control type", kind: "enum", get: (e) => e.control },
  { field: "num_cameras", label: "Cameras", kind: "range", get: (e) => e.num_cameras, int: true },
  { field: "robot_frames", label: "Robot frames", kind: "range", get: (e) => e.robot_frames, int: true },
  { field: "has_annotations", label: "Annotations", kind: "bool", get: (e) => e.has_annotations },
];

function initFilter(records, coverage) {
  state.filter = { records, coverage, active: {}, scanning: false };
  buildFilterFacets();
  applyFilter();
  const btn = $("#filter-scan-btn");
  btn.onclick = startFullScan;
  btn.disabled = false;  // a prior source's aborted scan may have left it disabled
  // Only offer "Scan all" when the current records are an incomplete sample.
  btn.classList.toggle("hidden", !coverage.sampled);
}

// A facet is "available" if some record has a non-null value for its field.
function facetAvailable(f) {
  return state.filter.records.some((e) => {
    const v = f.get(e);
    return v !== null && v !== undefined && v !== "";
  });
}

function buildFilterFacets() {
  const wrap = $("#filter-controls");
  wrap.innerHTML = "";
  FILTER_FACETS.forEach((f) => {
    const box = el("div", "facet");
    box.appendChild(el("div", "facet-label", f.label));
    if (!facetAvailable(f)) {
      box.classList.add("facet-disabled");
      box.appendChild(el("div", "facet-na subtle", "not available for this dataset"));
      wrap.appendChild(box);
      return;
    }
    if (f.kind === "range") buildRangeFacet(box, f);
    else if (f.kind === "enum") buildEnumFacet(box, f);
    else if (f.kind === "bool") buildBoolFacet(box, f);
    wrap.appendChild(box);
  });
}

function buildRangeFacet(box, f) {
  const vals = state.filter.records.map(f.get).filter((v) => v != null);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (f.int) { lo = Math.floor(lo); hi = Math.ceil(hi); }
  const row = el("div", "facet-range");
  const minIn = Object.assign(document.createElement("input"),
    { type: "number", value: f.int ? lo : Math.floor(lo), min: lo, max: hi, className: "facet-num" });
  const maxIn = Object.assign(document.createElement("input"),
    { type: "number", value: f.int ? hi : Math.ceil(hi), min: lo, max: hi, className: "facet-num" });
  const sync = () => {
    // An empty/invalid box means "no bound on that side" — treat as ±∞ rather than
    // NaN (every comparison against NaN is false, which would hide all episodes).
    const a = parseFloat(minIn.value), b = parseFloat(maxIn.value);
    const loB = Number.isNaN(a) ? -Infinity : a;
    const hiB = Number.isNaN(b) ? Infinity : b;
    state.filter.active[f.field] = (e) => {
      const v = f.get(e);
      return v != null && v >= loB && v <= hiB;
    };
    applyFilter();
  };
  minIn.oninput = sync; maxIn.oninput = sync;
  row.appendChild(minIn);
  row.appendChild(el("span", "facet-dash", "–"));
  row.appendChild(maxIn);
  box.appendChild(row);
}

function buildEnumFacet(box, f) {
  const seen = [...new Set(state.filter.records.map(f.get).filter((v) => v != null && v !== ""))].sort();
  const row = el("div", "facet-chips");
  const chosen = new Set();
  seen.forEach((val) => {
    const chip = el("button", "facet-chip", String(val));
    chip.onclick = () => {
      if (chosen.has(val)) { chosen.delete(val); chip.classList.remove("on"); }
      else { chosen.add(val); chip.classList.add("on"); }
      state.filter.active[f.field] = chosen.size
        ? (e) => chosen.has(f.get(e))
        : null;
      applyFilter();
    };
    row.appendChild(chip);
  });
  box.appendChild(row);
}

function buildBoolFacet(box, f) {
  const row = el("div", "facet-chips");
  const opts = [["any", null], ["yes", true], ["no", false]];
  opts.forEach(([lbl, want], i) => {
    const chip = el("button", "facet-chip" + (i === 0 ? " on" : ""), lbl);
    chip.onclick = () => {
      row.querySelectorAll(".facet-chip").forEach((c) => c.classList.remove("on"));
      chip.classList.add("on");
      state.filter.active[f.field] = want === null ? null : (e) => f.get(e) === want;
      applyFilter();
    };
    row.appendChild(chip);
  });
  box.appendChild(row);
}

// Run every active predicate over the records (AND semantics) and render matches.
function applyFilter() {
  const { records, active } = state.filter;
  const preds = Object.values(active).filter(Boolean);
  const matches = records.filter((e) => preds.every((p) => p(e)));
  renderFilterResults(matches);
  updateFilterCoverage(matches.length);
}

function updateFilterCoverage(matchCount) {
  const { coverage, records } = state.filter;
  const scanned = records.length;
  const parts = [];
  if (matchCount != null) parts.push(`${matchCount.toLocaleString()} matching`);
  parts.push(coverage.sampled && !coverage.full
    ? `of ${scanned.toLocaleString()} sampled (dataset has ${coverage.total.toLocaleString()})`
    : `of ${scanned.toLocaleString()} scanned`);
  $("#filter-coverage").textContent = parts.join(" ");
}

const FILTER_RESULT_CAP = 200;

function renderFilterResults(matches) {
  const wrap = $("#filter-results");
  wrap.innerHTML = "";
  if (!matches.length) {
    wrap.appendChild(el("div", "subtle empty-note", "No episodes match the current filters."));
    return;
  }
  const shown = matches.slice(0, FILTER_RESULT_CAP);
  shown.forEach((e) => {
    const row = el("div", "fr-row");
    row.appendChild(el("div", "fr-task", e.task));
    row.appendChild(el("div", "fr-ep mono", parseEpisodeName(e.episode).name));
    row.appendChild(el("div", "fr-dur mono", fmtDur(e.duration_s)));
    const tags = el("div", "fr-tags");
    if (e.status) tags.appendChild(el("span", "fr-tag " + e.status, e.status));
    if (e.has_annotations) tags.appendChild(el("span", "fr-tag ann", `${e.n_annotations ?? "?"} subtasks`));
    if (e.num_cameras) tags.appendChild(el("span", "fr-tag", `${e.num_cameras} cam`));
    row.appendChild(tags);
    row.onclick = () => { selectTask(e.task, e.episode); };
    wrap.appendChild(row);
  });
  if (matches.length > shown.length) {
    wrap.appendChild(el("div", "fr-more subtle",
      `+${(matches.length - shown.length).toLocaleString()} more — narrow the filters`));
  }
}

// Upgrade from the sampled seed to full coverage: kick off the background scan and
// poll, refreshing the filter as records stream in. Cached, so re-runs are fast.
async function startFullScan() {
  if (state.filter.scanning) return;
  state.filter.scanning = true;
  const forSource = state.source;
  const btn = $("#filter-scan-btn");
  btn.disabled = true;
  try {
    await fetch(`${apiBase()}/scan`, { method: "POST" });
    while (true) {
      const snap = await api(`${apiBase()}/scan`);
      if (forSource !== state.source) return;  // user switched away
      // Refresh records live but DON'T rebuild facets mid-scan (that would reset
      // the inputs the user is touching); just re-apply their predicates. Rebuild
      // once at the end so newly-seen values widen ranges / reveal chips.
      state.filter.records = snap.episodes;
      state.filter.coverage = { total: snap.total_episodes, scanned: snap.scanned,
                                sampled: true, full: snap.done };
      $("#filter-scan-status").textContent =
        `scanning ${snap.scanned.toLocaleString()} / ${snap.total_episodes.toLocaleString()}…`;
      applyFilter();
      if (snap.done) {
        // Rebuild facets so newly-seen values widen ranges / reveal chips — but
        // ONLY if the user hasn't set any filter yet. Rebuilding resets controls to
        // their default (unfiltered) display, which would desync from still-active
        // predicates; when filters are active we keep the current controls as-is.
        if (!Object.values(state.filter.active).some(Boolean)) buildFilterFacets();
        applyFilter();
        $("#filter-scan-status").textContent = `scanned all ${snap.scanned.toLocaleString()}`;
        btn.classList.add("hidden");
        break;
      }
      await new Promise((r) => setTimeout(r, 1500));
    }
  } catch (e) {
    $("#filter-scan-status").textContent = "scan failed: " + e.message;
  } finally {
    state.filter.scanning = false;
    btn.disabled = false;  // always recover the button (abort, error, or success)
  }
}

function setupCanvas(id) {
  const canvas = $("#" + id);
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  return { ctx, W, H };
}

function niceDuration(s) {
  return s >= 3600 ? `${(s / 3600).toFixed(1)} h` : s >= 60 ? `${(s / 60).toFixed(1)} min` : `${s.toFixed(0)} s`;
}

// Histogram of episode duration (seconds).
function drawHistogram(eps) {
  const { ctx, W, H } = setupCanvas("hist-canvas");
  $("#hist-axis").innerHTML = "";
  if (!eps.length) return;

  const durs = eps.map((e) => e.duration_s);
  const lo = 0;
  const hi = Math.max(...durs);
  const nBins = Math.min(20, Math.max(6, Math.round(Math.sqrt(eps.length) * 2)));
  const binW = (hi - lo) / nBins || 1;
  const bins = new Array(nBins).fill(0);
  durs.forEach((d) => {
    let b = Math.floor((d - lo) / binW);
    if (b >= nBins) b = nBins - 1;
    if (b < 0) b = 0;
    bins[b]++;
  });
  const maxCount = Math.max(...bins);

  ctx.font = "11px 'JetBrains Mono', monospace";
  const yTicks = niceTicks(0, maxCount, 4);
  // left pad fits the widest count label (a fixed 30 px clipped "1400" to "L400")
  const pad = { l: Math.ceil(Math.max(...yTicks.map((v) => ctx.measureText(fmtN(v)).width))) + 12, r: 8, t: 10, b: 8 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;

  // y gridlines + labels (counts)
  ctx.fillStyle = cssVar("--text-faint");
  ctx.textAlign = "right";
  yTicks.forEach((v) => {
    const y = pad.t + plotH * (1 - v / (maxCount || 1));
    ctx.strokeStyle = cssVar("--grid-line");
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(fmtN(v), pad.l - 5, y + 3);
  });

  // bars
  const gap = 2;
  const bw = plotW / nBins;
  for (let i = 0; i < nBins; i++) {
    if (!bins[i]) continue;
    const h = plotH * (bins[i] / maxCount);
    const x = pad.l + i * bw;
    const y = pad.t + plotH - h;
    ctx.fillStyle = cssVar("--accent");
    ctx.fillRect(x + gap / 2, y, bw - gap, h);
  }

  // x-axis labels (min / mid / max duration)
  const axis = $("#hist-axis");
  [lo, lo + (hi - lo) / 2, hi].forEach((v) => axis.appendChild(el("span", null, niceDuration(v))));
}

// Scatter: episode duration (y) vs recorded wallclock time (x), colored by task.
function drawScatter(eps, colors) {
  const { ctx, W, H } = setupCanvas("scatter-canvas");
  $("#scatter-axis").innerHTML = "";
  const pts = eps
    .filter((e) => e.timestamp)
    .map((e) => ({ t: Date.parse(e.timestamp), y: e.duration_s, task: e.task, ep: e.episode }))
    .filter((p) => !isNaN(p.t));
  if (!pts.length) return;

  const tMin = Math.min(...pts.map((p) => p.t));
  const tMax = Math.max(...pts.map((p) => p.t));
  const yMax = Math.max(...pts.map((p) => p.y));
  const tSpan = tMax - tMin || 1;

  const pad = { l: 30, r: 8, t: 10, b: 8 };
  const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
  const X = (t) => pad.l + ((t - tMin) / tSpan) * plotW;
  const Y = (y) => pad.t + plotH * (1 - y / (yMax || 1));

  // y gridlines (duration)
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.textAlign = "right";
  niceTicks(0, yMax, 4).forEach((v) => {
    const y = Y(v);
    ctx.strokeStyle = cssVar("--grid-line");
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = cssVar("--text-faint");
    ctx.fillText(niceDuration(v), pad.l - 5, y + 3);
  });

  // points
  pts.forEach((p) => {
    ctx.fillStyle = colors[p.task] || cssVar("--accent");
    ctx.beginPath();
    ctx.arc(X(p.t), Y(p.y), 4, 0, Math.PI * 2);
    ctx.fill();
  });

  // x-axis labels (dates)
  const fmt = (ms) => {
    const d = new Date(ms);
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  };
  const axis = $("#scatter-axis");
  [tMin, tMin + tSpan / 2, tMax].forEach((t) => axis.appendChild(el("span", null, fmt(t))));
}

// Produce up to `count` "nice" round tick values between lo and hi.
function niceTicks(lo, hi, count) {
  if (hi <= lo) return [0];
  const raw = (hi - lo) / count;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const step = (norm >= 5 ? 5 : norm >= 2 ? 2 : 1) * mag;
  const ticks = [];
  for (let v = 0; v <= hi + 1e-9; v += step) ticks.push(Math.round(v * 100) / 100);
  return ticks;
}

function renderTaskHead(task) {
  const head = $("#task-head");
  head.innerHTML = "";
  const t = (state.overviewTasks || []).find((x) => x.task === task);
  if (!t || (!t.preview && !t.facts)) { head.classList.add("hidden"); return; }
  head.classList.remove("hidden");
  if (t.preview) head.appendChild(previewBox(state.source, { task, ...t.preview }));
  const line = factsLine(t.facts);
  if (line) head.appendChild(el("div", "facts", line));
}

async function selectTask(task, autoEpisode = null) {
  state.task = task;
  state.facts = {};
  $("#task-select").value = task;
  renderTaskHead(task);
  try {
    state.episodesLoading = true;
    const listP = api(`${apiBase()}/tasks/${encodeURIComponent(task)}/episodes`);
    // a deep-linked episode opens as soon as its detail lands; the (slow on big tasks) list only feeds the sidebar
    // and the pager, which catch up below. An unknown episode fails loud in selectEpisode.
    const detailP = autoEpisode && state.episode !== autoEpisode ? selectEpisode(autoEpisode) : null;
    const { episodes, total, featured } = await listP;
    state.episodesLoading = false;
    state.episodes = episodes;
    state.episodesTotal = total;
    state.episodesFeatured = !!featured;          // a pre-rendered sample; the rest of the task loads on demand
    renderEpisodeList();
    if (state.episode) updateEpisodeNav();
    loadEpisodeFacts(task);   // fills in timestamps/status when it lands
    await detailP;
  } catch (e) {
    toast("Failed to load episodes: " + e.message);
  }
}

// Timestamp + success/failure per episode, for the sidebar rows. Fetched after the
// list renders (it can take a few seconds on a big task) and never fatal: a failure
// or an unsupported source just leaves the rows showing indices only. Stamped with
// the task it was requested for so a fast task switch can't apply stale labels.
async function loadEpisodeFacts(task) {
  try {
    const r = await api(`${apiBase()}/tasks/${encodeURIComponent(task)}/episode-facts`);
    if (state.task !== task) return;
    state.facts = r.facts || {};
    renderEpisodeList();
  } catch (_) { /* labels are optional */ }
}

// Episode lists can be very large (YAM tasks have >1000). Cap the rendered rows
// so the sidebar stays responsive; the search box narrows within the full list.
const EPISODE_RENDER_CAP = 300;

// Sidebar Episode dropdown: the featured episodes (or all, once loaded), the current one selected, plus a
// "show all" entry that loads the full task. Picking one opens it; the bottom pager scrubs through the same list.
function renderEpisodeSelect() {
  const sel = $("#episode-select");
  if (!sel) return;
  sel.innerHTML = "";
  if (!state.episode) sel.appendChild(new Option("Pick an episode…", "", true, true));
  state.episodes.forEach((ep, i) => {
    const parsed = parseEpisodeName(ep);
    sel.appendChild(new Option(`${i} · ${parsed.name !== ep ? parsed.name : ep}`, ep, false, ep === state.episode));
  });
  if (state.episodesFeatured && state.episodesTotal > state.episodes.length) {
    sel.appendChild(new Option(`Show all ${state.episodesTotal.toLocaleString()} episodes…`, "__all__"));
  }
  sel.onchange = async () => {
    const v = sel.value;
    if (v === "__all__") {
      const { episodes } = await api(`${apiBase()}/tasks/${encodeURIComponent(state.task)}/episodes?all=1`);
      state.episodes = episodes; state.episodesFeatured = false; renderEpisodeList();
      return;
    }
    if (v) selectEpisode(v);
  };
}

function renderEpisodeList() {
  renderEpisodeSelect();
  const filter = $("#episode-search").value.toLowerCase();
  const list = $("#episode-list");
  list.innerHTML = "";
  // Index is the episode's stable position in the task list — ZERO-based, oldest
  // first, so it matches the episode numbering raiden itself records on disk
  // (0000, 0001, ...). Computed off the full list so it doesn't renumber as the
  // search box narrows the visible rows.
  const matched = state.episodes
    .map((ep, i) => ({ ep, idx: i }))
    .filter(({ ep }) => ep.toLowerCase().includes(filter));
  const shown = matched.slice(0, EPISODE_RENDER_CAP);
  // the task's full episode count, not the featured sample's length (a "5" over a 415-episode task read as 5)
  $("#episode-count").textContent = state.episodesLoading && !matched.length ? "…" : fmtN(filter ? matched.length : (state.episodesTotal || matched.length));
  const width = String(Math.max(0, state.episodes.length - 1)).length;
  shown.forEach(({ ep, idx }) => {
    const li = el("li");
    li.classList.toggle("active", ep === state.episode);
    const head = el("div", "ep-li-head");
    // Zero-padded to the task's widest index so the rows form a clean column.
    head.appendChild(el("div", "ep-li-idx mono", String(idx).padStart(width, "0")));
    const f = (state.facts || {})[ep];
    const st = (f && f.status ? f.status : "").toLowerCase();
    if (st) {
      const badge = el("div", "ep-li-status " + statusClass(st), statusMark(st));
      badge.title = f.status;
      head.appendChild(badge);
    }
    li.appendChild(head);
    // Timestamp: from the metadata when we have it, else parsed out of the
    // episode's own name (raiden dirs are station_<ISO timestamp>).
    const parsed = parseEpisodeName(ep);
    // dates are not shown (user, 2026-10-31); the readable episode name stands in when it differs from the id
    const sub = parsed.name !== ep ? parsed.name : "";
    if (sub) li.appendChild(el("div", "ep-li-when mono", sub));
    li.onclick = () => selectEpisode(ep);
    list.appendChild(li);
  });
  if (matched.length > shown.length) {
    const more = el("li", "ep-li-more", `+${matched.length - shown.length} more — refine search`);
    more.style.pointerEvents = "none";
    list.appendChild(more);
  }
  if (state.episodesFeatured && !filter) {
    const more = el("li", "ep-li-more ep-li-all", `show all ${state.episodesTotal.toLocaleString()} episodes`);
    more.onclick = async () => {
      const { episodes } = await api(`${apiBase()}/tasks/${encodeURIComponent(state.task)}/episodes?all=1`);
      state.episodes = episodes; state.episodesFeatured = false; renderEpisodeList();
    };
    list.appendChild(more);
  }
}

// success/failure/pending -> the status-badge palette already used on the detail page.
function statusClass(st) {
  const v = verdictLabel(st);
  return v === "success" || v === "failure" ? v : "neutral";
}

// A compact glyph rather than the word, to fit the sidebar row (title carries the word).
function statusMark(st) {
  const v = verdictLabel(st);
  return v === "success" ? "✓" : v === "failure" ? "✕" : "•";
}

// "2026-08-04T17:19:47.275092" -> "2026-08-04 · 17:19:47" (no Date parsing: these are
// local wallclock stamps with no zone, and Date would re-interpret them).
function formatStamp(ts) {
  const m = String(ts).match(/^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})/);
  return m ? `${m[1]} · ${m[2]}` : null;
}

// Episode names are either "station_2026-06-30T17-19-12..." (raiden) or
// "episode_<uuid>" (YAM). Show a readable label + timestamp when present.
function parseEpisodeName(ep) {
  const m = ep.match(/^(.*?)_(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})/);
  if (m) return { name: m[1], when: `${m[2]} · ${m[3]}:${m[4]}:${m[5]}` };
  const u = ep.match(/^episode_([0-9a-f]{8})/);
  if (u) return { name: `episode ${u[1]}`, when: null };
  const w = ep.match(/episode_(\d+)$/);                     // webbed "chunk_000__episode_000003", LeRobot "episode_000003"
  if (w) return { name: `episode ${parseInt(w[1], 10)}`, when: null };
  return { name: ep, when: null };
}

/* ---------------- Episode detail ---------------- */

async function selectEpisode(ep) {
  stopPlayback();
  state.episode = ep;
  updateHash();
  renderEpisodeList();
  updateEpisodeNav();
  setPreviewPlaying(false);
  // No loading screen (user, 2026-11-01): the header takes the episode's name right away and whatever is on screen
  // (the overview, or the previous episode's cameras and plots, paused) stays until the new detail renders.
  const firstOpen = $("#episode-view").classList.contains("hidden");
  if (!firstOpen) {
    $("#ep-instruction").textContent = parseEpisodeName(ep).name;
    $("#ep-name").textContent = ep;
  }
  try {
    const detail = await api(
      `${apiBase()}/tasks/${encodeURIComponent(state.task)}/episodes/${encodeURIComponent(ep)}`
    );
    if (state.episode !== ep) return;   // the user moved on while this one loaded
    state.detail = detail;
    $("#catalog-view").classList.add("hidden");   // a deep link lands here straight from the catalog
    $("#overview-view").classList.add("hidden");
    $("#episode-view").classList.remove("hidden");
    renderDetail(detail);
  } catch (e) {
    toast("Failed to load episode: " + e.message);
    if (!firstOpen) $("#ep-instruction").textContent = "Error loading episode";
  }
}

/* ---------------- Episode navigation: slider + prev/next + arrow keys ---------- */

// Sync the header nav bar (slider position, counter, button disabled state) to the
// current episode's index within the task list.
function updateEpisodeNav() {
  const eps = state.episodes;
  const i = eps.indexOf(state.episode);
  const n = eps.length;
  const slider = $("#ep-slider");
  const pos = $("#ep-pos");
  const prev = $("#ep-prev");
  const next = $("#ep-next");
  if (i < 0 || !n) {
    pos.textContent = "— / —";
    slider.max = "0"; slider.value = "0"; slider.disabled = true;
    prev.disabled = next.disabled = true;
    return;
  }
  slider.disabled = false;
  slider.max = String(n - 1);
  // Slider left→right = first→last in the task list (which is oldest→newest).
  slider.value = String(i);
  // Zero-based index / highest index, zero-padded to match the sidebar labels (and
  // raiden's own numbering) — "ep" makes it read as an index, not an Nth-of-M count.
  const w = String(n - 1).length;
  pos.textContent = `ep ${String(i).padStart(w, "0")} / ${n - 1}`;
  prev.disabled = i === 0;
  next.disabled = i === n - 1;
}

// Step to the episode `delta` positions away in the task list (bounded).
function stepEpisode(delta) {
  const eps = state.episodes;
  const i = eps.indexOf(state.episode);
  if (i < 0) return;
  const j = Math.min(eps.length - 1, Math.max(0, i + delta));
  if (j !== i) selectEpisode(eps[j]);
}

function renderDetail(d) {
  const md = d.metadata || {};
  // instruction is a top-level field now (both sources); fall back to metadata.
  $("#ep-instruction").textContent =
    d.instruction || md.task_instruction || md.task_name || d.episode;
  const src = (state.sources || []).find((x) => x.id === state.source);
  $("#ep-dataset").textContent = src ? src.label : state.source;
  $("#ep-task").textContent = d.task;
  $("#ep-name").textContent = d.episode;

  // Verdict badge: for a rollout the judge's verdict (metadata.verdict / outcome), else the recording status.
  // `status` on a rollout is the recording's completion state, which is "success" even for a failed attempt.
  const verdict = verdictLabel(md.verdict || md.outcome || d.status);
  const badge = $("#ep-status");
  if (verdict) {
    badge.textContent = verdict;
    badge.className = "status-badge " + statusClass(verdict);
    badge.classList.remove("hidden");
  } else {
    badge.classList.add("hidden");  // YAM episodes carry no status
  }

  // Eye toggle only applies to stereo (raiden). Hide it when cameras are single-eye.
  const hasStereo = (d.cameras || []).some((c) => (c.eyes || []).length > 1);
  $("#eye-toggle").classList.toggle("hidden", !hasStereo);

  // EE-trace toggle only when the source provides projectable traces.
  const hasTraces = !!(d.ee_traces && d.ee_traces.cameras &&
                       Object.keys(d.ee_traces.cameras).length && d.ee_traces.arms.length);
  $("#trace-toggle").classList.toggle("hidden", !hasTraces);

  buildCameraGrid(d.cameras || []);
  renderShardTicks(d.shard_bounds_s || [], md.duration_s || 0);
  renderMeta(md, d);
  renderRollout(md);
  // the plots, calibration and language panels build after the cameras have painted (skipped if the user moved on)
  requestAnimationFrame(() => {
    if (state.detail !== d) return;
    renderPlots(d.robot);
    renderCalibration(d.calibration, d.cameras || []);
    renderAnnotations(d.annotations || [], md.duration_s || 0);
  });
}

// Camera labels read the same across sources: raiden "ego_camera" / webbed "cam_high" -> "ego",
// "left_wrist_camera" / "cam_left_wrist" / DROID "wrist_left" -> "left wrist"; a "_depth" stream keeps its suffix.
function prettyCam(name) {
  const n = String(name).replace(/^observation\.images?\./, "").replace(/_camera$/, "").replace(/^cam_/, "");
  const depth = /_depth$/.test(n) ? " depth" : "", base = n.replace(/_depth$/, "");
  const side = /(^|_)(left|right)(_|$)/.exec(base);
  if (/wrist/.test(base) && side) return `${side[2]} wrist${depth}`;
  if (/^(ego|high|top|head)$/.test(base)) return `ego${depth}`;
  return base.replace(/_/g, " ") + depth;
}

/* ---------------- Camera grid ---------------- */

function buildCameraGrid(cameras) {
  stopPlayback();
  const grid = $("#camera-grid");
  grid.innerHTML = "";
  state.tiles = [];
  state.master = null;
  state.duration = 0;

  if (!cameras.length) {
    grid.style.gridTemplateColumns = "";
    grid.appendChild(makeCamTile(null, "No cameras recorded for this episode."));
    return;
  }
  // Layout (user, 2026-11-01: "2x3 for UW, be smart"): RGB cameras form the top row and each camera's depth stream
  // sits directly beneath it (same column), so webbed's 3 rgb + 3 depth is a 2x3. Without depth pairs: one row up to
  // four across, otherwise two balanced rows.
  const isDepth = (c) => /_depth$/.test(c.name);
  const rgb = cameras.filter((c) => !isDepth(c));
  const depth = cameras.filter(isDepth);
  const paired = depth.length && depth.every((d) => rgb.some((c) => c.name === d.name.replace(/_depth$/, "")));
  let ordered = cameras, cols;
  if (paired) {
    const depthOf = (c) => depth.find((d) => d.name === `${c.name}_depth`);
    ordered = [...rgb, ...rgb.map(depthOf).filter(Boolean)];
    cols = rgb.length;
  } else {
    cols = cameras.length <= 4 ? cameras.length : Math.ceil(cameras.length / 2);
  }
  grid.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;

  // One tile per camera, in a stable order. Stub cameras (no video) render a
  // graceful placeholder rather than a broken player.
  ordered.forEach((c) => {
    if (c.has_video) {
      grid.appendChild(makeVideoTile(c));
    } else {
      grid.appendChild(makeCamTile(c.name, "No recorded video", "stub file — header only"));
    }
  });
}

// A static (non-video) tile: missing camera or an error placeholder.
function makeCamTile(name, msg, sub, isError = false) {
  const tile = el("div", "cam-tile");
  if (name) tile.appendChild(camLabel(name));
  const ov = tileOverlay(msg);
  ov.el.querySelector(".spinner").remove();     // static: nothing is in flight
  if (isError) ov.fail(sub); else ov.set(msg, sub || "");
  tile.appendChild(ov.el);
  return tile;
}

function camLabel(name, dims) {
  const lab = el("div", "cam-label", prettyCam(name));
  if (dims) lab.appendChild(el("span", "cam-dims", dims));
  return lab;
}

function makeVideoTile(c) {
  const tile = el("div", "cam-tile");
  const label = camLabel(c.name);
  const video = document.createElement("video");
  video.playsInline = true;
  video.preload = "metadata";      // header + first frame per tile; the stream loads on play / seek
  video.muted = true;              // required for programmatic play of many tiles
  const ov = tileOverlay();

  tile.appendChild(video);
  // EE-trace overlay canvas (only meaningful for cameras with projection params).
  const traceCanvas = el("canvas", "cam-trace");
  tile.appendChild(traceCanvas);
  tile.appendChild(label);
  tile.appendChild(ov.el);

  const clipBase =
    `${apiBase()}/tasks/${encodeURIComponent(state.task)}/episodes/${encodeURIComponent(state.episode)}`;
  const clipQuery = `camera=${encodeURIComponent(c.name)}&eye=${state.eye}`;
  const url = `${clipBase}/video?${clipQuery}`;
  const statusUrl = `${clipBase}/video/status?${clipQuery}`;
  const poster = posterUrl(clipBase, clipQuery);
  if (poster) video.poster = poster;
  // Which episode this tile was mounted for, so a poll that outlives a navigation
  // stops instead of loading a clip into a torn-down tile.
  const mountedTask = state.task, mountedEpisode = state.episode;

  // Projection params for this camera, if the source provided EE traces.
  const proj = (state.detail && state.detail.ee_traces && state.detail.ee_traces.cameras)
    ? state.detail.ee_traces.cameras[c.name] : null;
  const tileState = { camera: c.name, video, ready: false, canvas: traceCanvas, proj };
  const onReady = () => {
    if (tileState.ready) return;
    tileState.ready = true;
    video.playbackRate = state.rate || 1;
    ov.hide();
    fitTileAspect(tile, video);
    label.innerHTML = "";
    label.appendChild(document.createTextNode(prettyCam(c.name)));
    label.appendChild(el("span", "cam-dims", `${video.videoWidth}×${video.videoHeight}`));
    // Track the longest clip as the master timeline driver.
    if (video.duration && video.duration > state.duration) {
      state.duration = video.duration;
      state.master = video;
    }
    if (!state.master) state.master = video;
    updateDurationUI();
    drawTrace(tileState, currentTime());  // show the trace from the current position
  };
  video.onloadedmetadata = onReady;
  video.oncanplay = onReady;
  video.onloadeddata = onReady;
  video.onerror = () => ov.fail("could not play this stream");
  const failWith = (msg) => ov.fail(msg);

  // Wait for the DECODE, then hand the clip to the element. Pointing video.src
  // straight at /video puts a multi-minute transcode (cross-region download plus
  // an ffmpeg pass) on the request the browser is blocked on, and the load
  // balancer's 60s idle timeout severs it — which the element reports through
  // onerror as "Could not decode this stream", a decode error for a timeout, while
  // the decode goes on to succeed server-side. See raiden_viz/clips.py.
  waitForClip(statusUrl, {
    stale: () => state.task !== mountedTask || state.episode !== mountedEpisode,
    onDecoding: () => ov.preparing(),
  }).then((res) => {
    if (!res) return;                 // navigated away; tile is gone
    if (!res.ok) { failWith(res.msg); return; }
    video.src = url;   // now a cache hit, so this returns promptly
    video.load();
  });

  state.tiles.push(tileState);
  return tile;
}

// Shard boundaries (webbed datasets are stored as ~48-step tar shards): small ticks under the scrubber.
function renderShardTicks(bounds, durationS) {
  const box = $("#shard-ticks");
  if (!box) return;
  box.innerHTML = "";
  box.classList.toggle("hidden", !bounds.length || !durationS);
  bounds.forEach((s) => {
    const tick = el("i");
    tick.style.left = `${Math.min(100, (s / durationS) * 100)}%`;
    tick.title = `shard boundary at ${s.toFixed(2)}s`;
    box.appendChild(tick);
  });
}

/* ---------------- Master transport: sync all tiles + plot cursor ---------------- */

function currentTime() {
  return state.master ? state.master.currentTime : 0;
}

function timelineDuration() {
  // Prefer the video duration; fall back to the robot trajectory length.
  return state.duration || state.robotDuration || 0;
}

function togglePlay() {
  if (state.playing) stopPlayback();
  else startPlayback();
}

function startPlayback() {
  if (!state.tiles.length) return;
  state.playing = true;
  $("#play-btn").textContent = "❚❚";
  // If at (or past) the end, restart from 0.
  const dur = timelineDuration();
  if (state.master && dur && state.master.currentTime >= dur - 0.05) {
    seekAll(0);
  }
  state.tiles.forEach((t) => { if (t.ready) t.video.play().catch(() => {}); });
  tick();
}

function stopPlayback() {
  state.playing = false;
  $("#play-btn").textContent = "▶";
  state.tiles.forEach((t) => t.video.pause());
  if (state.raf) { cancelAnimationFrame(state.raf); state.raf = null; }
}

function seekAll(seconds) {
  state.tiles.forEach((t) => {
    if (t.ready) { try { t.video.currentTime = seconds; } catch (_) {} }
  });
}

let _scrubTimer = null;
function onScrub(ev) {
  const dur = timelineDuration();
  if (!dur) return;
  const secs = (ev.target.value / 1000) * dur;
  updateTransportUI(secs);
  drawAllCursors(secs);
  drawAllTraces(secs);
  clearTimeout(_scrubTimer);
  _scrubTimer = setTimeout(() => {
    const wasPlaying = state.playing;
    if (wasPlaying) stopPlayback();
    seekAll(secs);
    if (wasPlaying) startPlayback();
  }, 80);
}

// Per-frame loop while playing: advance scrubber + move plot cursors in lockstep.
function tick() {
  if (!state.playing) return;
  const dur = timelineDuration();
  const t = currentTime();
  updateTransportUI(t);
  drawAllCursors(t);
  drawAllTraces(t);
  // Master clip ended -> stop and pin at the end.
  if (state.master && dur && state.master.ended) {
    stopPlayback();
    updateTransportUI(dur);
    drawAllCursors(dur);
    return;
  }
  state.raf = requestAnimationFrame(tick);
}

function updateDurationUI() {
  updateTransportUI(currentTime());
}

/* ---------------- EE future-trace overlay on camera tiles ---------------- */

const EE_TRACE_STEPS = 8;      // how many future waypoints to draw
const EE_TRACE_HORIZON_S = 1.5;  // over what future time window

// Project a base-frame point (x,y,z) to pixel coords for a camera's params.
// Convention: X_cam = R^T (X_base - t); uv = K X_cam (verified against real frames).
function projectPoint(p, proj, W, H) {
  const R = proj.R, t = proj.t, K = proj.K;
  const d = [p[0] - t[0], p[1] - t[1], p[2] - t[2]];
  // camera coords = R^T d  (R rows dotted with d)
  const cx = R[0][0]*d[0] + R[1][0]*d[1] + R[2][0]*d[2];
  const cy = R[0][1]*d[0] + R[1][1]*d[1] + R[2][1]*d[2];
  const cz = R[0][2]*d[0] + R[1][2]*d[1] + R[2][2]*d[2];
  if (cz <= 0) return null;  // behind camera
  // scale K to the actual canvas size (image_size is the calibrated size)
  const [iw, ih] = proj.image_size || [W, H];
  const sx = W / iw, sy = H / ih;
  const u = (K[0][0]*cx/cz + K[0][2]) * sx;
  const v = (K[1][1]*cy/cz + K[1][2]) * sy;
  return [u, v];
}

// dark(now) -> bright(future) gradient, hue blue->cyan->green. Returns CSS rgb.
function traceColor(f) {
  const hue = 210 - 150 * f;         // 210(blue) -> 60(yellow-green)
  const light = 40 + 45 * f;          // dark -> bright
  return `hsl(${hue}, 90%, ${light}%)`;
}

function drawTrace(tileState, secs) {
  const { canvas, video, proj } = tileState;
  const ee = state.detail && state.detail.ee_traces;
  const cv = canvas.getContext("2d");
  // size canvas to displayed video box
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  cv.clearRect(0, 0, W, H);
  if (!proj || !ee || !state.eeTraceOn) return;

  const times = ee.time;
  if (!times || !times.length) return;
  // current index by playback time
  const dur = ee.duration_s || timelineDuration();
  let i0 = Math.round((secs / dur) * (times.length - 1));
  i0 = Math.max(0, Math.min(times.length - 1, i0));
  const span = Math.max(1, Math.round((EE_TRACE_HORIZON_S / dur) * (times.length - 1)));
  const step = Math.max(1, Math.round(span / EE_TRACE_STEPS));

  ee.arms.forEach((arm) => {
    const pts = [];
    for (let k = 0; k < EE_TRACE_STEPS; k++) {
      const i = Math.min(times.length - 1, i0 + k * step);
      const uv = projectPoint(arm.xyz[i], proj, W, H);
      if (uv) pts.push(uv);
    }
    if (pts.length < 1) return;
    // connecting line
    for (let k = 0; k < pts.length - 1; k++) {
      cv.strokeStyle = traceColor(k / (EE_TRACE_STEPS - 1));
      cv.lineWidth = 2.5;
      cv.beginPath(); cv.moveTo(pts[k][0], pts[k][1]); cv.lineTo(pts[k+1][0], pts[k+1][1]); cv.stroke();
    }
    // waypoint dots
    pts.forEach((p, k) => {
      cv.fillStyle = traceColor(k / (EE_TRACE_STEPS - 1));
      cv.beginPath(); cv.arc(p[0], p[1], k === 0 ? 5 : 3.5, 0, Math.PI * 2); cv.fill();
      cv.lineWidth = 1; cv.strokeStyle = "rgba(0,0,0,0.5)"; cv.stroke();
    });
  });
}

function drawAllTraces(secs) {
  state.tiles.forEach((t) => { if (t.ready && t.proj) drawTrace(t, secs); });
}

function updateTransportUI(secs) {
  const dur = timelineDuration();
  const label = dur ? `${secs.toFixed(1)} / ${dur.toFixed(1)} s` : fmtDur(secs);
  $("#time-label").textContent = label;
  const sc = $("#scrubber");
  if (dur && document.activeElement !== sc) {
    sc.value = String(Math.round((secs / dur) * 1000));
  }
}

// Consistent empty-state across every metadata section: rather than hide a card
// or silently drop it, always render the section and say the data isn't available
// for this episode. Messages stay source-agnostic (no raiden-only filenames).
function notAvailable(container, msg) {
  container.innerHTML = "";
  container.appendChild(el("div", "subtle empty-note", msg || "Not available for this episode."));
}

function renderMeta(md, d) {
  const grid = $("#meta-grid");
  grid.innerHTML = "";
  $("#side-meta").classList.remove("hidden");   // the sidebar block shows while an episode is open
  const rs = (d.robot && d.robot.summary) || {};
  const rows = [
    ["Teacher", md.teacher_name],
    ["Station", md.station_name],
    ["Control", md.control],
    // Duration/frames/rate: prefer episode metadata (raiden), else robot summary (yam).
    ["Duration", md.duration_s != null ? fmtDur(md.duration_s) : rs.duration_s != null ? fmtDur(rs.duration_s) : null],
    ["Robot frames", md.robot_frames != null ? fmtN(md.robot_frames) : rs.num_steps != null ? fmtN(rs.num_steps) : null],
    ["Robot rate", md.robot_hz != null ? `${(+md.robot_hz).toFixed(1)} Hz`
                   : rs.hz != null ? `${(+rs.hz).toFixed(1)} Hz` : null],
    ["Control rate", md.control_hz != null ? `${md.control_hz} Hz` : null],
    ["Camera FPS", md.camera_fps],
    ["Arm", md.arm_type],
    ["Cameras", (d.cameras || []).length || null],
    ["Subtasks", md.num_annotations || null],
    ["Timestamp", md.timestamp ? md.timestamp.replace("T", " ").slice(0, 19) : null],
    // "Converted" row dropped (user, 2026-10-31)
    // yam-eval policy rollouts: just the verdict and the policy family, here instead of a separate card
    ["Family", md.rollout_info && md.rollout_info.family],
    ["Verdict", verdictLabel(md.verdict)],
  ];
  let shown = 0;
  rows.forEach(([k, val]) => {
    if (val == null || val === "") return;
    const row = el("div", "meta-row");
    row.appendChild(el("div", "meta-key", k));
    const isMono = k === "Timestamp" || k === "Robot frames";
    row.appendChild(el("div", "meta-val" + (isMono ? " mono" : ""), String(val)));
    grid.appendChild(row);
    shown++;
  });
  if (!shown) notAvailable(grid, "No metadata available for this episode.");
}

// Rollout / policy provenance. Only rfm_rl rollout episodes carry
// metadata.rollout_info; when it is absent the whole card is hidden (data-driven,
// not an empty-state note) since it is not a universal section. Reuses the
// Metadata row styling; the long checkpoint path is a full-width wrapping row.
function renderRollout(md) {
  const card = $("#rollout-card");
  const ri = md && md.rollout_info;
  if (!ri || typeof ri !== "object") { card.classList.add("hidden"); return; }
  // yam-eval rollouts (they carry a score block / verdict): Family + Verdict live in the Metadata card, nothing else
  if (md.score || md.verdict) { card.classList.add("hidden"); return; }
  card.classList.remove("hidden");
  $("#rollout-generator").textContent = "";   // generator id (e.g. yam_eval_policy_rollout) not shown (user, 2026-10-31)
  const body = $("#rollout-body");
  body.innerHTML = "";
  const sc = md.score || {};   // yam-eval rollouts: the operator's / judge's score block
  const rows = [
    ["Model", md.label || sc.label, false],
    ["Family", ri.family, false],
    ["Prompt", ri.prompt, false],
    ["Verdict", verdictLabel(md.verdict), false],
    ["Judge", sc.source, true],
    ["Station", sc.station, false],
    ["Policy", ri.policy, false],
    ["Config", ri.config_name, true],
    ["Action space", ri.action_space, false],
    ["Control rate", ri.control_hz != null ? `${ri.control_hz} Hz` : null, false],
    ["Ticks requested", ri.n_ticks_requested, false],
    ["Actor / tick", ri.actor_per_tick, false],
    ["Ensemble coeff", ri.ensemble_coeff, false],
    ["Max joint delta", ri.max_joint_delta, false],
    ["Verdict", md.verdict ? null : verdictLabel(ri.verdict), false],   // rfm_rl rollouts keep theirs inside rollout_info
    ["GT episode", ri.gt_episode, false],
    ["Git commit", ri.git_commit ? String(ri.git_commit).slice(0, 10) : null, true],
  ];
  let shown = 0;
  rows.forEach(([k, val, mono]) => {
    if (val == null || val === "") return;
    const row = el("div", "meta-row");
    row.appendChild(el("div", "meta-key", k));
    row.appendChild(el("div", "meta-val" + (mono ? " mono" : ""), String(val)));
    body.appendChild(row);
    shown++;
  });
  if (ri.ckpt) {
    const row = el("div", "meta-row rollout-ckpt");
    row.appendChild(el("div", "meta-key", "Checkpoint"));
    row.appendChild(el("div", "meta-val mono", String(ri.ckpt)));
    body.appendChild(row);
    shown++;
  }
  if (!shown) notAvailable(body, "No rollout parameters recorded for this episode.");
}

// Language labels: the subtask / Argus {t, text} transitions from the episode detail become segments [t_i, t_{i+1})
// drawn twice — colored blocks on a track above the scrubber (same width, so the playhead lines up) and one row
// each in the Language card (swatch, start, text). One color per distinct label. Synced to the video clock like
// the plot cursors (updateLangTimeline runs from drawAllCursors); clicking a block or row seeks to the segment
// start and leaves the play/pause state alone. Hidden when the episode has no labels.
function renderAnnotations(anns, durationS) {
  const track = $("#lang-track"), card = $("#lang-card"), list = $("#lang-list");
  if (!track) return;
  const timed = anns.filter((a) => a.t != null).sort((a, b) => a.t - b.t);
  track.classList.toggle("hidden", !timed.length);
  card.classList.toggle("hidden", !timed.length);
  track.innerHTML = "";
  list.innerHTML = "";
  if (!timed.length) { state.langSegs = []; return; }
  const last = timed[timed.length - 1].t;
  const dur = durationS > last ? durationS : last + 1;   // no duration known: give the last label a second
  state.langSegs = timed.map((a, i) => ({ start: a.t, end: i + 1 < timed.length ? timed[i + 1].t : dur, text: a.text || "" }));
  state.langDur = dur;
  $("#lang-count").textContent = `${state.langSegs.length} segments`;
  const labels = [...new Set(state.langSegs.map((s) => s.text))];
  state.langSegs.forEach((s, i) => {
    const color = PALETTE[labels.indexOf(s.text) % PALETTE.length];
    const seek = () => { seekAll(s.start); updateTransportUI(s.start); drawAllCursors(s.start); drawAllTraces(s.start); };
    const bar = el("div", "lang-seg");
    bar.style.left = `${(100 * s.start) / dur}%`;
    bar.style.width = `${(100 * (s.end - s.start)) / dur}%`;
    bar.style.background = color;
    bar.title = `${s.start.toFixed(1)}–${s.end.toFixed(1)} s · ${s.text}`;
    bar.dataset.i = i;
    bar.onclick = seek;
    track.appendChild(bar);
    const row = el("div", "lang-row");
    row.dataset.i = i;
    const sw = el("span", "lang-swatch");
    sw.style.background = color;
    row.appendChild(sw);
    row.appendChild(el("span", "lang-t mono", fmtDur(s.start)));
    row.appendChild(el("span", "lang-text", s.text));
    row.onclick = seek;
    list.appendChild(row);
  });
  track.appendChild(el("div", "lang-head"));
  updateLangTimeline(currentTime());
}

// Move the playhead and highlight the segment that contains `secs` (track block + list row, scrolled into view).
function updateLangTimeline(secs) {
  const segs = state.langSegs || [];
  if (!segs.length) return;
  let active = -1;
  segs.forEach((s, i) => { if (secs >= s.start && secs < s.end) active = i; });
  if (active < 0 && secs >= segs[segs.length - 1].end) active = segs.length - 1;
  document.querySelectorAll("#lang-track .lang-seg, #lang-list .lang-row").forEach((n) => {
    const on = Number(n.dataset.i) === active;
    if (on && !n.classList.contains("active") && n.classList.contains("lang-row")) n.scrollIntoView({ block: "nearest" });
    n.classList.toggle("active", on);
  });
  const head = $("#lang-track .lang-head");
  if (head) head.style.left = `${Math.min(100, Math.max(0, (100 * secs) / state.langDur))}%`;
}

/* ---------------- State & action plots ---------------- */

const PALETTE = ["#6ea8fe", "#f472b6", "#4ade80", "#fbbf24", "#a78bfa", "#22d3ee", "#fb923c"];

function renderPlots(robot) {
  const wrap = $("#plots");
  wrap.innerHTML = "";
  state.plots = [];
  state.robotDuration = 0;
  renderPlotHelp(robot);
  if (!robot || !robot.signals || !Object.keys(robot.signals).length) {
    $("#plot-summary").textContent = "";
    notAvailable(wrap, "No state & action data for this episode.");
    return;
  }
  const s = robot.summary || {};
  state.robotDuration = s.duration_s || 0;
  $("#plot-summary").textContent =
    [s.num_steps != null ? `${fmtN(s.num_steps)} steps` : null,
     s.duration_s != null ? fmtDur(s.duration_s) : null,
     s.hz != null ? `${s.hz} Hz` : null].filter(Boolean).join(" · ");

  const t = robot.time || [];
  const layout = robot.joint_legend && robot.joint_legend.layout;
  if (layout && layout.length) { renderPlotGrid(wrap, t, robot, layout); return; }
  // Show the most informative signals: position + gripper commands, both arms.
  const order = Object.keys(robot.signals).sort(plotPriority);
  order.forEach((key) => {
    const sig = robot.signals[key];
    if (!sig.series || !sig.series.length) return;
    const block = el("div", "plot-block");
    const title = el("div", "plot-title");
    const axesInfo = (robot.joint_legend && robot.joint_legend.signals && robot.joint_legend.signals[key]) || [];
    const units = [...new Set(axesInfo.map((a) => a.unit).filter(Boolean))];
    const name = el("span", null, prettySignal(key));
    if (units.length === 1) name.appendChild(el("span", "unit", units[0]));
    title.appendChild(name);
    title.appendChild(el("span", "range", `[${(+sig.min).toFixed(3)}, ${(+sig.max).toFixed(3)}]`));
    block.appendChild(title);

    // Two stacked canvases: static series underneath, thin playback cursor on top.
    const wrapC = el("div", "plot-canvas-wrap");
    const series = el("canvas", "plot-series");
    const cursor = el("canvas", "plot-cursor");
    wrapC.appendChild(series);
    wrapC.appendChild(cursor);
    block.appendChild(wrapC);
    if (sig.dims > 1) block.appendChild(makeLegend(sig.dims, axesInfo));
    wrap.appendChild(block);

    whenVisible(wrapC, () => {
      drawSeries(series, t, sig);
      state.plots.push(sizeCanvas(cursor));
    });
  });
}

// Run `fn` once, when `node` is in (or within 300 px of) the viewport: a long plot grid paints incrementally as the
// user scrolls instead of drawing every canvas up front. Without IntersectionObserver: next frame.
const PLOT_OBSERVER = ("IntersectionObserver" in window)
  ? new IntersectionObserver((entries) => entries.forEach((e) => {
      if (!e.isIntersecting) return;
      PLOT_OBSERVER.unobserve(e.target);
      const fn = e.target._onVisible; delete e.target._onVisible; if (fn) fn();
    }), { rootMargin: "300px" })
  : null;
function whenVisible(node, fn) {
  if (!PLOT_OBSERVER) { requestAnimationFrame(fn); return; }
  node._onVisible = fn; PLOT_OBSERVER.observe(node);
}

// Size a canvas to its box (DPR-aware) and return a handle for cursor drawing.
function sizeCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  return { canvas, ctx, W, H };
}

const PLOT_PAD = { l: 6, r: 6 };  // must match drawSeries horizontal padding

// Draw the vertical playback cursor on every plot at time `secs`.
function drawAllCursors(secs) {
  updateLangTimeline(secs);
  const dur = timelineDuration();
  const frac = dur > 0 ? Math.min(1, Math.max(0, secs / dur)) : 0;
  state.plots.forEach((p) => {
    p.ctx.clearRect(0, 0, p.W, p.H);
    const x = PLOT_PAD.l + frac * (p.W - PLOT_PAD.l - PLOT_PAD.r);
    p.ctx.strokeStyle = cssVar("--bad");
    p.ctx.lineWidth = 1.5;
    p.ctx.beginPath();
    p.ctx.moveTo(x, 0);
    p.ctx.lineTo(x, p.H);
    p.ctx.stroke();
  });
}

// A view of `dims` columns of a signal as its own small signal (series sliced, min/max over the slice).
function subSignal(sig, idx) {
  const series = sig.series.map((row) => idx.map((i) => row[i]));
  let lo = Infinity, hi = -Infinity;
  series.forEach((r) => r.forEach((v) => { if (v < lo) lo = v; if (v > hi) hi = v; }));
  return { dims: idx.length, series, min: lo === Infinity ? 0 : lo, max: hi === -Infinity ? 0 : hi,
           names: sig.names ? idx.map((i) => sig.names[i]) : undefined };
}

// Bimanual EE-pose and joint-space sets: one panel per (arm × quantity), arms side by side so they line up
// (position / rotation / gripper / joints rows). Rotation panels show roll/pitch/yaw (server-derived from rot6d)
// with a "raw" toggle for the 6 components. Built from robot.joint_legend.layout (raiden_viz/embodiments.layout).
// State and action (pos / cmd, follower / leader) are separate subsections, each with the full arm grid.
function plotSection(key) { return /(^|_)(action|cmd|leader)(_|$)/.test(key) ? "action" : "state"; }

function renderPlotGrid(wrap, t, robot, layout) {
  const legend = (robot.joint_legend && robot.joint_legend.signals) || {};
  const sections = [...new Set(layout.map((p) => plotSection(p.raw_key || p.key)))].sort();   // action < state → flip
  sections.reverse();   // State first, then Action
  sections.forEach((section, si) => {
    const panels = layout.filter((p) => plotSection(p.raw_key || p.key) === section);
    if (sections.length > 1) {
      const head = el("div", "plot-section-head" + (si ? " next" : ""), section);
      wrap.appendChild(head);
    }
    renderArmGrid(wrap, t, robot, panels, legend);
  });
}

function renderArmGrid(wrap, t, robot, layout, legend) {
  const arms = [...new Set(layout.map((p) => p.arm))].sort((a, b) => ({ left: 0, "": 1, right: 2 }[a] - { left: 0, "": 1, right: 2 }[b]));
  const grid = el("div", "plot-grid");
  grid.style.gridTemplateColumns = `repeat(${arms.length}, minmax(0, 1fr))`;
  wrap.appendChild(grid);
  if (arms.length > 1) arms.forEach((a) => grid.appendChild(el("div", "plot-arm-head", a ? `${a} arm` : "")));
  const rows = [...new Set(layout.map((p) => p.row))];
  rows.forEach((row) => {
    arms.forEach((arm) => {
      const cell = el("div", "plot-cell");
      grid.appendChild(cell);
      layout.filter((p) => p.row === row && p.arm === arm).forEach((p) => {
        const sig = robot.signals[p.key];
        if (!sig || !sig.series || !sig.series.length) return;
        const axesInfo = (legend[p.key] || []).filter((a) => p.idx.includes(a.i));
        const block = el("div", "plot-block");
        const title = el("div", "plot-title");
        const name = el("span", null, row);
        const units = [...new Set((p.raw_key ? [] : axesInfo).map((a) => a.unit).filter(Boolean))];
        name.appendChild(el("span", "unit", p.raw_key ? "deg" : (units.length === 1 ? units[0] : "")));
        title.appendChild(name);
        const right = el("span", "plot-title-right");
        const range = el("span", "range");
        right.appendChild(range);
        block.appendChild(title);
        title.appendChild(right);
        const wrapC = el("div", "plot-canvas-wrap");
        const series = el("canvas", "plot-series");
        const cursor = el("canvas", "plot-cursor");
        wrapC.appendChild(series); wrapC.appendChild(cursor);
        block.appendChild(wrapC);
        const legendBox = el("div");
        block.appendChild(legendBox);
        cell.appendChild(block);
        let raw = false;
        const draw = () => {
          const useRaw = raw && p.raw_key;
          const src = useRaw ? robot.signals[p.raw_key] : sig;
          const idx = useRaw ? p.raw_idx : p.idx;
          const sub = subSignal(src, idx);
          const info = useRaw ? (legend[p.raw_key] || []).filter((a) => idx.includes(a.i))
                              : (p.raw_key ? [0, 1, 2].map((i) => ({ i, name: ["roll", "pitch", "yaw"][i], meaning: "intrinsic xyz Euler angle", unit: "deg" })) : axesInfo);
          range.textContent = `[${(+sub.min).toFixed(3)}, ${(+sub.max).toFixed(3)}]`;
          legendBox.innerHTML = "";
          if (sub.dims > 1) legendBox.appendChild(makeLegend(sub.dims, info.map((a, k) => ({ ...a, i: k }))));
          whenVisible(wrapC, () => {
            drawSeries(series, t, sub);
            if (!block._cursor) { block._cursor = sizeCanvas(cursor); state.plots.push(block._cursor); }
          });
        };
        if (p.raw_key) {
          const tog = el("button", "raw-toggle", "raw");
          tog.type = "button"; tog.title = "Show the 6 raw rot6d components";
          tog.onclick = () => { raw = !raw; tog.classList.toggle("active", raw); draw(); };
          right.appendChild(tog);
        }
        draw();
      });
    });
  });
}

function plotPriority(a, b) {
  const rank = (k) => {
    if (/gripper_pos/.test(k)) return 0;
    if (/joint_pos_7d/.test(k)) return 1;
    if (/joint_cmd/.test(k)) return 2;
    if (/joint_pos/.test(k)) return 3;
    if (/vel/.test(k)) return 5;
    if (/eff/.test(k)) return 6;
    return 4;
  };
  return rank(a) - rank(b) || a.localeCompare(b);
}

function prettySignal(k) {
  return k
    .replace(/^follower_/, "")
    .replace(/^l_/, "left ")
    .replace(/^r_/, "right ")
    .replace(/_/g, " ");
}

// Series legend: the axis's short name when the legend knows it and the row stays readable (≤ 8 series);
// the bare index otherwise. The full table is behind the card's ? button.
function makeLegend(dims, axesInfo = []) {
  const leg = el("div", "legend");
  const useNames = dims <= 8 && axesInfo.length === dims && axesInfo.every((a) => a.name && !/^dim \d+$/.test(a.name));
  for (let i = 0; i < dims; i++) {
    const s = el("span");
    const sw = el("i");
    sw.style.background = PALETTE[i % PALETTE.length];
    s.appendChild(sw);
    const label = useNames ? axesInfo[i].name.replace(/^(left|right) /, "") : `${i}`;
    s.appendChild(el("span", null, label));
    if (useNames) s.title = `${i}: ${axesInfo[i].meaning}`;
    leg.appendChild(s);
  }
  return leg;
}

// The ? on the trajectories card: one popover with the dataset's convention and, per plotted signal, the
// index → name / meaning / unit table (built server-side in raiden_viz/embodiments.py).
function renderPlotHelp(robot) {
  const btn = $("#plot-help"), pop = $("#plot-help-pop");
  const lg = robot && robot.joint_legend;
  pop.hidden = true; btn.setAttribute("aria-expanded", "false");
  if (!lg) { btn.hidden = true; return; }
  btn.hidden = false;
  pop.innerHTML = "";
  let groups;
  if (lg.layout && lg.layout.length) {
    const secs = [...new Set(lg.layout.map((p) => plotSection(p.raw_key || p.key)))].sort().reverse();
    groups = [];
    secs.forEach((s) => lg.layout.filter((p) => plotSection(p.raw_key || p.key) === s).forEach((p) => {
      const key = p.raw_key || p.key, idx = p.raw_idx || p.idx;
      const ax = (lg.signals[key] || []).filter((a) => idx.includes(a.i));
      if (ax.length) groups.push({ title: (secs.length > 1 ? `${s} · ` : "") + p.label, axes: ax });
    }));
  } else {
    groups = Object.keys(robot.signals || {}).sort(plotPriority)
      .map((key) => ({ title: prettySignal(key), axes: lg.signals[key] || [] })).filter((g) => g.axes.length);
  }
  pop.appendChild(conventionView(lg, { groups, expanded: true }));
  btn.onclick = () => { pop.hidden = !pop.hidden; btn.setAttribute("aria-expanded", String(!pop.hidden)); };
}

function drawSeries(canvas, t, sig) {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);

  const pad = { l: 6, r: 6, t: 8, b: 8 };
  const series = sig.series; // [n][dims]
  const n = series.length;
  if (!n) return;
  let lo = sig.min, hi = sig.max;
  if (hi - lo < 1e-9) { hi += 0.5; lo -= 0.5; }
  const pane = 0.05 * (hi - lo);
  lo -= pane; hi += pane;

  const x = (i) => pad.l + (i / (n - 1 || 1)) * (W - pad.l - pad.r);
  const y = (v) => pad.t + (1 - (v - lo) / (hi - lo)) * (H - pad.t - pad.b);

  // zero baseline
  if (lo < 0 && hi > 0) {
    ctx.strokeStyle = cssVar("--grid-line");
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, y(0)); ctx.lineTo(W - pad.r, y(0)); ctx.stroke();
  }

  const dims = sig.dims;
  for (let d = 0; d < dims; d++) {
    ctx.strokeStyle = PALETTE[d % PALETTE.length];
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const v = series[i][d];
      const px = x(i), py = y(v);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }
}

/* ---------------- Calibration ---------------- */

function renderCalibration(calib, cameras) {
  const body = $("#calib-body");
  body.innerHTML = "";
  const card = $(".calib-card");
  if (!calib || !calib.cameras || !Object.keys(calib.cameras).length) {
    card.classList.add("collapsed");
    notAvailable(body, "No camera calibration available for this episode.");
    return;
  }
  // The "Check alignment" hint only makes sense when some camera actually offers
  // that overlay (needs base-frame extrinsics — raiden only, not the xdof sidecar).
  const anyOverlay = Object.values(calib.cameras).some((c) => c.extrinsics);
  $(".calib-hint").classList.toggle("hidden", !anyOverlay);
  Object.entries(calib.cameras).forEach(([name, c]) => {
    const box = el("div", "calib-cam");
    const h = el("h4", null, prettyCam(name));
    if (c.type) h.appendChild(el("span", "tag", c.type));
    box.appendChild(h);
    const cm = c.intrinsics && c.intrinsics.camera_matrix;
    if (cm) {
      kv(box, "fx", cm[0][0].toFixed(1));
      kv(box, "fy", cm[1][1].toFixed(1));
      kv(box, "cx", cm[0][2].toFixed(1));
      kv(box, "cy", cm[1][2].toFixed(1));
    }
    if (c.intrinsics && c.intrinsics.image_size) {
      kv(box, "size", c.intrinsics.image_size.join("×"));
    }
    if (c.serial_number) kv(box, "serial", String(c.serial_number));
    // Distortion (xdof sidecar carries it; raiden's rectified calib does not).
    if (c.distortion && c.distortion.length) {
      kv(box, "distortion", c.distortion.map((x) => x.toFixed(4)).join(", "));
      if (c.distortion_model) kv(box, "model", c.distortion_model);
    }
    if (c.baseline_m) kv(box, "baseline", `${(c.baseline_m * 1000).toFixed(1)} mm`);
    // Calibration check: only scene-type cameras carry base-frame extrinsics we
    // can project. A button renders the arm-base axes onto a still frame.
    if (c.extrinsics) {
      const btn = el("button", "calib-check-btn", "Check alignment");
      const holder = el("div", "calib-overlay-holder");
      btn.onclick = () => loadCalibOverlay(name, btn, holder);
      box.appendChild(btn);
      box.appendChild(holder);
    }
    body.appendChild(box);
  });
}

// Load the calibration overlay image for one camera into its holder.
function loadCalibOverlay(camera, btn, holder) {
  btn.disabled = true;
  btn.textContent = "Rendering…";
  const url = `${apiBase()}/tasks/${encodeURIComponent(state.task)}` +
    `/episodes/${encodeURIComponent(state.episode)}/calib?camera=${encodeURIComponent(camera)}`;
  const img = new Image();
  img.className = "calib-overlay-img";
  img.onload = () => { holder.innerHTML = ""; holder.appendChild(img); btn.textContent = "Refresh"; btn.disabled = false; };
  img.onerror = () => { btn.textContent = "Check alignment"; btn.disabled = false; toast("Could not render overlay for " + camera); };
  img.src = url + `&_=${state.episode}`;  // cache-key stable per episode
}

function kv(parent, k, v) {
  const row = el("div", "kv");
  row.appendChild(el("span", null, k));
  row.appendChild(el("span", null, v));
  parent.appendChild(row);
}

init();
