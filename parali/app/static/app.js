"use strict";

// Probability bands for the map (calibrated probability of a fire in the next 3 days).
// One orange hue, brighter = higher risk (validated as an ordinal ramp on the dark map).
const BANDS = [
  { min: 0.35, color: "#ffb36b", label: "35% or more" },
  { min: 0.20, color: "#ec7a2e", label: "20 to 35%" },
  { min: 0.10, color: "#c2541a", label: "10 to 20%" },
  { min: 0.05, color: "#8a3a12", label: "5 to 10%" },
];
const ACCENT = "#76b900";
// Below 5% the cell is left clear so the map highlights where action is needed.

const state = { dates: [], index: 0, selected: null, metrics: null, bulletin: null, lang: "en", timeline: [], year: null, mode: "replay", version: "", timer: null };
const $ = (id) => document.getElementById(id);
const pct = (x, digits = 0) => `${(100 * x).toFixed(digits)}%`;

async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  return res.json();
}

// Day data (map, fires, top cells) is kept in memory and the next day is fetched ahead,
// so stepping and playing through the season don't wait for the network.
// Every request names the season; live data also carries its build time, so a rebuild
// (every few hours) gets fresh URLs instead of stale browser-cached ones.
const qs = (d) => `date=${d}&season=${state.year}` + (state.version ? `&v=${encodeURIComponent(state.version)}` : "");
const dayCache = new Map();
function dayData(d) {
  const key = `${state.year}|${state.version}|${d}`;
  if (!dayCache.has(key)) {
    const p = Promise.all([
      getJSON(`/api/risk?${qs(d)}&min_prob=0.05`),
      getJSON(`/api/fires?${qs(d)}`),
      getJSON(`/api/top?${qs(d)}&n=10`),
      getJSON(`/api/unreported?${qs(d)}`).catch(() => null),
    ]);
    p.catch(() => dayCache.delete(key));
    dayCache.set(key, p);
    if (dayCache.size > 40) dayCache.delete(dayCache.keys().next().value);
  }
  return dayCache.get(key);
}

const map = new maplibregl.Map({
  container: "map",
  style: {
    version: 8,
    sources: {
      base: {
        type: "raster",
        tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
        tileSize: 256,
        maxzoom: 19,
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
      },
    },
    // OpenStreetMap tiles turned into a dark basemap: grey, brightness inverted, low contrast
    layers: [{
      id: "base", type: "raster", source: "base",
      paint: { "raster-saturation": -1, "raster-brightness-min": 0.86, "raster-brightness-max": 0.04, "raster-contrast": 0.15 },
    }],
  },
  center: [75.7, 30.3],
  zoom: 6.4,
  attributionControl: { compact: true },
});
map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");

function fillColor() {
  const expr = ["case"];
  for (const b of BANDS) expr.push([">=", ["get", "prob"], b.min], b.color);
  expr.push("rgba(0,0,0,0)");
  return expr;
}

function buildLegend() {
  $("legend").innerHTML = BANDS.map(
    (b) => `<li><span class="swatch" style="background:${b.color}"></span>${b.label}</li>`
  ).join("");
}

async function loadDay() {
  const d = state.dates[state.index];
  $("date-label").textContent = new Date(d + "T00:00:00").toLocaleDateString("en-IN", {
    weekday: "short", day: "numeric", month: "short", year: "numeric",
  });
  $("date-range").value = state.index;
  renderTimeline();
  const [risk, fires, top, unreported] = await dayData(d);
  if (state.dates[state.index] !== d) return; // the user already moved on
  for (const k of [1, 2]) if (state.dates[state.index + k]) dayData(state.dates[state.index + k]);
  map.getSource("risk").setData(risk);
  map.getSource("fires").setData(fires);
  renderUnreported(unreported);
  renderTop(top);
  if (state.selected) selectCell(state.selected, false);
  loadBulletin(d);
  loadAir(d);
}

async function loadBulletin(d) {
  try {
    state.bulletin = await getJSON(`/api/bulletin?${qs(d)}`);
  } catch {
    state.bulletin = null;
  }
  renderBulletin();
}

function esc(text) {
  return String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function renderBulletin() {
  const b = state.bulletin;
  if (!b) { $("b-headline").textContent = "Bulletin unavailable for this date."; return; }
  const t = b[state.lang];
  $("b-headline").textContent = t.headline;
  $("b-summary").textContent = t.summary;
  $("b-actions").innerHTML = t.actions.map((a) => `<li>${esc(a)}</li>`).join("");
  $("b-districts").innerHTML = b.districts
    .map((d) => `<li><span>${esc(d.district)}, ${esc(d.state)} · ${d.fires_last_3d} fires in 3 days (${d.trend})</span><span class="lvl ${d.level}">${d.level}</span></li>`)
    .join("");
  $("b-status").classList.toggle("approved", b.status === "approved");
  $("b-status").textContent = b.status === "approved"
    ? `Approved by ${b.approved_by}. Written by: ${b.writer === "llm" ? "AI agents" : "agents (template)"}.`
    : `Draft, waiting for an official's approval. Written by: ${b.writer === "llm" ? "AI agents" : "agents (template)"}.`;
  $("approve-form").hidden = b.status === "approved";
}

function setLang(lang) {
  state.lang = lang;
  $("lang-en").classList.toggle("active", lang === "en");
  $("lang-hi").classList.toggle("active", lang === "hi");
  $("lang-en").setAttribute("aria-pressed", lang === "en");
  $("lang-hi").setAttribute("aria-pressed", lang === "hi");
  renderBulletin();
}

function renderTop(rows) {
  $("top-list").innerHTML = rows
    .map(
      (r, i) => `<li><button data-cell="${r.cell}" data-lon="${r.lon}" data-lat="${r.lat}">
        <span class="rank">${String(i + 1).padStart(2, "0")}</span>
        <span>${esc(r.district)}, ${esc(r.state)}</span><span class="pct">${pct(r.prob)}</span></button></li>`
    )
    .join("");
  $("top-list").querySelectorAll("button").forEach((btn) =>
    btn.addEventListener("click", () => {
      map.flyTo({ center: [Number(btn.dataset.lon), Number(btn.dataset.lat)], zoom: 7.6 });
      selectCell(btn.dataset.cell, true);
    })
  );
}

function highlight(cell) {
  for (const id of ["risk-selected", "risk-selected-halo"]) map.setFilter(id, ["==", ["get", "cell"], cell]);
}

async function selectCell(cell, scroll) {
  state.selected = cell;
  highlight(cell);
  const d = state.dates[state.index];
  let info;
  try {
    info = await getJSON(`/api/cell/${cell}?${qs(d)}`);
  } catch {
    return;
  }
  showTab("risk");
  $("detail").hidden = false;
  $("d-district").textContent = `${info.district}, ${info.state}`;
  $("d-meta").textContent = `Cell ${info.cell} · ${info.lat.toFixed(3)}, ${info.lon.toFixed(3)}`;
  $("d-prob").textContent = pct(info.prob);
  $("d-rank").textContent = `Top ${Math.max(1, Math.ceil(100 * (1 - info.pct_rank)))}%`;
  const maxShap = Math.max(...info.reasons.map((r) => Math.abs(r.shap)), 1e-6);
  $("d-reasons").innerHTML = info.reasons
    .map((r) => {
      const width = Math.round((100 * Math.abs(r.shap)) / maxShap);
      const dir = r.shap >= 0 ? "raises risk" : "lowers risk";
      return `<li>${r.text} <span class="muted">(${dir})</span>
        <div class="reason-bar ${r.shap < 0 ? "neg" : ""}" style="width:${width}%"></div></li>`;
    })
    .join("");
  const maxFires = Math.max(...info.history.map((h) => h.fires), 1);
  $("d-history").innerHTML = info.history
    .map((h) => {
      const height = Math.round((100 * h.fires) / maxFires);
      return `<span class="${h.fires ? "" : "zero"}" style="height:${Math.max(height, 4)}%" title="${h.date}: ${h.fires} fire(s)"></span>`;
    })
    .join("");
  const n = info.fires_next3_actual;
  $("d-outcome").textContent =
    n === null || n === undefined
      ? "What actually happened: not known yet. The 3 days after this date have not all passed."
      : n > 0
      ? `What actually happened: ${n} fire(s) were detected here in the next 3 days.`
      : "What actually happened: no fires were detected here in the next 3 days.";
  if (scroll) $("detail").scrollIntoView({ behavior: "smooth", block: "start" });
}

map.on("load", async () => {
  buildLegend();
  map.addSource("risk", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  map.addSource("fires", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  map.addSource("districts", { type: "geojson", data: "/api/districts" });
  map.addSource("unreported", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  map.addSource("study-areas", { type: "geojson", data: { type: "FeatureCollection", features: [] } });

  map.addLayer({ id: "risk-fill", type: "fill", source: "risk", paint: { "fill-color": fillColor(), "fill-opacity": 0.82, "fill-outline-color": "rgba(0,0,0,0.45)" } });
  map.addLayer({ id: "districts-line", type: "line", source: "districts", paint: { "line-color": "#8a8a8a", "line-width": 0.6, "line-opacity": 0.55 } });
  map.addLayer({ id: "risk-selected-halo", type: "line", source: "risk", filter: ["==", ["get", "cell"], ""], paint: { "line-color": ACCENT, "line-width": 9, "line-opacity": 0.3, "line-blur": 3 } });
  map.addLayer({ id: "risk-selected", type: "line", source: "risk", filter: ["==", ["get", "cell"], ""], paint: { "line-color": ACCENT, "line-width": 3 } });
  map.addLayer({
    id: "fires", type: "circle", source: "fires",
    paint: { "circle-radius": 2.8, "circle-color": "#ffffff", "circle-stroke-color": "#ff5a36", "circle-stroke-width": 1.2 },
  });

  // possible unreported burns: hollow amber rings (not fires: places to check), and the areas covered
  map.addLayer({ id: "study-areas", type: "line", source: "study-areas", paint: { "line-color": "#fab219", "line-width": 1, "line-dasharray": [3, 3], "line-opacity": 0.7 } });
  map.addLayer({
    id: "unreported", type: "circle", source: "unreported",
    paint: { "circle-radius": ["interpolate", ["linear"], ["zoom"], 6, 2.2, 10, 6], "circle-color": "rgba(0,0,0,0)", "circle-stroke-color": "#fab219", "circle-stroke-width": 1.4 },
  });

  map.on("click", "risk-fill", (e) => selectCell(e.features[0].properties.cell, true));
  map.on("mouseenter", "risk-fill", () => (map.getCanvas().style.cursor = "pointer"));
  map.on("mouseleave", "risk-fill", () => (map.getCanvas().style.cursor = ""));

  await loadSeason(null, true);
  // live data is rebuilt every few hours: pick up a new build without a page reload
  setInterval(refreshLive, 10 * 60 * 1000);
});

const SHORT_DATE = { day: "numeric", month: "short" };
const fmtDate = (iso) => new Date(iso.length === 10 ? iso + "T00:00:00" : iso).toLocaleDateString("en-IN", SHORT_DATE);

// Load a season (null = the server's default: live when available) and everything that depends on it.
async function loadSeason(season, first = false) {
  const meta = await getJSON("/api/meta" + (season ? `?season=${season}` : ""));
  if (first && meta.bbox) map.fitBounds([[meta.bbox[0], meta.bbox[1]], [meta.bbox[2], meta.bbox[3]]], { padding: 24, duration: 0 });
  const keepDate = !first && meta.season === state.year ? state.dates[state.index] : null;
  state.year = meta.season;
  state.mode = meta.mode;
  state.version = meta.live ? meta.live.built_at : "";
  state.dates = meta.dates;
  const at = keepDate ? meta.dates.indexOf(keepDate) : -1;
  state.index = at >= 0 ? at : Math.max(0, meta.dates.indexOf(meta.default_date));
  $("date-range").max = meta.dates.length - 1;
  if (!keepDate) {
    state.selected = null;
    $("detail").hidden = true;
    highlight("");
  }
  renderSeasonSwitch(meta);
  renderHeader(meta);
  try { state.timeline = await getJSON(`/api/season?season=${state.year}` + (state.version ? `&v=${encodeURIComponent(state.version)}` : "")); } catch { state.timeline = []; }
  await loadDay();
}

function renderSeasonSwitch(meta) {
  const seg = $("season-seg");
  const seasons = meta.seasons || [];
  seg.hidden = seasons.length < 2;
  seg.innerHTML = seasons
    .map((s) => {
      const on = s.season === meta.season;
      const label = s.mode === "live" ? `<span class="live-dot" aria-hidden="true"></span>Live ${s.season}` : `${s.season} replay`;
      return `<button class="seg-btn${on ? " active" : ""}" aria-pressed="${on}" data-season="${s.season}">${label}</button>`;
    })
    .join("");
}

$("season-seg").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-season]");
  if (!btn || Number(btn.dataset.season) === state.year) return;
  setPlaying(false);
  loadSeason(Number(btn.dataset.season));
});

function renderHeader(meta) {
  const live = meta.mode === "live";
  const badge = $("mode-badge");
  badge.classList.toggle("replay", !live);
  if (live) {
    const built = new Date(meta.live.built_at);
    badge.textContent = `Satellite data to ${fmtDate(meta.live.last_data_date)}`;
    badge.title = `Rebuilt ${built.toLocaleString("en-IN", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })} from ${meta.live.source}`;
  } else {
    badge.textContent = `${meta.season} season · scored`;
    badge.title = "A finished season the model never saw in training, replayed day by day";
  }
  $("timeline-title").textContent = live ? `Fires detected per day, ${meta.season} season so far` : `Fires detected per day, ${meta.season} season`;
  $("data-line").textContent = live
    ? "Data: NASA FIRMS (VIIRS, near-real-time), Open-Meteo forecast, geoBoundaries."
    : "Data: NASA FIRMS (VIIRS), Open-Meteo ERA5, geoBoundaries.";

  const m = meta.metrics && meta.metrics.test;
  const rule = meta.metrics && meta.metrics.best_rule;
  for (const id of ["kpi-capture", "kpi-capture-rule", "kpi-prauc", "kpi-prauc-rule"]) $(id).textContent = id.endsWith("rule") ? "" : "–";
  $("kpi-prauc-label").textContent = live ? `PR-AUC (${meta.season} so far)` : `PR-AUC (${meta.season}, unseen)`;
  $("kpis").setAttribute("aria-label", live ? `Model accuracy on the ${meta.season} season so far` : `Model performance on the unseen ${meta.season} season`);
  if (!m || !rule) {
    $("metrics-line").textContent = live
      ? "Accuracy appears once the first forecasts' 3-day windows have passed."
      : "";
    return;
  }
  const scope = live
    ? `So far this season (${meta.metrics.days_scored} days whose outcome is known)`
    : `On the unseen ${meta.season} season`;
  $("metrics-line").textContent =
    `${scope}, the 10% of cells ranked highest each day held ${pct(m.fire_capture_top10pct, 1)} ` +
    `of the next 3 days' fires (best simple rule: ${pct(rule.fire_capture_top10pct, 1)}).`;
  $("kpi-capture").textContent = pct(m.fire_capture_top10pct, 1);
  $("kpi-capture-rule").textContent = `best rule ${pct(rule.fire_capture_top10pct, 1)}`;
  $("kpi-prauc").textContent = m.pr_auc.toFixed(3);
  $("kpi-prauc-rule").textContent = `best rule ${rule.pr_auc.toFixed(3)}`;
}

async function refreshLive() {
  if (state.mode !== "live" || state.timer) return;
  try {
    const meta = await getJSON(`/api/meta?season=${state.year}`);
    if (meta.live && meta.live.built_at !== state.version) {
      const onLatest = state.index === state.dates.length - 1;
      await loadSeason(state.year);
      if (onLatest && state.index !== state.dates.length - 1) { state.index = state.dates.length - 1; loadDay(); }
    }
  } catch { /* try again next time */ }
}

$("date-range").addEventListener("input", (e) => { state.index = Number(e.target.value); loadDay(); });
function step(delta) {
  const next = state.index + delta;
  if (next < 0 || next > state.dates.length - 1) return false;
  state.index = next;
  loadDay();
  return true;
}
$("prev-day").addEventListener("click", () => step(-1));
$("next-day").addEventListener("click", () => step(1));
// arrow keys move through the season unless the user is typing
document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, textarea, select") || e.altKey || e.ctrlKey || e.metaKey) return;
  if (e.key === "ArrowLeft") step(-1);
  if (e.key === "ArrowRight") step(1);
});

// Play the season: one day per second, stops at the last day.
const PLAY = '<path d="M7 5v14l12-7z" fill="currentColor"/>';
const PAUSE = '<path d="M7 5h4v14H7zM13 5h4v14h-4z" fill="currentColor"/>';
function setPlaying(on) {
  clearInterval(state.timer);
  state.timer = on ? setInterval(() => { if (!step(1)) setPlaying(false); }, 1000) : null;
  $("play").classList.toggle("playing", on);
  $("play-icon").innerHTML = on ? PAUSE : PLAY;
  $("play").setAttribute("aria-label", on ? "Pause" : "Play the season");
}
$("play").addEventListener("click", () => {
  if (!state.timer && state.index >= state.dates.length - 1) state.index = 0;
  setPlaying(!state.timer);
});

// Season timeline: fires detected per day, the selected day in the accent colour.
function renderTimeline() {
  const svg = $("timeline");
  const rows = state.timeline;
  if (!rows.length) { svg.innerHTML = ""; return; }
  const w = svg.clientWidth || 600, h = 46, top = 2, axis = 12;
  const max = Math.max(...rows.map((r) => r.fires), 1);
  const bw = w / rows.length, gap = Math.min(2, bw * 0.25);
  const ticks = [];
  rows.forEach((r, i) => {
    if (r.date.endsWith("-01")) ticks.push(`<text class="tick" x="${i * bw}" y="${h}">${new Date(r.date + "T00:00:00").toLocaleDateString("en-IN", { month: "short" })}</text>`);
  });
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.innerHTML =
    rows.map((r, i) => {
      const bh = Math.max(1, ((h - axis - top) * r.fires) / max);
      const cls = i === state.index ? "bar current" : r.fires ? "bar fire" : "bar";
      return `<rect class="${cls}" data-i="${i}" x="${i * bw + gap / 2}" y="${h - axis - bh}" width="${Math.max(1, bw - gap)}" height="${bh}" rx="1"></rect>`;
    }).join("") +
    `<line class="base" x1="0" x2="${w}" y1="${h - axis + 0.5}" y2="${h - axis + 0.5}"></line>` + ticks.join("");
  const r = rows[state.index];
  if (r) {
    $("timeline-readout").innerHTML = `<b>${r.fires}</b> fires detected · <b>${r.expected_cells}</b> cells expected to burn · <b>${r.high_risk_cells}</b> at high risk`;
  }
}
window.addEventListener("resize", renderTimeline);

// Hover tooltip on the timeline (the transparent slider sits on top and receives the pointer).
const tip = document.createElement("div");
tip.className = "tooltip";
tip.hidden = true;
document.querySelector(".timeline-wrap").appendChild(tip);
$("date-range").addEventListener("pointermove", (e) => {
  const rows = state.timeline;
  if (!rows.length) return;
  const box = $("timeline").getBoundingClientRect();
  const i = Math.min(rows.length - 1, Math.max(0, Math.floor(((e.clientX - box.left) / box.width) * rows.length)));
  const r = rows[i];
  $("timeline").querySelectorAll(".bar.hover").forEach((b) => b.classList.remove("hover"));
  const bar = $("timeline").querySelector(`.bar[data-i="${i}"]`);
  if (bar && i !== state.index) bar.classList.add("hover");
  const d = new Date(r.date + "T00:00:00").toLocaleDateString("en-IN", { day: "numeric", month: "short" });
  tip.innerHTML = `<b>${d}</b> · ${r.fires} fires · ${r.expected_cells} cells expected`;
  tip.hidden = false;
  const wrap = document.querySelector(".timeline-wrap").getBoundingClientRect();
  const x = Math.min(Math.max(e.clientX - wrap.left - 70, 0), wrap.width - 200);
  tip.style.left = `${x}px`;
  tip.style.top = `-6px`;
});
$("date-range").addEventListener("pointerleave", () => {
  tip.hidden = true;
  $("timeline").querySelectorAll(".bar.hover").forEach((b) => b.classList.remove("hover"));
});

// Tabs
const TABS = ["risk", "air", "bulletin"];
function showTab(name) {
  for (const t of TABS) {
    const on = t === name;
    $(`tab-${t}`).classList.toggle("active", on);
    $(`tab-${t}`).setAttribute("aria-selected", on);
    $(`pane-${t}`).hidden = !on;
  }
}
for (const t of TABS) $(`tab-${t}`).addEventListener("click", () => showTab(t));

$("show-fires").addEventListener("change", (e) => map.setLayoutProperty("fires", "visibility", e.target.checked ? "visible" : "none"));
$("show-unreported").addEventListener("change", (e) => {
  for (const id of ["unreported", "study-areas"]) map.setLayoutProperty(id, "visibility", e.target.checked ? "visible" : "none");
});

// Possible unreported burns (parali/detect/hidden.py): Sentinel-2 blocks that look freshly burned
// with no VIIRS fire within ~1 km. Shown as places to check, never as confirmed fires.
function renderUnreported(u) {
  const card = $("unreported-card");
  if (!u || !u.areas) { card.hidden = true; $("unreported-toggle").hidden = true; return; }
  $("unreported-toggle").hidden = false;
  map.getSource("unreported").setData(u);
  map.getSource("study-areas").setData({
    type: "FeatureCollection",
    features: u.areas.map((a) => {
      const [x0, y0, x1, y1] = a.bbox;
      return { type: "Feature", properties: { name: a.name }, geometry: { type: "Polygon", coordinates: [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]] } };
    }),
  });
  card.hidden = false;
  if (!u.window) {
    $("unreported-text").textContent = "No pair of clear Sentinel-2 images ended in the 10 days before this date.";
    return;
  }
  const names = { tarntaran: "Tarn Taran-Amritsar", sangrur: "Sangrur-Patiala", kaithal: "Kaithal-Kurukshetra" };
  const w = u.window;
  $("unreported-text").innerHTML =
    `Between <b>${shortDate(w.from)}</b> and <b>${shortDate(w.to)}</b>, <b>${w.count.toLocaleString("en-IN")}</b> blocks of about 16 ha ` +
    `changed like a burned field on Sentinel-2 photos but had no fire detected within ~1 km ` +
    `(${Object.entries(w.by_area).map(([k, n]) => `${names[k] || k} ${n.toLocaleString("en-IN")}`).join(", ")}). ` +
    `In the same images VIIRS detected fires in ${w.detected.toLocaleString("en-IN")} blocks.` +
    (w.count ? ` The map rings the ${w.shown_per_area} most burn-like per area: check those first.` : "");
}
$("close-detail").addEventListener("click", () => {
  state.selected = null;
  $("detail").hidden = true;
  highlight("");
});

$("lang-en").addEventListener("click", () => setLang("en"));
$("lang-hi").addEventListener("click", () => setLang("hi"));

$("approve-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = $("approver").value.trim();
  if (name.length < 2) { $("approver").focus(); return; }
  const res = await fetch(`/api/bulletin/approve?${qs(state.dates[state.index])}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ official: name }),
  });
  if (res.ok) { state.bulletin = await res.json(); renderBulletin(); }
});

// ---------- Delhi air: PM2.5, the crop fires' share, next 3 days (parali/smoke) ----------
// India's PM2.5 index bands (CPCB, 24-hour average, µg/m³)
const AQI = [[30, "Good"], [60, "Satisfactory"], [90, "Moderate"], [120, "Poor"], [250, "Very poor"], [Infinity, "Severe"]];
const aqi = (pm) => AQI.find(([max]) => pm <= max)[1];
const shortDate = (iso) => new Date(iso + "T00:00:00").toLocaleDateString("en-IN", { weekday: "short", day: "numeric", month: "short" });
// the two variants can cross on days with almost no fires, so always print low-high
const range = (a, b) => { const [lo, hi] = [Math.min(a, b), Math.max(a, b)].map((x) => Math.round(100 * x)); return lo === hi ? `${lo}%` : `${lo}-${hi}%`; };

async function loadAir(d) {
  let a;
  try { a = await getJSON(`/api/smoke?${qs(d)}`); } catch { a = null; }
  if (state.dates[state.index] !== d) return;
  state.air = a;
  $("tab-air").hidden = !a;
  if (!a) { if (!$("pane-air").hidden) showTab("risk"); return; }
  const day = a.day;
  const measured = day.measured !== null;
  const pm = measured ? day.measured : day.predicted;
  $("air-when").textContent = shortDate(day.date);
  $("air-pm").textContent = Math.round(pm);
  $("air-pm-label").textContent = measured ? "PM2.5 in Delhi, µg/m³ (measured)" : "PM2.5 in Delhi, µg/m³ (model; not measured yet)";
  $("air-share").textContent = range(day.share_low, day.share_high);
  const [ugLo, ugHi] = [day.share_low, day.share_high].map((x) => Math.round(day.predicted * x)).sort((x, y) => x - y);
  $("air-cat").innerHTML = `<b>${aqi(pm)}</b> air (India's index). Crop fires added about <b>${ugLo === ugHi ? ugLo : `${ugLo}-${ugHi}`} µg/m³</b>; the rest is local pollution held in by the weather.`;
  $("air-next-title").textContent = a.next.some((n) => n.forecast) ? "Next 3 days (forecast)" : "The 3 days after (model vs measured)";
  $("air-next").innerHTML = a.next.map((n) => `
    <li><span>${shortDate(n.date)}</span><span class="val">${Math.round(n.predicted)}</span>
      <span class="sub">${aqi(n.predicted)} · fires ${range(n.share_low, n.share_high)}${n.measured !== null ? ` · measured ${Math.round(n.measured)}` : ""}</span></li>`).join("")
    || `<li><span class="muted">No days after this one in the season.</span></li>`;
  const top = day.districts.length ? day.districts[0].share : 1;
  $("air-districts").innerHTML = day.districts.map((x) => `
    <li><span>${esc(x.district)}, ${esc(x.state)}</span><span class="pct">${pct(x.share)}</span>
      <span class="bar" style="width:${Math.max(3, Math.round((100 * x.share) / top))}%"></span></li>`).join("")
    || `<li><span class="muted">No fires upwind of Delhi in the 3 days before.</span></li>`;
  const t = a.test;
  $("air-note").textContent =
    (t && t.weather_and_fires ? `Model: the weather plus the fires upwind in the previous 3 days. On the unseen 2025 season its average error was ${t.weather_and_fires} µg/m³ (season-average guess ${t.season_average}, weather alone ${t.weather_only}). ` : "") +
    (a.score.mae !== null ? `This season so far: ${a.score.mae} µg/m³ over ${a.score.days} measured days. ` : "") +
    "Measurements: US Embassy monitor, New Delhi (OpenAQ). The share is a range because the season's timing and the burning overlap; see docs/SMOKE.md.";
  renderAirChart();
}

function renderAirChart() {
  const a = state.air;
  const svg = $("air-chart");
  if (!a || $("pane-air").hidden) return;
  const W = svg.clientWidth || 360, H = 170, L = 30, R = 6, T = 8, B = 18;
  const rows = a.series;
  const max = Math.max(150, ...rows.map((r) => Math.max(r.predicted, r.measured || 0))) * 1.05;
  const x = (i) => L + (i * (W - L - R)) / Math.max(1, rows.length - 1);
  const y = (v) => T + (H - T - B) * (1 - v / max);
  const step = max > 300 ? 100 : 50;
  let g = "";
  for (let v = 0; v <= max; v += step) g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text class="axis" x="${L - 4}" y="${y(v) + 3}" text-anchor="end">${v}</text>`;
  g += `<line class="ref" x1="${L}" x2="${W - R}" y1="${y(60)}" y2="${y(60)}"/>`;
  // fire part: between the model without fires and the model (low estimate)
  const top = rows.map((r, i) => `${x(i)},${y(r.predicted)}`);
  const base = rows.map((r, i) => `${x(i)},${y(r.without_fires)}`).reverse();
  g += `<polygon class="fire" points="${top.concat(base).join(" ")}"/>`;
  const firstAhead = rows.findIndex((r) => r.forecast);
  const past = firstAhead < 0 ? rows : rows.slice(0, firstAhead + 1);
  g += `<polyline class="model" points="${past.map((r, i) => `${x(i)},${y(r.predicted)}`).join(" ")}"/>`;
  if (firstAhead > 0) g += `<polyline class="model ahead" points="${rows.slice(firstAhead - 1).map((r, j) => `${x(j + firstAhead - 1)},${y(r.predicted)}`).join(" ")}"/>`;
  rows.forEach((r, i) => { if (r.measured !== null) g += `<circle class="obs" cx="${x(i)}" cy="${y(r.measured)}" r="2.6"/>`; });
  const sel = rows.findIndex((r) => r.date === a.day.date);
  if (sel >= 0) g += `<line class="cursor" x1="${x(sel)}" x2="${x(sel)}" y1="${T}" y2="${H - B}"/>`;
  rows.forEach((r, i) => { if (r.date.endsWith("-01")) g += `<text class="axis" x="${x(i)}" y="${H - 4}" text-anchor="middle">${new Date(r.date + "T00:00:00").toLocaleDateString("en-IN", { month: "short" })}</text>`; });
  g += `<line class="hover" id="air-hover" x1="0" x2="0" y1="${T}" y2="${H - B}" visibility="hidden"/>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = g;
  svg.dataset.geom = JSON.stringify({ L, R, W, n: rows.length });
}

const airTip = document.createElement("div");
airTip.className = "tooltip";
airTip.hidden = true;
document.querySelector(".air-chart-wrap").appendChild(airTip);
$("air-chart").addEventListener("mousemove", (e) => {
  const a = state.air;
  if (!a) return;
  const { L, R, W, n } = JSON.parse($("air-chart").dataset.geom || "{}");
  const box = $("air-chart").getBoundingClientRect();
  const px = ((e.clientX - box.left) * W) / box.width;
  const i = Math.max(0, Math.min(n - 1, Math.round(((px - L) * (n - 1)) / (W - L - R))));
  const r = a.series[i];
  const hx = L + (i * (W - L - R)) / Math.max(1, n - 1);
  const line = $("air-hover");
  line.setAttribute("x1", hx); line.setAttribute("x2", hx); line.setAttribute("visibility", "visible");
  airTip.innerHTML = `<b>${shortDate(r.date)}</b> · model ${Math.round(r.predicted)}${r.measured !== null ? ` · measured ${Math.round(r.measured)}` : ""} · fires ${range(r.share_low, r.share_high)}${r.forecast ? " · forecast" : ""}`;
  airTip.hidden = false;
  const left = (hx / W) * box.width;
  airTip.style.left = `${Math.min(Math.max(0, left - 90), box.width - 200)}px`;
  airTip.style.top = "-30px";
});
$("air-chart").addEventListener("mouseleave", () => {
  airTip.hidden = true;
  const line = $("air-hover");
  if (line) line.setAttribute("visibility", "hidden");
});
$("tab-air").addEventListener("click", () => requestAnimationFrame(renderAirChart));
window.addEventListener("resize", renderAirChart);
