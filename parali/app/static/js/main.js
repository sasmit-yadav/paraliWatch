"use strict";
// Parali Watch dashboard: "where should I act today in my district?" first; the region map,
// Delhi air and accuracy one click away. State that matters (district, date, area, language,
// season) lives in the URL so a view can be shared as a link.
import { loadAir, renderAirChart } from "./air.js";
import { $, dayData, esc, getJSON, postJSON, qs } from "./api.js";
import { applyStatic, fmtDate, fmtNum, lang, LANGS, pct, setLang, t } from "./i18n.js";
import { BANDS, createMap } from "./map.js";

const app = {
  meta: null, year: null, mode: "replay", version: "", dates: [], index: 0,
  district: "", districts: [], selected: null, timeline: [], timer: null,
  bulletin: null, top: [], today: null, cellInfo: null,
};
let mapView = null;

// ---------- small helpers ----------
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode: fine */ } },
};
const day = () => app.dates[app.index];
const levelText = (lvl) => t(`level_${lvl}`);
const placeLine = (r) => {
  const villages = r.villages?.length ? r.villages.slice(0, 3).join(", ") : "";
  const block = r.block ? `${r.block} ${t("block").toLowerCase()}` : r.district;
  return { block, villages, more: r.more_villages || 0 };
};
const mapsLink = (lat, lon) => `https://www.google.com/maps/dir/?api=1&destination=${lat},${lon}`;

// ---------- URL state ----------
function readUrl() {
  const p = new URLSearchParams(location.search);
  return { district: p.get("district"), date: p.get("date"), cell: p.get("cell"), lang: p.get("lang"), season: p.get("season") };
}
function writeUrl() {
  const p = new URLSearchParams();
  if (app.district) p.set("district", app.district);
  if (day()) p.set("date", day());
  if (app.selected) p.set("cell", app.selected);
  if (lang() !== "en") p.set("lang", lang());
  if (app.meta && app.meta.seasons.length > 1 && app.mode !== "live") p.set("season", app.year);
  history.replaceState(null, "", `${location.pathname}${p.toString() ? "?" + p : ""}`);
}

// ---------- errors ----------
function showError(on, retry) {
  $("error-card").hidden = !on;
  if (on) {
    $("error-text").textContent = t("error_load");
    $("retry").onclick = () => { showError(false); retry(); };
  }
}

// ---------- header: freshness, season switch, language ----------
function renderFreshness() {
  const f = app.meta.freshness;
  const badge = $("fresh-badge");
  const banner = $("banner");
  banner.hidden = true;
  banner.className = "banner";
  if (app.mode !== "live" || !f) {
    badge.hidden = false;
    badge.className = "badge replay";
    badge.textContent = t("replay", { y: app.year });
    badge.title = t("replay_note", { y: app.year });
    return;
  }
  badge.hidden = false;
  badge.className = `badge ${f.level}`;
  badge.textContent = t("data_to", { d: fmtDate(f.last_data_date, { day: "numeric", month: "short" }) });
  badge.title = f.built_at ? `Rebuilt ${new Date(f.built_at).toLocaleString()}` : "";
  const msg = {
    stale: t("fresh_stale", { h: fmtNum(Math.round(f.age_hours)) }),
    error: t("fresh_error", { d: fmtDate(f.last_data_date) }),
    season_over: t("fresh_season_over", { d: fmtDate(f.season_end) }),
  }[f.level];
  if (msg) {
    banner.hidden = false;
    banner.classList.add(f.level === "season_over" ? "info" : "warn");
    banner.textContent = msg;
  }
}

function renderSeasonSwitch() {
  const seg = $("season-seg");
  const seasons = app.meta.seasons || [];
  seg.hidden = seasons.length < 2;
  seg.innerHTML = seasons
    .map((s) => {
      const on = s.season === app.year;
      const label = s.mode === "live" ? `<span class="live-dot" aria-hidden="true"></span>${t("live", { y: s.season })}` : t("replay", { y: s.season });
      return `<button class="seg-btn${on ? " active" : ""}" aria-pressed="${on}" data-season="${s.season}">${label}</button>`;
    })
    .join("");
}

function renderLangSwitch() {
  for (const b of $("lang-seg").querySelectorAll("button")) {
    const on = b.dataset.lang === lang();
    b.classList.toggle("active", on);
    b.setAttribute("aria-pressed", on);
  }
}

function renderDistrictSelect() {
  const byState = {};
  for (const d of app.districts) (byState[d.state] ||= []).push(d);
  $("district-select").innerHTML =
    `<option value="">${esc(t("all_districts"))}</option>` +
    Object.entries(byState)
      .map(([st, ds]) => `<optgroup label="${esc(st)}">${ds.map((d) => `<option value="${esc(d.district)}"${d.district === app.district ? " selected" : ""}>${esc(d.district)}</option>`).join("")}</optgroup>`)
      .join("");
}

// ---------- the day ----------
async function loadDay() {
  const d = day();
  $("date-label").textContent = fmtDate(d);
  $("date-range").value = app.index;
  $("today-date").textContent = fmtDate(d, { day: "numeric", month: "short" });
  renderTimeline();
  writeUrl();
  $("act-card").classList.add("loading");
  let data;
  try {
    data = await dayData(app, d);
  } catch {
    $("act-card").classList.remove("loading");
    if (day() === d) showError(true, loadDay);
    return;
  }
  if (day() !== d) return; // the user already moved on
  showError(false);
  $("act-card").classList.remove("loading");
  for (const k of [1, 2]) if (app.dates[app.index + k]) dayData(app, app.dates[app.index + k]).catch(() => {});
  const [risk, fires, top, today, summary] = data;
  mapView.setRisk(risk);
  mapView.setFires(fires);
  app.top = top;
  app.today = today;
  renderToday(today);
  renderAct(top);
  renderWatch(summary);
  if (app.selected) selectCell(app.selected, { fly: false });
  const isCurrent = () => day() === d;
  loadBulletin(d);
  loadTrack(d);
  loadAir(app, d, isCurrent);
  if (app.meta.research_layers) loadUnreported(d);
}

function renderToday(x) {
  $("today-title").textContent = app.district ? t("today_in", { d: app.district }) : t("today_region");
  $("t-high").textContent = fmtNum(x.high);
  $("t-expected").textContent = fmtNum(x.expected_fire_areas);
  $("t-fires").textContent = fmtNum(x.fires_last_3d);
  $("t-trend").textContent = `${t(`trend_${x.trend}`)} · ${t("vs_prev", { n: fmtNum(x.fires_prev_3d) })}`;
  $("t-trend").className = `stat-sub trend-${x.trend}`;
}

function renderAct(rows) {
  $("act-list").innerHTML = rows
    .map((r, i) => {
      const p = placeLine(r);
      const where = app.district ? "" : `<span class="act-district">${esc(r.district)}</span>`;
      return `<li><button data-cell="${r.cell}" aria-label="${esc(`${p.block}: ${p.villages}`)}">
        <span class="rank">${String(i + 1).padStart(2, "0")}</span>
        <span class="act-main"><span class="act-block">${esc(p.block)}</span>${where}
          <span class="act-villages">${esc(p.villages)}${p.more ? ` <span class="muted">${esc(t("and_more", { n: p.more }))}</span>` : ""}</span></span>
        <span class="act-right"><span class="lvl ${r.level.replace(" ", "-")}">${esc(levelText(r.level))}</span><span class="pct">${pct(r.prob)}</span></span>
      </button></li>`;
    })
    .join("") || `<li class="muted small">${esc(t("no_data_day"))}</li>`;
  $("act-list").querySelectorAll("button").forEach((btn) => btn.addEventListener("click", () => selectCell(btn.dataset.cell, { fly: true, scroll: true })));
}

function renderWatch(summary) {
  $("watch-card").hidden = !!app.district;
  if (app.district) return;
  $("watch-list").innerHTML = summary
    .slice(0, 8)
    .map((s) => `<li><button data-district="${esc(s.district)}"><span>${esc(s.district)}, ${esc(s.state)}</span>
      <span class="muted small">${fmtNum(s.expected_fire_areas)} ${esc(t("expected_short"))}</span></button></li>`)
    .join("");
  $("watch-list").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => setDistrict(b.dataset.district)));
}

// ---------- the selected area ----------
async function selectCell(cell, { fly = false, scroll = false } = {}) {
  app.selected = cell;
  mapView.highlightCell(cell);
  writeUrl();
  const d = day();
  let info;
  try {
    info = await getJSON(`/api/cell/${cell}?${qs(app, d)}`);
  } catch {
    return;
  }
  if (day() !== d || app.selected !== cell) return;
  app.cellInfo = info;
  showTab("district");
  const p = placeLine(info);
  $("detail").hidden = false;
  $("d-title").textContent = p.block;
  $("d-sub").textContent = [info.tehsil ? `${t("tehsil")}: ${info.tehsil}` : "", `${info.district}, ${info.state}`].filter(Boolean).join(" · ");
  $("d-prob").textContent = pct(info.prob);
  $("d-prob-label").textContent = t("legend_title");
  $("d-level").textContent = levelText(info.level);
  $("d-rank").textContent = `Top ${Math.max(1, Math.ceil(100 * (1 - info.pct_rank)))}%`;
  const names = info.village_points.map((v) => v.name);
  $("d-villages").textContent = names.join(", ") || "–";
  $("d-directions").href = mapsLink(info.lat, info.lon);
  const maxShap = Math.max(...info.reasons.map((r) => Math.abs(r.shap)), 1e-6);
  $("d-reasons").innerHTML = info.reasons
    .map((r) => {
      const width = Math.round((100 * Math.abs(r.shap)) / maxShap);
      const text = (r.text_i18n && r.text_i18n[lang()]) || r.text;
      return `<li>${esc(text)} <span class="muted">(${esc(r.shap >= 0 ? t("raises") : t("lowers"))})</span>
        <div class="reason-bar ${r.shap < 0 ? "neg" : ""}" style="width:${width}%"></div></li>`;
    })
    .join("");
  const maxFires = Math.max(...info.history.map((h) => h.fires), 1);
  $("d-history").innerHTML = info.history
    .map((h) => `<span class="${h.fires ? "" : "zero"}" style="height:${Math.max(Math.round((100 * h.fires) / maxFires), 4)}%" title="${h.date}: ${h.fires}"></span>`)
    .join("");
  $("d-history").setAttribute("aria-label", t("history"));
  const n = info.fires_next3_actual;
  $("d-outcome").textContent = n === null || n === undefined ? t("outcome_unknown") : n > 0 ? t("outcome_fires", { n }) : t("outcome_none");
  $("report-status").textContent = "";
  mapView.showVillages(info.village_points);
  if (fly) mapView.flyTo(info.lon, info.lat);
  if (scroll) $("detail").scrollIntoView({ behavior: "smooth", block: "start" });
}

function closeDetail() {
  app.selected = null;
  app.cellInfo = null;
  $("detail").hidden = true;
  mapView.highlightCell(null);
  mapView.showVillages([]);
  writeUrl();
}

function renderReportOptions() {
  const opts = ["burning", "burned", "harvested", "ploughed", "standing", "nothing"];
  $("report-options").innerHTML = opts
    .map((o, i) => `<label class="chip"><input type="radio" name="observed" value="${o}"${i === 0 ? " required" : ""}> ${esc(t(`obs_${o}`))}</label>`)
    .join("");
}

async function sendReport(e) {
  e.preventDefault();
  const info = app.cellInfo;
  const observed = new FormData($("report-form")).get("observed");
  if (!info || !observed) return;
  const r = await postJSON("/api/field-report", {
    date: day(), cell: info.cell, district: info.district, observed, village: info.villages?.[0] || null,
  });
  $("report-status").textContent = r.ok ? t("report_sent") : t("report_failed");
  if (r.ok) { $("report-form").reset(); loadReports(); }
}

// ---------- track record, field reports, accuracy ----------
async function loadTrack(d) {
  try {
    const tr = await getJSON(`/api/track-record?${qs(app, d, { district: app.district })}`);
    if (day() !== d) return;
    $("track-text").textContent = !tr.days
      ? t("track_none")
      : app.district
      ? t("track_line", { days: tr.days, burned: fmtNum(tr.burned), flagged: fmtNum(tr.flagged) })
      : t("track_line_region", { days: tr.days, burned: fmtNum(tr.burned), flagged: fmtNum(tr.flagged), share: tr.fires ? pct(tr.fires_in_flagged / tr.fires) : "–" });
    if (!app.district) $("acc-track").textContent = $("track-text").textContent;
  } catch {
    $("track-text").textContent = "";
  }
  loadReports();
}

async function loadReports() {
  if (!app.district) { $("reports-text").textContent = ""; return; }
  try {
    const r = await getJSON(`/api/field-report?district=${encodeURIComponent(app.district)}`);
    $("reports-text").textContent = r.total ? t("reports_so_far", { n: fmtNum(r.total) }) : "";
  } catch { /* optional */ }
}

function renderAccuracy() {
  const m = app.meta.metrics && app.meta.metrics.test;
  const rule = app.meta.metrics && app.meta.metrics.best_rule;
  const live = app.mode === "live";
  $("acc-scope").textContent = live ? t("acc_scope_live", { y: app.year, n: app.meta.metrics?.days_scored ?? 0 }) : t("acc_scope_replay", { y: app.year });
  if (!m || !rule) { $("acc-capture").textContent = $("acc-prauc").textContent = "–"; return; }
  $("acc-capture").textContent = pct(m.fire_capture_top10pct, 1);
  $("acc-capture-rule").textContent = t("best_rule", { v: pct(rule.fire_capture_top10pct, 1) });
  $("acc-prauc").textContent = m.pr_auc.toFixed(3);
  $("acc-prauc-rule").textContent = t("best_rule", { v: rule.pr_auc.toFixed(3) });
}

// ---------- unreported burns (research layer) ----------
async function loadUnreported(d) {
  let u = null;
  try { u = await getJSON(`/api/unreported?${qs(app, d)}`); } catch { u = null; }
  if (day() !== d) return;
  $("research").hidden = !u;
  if (!u) return;
  mapView.setUnreported(u);
  const w = u.window;
  $("unreported-text").textContent = !w
    ? "No pair of clear Sentinel-2 images ended in the 10 days before this date."
    : `${fmtDate(w.from, { day: "numeric", month: "short" })} – ${fmtDate(w.to, { day: "numeric", month: "short" })}: ${fmtNum(w.count)} burn-like blocks of ~16 ha with no fire detected within ~1 km (VIIRS detected ${fmtNum(w.detected)}). The ${w.shown_per_area} most burn-like per area are ringed.`;
}

// ---------- bulletin ----------
async function loadBulletin(d) {
  try {
    app.bulletin = await getJSON(`/api/bulletin?${qs(app, d, { district: app.district })}`);
  } catch {
    app.bulletin = null;
  }
  if (day() === d) renderBulletin();
}

function bulletinText() {
  const b = app.bulletin;
  const tx = b[lang()] || b.en;
  return `${tx.headline}\n\n${tx.summary}\n\n${tx.actions.map((a) => `• ${a}`).join("\n")}\n\n${fmtDate(b.date)} · Parali Watch`;
}

function renderBulletin() {
  const b = app.bulletin;
  $("b-scope").textContent = app.district || t("bulletin_region");
  if (!b) { $("b-headline").textContent = t("no_data_day"); return; }
  const tx = b[lang()] || b.en;
  $("b-headline").textContent = tx.headline;
  $("b-summary").textContent = tx.summary;
  $("b-actions").innerHTML = tx.actions.map((a) => `<li>${esc(a)}</li>`).join("");
  $("b-districts").innerHTML = app.district
    ? ""
    : b.districts
        .map((d) => `<li><span>${esc(d.district)}, ${esc(d.state)} · ${d.fires_last_3d} · ${esc(t(`trend_${d.trend}`))}</span><span class="lvl ${d.level}">${esc(levelText(d.level))}</span></li>`)
        .join("");
  const approved = b.status === "approved";
  $("b-status").classList.toggle("approved", approved);
  $("b-status").textContent = `${approved ? t("approved_by", { n: b.approved_by }) : t("draft")} ${b.writer === "llm" ? t("written_llm") : t("written_template")}`;
  $("b-changed").hidden = !b.data_changed_since_approval;
  $("approve-form").hidden = approved || !app.meta.approval_enabled;
  $("approve-msg").textContent = !approved && !app.meta.approval_enabled ? t("approval_off") : "";
}

async function approve(e) {
  e.preventDefault();
  const name = $("approver").value.trim();
  if (name.length < 2) { $("approver").focus(); return; }
  const r = await postJSON(`/api/bulletin/approve?${qs(app, day(), { district: app.district })}`, { official: name }, { "X-Approve-Token": $("approve-code").value });
  if (r.ok) {
    app.bulletin = { ...r.data, data_changed_since_approval: false };
    $("approve-code").value = "";
    renderBulletin();
  } else {
    $("approve-msg").textContent = r.status === 403 ? t("approval_off") : t("approve_failed");
  }
}

// ---------- sharing: WhatsApp text, CSV, print ----------
function actListText() {
  const x = app.today;
  const head = `${app.district ? t("today_in", { d: app.district }) : t("today_region")} · ${fmtDate(day())}`;
  const nums = `${t("high_areas")}: ${x.high} · ${t("expected")}: ${x.expected_fire_areas} · ${t("fires_3d")}: ${x.fires_last_3d} (${t(`trend_${x.trend}`)})`;
  const rows = app.top.map((r, i) => {
    const p = placeLine(r);
    return `${i + 1}. ${p.block}${app.district ? "" : ` (${r.district})`}: ${p.villages} – ${levelText(r.level)} ${pct(r.prob)}\n   ${mapsLink(r.lat, r.lon)}`;
  });
  return `*${head}*\n${nums}\n\n*${t("where_to_act")}*\n${rows.join("\n")}\n\n${location.href}`;
}

async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = Object.assign(document.createElement("textarea"), { value: text });
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  const old = btn.textContent;
  btn.textContent = t("copied");
  setTimeout(() => (btn.textContent = old), 1500);
}

function downloadCsv() {
  const cols = ["rank", "district", "block", "tehsil", "villages", "level", "chance_next_3_days", "lat", "lon", "directions"];
  const cell = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const lines = app.top.map((r, i) => [i + 1, r.district, r.block, r.tehsil, [...(r.villages || [])].join("; "), r.level, pct(r.prob), r.lat, r.lon, mapsLink(r.lat, r.lon)].map(cell).join(","));
  const blob = new Blob(["﻿" + [cols.join(","), ...lines].join("\n")], { type: "text/csv;charset=utf-8" });
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: `parali-watch_${(app.district || "all").replace(/\s+/g, "-")}_${day()}.csv` });
  a.click();
  URL.revokeObjectURL(a.href);
}

function printPane(tab) {
  showTab(tab);
  document.body.dataset.print = tab;
  window.print();
  delete document.body.dataset.print;
}

// ---------- timeline and stepping ----------
function renderTimeline() {
  const svg = $("timeline");
  const rows = app.timeline;
  $("timeline-title").textContent = t("timeline_title", { y: app.year });
  if (!rows.length) { svg.innerHTML = ""; return; }
  const w = svg.clientWidth || 600, h = 46, top = 2, axis = 12;
  const max = Math.max(...rows.map((r) => r.fires), 1);
  const bw = w / rows.length, gap = Math.min(2, bw * 0.25);
  const ticks = rows
    .map((r, i) => (r.date.endsWith("-01") ? `<text class="tick" x="${i * bw}" y="${h}">${fmtDate(r.date, { month: "short" })}</text>` : ""))
    .join("");
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.innerHTML =
    rows.map((r, i) => {
      const bh = Math.max(1, ((h - axis - top) * r.fires) / max);
      const cls = i === app.index ? "bar current" : r.fires ? "bar fire" : "bar";
      return `<rect class="${cls}" x="${i * bw + gap / 2}" y="${h - axis - bh}" width="${Math.max(1, bw - gap)}" height="${bh}" rx="1"></rect>`;
    }).join("") + `<line class="base" x1="0" x2="${w}" y1="${h - axis + 0.5}" y2="${h - axis + 0.5}"></line>` + ticks;
  const r = rows[app.index];
  if (r) $("timeline-readout").innerHTML = t("timeline_readout", { f: fmtNum(r.fires), e: fmtNum(Math.round(r.expected_cells)) });
}

function step(delta) {
  const next = app.index + delta;
  if (next < 0 || next > app.dates.length - 1) return false;
  app.index = next;
  loadDay();
  return true;
}

const PLAY = '<path d="M7 5v14l12-7z" fill="currentColor"/>';
const PAUSE = '<path d="M7 5h4v14H7zM13 5h4v14h-4z" fill="currentColor"/>';
function setPlaying(on) {
  clearInterval(app.timer);
  app.timer = on ? setInterval(() => { if (!step(1)) setPlaying(false); }, 1200) : null;
  $("play").classList.toggle("playing", on);
  $("play-icon").innerHTML = on ? PAUSE : PLAY;
  $("play").setAttribute("aria-label", on ? t("pause") : t("play"));
}

// ---------- tabs and views ----------
const TABS = ["district", "bulletin", "air", "accuracy"];
function showTab(name) {
  for (const tb of TABS) {
    const on = tb === name;
    $(`tab-${tb}`).classList.toggle("active", on);
    $(`tab-${tb}`).setAttribute("aria-selected", on);
    $(`pane-${tb}`).hidden = !on;
  }
  if (name === "air") requestAnimationFrame(renderAirChart);
}

function setView(v) {
  $("layout").dataset.view = v;
  $("view-list").classList.toggle("active", v === "list");
  $("view-map").classList.toggle("active", v === "map");
  if (v === "map") requestAnimationFrame(() => mapView.resize());
}

// ---------- district, language, season ----------
function setDistrict(name, { animate = true } = {}) {
  app.district = name || "";
  store.set("pw.district", app.district);
  $("district-select").value = app.district;
  $("tab-district").textContent = app.district ? t("tab_district") : t("tab_overview");
  const d = app.districts.find((x) => x.district === app.district);
  if (d) mapView.focusDistrict(d.district, d.bbox, animate);
  else { mapView.focusDistrict("", null); if (app.meta) mapView.fitAll(app.meta.bbox); }
  closeDetail();
  loadDay();
}

function applyLang(l) {
  setLang(l);
  store.set("pw.lang", lang());
  applyStatic();
  renderLangSwitch();
  renderDistrictSelect();
  renderReportOptions();
  renderLegend();
  $("tab-district").textContent = app.district ? t("tab_district") : t("tab_overview");
  if (!app.meta) return;
  renderFreshness();
  renderSeasonSwitch();
  renderAccuracy();
  if (app.today) renderToday(app.today);
  renderAct(app.top);
  renderBulletin();
  renderTimeline();
  $("date-label").textContent = fmtDate(day());
  if (app.selected) selectCell(app.selected);
  writeUrl();
}

function renderLegend() {
  $("legend").innerHTML = BANDS.map((b) => `<li><span class="swatch" style="background:${b.color};opacity:${b.opacity}"></span>${esc(t(b.key))} · ${b.label}</li>`).join("");
}

async function loadSeason(season, { keepDate = null } = {}) {
  const meta = await getJSON("/api/meta" + (season ? `?season=${season}` : ""));
  app.meta = meta;
  app.year = meta.season;
  app.mode = meta.mode;
  app.version = meta.live ? meta.live.built_at : "";
  app.dates = meta.dates;
  const at = keepDate ? meta.dates.indexOf(keepDate) : -1;
  app.index = at >= 0 ? at : Math.max(0, meta.dates.indexOf(meta.default_date));
  $("date-range").max = meta.dates.length - 1;
  renderSeasonSwitch();
  renderFreshness();
  renderAccuracy();
  try {
    app.timeline = await getJSON(`/api/season?season=${app.year}` + (app.version ? `&v=${encodeURIComponent(app.version)}` : ""));
  } catch {
    app.timeline = [];
  }
  await loadDay();
}

async function refreshLive() {
  if (app.mode !== "live" || app.timer) return;
  try {
    const meta = await getJSON(`/api/meta?season=${app.year}`);
    if (meta.live && meta.live.built_at !== app.version) {
      const onLatest = app.index === app.dates.length - 1;
      await loadSeason(app.year, { keepDate: onLatest ? null : day() });
    } else {
      app.meta.freshness = meta.freshness;
      renderFreshness();
    }
  } catch { /* try again next time */ }
}

// ---------- start ----------
async function start() {
  const url = readUrl();
  if (window.matchMedia("(max-width: 900px)").matches) $("legend-box").open = false; // phones: map first
  applyLang(url.lang || store.get("pw.lang") || (navigator.language || "en").slice(0, 2));
  let meta;
  try {
    meta = await getJSON("/api/meta" + (url.season ? `?season=${url.season}` : ""));
  } catch {
    showError(true, start);
    return;
  }
  mapView = createMap({ basemap: meta.basemap, onCellClick: (cell) => selectCell(cell, { scroll: true }) });
  await mapView.ready;
  mapView.fitAll(meta.bbox);
  try { app.districts = await getJSON("/api/district-list"); } catch { app.districts = []; }
  const wanted = url.district ?? store.get("pw.district") ?? "";
  app.district = app.districts.some((d) => d.district === wanted) ? wanted : "";
  renderDistrictSelect();
  $("tab-district").textContent = app.district ? t("tab_district") : t("tab_overview");
  if (url.cell) app.selected = url.cell;
  await loadSeason(url.season ? Number(url.season) : null, { keepDate: url.date });
  const d = app.districts.find((x) => x.district === app.district);
  if (d) mapView.focusDistrict(d.district, d.bbox, false);
  setInterval(refreshLive, 10 * 60 * 1000);
}

// ---------- events ----------
$("district-select").addEventListener("change", (e) => setDistrict(e.target.value));
$("lang-seg").addEventListener("click", (e) => { const b = e.target.closest("button[data-lang]"); if (b) applyLang(b.dataset.lang); });
$("season-seg").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-season]");
  if (!b || Number(b.dataset.season) === app.year) return;
  setPlaying(false);
  closeDetail();
  loadSeason(Number(b.dataset.season));
});
for (const tb of TABS) $(`tab-${tb}`).addEventListener("click", () => showTab(tb));
$("view-list").addEventListener("click", () => setView("list"));
$("view-map").addEventListener("click", () => setView("map"));
$("close-detail").addEventListener("click", closeDetail);
$("report-form").addEventListener("submit", sendReport);
$("approve-form").addEventListener("submit", approve);
$("copy-whatsapp").addEventListener("click", (e) => copyText(actListText(), e.currentTarget));
$("b-copy").addEventListener("click", (e) => app.bulletin && copyText(bulletinText(), e.currentTarget));
$("download-csv").addEventListener("click", downloadCsv);
$("print").addEventListener("click", () => printPane("district"));
$("b-print").addEventListener("click", () => printPane("bulletin"));
$("show-fires").addEventListener("change", (e) => mapView.showFires(e.target.checked));
$("show-unreported").addEventListener("change", (e) => mapView.showUnreported(e.target.checked));
$("date-range").addEventListener("input", (e) => { app.index = Number(e.target.value); loadDay(); });
$("prev-day").addEventListener("click", () => step(-1));
$("next-day").addEventListener("click", () => step(1));
$("play").addEventListener("click", () => {
  if (!app.timer && app.index >= app.dates.length - 1) app.index = 0;
  setPlaying(!app.timer);
});
document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, textarea, select") || e.altKey || e.ctrlKey || e.metaKey) return;
  if (e.key === "ArrowLeft") step(-1);
  if (e.key === "ArrowRight") step(1);
});
window.addEventListener("resize", () => { renderTimeline(); renderAirChart(); });
if (!LANGS.includes(lang())) setLang("en");

start();
