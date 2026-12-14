// Delhi air tab: PM2.5, the crop fires' share, next 3 days (parali/smoke).
import { $, esc, getJSON, qs } from "./api.js";
import { fmtDate, pct, t } from "./i18n.js";

// India's PM2.5 index bands (CPCB, 24-hour average, µg/m³)
const AQI = [[30, "Good"], [60, "Satisfactory"], [90, "Moderate"], [120, "Poor"], [250, "Very poor"], [Infinity, "Severe"]];
const aqi = (pm) => AQI.find(([max]) => pm <= max)[1];
const short = (iso) => fmtDate(iso, { weekday: "short", day: "numeric", month: "short" });
// the two variants can cross on days with almost no fires, so always print low-high
const range = (a, b) => {
  const [lo, hi] = [Math.min(a, b), Math.max(a, b)].map((x) => Math.round(100 * x));
  return lo === hi ? `${lo}%` : `${lo}-${hi}%`;
};

let air = null;

export async function loadAir(app, d, isCurrent) {
  let a;
  try { a = await getJSON(`/api/smoke?${qs(app, d)}`); } catch { a = null; }
  if (!isCurrent()) return;
  air = a;
  $("tab-air").hidden = !a;
  if (!a) return;
  const day = a.day;
  const measured = day.measured !== null;
  const pm = measured ? day.measured : day.predicted;
  $("air-when").textContent = short(day.date);
  $("air-pm").textContent = Math.round(pm);
  $("air-pm-label").textContent = `${t("air_pm")} (${measured ? "measured" : "model"})`;
  $("air-share").textContent = range(day.share_low, day.share_high);
  const [ugLo, ugHi] = [day.share_low, day.share_high].map((x) => Math.round(day.predicted * x)).sort((x, y) => x - y);
  $("air-cat").innerHTML = `<b>${aqi(pm)}</b> air (India's index). Crop fires added about <b>${ugLo === ugHi ? ugLo : `${ugLo}-${ugHi}`} µg/m³</b>; the rest is local pollution held in by the weather.`;
  $("air-next").innerHTML = a.next.map((n) => `
    <li><span>${short(n.date)}</span><span class="val">${Math.round(n.predicted)}</span>
      <span class="sub">${aqi(n.predicted)} · fires ${range(n.share_low, n.share_high)}${n.measured !== null ? ` · measured ${Math.round(n.measured)}` : ""}</span></li>`).join("")
    || `<li><span class="muted">No days after this one in the season.</span></li>`;
  const top = day.districts.length ? day.districts[0].share : 1;
  $("air-districts").innerHTML = day.districts.map((x) => `
    <li><span>${esc(x.district)}, ${esc(x.state)}</span><span class="pct">${pct(x.share)}</span>
      <span class="bar" style="width:${Math.max(3, Math.round((100 * x.share) / top))}%"></span></li>`).join("")
    || `<li><span class="muted">No fires upwind of Delhi in the 3 days before.</span></li>`;
  const m = a.test;
  $("air-note").textContent =
    (m && m.weather_and_fires
      ? `Model: the weather plus the fires upwind in the previous 3 days. On the unseen 2025 season its average error was ${m.weather_and_fires} µg/m³, against ${m.weather_only} for weather alone: adding the fires improves it only a little, so treat the fires' share as a rough range. `
      : "") +
    (a.score.mae !== null ? `This season so far: ${a.score.mae} µg/m³ average error over ${a.score.days} measured days. ` : "") +
    "Measurements: US Embassy monitor, New Delhi (OpenAQ). For an official estimate of the stubble share, compare with IITM Pune's Decision Support System for Delhi.";
  renderAirChart();
}

export function renderAirChart() {
  const svg = $("air-chart");
  if (!air || $("pane-air").hidden) return;
  const W = svg.clientWidth || 360, H = 170, L = 30, R = 6, T = 8, B = 18;
  const rows = air.series;
  const max = Math.max(150, ...rows.map((r) => Math.max(r.predicted, r.measured || 0))) * 1.05;
  const x = (i) => L + (i * (W - L - R)) / Math.max(1, rows.length - 1);
  const y = (v) => T + (H - T - B) * (1 - v / max);
  const step = max > 300 ? 100 : 50;
  let g = "";
  for (let v = 0; v <= max; v += step) g += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text class="axis" x="${L - 4}" y="${y(v) + 3}" text-anchor="end">${v}</text>`;
  g += `<line class="ref" x1="${L}" x2="${W - R}" y1="${y(60)}" y2="${y(60)}"/>`;
  const top = rows.map((r, i) => `${x(i)},${y(r.predicted)}`);
  const base = rows.map((r, i) => `${x(i)},${y(r.without_fires)}`).reverse();
  g += `<polygon class="fire" points="${top.concat(base).join(" ")}"/>`;
  const firstAhead = rows.findIndex((r) => r.forecast);
  const past = firstAhead < 0 ? rows : rows.slice(0, firstAhead + 1);
  g += `<polyline class="model" points="${past.map((r, i) => `${x(i)},${y(r.predicted)}`).join(" ")}"/>`;
  if (firstAhead > 0) g += `<polyline class="model ahead" points="${rows.slice(firstAhead - 1).map((r, j) => `${x(j + firstAhead - 1)},${y(r.predicted)}`).join(" ")}"/>`;
  rows.forEach((r, i) => { if (r.measured !== null) g += `<circle class="obs" cx="${x(i)}" cy="${y(r.measured)}" r="2.6"/>`; });
  const sel = rows.findIndex((r) => r.date === air.day.date);
  if (sel >= 0) g += `<line class="cursor" x1="${x(sel)}" x2="${x(sel)}" y1="${T}" y2="${H - B}"/>`;
  rows.forEach((r, i) => { if (r.date.endsWith("-01")) g += `<text class="axis" x="${x(i)}" y="${H - 4}" text-anchor="middle">${fmtDate(r.date, { month: "short" })}</text>`; });
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = g;
}
