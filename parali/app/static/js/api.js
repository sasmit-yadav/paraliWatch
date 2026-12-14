// Fetching from the Parali Watch API, with the season and the live build in every URL so a
// rebuild (every few hours) gets fresh responses instead of stale browser-cached ones.

export const $ = (id) => document.getElementById(id);

export function esc(text) {
  return String(text ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

export async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) {
    const err = new Error(`${url}: ${res.status}`);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

export async function postJSON(url, body, headers = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...headers },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  return { ok: res.ok, status: res.status, data };
}

// Query string for a day: date, season, live build version, and the district when given.
export function qs(app, d, extra = {}) {
  const p = new URLSearchParams({ date: d, season: app.year });
  if (app.version) p.set("v", app.version);
  for (const [k, v] of Object.entries(extra)) if (v !== null && v !== undefined && v !== "") p.set(k, v);
  return p.toString();
}

// Day data (map, fires, top areas) is cached in memory and the next days are fetched ahead,
// so stepping and playing through the season don't wait for the network.
const dayCache = new Map();
export function dayData(app, d) {
  const key = `${app.year}|${app.version}|${app.district}|${d}`;
  if (!dayCache.has(key)) {
    const p = Promise.all([
      getJSON(`/api/risk?${qs(app, d)}&min_prob=0.05`),
      getJSON(`/api/fires?${qs(app, d)}`),
      getJSON(`/api/top?${qs(app, d, { district: app.district })}&n=10`),
      getJSON(`/api/district-today?${qs(app, d, { district: app.district })}`),
      getJSON(`/api/district-summary?${qs(app, d)}`),
    ]);
    p.catch(() => dayCache.delete(key));
    dayCache.set(key, p);
    if (dayCache.size > 40) dayCache.delete(dayCache.keys().next().value);
  }
  return dayCache.get(key);
}
