// The map: risk by area, fires, the chosen district's outline, the selected area's villages,
// and (research layer, off by default) possible unreported burns.

// Probability bands (calibrated chance of a fire in the next 3 days). One orange hue, brighter =
// higher risk. Below 10% is drawn faint so "no colour" is not read as "safe"; below 5% is clear.
export const BANDS = [
  { min: 0.35, color: "#ffb36b", opacity: 0.9, key: "level_high", label: "35%+" },
  { min: 0.2, color: "#ec7a2e", opacity: 0.85, key: "level_medium", label: "20–35%" },
  { min: 0.1, color: "#c2541a", opacity: 0.8, key: "level_low", label: "10–20%" },
  { min: 0.05, color: "#6b2f10", opacity: 0.55, key: "level_very low", label: "5–10%" },
];
const ACCENT = "#76b900";
const empty = () => ({ type: "FeatureCollection", features: [] });

export function createMap({ basemap, onCellClick }) {
  const map = new maplibregl.Map({
    container: "map",
    style: {
      version: 8,
      sources: {
        base: { type: "raster", tiles: [basemap.tiles], tileSize: 256, maxzoom: 19, attribution: basemap.attribution },
      },
      // raster tiles turned into a dark basemap: grey, brightness inverted, low contrast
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

  const fill = ["case"];
  const opacity = ["case"];
  for (const b of BANDS) {
    fill.push([">=", ["get", "prob"], b.min], b.color);
    opacity.push([">=", ["get", "prob"], b.min], b.opacity);
  }
  fill.push("rgba(0,0,0,0)");
  opacity.push(0);

  const ready = new Promise((resolve) => map.on("load", resolve)).then(() => {
    for (const id of ["risk", "fires", "districts", "unreported", "study-areas", "villages"]) map.addSource(id, { type: "geojson", data: empty() });
    // lighter when zoomed into a district, so roads and village dots show through
    const zoomOpacity = ["interpolate", ["linear"], ["zoom"], 7, opacity, 10, ["*", 0.5, opacity]];
    map.addLayer({ id: "risk-fill", type: "fill", source: "risk", paint: { "fill-color": fill, "fill-opacity": zoomOpacity, "fill-outline-color": "rgba(0,0,0,0.45)" } });
    map.addLayer({ id: "districts-line", type: "line", source: "districts", paint: { "line-color": "#8a8a8a", "line-width": 0.6, "line-opacity": 0.55 } });
    map.addLayer({ id: "district-focus", type: "line", source: "districts", filter: ["==", ["get", "district"], ""], paint: { "line-color": "#ffffff", "line-width": 2.2 } });
    map.addLayer({ id: "risk-selected-halo", type: "line", source: "risk", filter: ["==", ["get", "cell"], ""], paint: { "line-color": ACCENT, "line-width": 9, "line-opacity": 0.3, "line-blur": 3 } });
    map.addLayer({ id: "risk-selected", type: "line", source: "risk", filter: ["==", ["get", "cell"], ""], paint: { "line-color": ACCENT, "line-width": 3 } });
    map.addLayer({ id: "fires", type: "circle", source: "fires", paint: { "circle-radius": 2.8, "circle-color": "#ffffff", "circle-stroke-color": "#ff5a36", "circle-stroke-width": 1.2 } });
    map.addLayer({ id: "villages", type: "circle", source: "villages", paint: { "circle-radius": 3, "circle-color": ACCENT, "circle-stroke-color": "#000", "circle-stroke-width": 1 } });
    // possible unreported burns: cyan rings (distinct from the orange risk ramp), off by default
    map.addLayer({ id: "study-areas", type: "line", source: "study-areas", layout: { visibility: "none" }, paint: { "line-color": "#4fd1e8", "line-width": 1, "line-dasharray": [3, 3], "line-opacity": 0.8 } });
    map.addLayer({
      id: "unreported", type: "circle", source: "unreported", layout: { visibility: "none" },
      paint: { "circle-radius": ["interpolate", ["linear"], ["zoom"], 6, 2.4, 10, 6], "circle-color": "rgba(0,0,0,0)", "circle-stroke-color": "#4fd1e8", "circle-stroke-width": 1.6 },
    });
    map.on("click", "risk-fill", (e) => onCellClick(e.features[0].properties.cell));
    map.on("mouseenter", "risk-fill", () => (map.getCanvas().style.cursor = "pointer"));
    map.on("mouseleave", "risk-fill", () => (map.getCanvas().style.cursor = ""));
    map.getSource("districts").setData("/api/districts");
  });

  // Village names for the selected area: small labelled markers (no glyph server needed).
  let villageMarkers = [];
  function showVillages(points) {
    villageMarkers.forEach((m) => m.remove());
    villageMarkers = points.slice(0, 5).map((p) => { // the largest few; all are dots
      const el = document.createElement("div");
      el.className = "village-label";
      el.textContent = p.name;
      return new maplibregl.Marker({ element: el, anchor: "left", offset: [6, 0] }).setLngLat(p.coordinates).addTo(map);
    });
    map.getSource("villages")?.setData({
      type: "FeatureCollection",
      features: points.map((p) => ({ type: "Feature", properties: { name: p.name }, geometry: { type: "Point", coordinates: p.coordinates } })),
    });
  }

  return {
    map,
    ready,
    setRisk: (d) => map.getSource("risk").setData(d),
    setFires: (d) => map.getSource("fires").setData(d),
    setUnreported(u) {
      map.getSource("unreported").setData(u || empty());
      map.getSource("study-areas").setData({
        type: "FeatureCollection",
        features: (u?.areas || []).map((a) => {
          const [x0, y0, x1, y1] = a.bbox;
          return { type: "Feature", properties: { name: a.name }, geometry: { type: "Polygon", coordinates: [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]] } };
        }),
      });
    },
    showUnreported(on) {
      for (const id of ["unreported", "study-areas"]) map.setLayoutProperty(id, "visibility", on ? "visible" : "none");
    },
    showFires: (on) => map.setLayoutProperty("fires", "visibility", on ? "visible" : "none"),
    highlightCell(cell) {
      for (const id of ["risk-selected", "risk-selected-halo"]) map.setFilter(id, ["==", ["get", "cell"], cell || ""]);
    },
    focusDistrict(name, bbox, animate = true) {
      map.setFilter("district-focus", ["==", ["get", "district"], name || ""]);
      if (bbox) map.fitBounds([[bbox[0], bbox[1]], [bbox[2], bbox[3]]], { padding: 30, duration: animate ? 600 : 0 });
    },
    fitAll(bbox) {
      map.fitBounds([[bbox[0], bbox[1]], [bbox[2], bbox[3]]], { padding: 24, duration: 0 });
    },
    flyTo: (lon, lat) => map.flyTo({ center: [lon, lat], zoom: Math.max(map.getZoom(), 10.6) }),
    showVillages,
    resize: () => map.resize(),
  };
}
