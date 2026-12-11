// RegionMap dashboard (no build step; Leaflet is loaded as a global).
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

// ------------------------------------------------------------------ helpers
const fmtBytes = b => b >= 1e9 ? (b / 1e9).toFixed(1) + " GB" : b >= 1e6 ? Math.round(b / 1e6) + " MB" : Math.round(b / 1e3) + " KB";
const fmtTime = s => s == null ? "–" : s < 90 ? Math.round(s) + " 秒" : s < 5400 ? Math.round(s / 60) + " 分" : (s / 3600).toFixed(1) + " 時間";
const fmtNum = n => n.toLocaleString("ja-JP");
const clone = o => JSON.parse(JSON.stringify(o));
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
function getPath(o, path) { return path.split(".").reduce((a, k) => (a == null ? a : a[k]), o); }
function setPath(o, path, v) {
  const ks = path.split("."); let a = o;
  ks.slice(0, -1).forEach((k, i) => { if (a[k] == null || typeof a[k] !== "object") a[k] = /^\d+$/.test(ks[i + 1]) ? [] : {}; a = a[k]; });
  a[ks[ks.length - 1]] = v;
}
function merge(base, over) {
  const out = clone(base);
  for (const [k, v] of Object.entries(over || {})) {
    if (v && typeof v === "object" && !Array.isArray(v) && out[k] && typeof out[k] === "object" && !Array.isArray(out[k])) out[k] = merge(out[k], v);
    else out[k] = clone(v);
  }
  return out;
}
function diff(full, base) {
  const out = {};
  for (const [k, v] of Object.entries(full)) {
    if (v && typeof v === "object" && !Array.isArray(v) && base && typeof base[k] === "object" && !Array.isArray(base[k])) {
      const d = diff(v, base[k]); if (Object.keys(d).length) out[k] = d;
    } else if (JSON.stringify(v) !== JSON.stringify(base ? base[k] : undefined)) out[k] = v;
  }
  return out;
}
function toast(msg, kind = "") {
  const el = document.createElement("div");
  el.className = "toast " + kind; el.textContent = msg;
  $("#toasts").append(el); setTimeout(() => el.remove(), kind === "err" ? 9000 : 4500);
}
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

// ------------------------------------------------------------------ API
class ApiError extends Error {}
async function api(path, opts = {}) {
  const o = { credentials: "same-origin", headers: {}, ...opts };
  if (o.json !== undefined) { o.body = JSON.stringify(o.json); o.headers["Content-Type"] = "application/json"; delete o.json; }
  const r = await fetch(path, o);
  if (r.status === 401) { showLogin(); throw new ApiError("認証が必要です"); }
  const ct = r.headers.get("content-type") || "";
  const data = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new ApiError((data && data.error) || `HTTP ${r.status}`);
  return data;
}

// ------------------------------------------------------------------ state
const S = {
  meta: null, cfg: null,
  name: "新しいマップ", preset: "satoyama",
  bbox: null,                      // [s, w, n, e]
  shape: null,                     // area map drawn as a polygon / freehand: [[lat, lon], ...] (bbox = its bounds)
  landmarks: [],                   // {name, bbox}
  spawn: null,                     // [lat, lon]
  mode: "area",                    // "area" (エリアマップ) | "landmarks" (ランドマークマップ)
  region: { scale: null, projection: "tmerc", compress: 4, blend_m: 100, gap_m: 300, overlap_pct: 0, warp: "2d", outside: "flat", vertical_mode: "auto", vscale: 1 },
  params: null,                    // full resolved params (client side)
  game: null,                      // game settings for the selected target
  gameTarget: "__new__",
  estimate: null, job: null, jobES: null, srvES: null, worlds: [], projectId: "",
};
const SCALE_MIN = 0.1, SCALE_MAX = 1000;  // metres per block, set in 0.1 m steps
function parseScale(v) {
  const x = parseFloat(v);
  if (!Number.isFinite(x)) return null;  // empty: automatic
  return Math.min(SCALE_MAX, Math.max(SCALE_MIN, Math.round(x * 10) / 10));
}

function basePresetParams() { return merge(S.meta.defaults, S.meta.presets[S.preset] || {}); }
function paramOverrides() { return diff(S.params, basePresetParams()); }
function landmarkUnion() {
  if (!S.landmarks.length) return null;
  const b = S.landmarks.map(l => l.bbox);
  return [Math.min(...b.map(x => x[0])), Math.min(...b.map(x => x[1])), Math.max(...b.map(x => x[2])), Math.max(...b.map(x => x[3]))];
}
function hasRange() { return S.mode === "landmarks" ? S.landmarks.length > 0 : !!S.bbox; }
function regionSpec() {
  const lm = S.mode === "landmarks";
  const r = { mode: S.mode, bbox: lm ? landmarkUnion() : S.bbox, projection: S.region.projection, compress: S.region.compress,
    blend_m: S.region.blend_m, landmarks: S.landmarks.map(l => ({ name: l.name, bbox: l.bbox })), vertical_mode: S.region.vertical_mode };
  if (lm) { r.gap_m = S.region.gap_m; r.overlap_pct = S.region.overlap_pct; } else r.warp = S.region.warp;
  if (S.mode === "area" && S.shape) { r.shape = S.shape; r.outside = S.region.outside; }
  if (S.region.scale) r.scale = S.region.scale;
  if (S.region.vertical_mode === "linear") r.vertical = { m_per_block: S.region.vscale };
  return r;
}
function body(extra = {}) {
  const p = clone(paramOverrides());
  setPath(p, "world.spawn", S.spawn);
  return { name: S.name, preset: S.preset, region: regionSpec(), params: p, game: S.gameTarget === "__new__" ? S.game : undefined, ...extra };
}

// ------------------------------------------------------------------ map
let map, rangeEd = null, shapeEd = null, gridLayer, tileLayer, previewLayer, spawnMarker, drawMode = null;
const lmEds = [];
const canvasR = L.canvas({ padding: 0.2 });

function initMap() {
  map = L.map("map", { zoomControl: true, preferCanvas: true }).setView([38.86, 141.35], 12);
  const osm = L.tileLayer(S.cfg.tile_url, { maxZoom: 19, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' }).addTo(map);
  const gsi = L.tileLayer("https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png", { maxZoom: 18, attribution: '<a href="https://maps.gsi.go.jp/development/ichiran.html">地理院タイル</a>' });
  const photo = L.tileLayer("https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg", { maxZoom: 18, attribution: '<a href="https://maps.gsi.go.jp/development/ichiran.html">地理院タイル(写真)</a>' });
  const landcover = L.tileLayer("/api/aerial/{z}/{x}/{y}.png", { minZoom: 13, maxZoom: 19, maxNativeZoom: 16, opacity: 0.75,
    attribution: '土地利用の推定: 国土地理院 シームレス空中写真 / Sentinel-2 cloudless 2016 (EOX, CC BY 4.0)' });
  L.control.layers({ "OpenStreetMap": osm, "地理院地図": gsi, "航空写真(地理院)": photo }, { "土地利用の推定(航空写真)": landcover }, { position: "topright" }).addTo(map);
  L.control.scale({ imperial: false }).addTo(map);
  gridLayer = L.layerGroup().addTo(map);
  tileLayer = L.layerGroup().addTo(map);

  const Tool = L.Control.extend({
    options: { position: "topleft" },
    onAdd() {
      const d = L.DomUtil.create("div", "mtool");
      d.innerHTML = `<button data-m="range" class="area-only" title="生成範囲を描く(ドラッグ)">□</button>
        <button data-m="poly" class="area-only" title="生成範囲を多角形で描く(クリックで頂点。最初の点をクリックかダブルクリックで閉じる)">⬠</button>
        <button data-m="free" class="area-only" title="生成範囲をフリーハンドで描く(ドラッグ)">✎</button>
        <button data-m="landmark" title="ランドマークを描く(ドラッグ)">★</button>
        <button data-m="spawn" title="スポーン地点を置く(クリック)">✚</button>
        <button data-m="partial" title="一部だけ作り直す範囲を描く(ドラッグ)">⟳</button>
        <button data-a="fit" title="範囲全体を表示">⌖</button>
        <input type="range" min="0" max="100" value="70" title="プレビューの濃さ" id="prev-op">`;
      L.DomEvent.disableClickPropagation(d); L.DomEvent.disableScrollPropagation(d);
      d.addEventListener("click", e => {
        const b = e.target.closest("button"); if (!b) return;
        if (b.dataset.a === "fit") return fitRange();
        setDrawMode(drawMode === b.dataset.m ? null : b.dataset.m);
      });
      d.querySelector("#prev-op").addEventListener("input", e => previewLayer && previewLayer.setOpacity(e.target.value / 100));
      return d;
    },
  });
  map.addControl(new Tool());

  let start = null, temp = null;
  map.on("mousedown", e => {
    if (!["range", "landmark", "partial"].includes(drawMode)) return;
    start = e.latlng;
    temp = L.rectangle([start, start], { color: { range: "#1f6fd1", landmark: "#e07b00", partial: "#c62828" }[drawMode], weight: 2, dashArray: "4", interactive: false }).addTo(map);
  });
  map.on("mousemove", e => { if (start && temp) temp.setBounds([start, e.latlng]); });
  map.on("mouseup", e => {
    if (!start) return;
    const b = L.latLngBounds(start, e.latlng); temp.remove(); temp = null; start = null;
    const mode = drawMode; setDrawMode(null);
    if (Math.abs(b.getNorth() - b.getSouth()) < 1e-4 || Math.abs(b.getEast() - b.getWest()) < 1e-4) return;
    const bb = [b.getSouth(), b.getWest(), b.getNorth(), b.getEast()];
    if (mode === "range") setRange(bb);
    else if (mode === "partial") setPartial(bb);
    else addLandmark(bb);
  });
  // polygon: click the vertices; click the first one again (or double-click) to close
  let poly = [], polyLine = null, rubber = null;
  const polyReset = () => { poly = []; [polyLine, rubber].forEach(l => l && l.remove()); polyLine = rubber = null; };
  const polyClose = () => {
    const pts = poly.slice(); polyReset(); setDrawMode(null);
    if (pts.length >= 3) setShape(pts); else toast("頂点が 3 つ以上必要です", "err");
  };
  map.on("click", e => {
    if (drawMode !== "poly") return;
    if (poly.length >= 3 && map.latLngToContainerPoint(poly[0]).distanceTo(e.containerPoint) < 10) return polyClose();
    const last = poly[poly.length - 1];
    if (last && map.latLngToContainerPoint(last).distanceTo(e.containerPoint) < 3) return;  // the double-click's 2nd click
    poly.push([e.latlng.lat, e.latlng.lng]);
    if (!polyLine) polyLine = L.polyline(poly, { color: "#1f6fd1", weight: 2, interactive: false }).addTo(map); else polyLine.setLatLngs(poly);
  });
  map.on("dblclick", () => { if (drawMode === "poly" && poly.length >= 3) polyClose(); });
  map.on("mousemove", e => {
    if (drawMode !== "poly" || !poly.length) return;
    const ll = [poly[poly.length - 1], [e.latlng.lat, e.latlng.lng], ...(poly.length >= 2 ? [poly[0]] : [])];
    if (!rubber) rubber = L.polyline(ll, { color: "#1f6fd1", weight: 1, dashArray: "4", interactive: false }).addTo(map); else rubber.setLatLngs(ll);
  });
  // freehand: drag; the outline is closed and simplified on release
  let free = null, freeLine = null;
  map.on("mousedown", e => {
    if (drawMode !== "free") return;
    free = [e.containerPoint]; freeLine = L.polyline([e.latlng], { color: "#1f6fd1", weight: 2, interactive: false }).addTo(map);
  });
  map.on("mousemove", e => {
    if (!free) return;
    if (e.containerPoint.distanceTo(free[free.length - 1]) < 3) return;
    free.push(e.containerPoint); freeLine.addLatLng(e.latlng);
  });
  map.on("mouseup", () => {
    if (!free) return;
    const px = L.LineUtil.simplify(free, 2); free = null; freeLine.remove(); freeLine = null; setDrawMode(null);
    if (px.length < 3) return toast("もう少し大きく描いてください", "err");
    setShape(px.slice(0, 2000).map(p => { const ll = map.containerPointToLatLng(p); return [ll.lat, ll.lng]; }));
  });
  document.addEventListener("keydown", e => { if (e.key === "Escape" && drawMode === "poly") { polyReset(); setDrawMode(null); } });

  map.on("click", e => {
    if (drawMode !== "spawn") return;
    setSpawn([e.latlng.lat, e.latlng.lng]); setDrawMode(null);
  });
}

function setDrawMode(m) {
  drawMode = m;
  $$(".mtool button[data-m]").forEach(b => b.classList.toggle("on", b.dataset.m === m));
  const c = map.getContainer();
  c.classList.toggle("drawing", !!m);
  if (["range", "landmark", "partial", "free"].includes(m)) map.dragging.disable(); else map.dragging.enable();
  if (m === "poly") map.doubleClickZoom.disable(); else map.doubleClickZoom.enable();
  if (m === "poly") return toast("クリックで頂点を置き、最初の点をクリック(またはダブルクリック)で閉じます。Esc で取り消し");
  if (m === "free") return toast("地図をドラッグして形を描きます。離すと閉じます");
  if (m) toast(m === "spawn" ? "地図をクリックしてスポーン地点を置きます" : "地図をドラッグして四角を描きます");
}

// Rectangle with corner handles and a move handle.
class RectEditor {
  constructor(bbox, opts) {
    this.opts = opts; this.bbox = bbox.slice();
    const lm = opts.kind === "landmark";
    this.rect = L.rectangle(this.bounds(), { color: lm ? "#e07b00" : "#1f6fd1", weight: 2, fillOpacity: lm ? 0.12 : 0.05, interactive: false }).addTo(map);
    const icon = cls => L.divIcon({ className: cls + (lm ? " lm" : ""), html: cls === "h-move" ? "✥" : "" });
    this.corners = [0, 1, 2, 3].map(i => {
      const m = L.marker(this.cornerLatLng(i), { draggable: true, icon: icon("h-corner"), keyboard: false }).addTo(map);
      m.on("drag", e => this.dragCorner(i, e.target.getLatLng()));
      m.on("dragend", () => this.changed());
      return m;
    });
    this.mover = L.marker(this.center(), { draggable: true, icon: icon("h-move"), keyboard: false }).addTo(map);
    this.mover.on("dragstart", e => { this._m0 = e.target.getLatLng(); this._b0 = this.bbox.slice(); });
    this.mover.on("drag", e => {
      const p = e.target.getLatLng(), dLat = p.lat - this._m0.lat, dLng = p.lng - this._m0.lng;
      this.bbox = [this._b0[0] + dLat, this._b0[1] + dLng, this._b0[2] + dLat, this._b0[3] + dLng]; this.redraw(false);
    });
    this.mover.on("dragend", () => this.changed());
    if (opts.label) this.mover.bindTooltip(opts.label, { permanent: true, direction: "right", className: "lm-label", offset: [10, 0] });
  }
  bounds() { return [[this.bbox[0], this.bbox[1]], [this.bbox[2], this.bbox[3]]]; }
  center() { return [(this.bbox[0] + this.bbox[2]) / 2, (this.bbox[1] + this.bbox[3]) / 2]; }
  cornerLatLng(i) { const [s, w, n, e] = this.bbox; return [[s, w], [s, e], [n, e], [n, w]][i]; }
  dragCorner(i, p) {
    const b = this.bbox;
    if (i === 0) { b[0] = p.lat; b[1] = p.lng; } if (i === 1) { b[0] = p.lat; b[3] = p.lng; }
    if (i === 2) { b[2] = p.lat; b[3] = p.lng; } if (i === 3) { b[2] = p.lat; b[1] = p.lng; }
    this.redraw(true, i);
  }
  normalize() { const [s, w, n, e] = this.bbox; this.bbox = [Math.min(s, n), Math.min(w, e), Math.max(s, n), Math.max(w, e)]; }
  redraw(keepDragged = false, skip = -1) {
    this.rect.setBounds(this.bounds());
    this.corners.forEach((m, i) => { if (!(keepDragged && i === skip)) m.setLatLng(this.cornerLatLng(i)); });
    if (!keepDragged || skip >= 0) this.mover.setLatLng(this.center());
  }
  set(bbox) { this.bbox = bbox.slice(); this.redraw(); }
  setLabel(t) { this.mover.setTooltipContent(t); }
  changed() { this.normalize(); this.redraw(); this.opts.onChange(this.bbox.slice()); }
  layers() { return [this.rect, this.mover, ...this.corners]; }
  remove() { this.layers().forEach(l => l.remove()); }
}

// Polygon / freehand outline: vertex handles (when there are few) and a move handle.
class ShapeEditor {
  constructor(pts, onChange) {
    this.pts = pts.map(p => p.slice()); this.onChange = onChange;
    this.poly = L.polygon(this.pts, { color: "#1f6fd1", weight: 2, fillOpacity: 0.05, interactive: false }).addTo(map);
    const icon = cls => L.divIcon({ className: cls, html: cls === "h-move" ? "✥" : "" });
    this.handles = this.pts.length <= 80 ? this.pts.map((p, i) => {
      const m = L.marker(p, { draggable: true, icon: icon("h-vertex"), keyboard: false }).addTo(map);
      m.on("drag", e => { const q = e.target.getLatLng(); this.pts[i] = [q.lat, q.lng]; this.poly.setLatLngs(this.pts); });
      m.on("dragend", () => this.changed());
      return m;
    }) : [];
    this.mover = L.marker(this.center(), { draggable: true, icon: icon("h-move"), keyboard: false }).addTo(map);
    this.mover.on("dragstart", e => { this._m0 = e.target.getLatLng(); this._p0 = this.pts.map(p => p.slice()); });
    this.mover.on("drag", e => {
      const q = e.target.getLatLng(), dLat = q.lat - this._m0.lat, dLng = q.lng - this._m0.lng;
      this.pts = this._p0.map(p => [p[0] + dLat, p[1] + dLng]); this.poly.setLatLngs(this.pts);
      this.handles.forEach((m, i) => m.setLatLng(this.pts[i]));
    });
    this.mover.on("dragend", () => this.changed());
  }
  center() { const b = L.latLngBounds(this.pts); return b.getCenter(); }
  layers() { return [this.poly, this.mover, ...this.handles]; }
  changed() { this.mover.setLatLng(this.center()); this.onChange(this.pts.map(p => p.slice())); }
  remove() { this.layers().forEach(l => l.remove()); }
}

function shapeBounds(pts) {
  const la = pts.map(p => p[0]), lo = pts.map(p => p[1]);
  return [Math.min(...la), Math.min(...lo), Math.max(...la), Math.max(...lo)];
}
function setShape(pts, { fit = false } = {}) {
  S.shape = pts.map(p => [+p[0].toFixed(6), +p[1].toFixed(6)]);
  if (shapeEd) shapeEd.remove();
  shapeEd = new ShapeEditor(S.shape, q => setShape(q));
  setRange(shapeBounds(S.shape), { fit, keepShape: true });
}
function clearShape() { S.shape = null; if (shapeEd) { shapeEd.remove(); shapeEd = null; } }
function renderShape() {
  const on = !!S.shape;
  $("#shape-row").hidden = !on;
  if (on) $("#shape-text").textContent = `形: ${S.shape.length} 頂点`;
  $("#outside").value = S.region.outside;
  if (rangeEd) rangeEd.layers().forEach(l => (S.mode === "area" && !on) ? l.addTo(map) : l.remove());
  if (shapeEd) shapeEd.layers().forEach(l => S.mode === "area" ? l.addTo(map) : l.remove());
}

function setRange(bb, { fromInputs = false, fit = false, keepShape = false } = {}) {
  if (!keepShape) clearShape();
  S.bbox = bb.map(v => +v.toFixed(6));
  if (!rangeEd) rangeEd = new RectEditor(S.bbox, { kind: "range", onChange: b => setRange(b) });
  else rangeEd.set(S.bbox);
  renderShape();
  if (!fromInputs) { $("#b-s").value = S.bbox[0]; $("#b-w").value = S.bbox[1]; $("#b-n").value = S.bbox[2]; $("#b-e").value = S.bbox[3]; }
  if (fit) fitRange();
  clearPreview();
  refresh();
}
function fitRange() { if (S.bbox) map.fitBounds([[S.bbox[0], S.bbox[1]], [S.bbox[2], S.bbox[3]]], { padding: [30, 30] }); }

function addLandmark(bb, name) {
  const lm = { name: name || `ランドマーク ${S.landmarks.length + 1}`, bbox: bb.map(v => +v.toFixed(6)) };
  S.landmarks.push(lm);
  lm.ed = new RectEditor(lm.bbox, { kind: "landmark", label: lm.name, onChange: b => { lm.bbox = b.map(v => +v.toFixed(6)); refresh(); } });
  renderLandmarks(); refresh();
}
function removeLandmark(i) { S.landmarks[i].ed.remove(); S.landmarks.splice(i, 1); renderLandmarks(); refresh(); }
function renderLandmarks() {
  const ul = $("#lm-list");
  if (!S.landmarks.length) {
    ul.innerHTML = S.mode === "landmarks" ? '<li class="empty">なし — 地図で ★ を押して、作りたい場所を囲んでください</li>'
      : '<li class="empty">なし — ランドマークの外は圧縮されません</li>';
    return;
  }
  ul.innerHTML = "";
  S.landmarks.forEach((lm, i) => {
    const li = document.createElement("li");
    li.innerHTML = `<input value="${esc(lm.name)}" maxlength="40" aria-label="ランドマーク名"><button title="移動">⌖</button><button title="削除">✕</button>`;
    const [inp, go, del] = li.children;
    inp.addEventListener("change", () => { lm.name = inp.value; lm.ed.setLabel(lm.name); });
    go.addEventListener("click", () => map.fitBounds([[lm.bbox[0], lm.bbox[1]], [lm.bbox[2], lm.bbox[3]]], { padding: [40, 40] }));
    del.addEventListener("click", () => removeLandmark(i));
    ul.append(li);
  });
}
let partialLayer = null;
function setPartial(bb) {
  if (partialLayer) { partialLayer.remove(); partialLayer = null; }
  S.partial = bb;
  if (bb) {
    partialLayer = L.rectangle([[bb[0], bb[1]], [bb[2], bb[3]]], { color: "#c62828", weight: 2, dashArray: "6 4", fillOpacity: 0.08 })
      .bindTooltip("一部の作り直し(クリックで解除)", { sticky: true }).addTo(map);
    partialLayer.on("click", () => setPartial(null));
    toast("「生成」でこの範囲だけを作り直します(四角をクリックで解除)");
  }
  $("#btn-generate").textContent = bb ? "一部を作り直す" : "生成";
}
function setSpawn(p) {
  S.spawn = p ? [+p[0].toFixed(6), +p[1].toFixed(6)] : null;
  if (spawnMarker) { spawnMarker.remove(); spawnMarker = null; }
  if (S.spawn) {
    spawnMarker = L.marker(S.spawn, { draggable: true, title: "スポーン地点" }).addTo(map);
    spawnMarker.on("dragend", e => { const ll = e.target.getLatLng(); S.spawn = [+ll.lat.toFixed(6), +ll.lng.toFixed(6)]; renderSpawn(); });
  }
  renderSpawn();
}
function renderSpawn() {
  $("#spawn-text").textContent = S.spawn ? `${S.spawn[0].toFixed(5)}, ${S.spawn[1].toFixed(5)}`
    : S.mode === "landmarks" ? "最初のランドマークの中心" : "範囲の中心";
}

// ------------------------------------------------------------------ estimate & grid
let estSeq = 0;
const refresh = debounce(async () => {
  if (!hasRange()) {
    S.estimate = null; drawLayout(null);
    ["#st-size", "#st-tiles", "#st-bytes", "#st-time", "#st-y"].forEach(id => { $(id).textContent = "–"; });
    $("#st-warn").hidden = true; return;
  }
  const my = ++estSeq;
  try {
    const e = await api("/api/estimate", { method: "POST", json: { region: regionSpec(), params: paramOverrides(), preset: S.preset } });
    if (my !== estSeq) return;
    S.estimate = e; renderEstimate();
    drawGrid();
  } catch (ex) { if (my === estSeq) toast(ex.message, "err"); }
}, 450);

function renderEstimate() {
  const e = S.estimate; if (!e) return;
  $("#st-size").textContent = `${fmtNum(e.size_blocks[0])}×${fmtNum(e.size_blocks[1])}`;
  $("#st-tiles").textContent = fmtNum(e.tiles);
  $("#st-bytes").textContent = "約 " + fmtBytes(e.bytes);
  $("#st-time").textContent = "約 " + fmtTime(e.seconds);
  $("#st-y").textContent = `${Math.round(e.y_range[0])}〜${Math.round(e.y_range[1])}`;
  const over = e.bytes > S.cfg.budget_bytes || e.seconds > S.cfg.max_seconds;
  $("#stats").classList.toggle("over", over);
  $("#st-bytes").parentElement.classList.toggle("over", e.bytes > S.cfg.budget_bytes);
  $("#st-time").parentElement.classList.toggle("over", e.seconds > S.cfg.max_seconds);
  $("#st-warn").hidden = !e.warnings.length; $("#st-warn-n").textContent = e.warnings.length;
  $("#rec-scale").textContent = e.recommended_scale;
  $("#rec-reasons").innerHTML = e.reasons.map(r => `<li>${esc(r)}</li>`).join("");
  $("#scale-val").textContent = S.region.scale ? S.region.scale : `自動(${e.scale})`;
  const v = e.vertical, el = e.elevation;
  $("#elev-info").textContent = `標高 ${Math.round(el.min)}〜${Math.round(el.max)} m → y ${Math.round(e.y_range[0])}〜${Math.round(e.y_range[1])}` +
    (v.knee_lo < 1e8 ? `(${Math.round(v.knee_lo)} m より上は 1 ブロック = ${v.upper_m_per_block.toFixed(2)} m)` : "") + ` / 標高データ: ${e.dem === "gsi" ? "国土地理院" : "世界(AWS)"}`;
}

const drawGrid = debounce(async () => {
  gridLayer.clearLayers();
  if (S.mode === "landmarks") { S.layout = S.estimate && S.estimate.layout; drawLayout(S.layout); return; }
  if (!$("#show-grid").checked || !S.bbox || !S.estimate) return;
  if (S.estimate.tiles > 6000) return;
  try {
    const g = await api("/api/grid", { method: "POST", json: { region: { ...regionSpec(), scale: S.estimate.scale } } });
    const style = { color: "#1f6fd1", weight: 1, opacity: 0.35, interactive: false, renderer: canvasR };
    g.lines.forEach(l => L.polyline(l, style).addTo(gridLayer));
    S.grid = g;
  } catch (ex) { /* overlay is optional */ }
}, 300);

// ------------------------------------------------------------------ forms (params)
function bindParams() {
  $("#gsi-bld").addEventListener("change", e => {
    const src = new Set(S.params.buildings.sources || ["osm"]);
    e.target.checked ? src.add("gsi") : src.delete("gsi");
    S.params.buildings.sources = ["osm", "gsi"].filter(x => src.has(x)); refresh();
  });
  $$("[data-p]").forEach(el => {
    const path = el.dataset.p;
    const ev = el.type === "range" || el.type === "number" ? "input" : "change";
    el.addEventListener(ev, () => {
      let v = el.type === "checkbox" ? el.checked : el.type === "number" || el.type === "range" ? +el.value : el.value;
      setPath(S.params, path, v);
      if (path === "vegetation.climate") { S.params.vegetation.species = clone(S.meta.climates[v].species); renderSpecies(); }
      renderParamValues(); refresh();
    });
  });
}
function renderParams() {
  $$("[data-p]").forEach(el => {
    const v = getPath(S.params, el.dataset.p);
    if (el.type === "checkbox") el.checked = !!v; else if (v != null) el.value = v;
  });
  renderSpecies(); renderParamValues(); renderGsi();
}
function renderGsi() { $("#gsi-bld").checked = (S.params.buildings.sources || []).includes("gsi"); }
function renderParamValues() { $$("[data-v]").forEach(el => { el.textContent = getPath(S.params, el.dataset.v); }); }
const SPECIES = { cedar: "スギ", oak: "広葉樹", birch: "シラカバ", acacia: "アカシア", jungle: "熱帯の木" };
function renderSpecies() {
  const sp = S.params.vegetation.species, box = $("#species");
  box.innerHTML = "";
  Object.keys(SPECIES).forEach(k => {
    const lab = document.createElement("label"); lab.className = "slider";
    lab.innerHTML = `${SPECIES[k]} <b>${sp[k] || 0}%</b><input type="range" min="0" max="100" step="5" value="${sp[k] || 0}">`;
    lab.querySelector("input").addEventListener("input", e => { sp[k] = +e.target.value; lab.querySelector("b").textContent = sp[k] + "%"; refresh(); });
    box.append(lab);
  });
}

// ------------------------------------------------------------------ scale tab
function bindScale() {
  const sc = $("#scale");
  sc.addEventListener("change", () => {
    S.region.scale = parseScale(sc.value);
    sc.value = S.region.scale ?? "";  // show the value rounded to 0.1 m
    $("#scale-val").textContent = S.region.scale || "自動"; refresh();
  });
  $("#scale-auto").addEventListener("click", () => { S.region.scale = null; sc.value = ""; $("#scale-val").textContent = "自動"; refresh(); });
  $("#rec-use").addEventListener("click", () => { if (!S.estimate) return; S.region.scale = parseScale(S.estimate.recommended_scale); sc.value = S.region.scale; refresh(); });
  $("#projection").addEventListener("change", e => { S.region.projection = e.target.value; refresh(); });
  $("#compress").addEventListener("input", e => { S.region.compress = +e.target.value; $("#k-val").textContent = e.target.value; refresh(); });
  $("#blend").addEventListener("input", e => { S.region.blend_m = +e.target.value; refresh(); });
  $("#warp").addEventListener("change", e => { S.region.warp = e.target.value; refresh(); });
  $("#gap").addEventListener("input", e => { const v = +e.target.value; if (v >= 50) { S.region.gap_m = v; refresh(); } });
  $("#overlap").addEventListener("input", e => { const v = +e.target.value; if (v >= 0 && v <= 50) { S.region.overlap_pct = v; refresh(); } });
  $$("#mode button").forEach(b => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $("#layout").addEventListener("click", () => { if (S.layoutPreview) window.open(S.layoutPreview.url, "_blank", "noopener"); });
  new ResizeObserver(() => drawLayout(S.layout)).observe($("#layout"));
  $("#vmode").addEventListener("change", e => { S.region.vertical_mode = e.target.value; $("#vscale").disabled = e.target.value !== "linear"; refresh(); });
  $("#vscale").addEventListener("input", e => { S.region.vscale = +e.target.value; refresh(); });
  $("#show-grid").addEventListener("change", drawGrid);
}
function renderScale() {
  $("#scale").value = S.region.scale ?? "";
  $("#projection").value = S.region.projection; $("#compress").value = S.region.compress; $("#k-val").textContent = S.region.compress;
  $("#blend").value = S.region.blend_m; $("#vmode").value = S.region.vertical_mode; $("#vscale").value = S.region.vscale;
  $("#vscale").disabled = S.region.vertical_mode !== "linear";
}

// ------------------------------------------------------------------ game tab
const RULES = { doDaylightCycle: "昼夜の進行", doWeatherCycle: "天候の変化", keepInventory: "所持品を保持", doMobSpawning: "モブの出現",
  doFireTick: "炎の延焼", tntExplodes: "TNT の爆発", pvp: "PvP", showCoordinates: "座標を表示", doImmediateRespawn: "即座にリスポーン", mobGriefing: "モブによる破壊" };
function renderGame() {
  const g = S.game;
  $$("[data-g]").forEach(el => {
    let v = getPath(g, el.dataset.g);
    if (el.type === "checkbox") el.checked = el.dataset.bool ? String(v) === "true" : !!v; else if (v != null) el.value = v;
  });
  const rules = $("#rules"); rules.innerHTML = "";
  Object.entries(RULES).forEach(([k, label]) => {
    const lab = document.createElement("label");
    const cur = g.gamerules[k];
    lab.innerHTML = `<input type="checkbox" ${cur === undefined ? "" : cur ? "checked" : ""}> ${label}${cur === undefined ? " <small>(既定)</small>" : ""}`;
    lab.querySelector("input").addEventListener("change", e => { g.gamerules[k] = e.target.checked; renderGame(); });
    rules.append(lab);
  });
  const ul = $("#players"); ul.innerHTML = "";
  const roleName = { operator: "オペレーター", member: "メンバー", visitor: "見学者" };
  Object.entries(g.players).forEach(([n, role]) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="grow">${esc(n)}</span><select>${Object.entries(roleName).map(([k, v]) => `<option value="${k}" ${k === role ? "selected" : ""}>${v}</option>`).join("")}</select><button title="削除">✕</button>`;
    li.querySelector("select").addEventListener("change", e => { g.players[n] = e.target.value; });
    li.querySelector("button").addEventListener("click", () => { delete g.players[n]; renderGame(); });
    ul.append(li);
  });
  g.banned.forEach((n, i) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="grow">⛔ ${esc(n)}(出入り禁止)</span><button title="解除">✕</button>`;
    li.querySelector("button").addEventListener("click", () => { g.banned.splice(i, 1); renderGame(); });
    ul.append(li);
  });
  if (!ul.children.length) ul.innerHTML = '<li class="empty">なし — 全員が「既定の権限」になります</li>';
  $("#g-note").hidden = !g.lan_workaround;
}
function bindGame() {
  $$("[data-g]").forEach(el => el.addEventListener("change", () => {
    let v = el.type === "checkbox" ? (el.dataset.bool ? String(el.checked) : el.checked) : el.value;
    setPath(S.game, el.dataset.g, v); renderGame();
  }));
  $("#pl-add").addEventListener("click", () => { const n = $("#pl-name").value.trim(); if (!n) return; S.game.players[n] = $("#pl-role").value; $("#pl-name").value = ""; renderGame(); });
  $("#pl-ban").addEventListener("click", () => { const n = $("#pl-name").value.trim(); if (!n) return; if (!S.game.banned.includes(n)) S.game.banned.push(n); delete S.game.players[n]; $("#pl-name").value = ""; renderGame(); });
  $("#g-target").addEventListener("change", async e => { S.gameTarget = e.target.value; await loadGame(); });
  $("#g-save").addEventListener("click", async () => {
    if (S.gameTarget === "__new__") { toast("これから生成するワールドの設定として保持しました(プロジェクトに保存されます)"); return; }
    try {
      const r = await api(`/api/worlds/${encodeURIComponent(S.gameTarget)}/game`, { method: "PUT", json: S.game });
      toast(r.restart_needed ? "保存しました。一部の設定はサーバーの再起動後に有効になります" : "保存しました");
    } catch (ex) { toast(ex.message, "err"); }
  });
}
async function loadGame() {
  if (S.gameTarget === "__new__") { S.game = S.newGame || clone(S.meta.game_defaults); S.newGame = S.game; }
  else { try { S.game = await api(`/api/worlds/${encodeURIComponent(S.gameTarget)}/game`); } catch (ex) { toast(ex.message, "err"); return; } }
  renderGame();
}

// ------------------------------------------------------------------ worlds tab
async function loadWorlds() {
  try { S.worlds = await api("/api/worlds"); } catch { return; }
  const ul = $("#worlds"); ul.innerHTML = "";
  const sel = $("#g-target"), cur = sel.value;
  sel.innerHTML = '<option value="__new__">これから生成するワールド</option>' + S.worlds.map(w => `<option value="${esc(w.name)}">${esc(w.name)}${w.active ? "(使用中)" : ""}</option>`).join("");
  sel.value = [...sel.options].some(o => o.value === cur) ? cur : "__new__";
  if (!S.worlds.length) ul.innerHTML = '<li class="empty">ワールドはまだありません</li>';
  S.worlds.forEach(w => {
    const li = document.createElement("li");
    const img = w.thumbnail ? `<img src="/api/worlds/${encodeURIComponent(w.name)}/thumbnail.png?t=${Math.round(w.modified)}" alt="">` : '<div class="noimg"></div>';
    li.innerHTML = `${img}<div><div class="wname">${esc(w.name)} ${w.active ? '<span class="badge">使用中</span>' : ""}</div>
      <div class="wmeta">${fmtBytes(w.bytes)} ・ ${new Date(w.modified * 1000).toLocaleString("ja-JP")}</div>
      <div class="wbtns">${w.active ? "" : '<button data-a="use">使う</button>'}<button data-a="export">書き出し</button><button data-a="backup">バックアップ</button>
      <button data-a="copy">複製</button>${w.active ? "" : '<button data-a="rename">名前</button><button data-a="delete">削除</button>'}
      ${w.bbox ? '<button data-a="show">地図</button>' : ""}</div></div>`;
    li.querySelector(".wbtns").addEventListener("click", async e => {
      const b = e.target.closest("button"); if (!b) return;
      const btns = li.querySelectorAll(".wbtns button");  // no second click while the first one runs
      btns.forEach(x => x.disabled = true);
      try { await worldAction(w, b.dataset.a); } finally { btns.forEach(x => x.disabled = false); }
    });
    ul.append(li);
  });
  loadBackups();
}
async function worldAction(w, a) {
  const n = encodeURIComponent(w.name);
  try {
    if (a === "use") {
      if (!(await confirmDlg("ワールドの切り替え", `サーバーを「${w.name}」に切り替えます。接続中のプレイヤーは切断されます。`))) return;
      toast("切り替えています…"); await api(`/api/worlds/${n}/activate`, { method: "POST" }); toast(`「${w.name}」に切り替えました`);
    } else if (a === "export") { location.href = `/api/worlds/${n}/export`; toast("書き出しを開始しました"); return; }
    else if (a === "backup") { const r = await api(`/api/worlds/${n}/backup`, { method: "POST" }); toast(`バックアップしました: ${r.file}`); }
    else if (a === "copy") { const nn = await promptDlg("複製", "新しいワールド名", `${w.name} のコピー`); if (!nn) return; await api(`/api/worlds/${n}/copy`, { method: "POST", json: { new: nn } }); toast("複製しました"); }
    else if (a === "rename") { const nn = await promptDlg("名前の変更", "新しいワールド名", w.name); if (!nn || nn === w.name) return; await api(`/api/worlds/${n}/rename`, { method: "POST", json: { new: nn } }); toast("名前を変えました"); }
    else if (a === "delete") {
      const r = await confirmDlg("ワールドの削除", `「${w.name}」を削除します。確認のためワールド名を入力してください。`, { input: true, check: "削除の前にバックアップを取る" });
      if (!r) return;
      toast(r.check ? "バックアップを取ってから削除しています…" : "削除しています…");
      const res = await api(`/api/worlds/${n}/delete`, { method: "POST", json: { confirm: r.input, backup: r.check } });
      toast(res.backup ? `削除しました(バックアップ: ${res.backup})` : "削除しました");
    } else if (a === "show") { const b = w.bbox; map.fitBounds([[b[0], b[1]], [b[2], b[3]]]); return; }
  } catch (ex) { toast(ex.message, "err"); }
  loadWorlds(); pollServer();
}
async function loadBackups() {
  let list = []; try { list = await api("/api/backups"); } catch { return; }
  const ul = $("#backups"); ul.innerHTML = list.length ? "" : '<li class="empty">なし</li>';
  list.slice(0, 40).forEach(b => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="grow">${esc(b.world)} / ${esc(b.file)} (${fmtBytes(b.bytes)})</span><button>別名で戻す</button>`;
    li.querySelector("button").addEventListener("click", async () => {
      const nn = await promptDlg("バックアップから戻す", "戻す先のワールド名(新しい名前)", `${b.world} 復元`); if (!nn) return;
      try { await api("/api/backups/restore", { method: "POST", json: { world: b.world, file: b.file, as: nn } }); toast("戻しました"); loadWorlds(); } catch (ex) { toast(ex.message, "err"); }
    });
    ul.append(li);
  });
}
async function loadJobs() {
  let list = []; try { list = await api("/api/jobs"); } catch { return; }
  const ul = $("#jobs"); ul.innerHTML = list.length ? "" : '<li class="empty">なし</li>';
  const st = { done: "完了", failed: "失敗", cancelled: "取消", interrupted: "中断", running: "実行中", queued: "待機" };
  list.slice(0, 30).forEach(j => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="grow">${esc(j.name || "")} ${j.kind === "generate" ? "→ " + esc(j.world) : "(プレビュー)"} ・ ${st[j.status] || j.status} ${j.progress[1] ? `${j.progress[0]}/${j.progress[1]}` : ""}</span>
      ${["interrupted", "failed", "cancelled"].includes(j.status) ? '<button data-a="resume">再開</button>' : ""}${j.result && j.result.preview ? '<button data-a="show">表示</button>' : ""}${["running", "queued"].includes(j.status) ? "" : '<button data-a="del">✕</button>'}`;
    li.addEventListener("click", async e => {
      const b = e.target.closest("button"); if (!b) return;
      try {
        if (b.dataset.a === "resume") { const r = await api(`/api/jobs/${j.id}/resume`, { method: "POST" }); followJob(r); }
        if (b.dataset.a === "show") showPreview(j);
        if (b.dataset.a === "del") { await api(`/api/jobs/${j.id}`, { method: "DELETE" }); loadJobs(); }
      } catch (ex) { toast(ex.message, "err"); }
    });
    ul.append(li);
  });
}
function bindWorlds() {
  $("#w-import").addEventListener("change", async e => {
    const f = e.target.files[0]; if (!f) return;
    const fd = new FormData(); fd.append("file", f);
    toast(`「${f.name}」を読み込んでいます…`);
    try { const r = await api("/api/worlds/import", { method: "POST", body: fd }); toast(`読み込みました: ${r.name}`); loadWorlds(); }
    catch (ex) { toast(ex.message, "err"); }
    e.target.value = "";
  });
  $("#d-jobs").addEventListener("toggle", e => e.target.open && loadJobs());
  $("#d-bds").addEventListener("toggle", e => e.target.open && renderBds());
  $("#bds-check").addEventListener("click", async () => {
    try {
      const u = await api("/api/bds/updates");
      $("#bds-info").textContent = `使用中: ${u.current || "不明"} / 最新: ${u.latest}` + (u.update_available ? "(更新があります)" : "(最新です)");
      $("#bds-update").hidden = !u.update_available;
    } catch (ex) { toast(ex.message, "err"); }
  });
  $("#bds-install").addEventListener("click", async () => {
    if (!$("#bds-eula").checked) { toast("EULA とプライバシーポリシーへの同意が必要です", "warn"); return; }
    if (!(await confirmDlg("BDS の更新", "バックアップを取ってからサーバーを止めて更新します。うまく起動しない場合は元の版に戻します。"))) return;
    toast("更新しています…(数分かかることがあります)");
    try { const r = await api("/api/bds/install", { method: "POST", json: { accept_eula: true } }); toast(`更新しました: ${r.version}`); renderBds(); }
    catch (ex) { toast(ex.message, "err"); }
  });
}
async function renderBds() { try { const s = await api("/api/server"); $("#bds-info").textContent = `使用中の版: ${s.version || "不明"}`; } catch {} }

// ------------------------------------------------------------------ jobs
async function startJob(kind) {
  if (!hasRange()) { toast(S.mode === "landmarks" ? "先にランドマークを 1 つ以上描いてください" : "先に生成範囲を指定してください", "warn"); return; }
  const e = S.estimate;
  if (e && (e.bytes > S.cfg.budget_bytes || e.seconds > S.cfg.max_seconds)) {
    if (!(await confirmDlg("上限を超えています", `推定 ${fmtBytes(e.bytes)}、${fmtTime(e.seconds)} です。このまま実行しますか?`))) return;
  }
  const extra = { kind };
  if (kind === "generate") {
    const w = ($("#w-target").value || S.name).trim();
    if (!w) { toast("生成先のワールド名を入力してください", "warn"); return; }
    const exists = S.worlds.find(x => x.name === w);
    if (S.partial && !exists) { toast("一部の作り直しは、既にあるワールドにだけ使えます", "warn"); return; }
    const msg = exists ? `既にあるワールド「${w}」の、${S.partial ? "赤い枠の" : "この"}範囲のチャンクを作り直します(プレイヤーが建てた物も上書きされます)。書き込み前に自動でバックアップを取ります。` + (exists.active ? "書き込みの間だけサーバーを止めます。" : "")
      : `新しいワールド「${w}」を作ります。`;
    if (!(await confirmDlg("生成", msg))) return;
    extra.world = w;
    if (S.partial) extra.area_bbox = S.partial;
  }
  try { followJob(await api("/api/jobs", { method: "POST", json: body(extra) })); }
  catch (ex) { toast(ex.message, "err"); }
}
function followJob(j) {
  S.job = j; setJobUI(true);
  $("#log-job").textContent = "";
  if (S.jobES) S.jobES.close();
  prepareTileOverlay(j);
  const es = new EventSource(`/api/jobs/${j.id}/events`);
  S.jobES = es;
  es.addEventListener("log", ev => {
    const msg = JSON.parse(ev.data).msg;
    appendLog("#log-job", msg);
    // show data download steps in the bar while tiles have not started yet
    if (/^(OSM|国土地理院|elevation|features|GSI)/.test(msg) && !/^tiles/.test(msg)) $("#prog-text").textContent = msg.slice(0, 80);
  });
  es.addEventListener("progress", ev => {
    const d = JSON.parse(ev.data);
    const pct = d.total ? Math.round(d.done / d.total * 100) : 0;
    $("#prog-fill").style.width = pct + "%";
    $("#prog-text").textContent = `${d.done}/${d.total} 区画 ${pct}%` + (d.eta != null ? ` 残り ${fmtTime(d.eta)}` : "");
    if (d.tile) markTile(d.tile);
  });
  es.addEventListener("status", ev => { const d = JSON.parse(ev.data); if (d.status === "running") $("#prog-text").textContent = "準備中(データの取得など)…"; });
  es.addEventListener("end", ev => {
    es.close(); S.jobES = null; const d = JSON.parse(ev.data); S.job = d; setJobUI(false);
    if (d.status === "done") {
      $("#prog-fill").style.width = "100%"; $("#prog-text").textContent = `完了(${fmtTime(d.result.seconds)})`;
      toast(d.kind === "generate" ? `「${d.world}」の生成が終わりました` : "プレビューができました");
      showPreview(d); if (d.kind === "generate") loadWorlds();
    } else if (d.status === "cancelled") { $("#prog-text").textContent = "キャンセルしました"; }
    else { $("#prog-text").textContent = "失敗しました"; toast(d.error || "失敗しました", "err"); }
    tileLayer.clearLayers(); loadJobs();
  });
  es.onerror = () => { /* EventSource retries automatically */ };
}
function setJobUI(running) {
  $("#btn-preview").disabled = running; $("#btn-generate").disabled = running; $("#btn-cancel").disabled = !running;
}
async function prepareTileOverlay(j) {
  tileLayer.clearLayers(); S.tileRects = {};
  try {
    const g = await api("/api/grid", { method: "POST", json: { region: j.project ? j.project.region : { ...regionSpec(), scale: S.estimate && S.estimate.scale } } });
    g.tiles.forEach(([tx, tz, s, w, n, e]) => {
      S.tileRects[`${tx},${tz}`] = L.rectangle([[s, w], [n, e]], { renderer: canvasR, weight: 0, fillColor: "#2f7a3e", fillOpacity: 0, interactive: false }).addTo(tileLayer);
    });
  } catch {}
}
function markTile(t) { const r = S.tileRects && S.tileRects[`${t[0]},${t[1]}`]; if (r) r.setStyle({ fillOpacity: 0.35 }); }
function showPreview(j) {
  if (!j.result || !j.result.preview_bounds) return;
  clearPreview();
  if (j.mode === "landmarks") {
    // a landmark map has no place on the real map: show it in the layout box instead
    const img = new Image();
    img.onload = () => { S.layoutPreview = { img, area: j.result.preview_area, url: img.src }; drawLayout(S.layout); };
    img.src = `/api/jobs/${j.id}/preview.png?t=${Date.now()}`;
    if (S.mode !== "landmarks") setMode("landmarks");
    toast("プレビューは「範囲」タブの配置図に表示しています(クリックで拡大)");
    return;
  }
  previewLayer = L.imageOverlay(`/api/jobs/${j.id}/preview.png?t=${Date.now()}`, j.result.preview_bounds, { opacity: $("#prev-op").value / 100 }).addTo(map);
  if (S.landmarks.length && S.mode === "area") toast("ランドマークで圧縮しているため、プレビューは地図と位置がずれて見えます(圧縮後のマップをそのまま表示しています)", "warn");
}
function clearPreview() {
  if (previewLayer) { previewLayer.remove(); previewLayer = null; }
  if (S.layoutPreview) { S.layoutPreview = null; drawLayout(S.layout); }
}

// ------------------------------------------------------------------ landmark map: mode and layout
function setMode(m) {
  S.mode = m === "landmarks" ? m : "area";
  const app = $("#app");
  app.classList.toggle("mode-landmarks", S.mode === "landmarks"); app.classList.toggle("mode-area", S.mode === "area");
  $$("#mode button").forEach(b => { const on = b.dataset.mode === S.mode; b.classList.toggle("on", on); b.setAttribute("aria-checked", on); });
  $("#lm-hint").textContent = S.mode === "landmarks" ? "作る場所(地図で ★)。間は自然につなぎます" : "等倍で残す範囲(地図で ★)";
  renderShape();
  gridLayer.clearLayers(); S.layout = null;
  clearPreview(); renderLandmarks(); renderSpawn(); drawLayout(null); refresh();
}
function drawLayout(lay) {
  const cv = $("#layout"); if (!cv || S.mode !== "landmarks") return;
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (!W || !H) return;
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  const note = $("#layout-note");
  if (!lay) { note.textContent = S.landmarks.length ? "配置図: 計算中…" : "配置図: ランドマークを 1 つ以上描いてください"; return; }
  const css = getComputedStyle(document.documentElement);
  const [X0, Z0, X1, Z1] = lay.bounds, pad = 6;
  const k = Math.min((W - 2 * pad) / (X1 - X0), (H - 2 * pad) / (Z1 - Z0));
  const ox = (W - (X1 - X0) * k) / 2, oz = (H - (Z1 - Z0) * k) / 2;
  const px = x => ox + (x - X0) * k, pz = z => oz + (z - Z0) * k;
  g.fillStyle = css.getPropertyValue("--panel"); g.fillRect(px(X0), pz(Z0), (X1 - X0) * k, (Z1 - Z0) * k);
  const pv = S.layoutPreview;
  if (pv) { const [a0, b0, a1, b1] = pv.area; g.drawImage(pv.img, px(a0), pz(b0), (a1 - a0) * k, (b1 - b0) * k); }
  const c = lay.rects.map(r => [px((r.x0 + r.x1) / 2), pz((r.z0 + r.z1) / 2)]);
  g.setLineDash([4, 3]); g.strokeStyle = css.getPropertyValue("--muted"); g.lineWidth = 1.5;
  lay.links.forEach(([i, j]) => { g.beginPath(); g.moveTo(...c[i]); g.lineTo(...c[j]); g.stroke(); });
  g.setLineDash([]);
  const lmc = css.getPropertyValue("--landmark").trim() || "#e07b00";
  g.font = "11px system-ui, sans-serif"; g.textBaseline = "top";
  lay.rects.forEach(r => {
    g.strokeStyle = lmc; g.lineWidth = 1.5;
    if (!pv) { g.fillStyle = lmc + "33"; g.fillRect(px(r.x0), pz(r.z0), (r.x1 - r.x0) * k, (r.z1 - r.z0) * k); }
    g.strokeRect(px(r.x0), pz(r.z0), (r.x1 - r.x0) * k, (r.z1 - r.z0) * k);
    g.fillStyle = css.getPropertyValue("--ink"); g.fillText(r.name, px(r.x0) + 2, pz(r.z0) + 2, Math.max(30, (r.x1 - r.x0) * k));
  });
  note.textContent = `配置図: ${fmtNum(X1 - X0)}×${fmtNum(Z1 - Z0)} ブロック・つなぎ ${fmtNum(lay.gap)} ブロック` +
    (lay.overlaps && lay.overlaps.length ? `・重なり ${lay.overlaps.length} か所` : "") + (pv ? "・プレビュー表示中" : "");
}
function appendLog(sel, line) {
  const el = $(sel); el.textContent += line + "\n";
  if (el.textContent.length > 200000) el.textContent = el.textContent.slice(-150000);
  el.scrollTop = el.scrollHeight;
}

// ------------------------------------------------------------------ server
async function pollServer() {
  try {
    const s = await api("/api/server");
    const label = { stopped: "停止中", starting: "起動中", running: "稼働中", stopping: "停止処理中", crashed: "異常終了" }[s.state] || s.state;
    $("#srv-dot").className = "dot " + s.state;
    $("#srv-text").textContent = `${label}${s.world ? " ・ " + s.world : ""}${s.state === "running" ? ` ・ ${s.players.length}人` : ""}`;
    $("#srv-text").title = s.players.join(", ");
    $("#srv-start").disabled = ["running", "starting"].includes(s.state);
    $("#srv-stop").disabled = ["stopped", "stopping"].includes(s.state);
    if (!s.installed) { $("#srv-text").textContent = "サーバー未インストール"; if (!S.setupShown) { S.setupShown = true; openSetup(); } }
  } catch { $("#srv-text").textContent = "サーバー: 不明"; }
}
function bindServer() {
  $("#srv-start").addEventListener("click", async () => { try { await api("/api/server/start", { method: "POST" }); toast("起動しています…"); } catch (ex) { toast(ex.message, "err"); } pollServer(); });
  $("#srv-stop").addEventListener("click", async () => {
    if (!(await confirmDlg("サーバーの停止", "ワールドを保存してから止めます。接続中のプレイヤーは切断されます。"))) return;
    try {
      let r = await api("/api/server/stop", { method: "POST" });
      if (r.result === "timeout" && await confirmDlg("止まりません", "30 秒たっても止まりませんでした。強制終了しますか?(保存されていない変更は失われます)"))
        r = await api("/api/server/stop?force=true", { method: "POST" });
      toast(r.result === "stopped" ? "止めました" : "止まっていません", r.result === "stopped" ? "" : "warn");
    } catch (ex) { toast(ex.message, "err"); }
    pollServer();
  });
  $("#srv-restart").addEventListener("click", async () => {
    if (!(await confirmDlg("サーバーの再起動", "接続中のプレイヤーは切断されます。"))) return;
    try { await api("/api/server/restart", { method: "POST" }); toast("再起動しています…"); } catch (ex) { toast(ex.message, "err"); }
    pollServer();
  });
  $("#console").addEventListener("submit", async e => {
    e.preventDefault(); const c = $("#console-in").value.trim(); if (!c) return;
    try { await api("/api/server/command", { method: "POST", json: { command: c } }); $("#console-in").value = ""; } catch (ex) { toast(ex.message, "err"); }
  });
}
function openServerLog() {
  if (S.srvES) return;
  $("#log-srv").textContent = "";
  S.srvES = new EventSource("/api/server/logs");
  S.srvES.addEventListener("line", ev => appendLog("#log-srv", JSON.parse(ev.data).line));
}

async function openSetup() {
  try {
    const sys = await api("/api/system");
    $("#setup-ips").textContent = `この PC の LAN のアドレス: ${sys.lan_ips.join(", ") || "不明"}(ダッシュボード: ポート ${sys.port})`;
    $("#setup-fw").textContent = sys.firewall.join("\n");
  } catch {}
  $("#dlg-setup").showModal();
}
function bindSetup() {
  $("#setup-install").addEventListener("click", async () => {
    if (!$("#setup-eula").checked) { $("#setup-err").textContent = "EULA とプライバシーポリシーへの同意が必要です"; return; }
    $("#setup-install").disabled = true; $("#setup-err").textContent = "ダウンロードしてインストールしています…";
    try { const r = await api("/api/bds/install", { method: "POST", json: { accept_eula: true } }); $("#dlg-setup").close(); toast(`サーバー ${r.version} を入れました`); pollServer(); loadWorlds(); }
    catch (ex) { $("#setup-err").textContent = ex.message; }
    $("#setup-install").disabled = false;
  });
}

// ------------------------------------------------------------------ dialogs
function confirmDlg(title, text, opts = {}) {
  return new Promise(res => {
    const d = $("#dlg-confirm");
    $("#cf-title").textContent = title; $("#cf-text").textContent = text;
    $("#cf-input").hidden = !opts.input; $("#cf-input").value = opts.value || ""; $("#cf-input").placeholder = opts.placeholder || "";
    $("#cf-check-wrap").hidden = !opts.check; $("#cf-check-text").textContent = opts.check || ""; $("#cf-check").checked = true;
    d.returnValue = "";
    d.onclose = () => {
      if (d.returnValue !== "ok") return res(false);
      res(opts.input || opts.check ? { input: $("#cf-input").value.trim(), check: $("#cf-check").checked } : true);
    };
    d.showModal(); if (opts.input) $("#cf-input").focus();
  });
}
async function promptDlg(title, text, value) { const r = await confirmDlg(title, text, { input: true, value }); return r ? r.input : null; }
function showLogin() { const d = $("#dlg-login"); if (!d.open) d.showModal(); }

// ------------------------------------------------------------------ projects
async function loadProjectList() {
  let list = []; try { list = await api("/api/projects"); } catch { return; }
  $("#p-list").innerHTML = '<option value="">― 保存したプロジェクト ―</option>' + list.map(p => `<option value="${esc(p.id)}">${esc(p.name || p.id)}</option>`).join("");
  if (S.projectId) $("#p-list").value = S.projectId;
}
async function saveProject() {
  if (!hasRange()) { toast(S.mode === "landmarks" ? "ランドマークがありません" : "生成範囲がありません", "warn"); return; }
  const id = (S.name || "project").replace(/[^A-Za-z0-9぀-ヿ一-鿿_\- ]/g, "_").slice(0, 48);
  try {
    await api(`/api/projects/${encodeURIComponent(id)}`, { method: "PUT", json: { ...body(), game: S.newGame, ui: { view: [map.getCenter().lat, map.getCenter().lng, map.getZoom()], region: S.region } } });
    S.projectId = id; toast(`保存しました: ${id}`); loadProjectList();
  } catch (ex) { toast(ex.message, "err"); }
}
async function loadProject(id) {
  try {
    const d = await api(`/api/projects/${encodeURIComponent(id)}`);
    S.projectId = id; S.name = d.name; $("#p-name").value = d.name;
    S.preset = d.preset || "satoyama"; $("#preset").value = S.preset;
    S.params = merge(basePresetParams(), d.params || {});
    const r = d.region; const ui = (d.ui && d.ui.region) || {};
    S.region = { scale: ui.scale !== undefined ? ui.scale : r.scale, projection: r.projection || "tmerc", compress: r.mode === "landmarks" ? (ui.compress || 4) : (r.compress || 4),
      blend_m: r.blend_m ?? 100, gap_m: r.gap_m || ui.gap_m || 300, overlap_pct: r.overlap_pct ?? ui.overlap_pct ?? 0,
      warp: r.warp || "axis", outside: r.outside || "flat", vertical_mode: ui.vertical_mode || "auto", vscale: ui.vscale || 1 };
    $("#gap").value = S.region.gap_m; $("#overlap").value = S.region.overlap_pct; $("#warp").value = S.region.warp;
    S.landmarks.forEach(l => l.ed.remove()); S.landmarks = [];
    (r.landmarks || []).forEach(l => addLandmark(l.bbox, l.name));
    S.newGame = merge(S.meta.game_defaults, d.game || {}); S.gameTarget = "__new__"; $("#g-target").value = "__new__"; await loadGame();
    setSpawn(S.params.world && S.params.world.spawn);
    renderParams(); renderScale();
    if (r.shape && r.mode !== "landmarks") setShape(r.shape, { fit: true });
    else setRange(r.bbox, { fit: true });
    setMode(r.mode || "area");
    toast(`読み込みました: ${d.name}`);
  } catch (ex) { toast(ex.message, "err"); }
}

// ------------------------------------------------------------------ search
function bindSearch() {
  const inp = $("#search"), ul = $("#search-results");
  const run = debounce(async () => {
    const q = inp.value.trim(); if (q.length < 2) { ul.hidden = true; return; }
    try {
      const res = await api(`/api/geocode?q=${encodeURIComponent(q)}`);
      ul.innerHTML = res.map((r, i) => `<li data-i="${i}">${esc(r.name)}</li>`).join("") || "<li>見つかりません</li>";
      ul.hidden = false; ul._res = res;
    } catch (ex) { toast(ex.message, "err"); }
  }, 600);
  inp.addEventListener("input", run);
  inp.addEventListener("keydown", e => { if (e.key === "Escape") ul.hidden = true; });
  ul.addEventListener("click", e => {
    const li = e.target.closest("li[data-i]"); if (!li) return;
    const r = ul._res[+li.dataset.i]; ul.hidden = true;
    if (r.bbox && r.bbox.length === 4) {
      const [s, n, w, e2] = r.bbox; map.fitBounds([[s, w], [n, e2]]);
      if (S.mode === "landmarks") { if (confirm("この場所をランドマークにしますか?")) addLandmark([s, w, n, e2], r.name.split(",")[0].slice(0, 40)); }
      else if (!S.bbox || confirm("この場所を生成範囲にしますか?")) setRange([s, w, n, e2]);
    } else map.setView([r.lat, r.lon], 14);
  });
  document.addEventListener("click", e => { if (!e.target.closest(".search")) ul.hidden = true; });
}

// ------------------------------------------------------------------ settings dialog
function bindSettings() {
  $("#btn-settings").addEventListener("click", () => {
    const f = $("#settings-form"), c = S.cfg;
    f.tile_url.value = c.tile_url; f.workers.value = c.workers; f.budget_gb.value = c.budget_bytes / 1e9; f.max_h.value = c.max_seconds / 3600;
    f.backup_keep.value = c.backup_keep ?? 7; f.backup_interval_h.value = c.backup_interval_h ?? 6; f.host.value = c.host; f.autostart_server.checked = c.autostart_server ?? true;
    f.map_on.checked = c.map_on ?? true; f.map_port.value = c.map_port || 8766; f.map_url.value = c.map_url || "";
    $("#map-pass").textContent = c.map_passphrase || "";
    $("#token-new").textContent = ""; $("#dlg-settings").showModal();
  });
  $("#map-pass-new").addEventListener("click", async () => {
    if (!(await confirmDlg("地図の合言葉を作り直す", "今の合言葉で地図を見ている人は、見られなくなります。ゲームの中の表示はサーバーの再起動後に変わります。"))) return;
    try { const r = await api("/api/map/passphrase", { method: "POST" }); S.cfg.map_passphrase = r.map_passphrase; $("#map-pass").textContent = r.map_passphrase; toast("地図の合言葉を作り直しました"); }
    catch (ex) { toast(ex.message, "err"); }
  });
  $("#dlg-settings").addEventListener("close", async () => {
    if ($("#dlg-settings").returnValue !== "save") return;
    const f = $("#settings-form");
    const b = { tile_url: f.tile_url.value, workers: +f.workers.value, budget_bytes: +f.budget_gb.value * 1e9, max_seconds: +f.max_h.value * 3600,
      backup_keep: +f.backup_keep.value, backup_interval_h: +f.backup_interval_h.value, host: f.host.value, autostart_server: f.autostart_server.checked,
      map_on: f.map_on.checked, map_port: +f.map_port.value, map_url: f.map_url.value.trim() };
    try {
      const r = await api("/api/config", { method: "PUT", json: b }); Object.assign(S.cfg, b);
      toast(r.restart_needed ? "保存しました(公開範囲・公開地図はアプリの再起動後に有効)" :
        r.server_restart_needed ? "保存しました(ゲームの中の表示はサーバーの再起動後に変わります)" : "保存しました"); refresh();
    } catch (ex) { toast(ex.message, "err"); }
  });
  $("#token-reset").addEventListener("click", async () => {
    if (!(await confirmDlg("合言葉の作り直し", "他の端末は新しい合言葉で入り直す必要があります。"))) { $("#dlg-settings").showModal(); return; }
    try { const r = await api("/api/token/reset", { method: "POST" }); $("#dlg-settings").showModal(); $("#token-new").textContent = "新しい合言葉: " + r.token; } catch (ex) { toast(ex.message, "err"); }
  });
}

// ------------------------------------------------------------------ init
async function boot() {
  // token from URL (QR code) -> cookie, then remove it from the address bar
  const url = new URL(location.href);
  const t = url.searchParams.get("token");
  if (t) {
    try { await api("/api/login", { method: "POST", json: { token: t } }); } catch {}
    url.searchParams.delete("token"); history.replaceState(null, "", url.pathname + url.search + url.hash);
  }
  $("#login-form").addEventListener("submit", async e => {
    e.preventDefault();
    try { await api("/api/login", { method: "POST", json: { token: $("#login-token").value } }); location.reload(); }
    catch (ex) { $("#login-err").textContent = ex.message; }
  });
  let sess;
  try { sess = await api("/api/session"); } catch { return; }
  S.cfg = sess.config;
  Object.assign(S.cfg, sess.config);
  S.meta = await api("/api/meta");
  S.params = basePresetParams();
  S.newGame = clone(S.meta.game_defaults); S.game = S.newGame;
  initMap();
  bindParams(); bindScale(); bindGame(); bindWorlds(); bindServer(); bindSearch(); bindSettings(); bindSetup();
  renderParams(); renderScale(); renderGame();

  $$(".tabs button").forEach(b => b.addEventListener("click", () => {
    $$(".tabs button").forEach(x => x.classList.toggle("on", x === b));
    $$(".tab").forEach(x => x.classList.toggle("on", x.id === "tab-" + b.dataset.tab));
    if (b.dataset.tab === "world") loadWorlds();
  }));
  $("#preset").addEventListener("change", e => { S.preset = e.target.value; S.params = basePresetParams(); renderParams(); refresh(); });
  $("#p-name").addEventListener("input", e => { S.name = e.target.value.trim() || "マップ"; });
  ["#b-s", "#b-w", "#b-n", "#b-e"].forEach(id => $(id).addEventListener("change", () => {
    const v = ["#b-s", "#b-w", "#b-n", "#b-e"].map(i => +$(i).value);
    if (v.every(Number.isFinite) && v[2] > v[0] && v[3] > v[1]) setRange(v, { fromInputs: true });
  }));
  $("#b-view").addEventListener("click", () => { const b = map.getBounds().pad(-0.1); setRange([b.getSouth(), b.getWest(), b.getNorth(), b.getEast()]); });
  $("#b-zoom").addEventListener("click", fitRange);
  $("#shape-clear").addEventListener("click", () => { if (S.bbox) setRange(S.bbox); });
  $("#outside").addEventListener("change", e => { S.region.outside = e.target.value; clearPreview(); refresh(); });
  $("#spawn-clear").addEventListener("click", () => setSpawn(null));
  $("#p-save").addEventListener("click", saveProject);
  $("#p-load").addEventListener("click", () => { const id = $("#p-list").value; if (id) loadProject(id); });
  $("#p-del").addEventListener("click", async () => {
    const id = $("#p-list").value; if (!id) return;
    if (!(await confirmDlg("プロジェクトの削除", `「${id}」を削除します(ワールドは消えません)。`))) return;
    try { await api(`/api/projects/${encodeURIComponent(id)}`, { method: "DELETE" }); loadProjectList(); } catch (ex) { toast(ex.message, "err"); }
  });
  $("#btn-preview").addEventListener("click", () => startJob("preview"));
  $("#btn-generate").addEventListener("click", () => startJob("generate"));
  $("#btn-cancel").addEventListener("click", async () => { if (S.job) try { await api(`/api/jobs/${S.job.id}/cancel`, { method: "POST" }); } catch (ex) { toast(ex.message, "err"); } });
  $("#st-warn").addEventListener("click", () => { $("#warn-list").innerHTML = (S.estimate?.warnings || []).map(w => `<li>${esc(w)}</li>`).join(""); $("#dlg-warn").showModal(); });
  $("#btn-log").addEventListener("click", () => { $("#drawer").hidden = !$("#drawer").hidden; });
  $("#drawer-close").addEventListener("click", () => { $("#drawer").hidden = true; });
  $$(".dtabs button[data-d]").forEach(b => b.addEventListener("click", () => {
    $$(".dtabs button[data-d]").forEach(x => x.classList.toggle("on", x === b));
    $("#log-job").hidden = b.dataset.d !== "job"; $("#log-srv-wrap").hidden = b.dataset.d !== "srv";
    if (b.dataset.d === "srv") openServerLog();
  }));

  await loadProjectList(); loadWorlds(); pollServer(); setInterval(pollServer, 4000);
  // resume following a running job after a reload
  try { const jobs = await api("/api/jobs"); const run = jobs.find(j => ["running", "queued"].includes(j.status)); if (run) followJob(run); } catch {}
  if (!S.bbox) setRange([38.855, 141.343, 38.872, 141.362], { fit: true });
  if (!$("#app").classList.contains("mode-landmarks")) setMode(S.mode);
}
boot();
