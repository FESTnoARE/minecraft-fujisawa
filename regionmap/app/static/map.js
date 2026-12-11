// Public map page (publicmap.py): the active world's map, place names and where the players are.
"use strict";
const $ = s => document.querySelector(s);
let map = null, meta = null, placeLayer = null, playerLayer = null;
const markers = {};  // player name -> marker
let follow = "";
try { follow = localStorage.getItem("rm-follow") || ""; } catch {}

async function api(path, opts = {}) {
  const r = await fetch(path, { credentials: "same-origin", ...opts,
    headers: opts.json ? { "Content-Type": "application/json" } : {}, body: opts.json ? JSON.stringify(opts.json) : undefined });
  if (r.status === 401) { showLogin(); throw new Error("login"); }
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || d.error || `HTTP ${r.status}`);
  return d;
}
function msg(text) { const m = $("#msg"); m.textContent = text || ""; m.hidden = !text; }
function showLogin() { $("#login").hidden = false; $("#bar").hidden = true; setTimeout(() => $("#pass").focus(), 50); }

$("#login").addEventListener("submit", async e => {
  e.preventDefault();
  try {
    await api("api/login", { method: "POST", json: { passphrase: $("#pass").value } });
    $("#login").hidden = true; $("#err").textContent = ""; start();
  } catch (ex) { if (ex.message !== "login") $("#err").textContent = ex.message; else $("#err").textContent = "合言葉が違います"; }
});

// block (x, z) -> map position: zoom zmax shows 1 pixel per block
function ll(x, z) { return map.unproject([x - meta.x0, z - meta.z0], meta.zmax); }

function areaName(x, z) {  // same rule as mapview.area_name
  const ps = meta.places || [];
  const near = (list, limit) => {
    let best = null, bd = Infinity;
    for (const p of list) { const d = Math.hypot(p[0] - x, p[1] - z); if (d < bd) { bd = d; best = p; } }
    return best && (limit == null || bd <= limit) ? best : null;
  };
  const a = near(ps.filter(p => p[4] >= 3)), b = near(ps.filter(p => p[4] < 3), 1500);
  return [a, b].filter(Boolean).map(p => p[2]).join(" ");
}

function drawPlaces() {
  placeLayer.clearLayers();
  const z = map.getZoom(), zm = meta.zmax;
  const minRank = z >= zm - 2 ? 0 : z >= zm - 3 ? 2 : z >= zm - 5 ? 3 : 4;
  for (const [x, zz, name, kind, rank] of meta.places || []) {
    if (rank < minRank) continue;
    L.marker(ll(x, zz), { interactive: false, keyboard: false,
      icon: L.divIcon({ className: "", html: `<div class="place r${rank}"></div>`, iconSize: null }) })
      .addTo(placeLayer).getElement().firstChild.textContent = name;
  }
}

function playerIcon(p) {
  const el = document.createElement("div");
  el.className = "pl" + (p.name === follow ? " me" : "");
  el.innerHTML = '<div class="arrow"></div><div class="dot"></div><div class="name"></div>';
  el.querySelector(".name").textContent = p.name;
  el.querySelector(".arrow").style.transform = `rotate(${(p.r || 0) + 180}deg)`;
  return L.divIcon({ className: "", html: el, iconSize: null });
}

async function poll() {
  try {
    const d = await api("api/players");
    const seen = new Set();
    for (const p of d.players) {
      if (p.d && p.d !== "overworld") continue;  // the map shows the overworld only
      seen.add(p.name);
      const pos = ll(p.x, p.z);
      if (markers[p.name]) markers[p.name].setLatLng(pos).setIcon(playerIcon(p));
      else markers[p.name] = L.marker(pos, { icon: playerIcon(p), interactive: false, zIndexOffset: 1000 }).addTo(playerLayer);
      if (p.name === follow) {
        map.panTo(pos, { animate: true });
        $("#here").textContent = `現在地: ${areaName(p.x, p.z) || "—"}(${Math.floor(p.x)}, ${Math.floor(p.z)})`;
      }
    }
    for (const n of Object.keys(markers)) if (!seen.has(n)) { markers[n].remove(); delete markers[n]; }
    const sel = $("#follow"), names = [...seen].sort();
    const have = [...sel.options].slice(1).map(o => o.value);
    for (const n of names.concat(follow && !names.includes(follow) ? [follow] : [])) {
      if (!have.includes(n)) sel.add(new Option(n, n));
    }
    sel.value = follow;
    if (!follow) $("#here").textContent = names.length ? `${names.length} 人がプレイ中` : "プレイ中の人はいません";
    else if (!seen.has(follow)) $("#here").textContent = `${follow} はいません`;
    msg("");
  } catch (ex) { if (ex.message !== "login") msg("サーバーにつながりません"); }
}

async function start() {
  try { meta = await api("api/map"); } catch (ex) { if (ex.message !== "login") msg(ex.message); return; }
  $("#bar").hidden = false;
  $("#title").textContent = meta.name || "地図";
  if (!map) {
    map = L.map("map", { crs: L.CRS.Simple, minZoom: 0, maxZoom: meta.zmax + 2, zoomControl: false, attributionControl: true });
    L.control.zoom({ position: "bottomright" }).addTo(map);
    map.attributionControl.setPrefix("").addAttribution("© OpenStreetMap contributors, 国土地理院");
    const bounds = L.latLngBounds(ll(meta.x0, meta.z1), ll(meta.x1, meta.z0));
    L.tileLayer(`tiles/{z}/{x}/{y}.${meta.format || "webp"}`, { tileSize: meta.tile || 256, minZoom: 0,
      maxNativeZoom: meta.zmax, maxZoom: meta.zmax + 2, noWrap: true, bounds }).addTo(map);
    placeLayer = L.layerGroup().addTo(map);
    playerLayer = L.layerGroup().addTo(map);
    if (meta.spawn) L.marker(ll(meta.spawn[0], meta.spawn[2]), { interactive: false,
      icon: L.divIcon({ className: "", html: '<div class="spawn" title="スポーン地点"></div>', iconSize: null }) }).addTo(map);
    map.fitBounds(bounds);
    if (follow) map.setZoom(meta.zmax);
    map.on("zoomend", drawPlaces);
    $("#follow").addEventListener("change", e => {
      follow = e.target.value;
      try { localStorage.setItem("rm-follow", follow); } catch {}
      if (follow) map.setZoom(Math.max(map.getZoom(), meta.zmax - 1));
      poll();
    });
    setInterval(poll, 2000);
  }
  drawPlaces();
  poll();
}

start();
