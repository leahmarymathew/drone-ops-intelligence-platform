const API_BASE = '';
const REFRESH_INTERVAL = 30000;
const MAP_CENTER = [20.5937, 78.9629];

let map, flightLayers, refreshTimer;

function initMap() {
  map = L.map('map', { zoomControl: false, attributionControl: false }).setView(MAP_CENTER, 5);
  L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
    maxZoom: 19,
  }).addTo(map);
  L.control.zoom({ position: 'bottomright' }).addTo(map);
  flightLayers = L.layerGroup().addTo(map);
}

async function fetchFlights() {
  const res = await fetch(`${API_BASE}/api/flights?limit=200`);
  if (!res.ok) return [];
  return res.json();
}

async function fetchLatestReport() {
  const res = await fetch(`${API_BASE}/api/reports?limit=1`);
  if (!res.ok) return null;
  const data = await res.json();
  return data[0] || null;
}

function groupFlightCoords(flights) {
  const groups = {};
  for (const f of flights) {
    if (!groups[f.flight_id]) groups[f.flight_id] = [];
    groups[f.flight_id].push([f.gps_lat, f.gps_lon]);
  }
  return groups;
}

function renderFlightPaths(flights) {
  flightLayers.clearLayers();
  const groups = groupFlightCoords(flights);
  for (const [fid, coords] of Object.entries(groups)) {
    if (coords.length < 2) continue;
    L.polyline(coords, {
      color: '#4299e1',
      weight: 2,
      opacity: 0.6,
      dashArray: '4 4',
    }).bindTooltip(`Flight ${fid}`, { sticky: true }).addTo(flightLayers);
    L.circleMarker(coords[0], { radius: 5, color: '#63b3ed', fillColor: '#63b3ed', fillOpacity: 1 })
      .bindTooltip('Start').addTo(flightLayers);
  }
}

function renderReport(report) {
  const panel = document.getElementById('report-content');
  if (!report) {
    panel.textContent = 'No operational report available yet. Trigger a batch detection to generate one.';
    return;
  }
  panel.textContent = report.anomaly_summary || 'Report processing...';
}

function updateRefreshTime() {
  const el = document.getElementById('last-refresh');
  if (el) el.textContent = new Date().toLocaleTimeString();
}

async function refresh() {
  try {
    const [flights, report] = await Promise.all([
      fetchFlights(),
      fetchLatestReport(),
    ]);
    renderFlightPaths(flights);
    renderReport(report);
    updateRefreshTime();
  } catch (e) {
    console.error('Refresh failed:', e);
  }
}

async function init() {
  initMap();
  await refresh();
  refreshTimer = setInterval(refresh, REFRESH_INTERVAL);
}

document.addEventListener('DOMContentLoaded', init);
