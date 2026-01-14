const API_BASE = '';
const REFRESH_INTERVAL = 30000;
const MAP_CENTER = [20.5937, 78.9629];

let map, flightLayers, anomalyLayers, refreshTimer;

function initMap() {
  map = L.map('map', { zoomControl: false, attributionControl: false }).setView(MAP_CENTER, 5);
  L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
    maxZoom: 19,
  }).addTo(map);
  L.control.zoom({ position: 'bottomright' }).addTo(map);
  flightLayers = L.layerGroup().addTo(map);
  anomalyLayers = L.layerGroup().addTo(map);
}

function severityColor(label) {
  return { high: '#fc8181', medium: '#f6ad55', low: '#faf089' }[label] || '#a0aec0';
}

function makeSeverityIcon(label) {
  const color = severityColor(label);
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">
    <circle cx="12" cy="12" r="10" fill="${color}" opacity="0.9" stroke="#1a1d27" stroke-width="2"/>
    <circle cx="12" cy="12" r="4" fill="#1a1d27"/>
  </svg>`;
  return L.divIcon({
    html: svg,
    className: '',
    iconSize: [24, 24],
    iconAnchor: [12, 12],
    popupAnchor: [0, -14],
  });
}

async function fetchFlights() {
  const res = await fetch(`${API_BASE}/api/flights?limit=200`);
  if (!res.ok) return [];
  return res.json();
}

async function fetchDetections() {
  const res = await fetch(`${API_BASE}/api/detections?limit=500&min_confidence=0.25`);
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

function renderAnomalyMarkers(detections) {
  anomalyLayers.clearLayers();
  const counts = { high: 0, medium: 0, low: 0 };
  const highSeverityClasses = ['crack', 'structural_damage', 'corrosion'];
  const medSeverityClasses = ['foreign_object'];

  for (const det of detections) {
    if (!det.gps_lat || !det.gps_lon) continue;
    let label = 'low';
    if (det.confidence >= 0.75 && highSeverityClasses.includes(det.class_label)) label = 'high';
    else if (det.confidence >= 0.50 || medSeverityClasses.includes(det.class_label)) label = 'medium';
    counts[label]++;

    const popup = `
      <div class="anomaly-popup">
        <h4>${det.class_label.replace(/_/g, ' ')}</h4>
        <span class="badge ${label}">${label}</span>
        <div style="margin-top:6px;font-size:11px;color:#718096;">
          Confidence: <strong style="color:#e2e8f0">${(det.confidence * 100).toFixed(1)}%</strong><br/>
          Flight: <strong style="color:#e2e8f0">${det.flight_id}</strong>
        </div>
      </div>
    `;
    L.marker([det.gps_lat, det.gps_lon], { icon: makeSeverityIcon(label) })
      .bindPopup(popup, { maxWidth: 220 })
      .addTo(anomalyLayers);
  }

  document.querySelector('.stat-chip.high .value').textContent = counts.high;
  document.querySelector('.stat-chip.medium .value').textContent = counts.medium;
  document.querySelector('.stat-chip.low .value').textContent = counts.low;
}

function renderReport(report) {
  const panel = document.getElementById('report-content');
  const siteList = document.getElementById('site-list');

  if (!report) {
    panel.textContent = 'No operational report available yet. Trigger a batch detection to generate one.';
    siteList.innerHTML = '';
    return;
  }

  panel.textContent = report.anomaly_summary || 'Report processing...';

  siteList.innerHTML = '<h2 style="margin-bottom:10px">Priority Sites</h2>';
  const priorities = report.site_priority_list || [];
  for (const site of priorities.slice(0, 8)) {
    const sev = site.max_severity >= 0.75 ? 'high' : site.max_severity >= 0.45 ? 'medium' : 'low';
    const card = document.createElement('div');
    card.className = `site-card ${sev}`;
    card.innerHTML = `
      <h3>#${site.priority_rank} ${site.site_zone}</h3>
      <div class="meta">${site.anomaly_count} anomalies &bull; max severity ${(site.max_severity * 100).toFixed(0)}% &bull; ${site.anomaly_types.join(', ')}</div>
    `;
    card.addEventListener('click', () => {
      if (site.gps_lat && site.gps_lon) map.setView([site.gps_lat, site.gps_lon], 12);
    });
    siteList.appendChild(card);
  }
}

function updateRefreshTime() {
  const el = document.getElementById('last-refresh');
  if (el) el.textContent = new Date().toLocaleTimeString();
}

async function refresh() {
  try {
    const [flights, detections, report] = await Promise.all([
      fetchFlights(),
      fetchDetections(),
      fetchLatestReport(),
    ]);
    renderFlightPaths(flights);
    renderAnomalyMarkers(detections);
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
