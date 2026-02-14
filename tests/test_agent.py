from __future__ import annotations
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from agent.nodes import flag_anomalies_node, prioritize_sites_node
from agent.state import AgentState


def make_state(**kwargs) -> AgentState:
    base: AgentState = {
        "agent_run_id": "test-run-1",
        "flight_ids": ["FLT-001"],
        "raw_detections": [],
        "anomalies": [],
        "site_priorities": [],
        "report_text": "",
        "recommended_actions": [],
        "error": None,
        "metadata": {},
    }
    base.update(kwargs)
    return base


SAMPLE_DETECTIONS = [
    {"detection_id": "d1", "flight_id": "FLT-001", "image_path": "/img/1.jpg",
     "bbox": {}, "class_label": "crack", "confidence": 0.92,
     "created_at": "2025-11-01T10:00:00", "site_zone": "Zone-A", "gps_lat": 26.9, "gps_lon": 75.7},
    {"detection_id": "d2", "flight_id": "FLT-001", "image_path": "/img/2.jpg",
     "bbox": {}, "class_label": "vegetation_encroachment", "confidence": 0.45,
     "created_at": "2025-11-01T10:01:00", "site_zone": "Zone-A", "gps_lat": 26.91, "gps_lon": 75.71},
    {"detection_id": "d3", "flight_id": "FLT-001", "image_path": "/img/3.jpg",
     "bbox": {}, "class_label": "structural_damage", "confidence": 0.88,
     "created_at": "2025-11-01T10:02:00", "site_zone": "Zone-B", "gps_lat": 22.2, "gps_lon": 71.1},
    {"detection_id": "d4", "flight_id": "FLT-001", "image_path": "/img/4.jpg",
     "bbox": {}, "class_label": "corrosion", "confidence": 0.30,
     "created_at": "2025-11-01T10:03:00", "site_zone": "Zone-A", "gps_lat": 26.92, "gps_lon": 75.72},
]


@pytest.mark.asyncio
async def test_flag_anomalies_filters_by_threshold():
    state = make_state(raw_detections=SAMPLE_DETECTIONS)
    result = await flag_anomalies_node(state, severity_threshold=0.45)
    anomalies = result["anomalies"]
    assert all(a["severity"] >= 0.45 for a in anomalies)


@pytest.mark.asyncio
async def test_flag_anomalies_computes_severity():
    state = make_state(raw_detections=SAMPLE_DETECTIONS[:1])
    result = await flag_anomalies_node(state)
    a = result["anomalies"][0]
    assert a["class_label"] == "crack"
    expected = round(0.92 * 0.85, 4)
    assert a["severity"] == pytest.approx(expected, abs=1e-3)


@pytest.mark.asyncio
async def test_flag_anomalies_assigns_severity_labels():
    state = make_state(raw_detections=SAMPLE_DETECTIONS)
    result = await flag_anomalies_node(state, severity_threshold=0.0)
    for a in result["anomalies"]:
        assert a["severity_label"] in ("high", "medium", "low")


@pytest.mark.asyncio
async def test_prioritize_sites_groups_by_zone():
    anomalies = [
        {"detection_id": "d1", "class_label": "crack", "confidence": 0.9,
         "severity": 0.76, "severity_label": "high", "site_zone": "Zone-A", "gps_lat": 26.9, "gps_lon": 75.7},
        {"detection_id": "d2", "class_label": "structural_damage", "confidence": 0.88,
         "severity": 0.88, "severity_label": "high", "site_zone": "Zone-B", "gps_lat": 22.2, "gps_lon": 71.1},
        {"detection_id": "d3", "class_label": "corrosion", "confidence": 0.7,
         "severity": 0.525, "severity_label": "medium", "site_zone": "Zone-A", "gps_lat": 26.91, "gps_lon": 75.71},
    ]
    state = make_state(anomalies=anomalies)
    result = await prioritize_sites_node(state)
    priorities = result["site_priorities"]
    zones = {p["site_zone"] for p in priorities}
    assert "Zone-A" in zones and "Zone-B" in zones


@pytest.mark.asyncio
async def test_prioritize_sites_ranks_correctly():
    anomalies = [
        {"detection_id": "d1", "class_label": "structural_damage", "confidence": 0.95,
         "severity": 0.95, "severity_label": "high", "site_zone": "Zone-Critical", "gps_lat": 15.3, "gps_lon": 75.7},
        {"detection_id": "d2", "class_label": "vegetation_encroachment", "confidence": 0.50,
         "severity": 0.25, "severity_label": "low", "site_zone": "Zone-Minor", "gps_lat": 11.1, "gps_lon": 78.6},
    ]
    state = make_state(anomalies=anomalies)
    result = await prioritize_sites_node(state)
    top = result["site_priorities"][0]
    assert top["site_zone"] == "Zone-Critical"
    assert top["priority_rank"] == 1
