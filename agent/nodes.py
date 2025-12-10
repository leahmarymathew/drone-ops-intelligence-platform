from __future__ import annotations
import json
import uuid
from datetime import datetime, timezone
from collections import defaultdict
from typing import List, Dict, Any

from .state import AgentState, AnomalyRecord, SitePriority

SEVERITY_WEIGHTS = {
    "structural_damage": 1.0,
    "crack": 0.85,
    "corrosion": 0.75,
    "foreign_object": 0.60,
    "vegetation_encroachment": 0.50,
}


def _severity_score(confidence: float, class_label: str) -> float:
    w = SEVERITY_WEIGHTS.get(class_label, 0.5)
    return round(confidence * w, 4)


def _severity_label(score: float) -> str:
    if score >= 0.75:
        return "high"
    elif score >= 0.45:
        return "medium"
    return "low"


async def ingest_results_node(state: AgentState, db_pool) -> AgentState:
    flight_ids = state.get("flight_ids", [])
    detections: List[Dict] = []

    async with db_pool.acquire() as conn:
        for fid in flight_ids:
            rows = await conn.fetch(
                """
                SELECT d.id, d.flight_id, d.image_path, d.bbox, d.class_label, d.confidence,
                       d.created_at, f.site_zone, f.gps_lat, f.gps_lon
                FROM detections d
                JOIN flights f ON d.flight_id = f.flight_id
                WHERE d.flight_id = $1
                ORDER BY d.created_at DESC
                """,
                fid,
            )
            for r in rows:
                detections.append({
                    "detection_id": str(r["id"]),
                    "flight_id": r["flight_id"],
                    "image_path": r["image_path"],
                    "bbox": json.loads(r["bbox"]) if isinstance(r["bbox"], str) else r["bbox"],
                    "class_label": r["class_label"],
                    "confidence": float(r["confidence"]),
                    "created_at": r["created_at"].isoformat(),
                    "site_zone": r["site_zone"],
                    "gps_lat": float(r["gps_lat"]),
                    "gps_lon": float(r["gps_lon"]),
                })

    return {**state, "raw_detections": detections}


async def flag_anomalies_node(state: AgentState, severity_threshold: float = 0.45) -> AgentState:
    anomalies: List[AnomalyRecord] = []
    for det in state.get("raw_detections", []):
        score = _severity_score(det["confidence"], det["class_label"])
        if score >= severity_threshold:
            anomalies.append({
                "detection_id": det["detection_id"],
                "class_label": det["class_label"],
                "confidence": det["confidence"],
                "severity": score,
                "severity_label": _severity_label(score),
                "site_zone": det.get("site_zone", "unknown"),
                "gps_lat": det.get("gps_lat", 0.0),
                "gps_lon": det.get("gps_lon", 0.0),
            })
    return {**state, "anomalies": anomalies}


async def prioritize_sites_node(state: AgentState) -> AgentState:
    grouped: Dict[str, List[AnomalyRecord]] = defaultdict(list)
    for a in state.get("anomalies", []):
        grouped[a["site_zone"]].append(a)

    priorities: List[SitePriority] = []
    for zone, items in grouped.items():
        severities = [a["severity"] for a in items]
        max_sev = max(severities)
        avg_sev = sum(severities) / len(severities)
        composite = max_sev * 0.5 + avg_sev * 0.3 + min(len(items) / 20, 1.0) * 0.2
        priorities.append({
            "site_zone": zone,
            "anomaly_count": len(items),
            "max_severity": max_sev,
            "avg_severity": round(avg_sev, 4),
            "anomaly_types": list({a["class_label"] for a in items}),
            "gps_lat": items[0]["gps_lat"],
            "gps_lon": items[0]["gps_lon"],
            "priority_rank": 0,
            "composite_score": round(composite, 4),
        })

    priorities.sort(key=lambda x: x["composite_score"], reverse=True)
    for i, p in enumerate(priorities):
        p["priority_rank"] = i + 1

    return {**state, "site_priorities": priorities}
