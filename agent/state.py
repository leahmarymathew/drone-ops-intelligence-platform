from __future__ import annotations
from typing import List, Optional, Dict, Any
from typing_extensions import TypedDict


class DetectionRecord(TypedDict):
    detection_id: str
    flight_id: str
    image_path: str
    bbox: Dict[str, float]
    class_label: str
    confidence: float
    created_at: str


class AnomalyRecord(TypedDict):
    detection_id: str
    class_label: str
    confidence: float
    severity: float
    severity_label: str
    site_zone: str
    gps_lat: float
    gps_lon: float


class SitePriority(TypedDict):
    site_zone: str
    anomaly_count: int
    max_severity: float
    avg_severity: float
    anomaly_types: List[str]
    gps_lat: float
    gps_lon: float
    priority_rank: int


class AgentState(TypedDict):
    agent_run_id: str
    flight_ids: List[str]
    raw_detections: List[DetectionRecord]
    anomalies: List[AnomalyRecord]
    site_priorities: List[SitePriority]
    report_text: str
    recommended_actions: List[str]
    error: Optional[str]
    metadata: Dict[str, Any]
