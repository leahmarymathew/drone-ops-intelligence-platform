from __future__ import annotations
from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator
import uuid


class FlightCreate(BaseModel):
    flight_id: str = Field(..., min_length=3, max_length=64)
    timestamp: datetime
    gps_lat: float = Field(..., ge=-90, le=90)
    gps_lon: float = Field(..., ge=-180, le=180)
    altitude: float = Field(..., ge=0, le=10000)
    speed: float = Field(..., ge=0, le=500)
    site_zone: str = Field(..., min_length=1, max_length=128)


class FlightResponse(BaseModel):
    id: int
    flight_id: str
    timestamp: datetime
    gps_lat: float
    gps_lon: float
    altitude: float
    speed: float
    site_zone: str
    created_at: datetime


class BBoxModel(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionCreate(BaseModel):
    flight_id: str
    image_path: str
    bbox: BBoxModel
    class_label: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class DetectionResponse(BaseModel):
    id: int
    flight_id: str
    image_path: str
    bbox: Dict[str, float]
    class_label: str
    confidence: float
    created_at: datetime


class BatchDetectionRequest(BaseModel):
    flight_id: str
    image_paths: List[str] = Field(..., min_length=1)
    trigger_agent: bool = True


class BatchDetectionResponse(BaseModel):
    flight_id: str
    total_images: int
    total_detections: int
    inference_time_ms: float
    results: List[DetectionResponse]
    agent_run_id: Optional[str] = None


class ReportTriggerRequest(BaseModel):
    flight_ids: List[str] = Field(..., min_length=1)
    agent_run_id: Optional[str] = None


class ReportResponse(BaseModel):
    id: int
    agent_run_id: str
    site_priority_list: List[Dict[str, Any]]
    anomaly_summary: str
    recommended_actions: List[str]
    created_at: datetime


class AnomalyResponse(BaseModel):
    id: int
    detection_id: int
    severity: float
    severity_label: str
    flagged_at: datetime
    agent_run_id: str


class HealthResponse(BaseModel):
    status: str
    db: str
    model_loaded: bool
    version: str = "1.0.0"
