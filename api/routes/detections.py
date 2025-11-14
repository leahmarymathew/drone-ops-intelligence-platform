from __future__ import annotations
import json
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
import asyncpg

from ..models import DetectionCreate, DetectionResponse
from ..database import insert_detection
from ..deps import get_db

router = APIRouter(prefix="/api/detections", tags=["detections"])


@router.get("", response_model=List[DetectionResponse])
async def list_detections(
    flight_id: Optional[str] = Query(None),
    class_label: Optional[str] = Query(None),
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
    limit: int = Query(100, le=500),
    offset: int = Query(0, ge=0),
    pool: asyncpg.Pool = Depends(get_db),
):
    conditions = ["confidence >= $1"]
    params = [min_confidence]
    idx = 2
    if flight_id:
        conditions.append(f"flight_id = ${idx}")
        params.append(flight_id)
        idx += 1
    if class_label:
        conditions.append(f"class_label = ${idx}")
        params.append(class_label)
        idx += 1
    where = " AND ".join(conditions)
    params.extend([limit, offset])
    query = f"SELECT * FROM detections WHERE {where} ORDER BY created_at DESC LIMIT ${idx} OFFSET ${idx+1}"
    async with pool.acquire() as conn:
        rows = await conn.fetch(query, *params)
    return [
        DetectionResponse(
            id=r["id"], flight_id=r["flight_id"], image_path=r["image_path"],
            bbox=json.loads(r["bbox"]) if isinstance(r["bbox"], str) else dict(r["bbox"]),
            class_label=r["class_label"], confidence=r["confidence"], created_at=r["created_at"],
        )
        for r in rows
    ]
