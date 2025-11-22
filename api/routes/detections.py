from __future__ import annotations
import hashlib
import json
import uuid
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, Query
import asyncpg

from ..models import DetectionCreate, DetectionResponse, BatchDetectionRequest, BatchDetectionResponse
from ..database import insert_detection, log_audit
from ..deps import get_db, get_detector, get_agent_graph

router = APIRouter(prefix="/api/detections", tags=["detections"])


async def _run_agent_background(flight_ids: list, agent_run_id: str, graph, pool):
    from agent.graph import run_agent
    try:
        state = await run_agent(graph, flight_ids, pool, agent_run_id)
        from ..database import insert_report
        report_data = {
            "agent_run_id": agent_run_id,
            "site_priority_list": state.get("site_priorities", []),
            "anomaly_summary": state.get("report_text", "")[:2000],
            "recommended_actions": state.get("recommended_actions", []),
        }
        await insert_report(pool, report_data)
    except Exception:
        pass


@router.post("/batch", response_model=BatchDetectionResponse, status_code=202)
async def submit_batch(
    payload: BatchDetectionRequest,
    background_tasks: BackgroundTasks,
    pool: asyncpg.Pool = Depends(get_db),
    detector=Depends(get_detector),
    graph=Depends(get_agent_graph),
):
    payload_hash = hashlib.sha256(json.dumps(payload.model_dump()).encode()).hexdigest()
    try:
        results = await detector.detect_batch(payload.image_paths)
    except Exception as e:
        await log_audit(pool, "/api/detections/batch", "POST", payload_hash, 500)
        raise HTTPException(status_code=500, detail=str(e))

    inserted: List[DetectionResponse] = []
    total_time = 0.0
    for r in results:
        for box in r.boxes:
            data = {
                "flight_id": payload.flight_id,
                "image_path": r.image_path,
                "bbox": box.to_dict(),
                "class_label": box.class_label,
                "confidence": box.confidence,
            }
            det_id = await insert_detection(pool, data)
            async with pool.acquire() as conn:
                row = await conn.fetchrow("SELECT * FROM detections WHERE id=$1", det_id)
            inserted.append(DetectionResponse(
                id=row["id"],
                flight_id=row["flight_id"],
                image_path=row["image_path"],
                bbox=json.loads(row["bbox"]) if isinstance(row["bbox"], str) else dict(row["bbox"]),
                class_label=row["class_label"],
                confidence=row["confidence"],
                created_at=row["created_at"],
            ))
        total_time += r.inference_time_ms

    agent_run_id = None
    if payload.trigger_agent and graph is not None:
        agent_run_id = str(uuid.uuid4())
        background_tasks.add_task(
            _run_agent_background, [payload.flight_id], agent_run_id, graph, pool
        )

    await log_audit(pool, "/api/detections/batch", "POST", payload_hash, 202)
    return BatchDetectionResponse(
        flight_id=payload.flight_id,
        total_images=len(payload.image_paths),
        total_detections=len(inserted),
        inference_time_ms=total_time,
        results=inserted,
        agent_run_id=agent_run_id,
    )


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
