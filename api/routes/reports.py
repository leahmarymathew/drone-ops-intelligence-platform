from __future__ import annotations
import uuid
from typing import List

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
import asyncpg

from ..models import ReportTriggerRequest, ReportResponse
from ..database import insert_report, log_audit
from ..deps import get_db, get_agent_graph

router = APIRouter(prefix="/api/reports", tags=["reports"])


@router.post("", response_model=ReportResponse, status_code=202)
async def trigger_report(
    payload: ReportTriggerRequest,
    background_tasks: BackgroundTasks,
    pool: asyncpg.Pool = Depends(get_db),
    graph=Depends(get_agent_graph),
):
    if graph is None:
        raise HTTPException(status_code=503, detail="Agent not available")

    agent_run_id = payload.agent_run_id or str(uuid.uuid4())

    from agent.graph import run_agent
    state = await run_agent(graph, payload.flight_ids, pool, agent_run_id)

    report_data = {
        "agent_run_id": agent_run_id,
        "site_priority_list": state.get("site_priorities", []),
        "anomaly_summary": state.get("report_text", ""),
        "recommended_actions": state.get("recommended_actions", []),
    }
    await insert_report(pool, report_data)
    await log_audit(pool, "/api/reports", "POST", None, 202)

    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT * FROM reports WHERE agent_run_id=$1", agent_run_id)

    import json
    return ReportResponse(
        id=row["id"],
        agent_run_id=row["agent_run_id"],
        site_priority_list=json.loads(row["site_priority_list"]) if isinstance(row["site_priority_list"], str) else list(row["site_priority_list"]),
        anomaly_summary=row["anomaly_summary"],
        recommended_actions=json.loads(row["recommended_actions"]) if isinstance(row["recommended_actions"], str) else list(row["recommended_actions"]),
        created_at=row["created_at"],
    )


@router.get("/{agent_run_id}", response_model=ReportResponse)
async def get_report(agent_run_id: str, pool: asyncpg.Pool = Depends(get_db)):
    import json
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT * FROM reports WHERE agent_run_id=$1", agent_run_id)
    if not row:
        raise HTTPException(status_code=404, detail="Report not found")
    return ReportResponse(
        id=row["id"],
        agent_run_id=row["agent_run_id"],
        site_priority_list=json.loads(row["site_priority_list"]) if isinstance(row["site_priority_list"], str) else list(row["site_priority_list"]),
        anomaly_summary=row["anomaly_summary"],
        recommended_actions=json.loads(row["recommended_actions"]) if isinstance(row["recommended_actions"], str) else list(row["recommended_actions"]),
        created_at=row["created_at"],
    )


@router.get("", response_model=List[ReportResponse])
async def list_reports(
    limit: int = 20,
    pool: asyncpg.Pool = Depends(get_db),
):
    import json
    async with pool.acquire() as conn:
        rows = await conn.fetch("SELECT * FROM reports ORDER BY created_at DESC LIMIT $1", limit)
    return [
        ReportResponse(
            id=r["id"],
            agent_run_id=r["agent_run_id"],
            site_priority_list=json.loads(r["site_priority_list"]) if isinstance(r["site_priority_list"], str) else list(r["site_priority_list"]),
            anomaly_summary=r["anomaly_summary"],
            recommended_actions=json.loads(r["recommended_actions"]) if isinstance(r["recommended_actions"], str) else list(r["recommended_actions"]),
            created_at=r["created_at"],
        )
        for r in rows
    ]
