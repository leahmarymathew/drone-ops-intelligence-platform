from __future__ import annotations
from typing import List

from fastapi import APIRouter, Depends, HTTPException
import asyncpg

from ..models import ReportResponse
from ..deps import get_db

router = APIRouter(prefix="/api/reports", tags=["reports"])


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
