from __future__ import annotations
import hashlib
import json
from typing import List, Optional
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Request, Query
import asyncpg

from ..models import FlightCreate, FlightResponse
from ..database import insert_flight, log_audit
from ..deps import get_db

router = APIRouter(prefix="/api/flights", tags=["flights"])


@router.post("", response_model=FlightResponse, status_code=201)
async def create_flight(
    payload: FlightCreate,
    request: Request,
    pool: asyncpg.Pool = Depends(get_db),
):
    data = payload.model_dump()
    payload_hash = hashlib.sha256(json.dumps(data, default=str).encode()).hexdigest()
    try:
        await insert_flight(pool, data)
    except Exception as e:
        await log_audit(pool, "/api/flights", "POST", payload_hash, 500)
        raise HTTPException(status_code=500, detail=str(e))

    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT * FROM flights WHERE flight_id=$1", payload.flight_id)

    await log_audit(pool, "/api/flights", "POST", payload_hash, 201)
    return FlightResponse(**dict(row))


@router.get("", response_model=List[FlightResponse])
async def list_flights(
    site_zone: Optional[str] = Query(None),
    limit: int = Query(100, le=500),
    offset: int = Query(0, ge=0),
    pool: asyncpg.Pool = Depends(get_db),
):
    async with pool.acquire() as conn:
        if site_zone:
            rows = await conn.fetch(
                "SELECT * FROM flights WHERE site_zone=$1 ORDER BY timestamp DESC LIMIT $2 OFFSET $3",
                site_zone, limit, offset,
            )
        else:
            rows = await conn.fetch(
                "SELECT * FROM flights ORDER BY timestamp DESC LIMIT $1 OFFSET $2",
                limit, offset,
            )
    return [FlightResponse(**dict(r)) for r in rows]


@router.get("/{flight_id}", response_model=FlightResponse)
async def get_flight(flight_id: str, pool: asyncpg.Pool = Depends(get_db)):
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT * FROM flights WHERE flight_id=$1", flight_id)
    if not row:
        raise HTTPException(status_code=404, detail="Flight not found")
    return FlightResponse(**dict(row))
