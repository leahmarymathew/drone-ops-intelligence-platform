from __future__ import annotations
import asyncpg
import json
from typing import Optional


CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS flights (
    id SERIAL PRIMARY KEY,
    flight_id TEXT UNIQUE NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL,
    gps_lat DOUBLE PRECISION NOT NULL,
    gps_lon DOUBLE PRECISION NOT NULL,
    altitude DOUBLE PRECISION NOT NULL,
    speed DOUBLE PRECISION NOT NULL,
    site_zone TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS detections (
    id SERIAL PRIMARY KEY,
    flight_id TEXT NOT NULL REFERENCES flights(flight_id),
    image_path TEXT NOT NULL,
    bbox JSONB NOT NULL,
    class_label TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS anomalies (
    id SERIAL PRIMARY KEY,
    detection_id INTEGER NOT NULL REFERENCES detections(id),
    severity DOUBLE PRECISION NOT NULL,
    severity_label TEXT NOT NULL,
    flagged_at TIMESTAMPTZ DEFAULT NOW(),
    agent_run_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reports (
    id SERIAL PRIMARY KEY,
    agent_run_id TEXT UNIQUE NOT NULL,
    site_priority_list JSONB NOT NULL DEFAULT '[]',
    anomaly_summary TEXT NOT NULL DEFAULT '',
    recommended_actions JSONB NOT NULL DEFAULT '[]',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS audit_log (
    id SERIAL PRIMARY KEY,
    endpoint TEXT NOT NULL,
    method TEXT NOT NULL,
    payload_hash TEXT,
    status_code INTEGER,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_detections_flight_id ON detections(flight_id);
CREATE INDEX IF NOT EXISTS idx_detections_class_label ON detections(class_label);
CREATE INDEX IF NOT EXISTS idx_anomalies_agent_run ON anomalies(agent_run_id);
CREATE INDEX IF NOT EXISTS idx_flights_site_zone ON flights(site_zone);
"""


async def create_pool(dsn: str, min_size: int = 2, max_size: int = 10) -> asyncpg.Pool:
    pool = await asyncpg.create_pool(dsn, min_size=min_size, max_size=max_size)
    async with pool.acquire() as conn:
        await conn.execute(CREATE_TABLES_SQL)
    return pool


async def insert_flight(pool: asyncpg.Pool, data: dict) -> int:
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO flights (flight_id, timestamp, gps_lat, gps_lon, altitude, speed, site_zone)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            ON CONFLICT (flight_id) DO UPDATE
              SET timestamp=EXCLUDED.timestamp, gps_lat=EXCLUDED.gps_lat,
                  gps_lon=EXCLUDED.gps_lon, altitude=EXCLUDED.altitude,
                  speed=EXCLUDED.speed, site_zone=EXCLUDED.site_zone
            RETURNING id
            """,
            data["flight_id"], data["timestamp"], data["gps_lat"], data["gps_lon"],
            data["altitude"], data["speed"], data["site_zone"],
        )
        return row["id"]


async def insert_detection(pool: asyncpg.Pool, data: dict) -> int:
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO detections (flight_id, image_path, bbox, class_label, confidence)
            VALUES ($1, $2, $3::jsonb, $4, $5)
            RETURNING id
            """,
            data["flight_id"], data["image_path"],
            json.dumps(data["bbox"]), data["class_label"], data["confidence"],
        )
        return row["id"]


async def insert_anomaly(pool: asyncpg.Pool, detection_id: int, severity: float, severity_label: str, agent_run_id: str) -> int:
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO anomalies (detection_id, severity, severity_label, agent_run_id)
            VALUES ($1, $2, $3, $4)
            RETURNING id
            """,
            detection_id, severity, severity_label, agent_run_id,
        )
        return row["id"]


async def insert_report(pool: asyncpg.Pool, data: dict) -> int:
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO reports (agent_run_id, site_priority_list, anomaly_summary, recommended_actions)
            VALUES ($1, $2::jsonb, $3, $4::jsonb)
            ON CONFLICT (agent_run_id) DO UPDATE
              SET site_priority_list=EXCLUDED.site_priority_list,
                  anomaly_summary=EXCLUDED.anomaly_summary,
                  recommended_actions=EXCLUDED.recommended_actions
            RETURNING id
            """,
            data["agent_run_id"],
            json.dumps(data["site_priority_list"]),
            data["anomaly_summary"],
            json.dumps(data["recommended_actions"]),
        )
        return row["id"]


async def log_audit(pool: asyncpg.Pool, endpoint: str, method: str, payload_hash: Optional[str], status_code: int) -> None:
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO audit_log (endpoint, method, payload_hash, status_code) VALUES ($1, $2, $3, $4)",
            endpoint, method, payload_hash, status_code,
        )
