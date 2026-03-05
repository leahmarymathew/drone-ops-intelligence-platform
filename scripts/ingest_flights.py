#!/usr/bin/env python3
"""Simulate and ingest flight telemetry data."""
from __future__ import annotations
import asyncio
import random
import httpx
from datetime import datetime, timezone, timedelta

API_BASE = "http://localhost:8000"

SITE_ZONES = [
    ("Rajasthan Solar Farm A", 26.9124, 75.7873),
    ("Gujarat Wind Corridor B", 22.2587, 71.1924),
    ("Karnataka Transmission Line C", 15.3173, 75.7139),
    ("Andhra Pradesh Solar Park D", 15.9129, 79.7400),
    ("Maharashtra Grid Station E", 19.7515, 75.7139),
    ("Tamil Nadu Coastal Tower F", 11.1271, 78.6569),
]

DEFECT_CLASSES = ["crack", "corrosion", "vegetation_encroachment", "structural_damage", "foreign_object"]


def random_gps_near(lat: float, lon: float, radius_deg: float = 0.05) -> tuple[float, float]:
    return (
        lat + random.uniform(-radius_deg, radius_deg),
        lon + random.uniform(-radius_deg, radius_deg),
    )


async def ingest_flight(client: httpx.AsyncClient, site: tuple, flight_num: int, base_time: datetime) -> str:
    zone_name, base_lat, base_lon = site
    flight_id = f"FLT-{zone_name[:3].upper()}-{flight_num:04d}"
    waypoints = [random_gps_near(base_lat, base_lon) for _ in range(10)]

    for i, (lat, lon) in enumerate(waypoints):
        payload = {
            "flight_id": flight_id,
            "timestamp": (base_time + timedelta(seconds=i * 30)).isoformat(),
            "gps_lat": lat,
            "gps_lon": lon,
            "altitude": random.uniform(50, 200),
            "speed": random.uniform(5, 25),
            "site_zone": zone_name,
        }
        resp = await client.post(f"{API_BASE}/api/flights", json=payload)
        if resp.status_code not in (200, 201):
            print(f"  [warn] Flight upsert: {resp.status_code}")

    print(f"  Ingested flight {flight_id} ({len(waypoints)} waypoints)")
    return flight_id


async def main():
    async with httpx.AsyncClient(timeout=30) as client:
        base_time = datetime.now(timezone.utc) - timedelta(hours=6)
        flight_ids = []
        for i, site in enumerate(SITE_ZONES):
            fid = await ingest_flight(client, site, i + 1, base_time + timedelta(hours=i))
            flight_ids.append(fid)
        print(f"\nIngested {len(flight_ids)} flights: {flight_ids}")


if __name__ == "__main__":
    asyncio.run(main())
