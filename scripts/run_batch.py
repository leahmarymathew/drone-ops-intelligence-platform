#!/usr/bin/env python3
"""Run batch inference on a directory of images."""
from __future__ import annotations
import asyncio
import sys
import os
import time
import httpx
from pathlib import Path

API_BASE = "http://localhost:8000"


async def run_batch(flight_id: str, image_dir: str, batch_size: int = 8) -> dict:
    images = [str(p) for p in Path(image_dir).glob("*.jpg")]
    if not images:
        print(f"No images found in {image_dir}")
        return {}

    print(f"Running batch inference on {len(images)} images for flight {flight_id}")
    t0 = time.perf_counter()

    async with httpx.AsyncClient(timeout=120) as client:
        payload = {
            "flight_id": flight_id,
            "image_paths": images,
            "trigger_agent": True,
        }
        resp = await client.post(f"{API_BASE}/api/detections/batch", json=payload)
        if resp.status_code not in (200, 201, 202):
            print(f"Error: {resp.status_code} - {resp.text}")
            return {}
        result = resp.json()

    elapsed = (time.perf_counter() - t0) * 1000
    print(f"Batch complete in {elapsed:.0f}ms")
    print(f"  Images: {result['total_images']}")
    print(f"  Detections: {result['total_detections']}")
    print(f"  Inference time: {result['inference_time_ms']:.0f}ms")
    if result.get("agent_run_id"):
        print(f"  Agent run ID: {result['agent_run_id']} (running in background)")
    return result


if __name__ == "__main__":
    flight_id = sys.argv[1] if len(sys.argv) > 1 else "FLT-TEST-0001"
    image_dir = sys.argv[2] if len(sys.argv) > 2 else "data/sample_images"
    asyncio.run(run_batch(flight_id, image_dir))
