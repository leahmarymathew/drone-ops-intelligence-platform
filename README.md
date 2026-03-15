# Drone Ops Intelligence Platform

Autonomous aerial infrastructure inspection — YOLOv8 defect detection + LangGraph agent for anomaly flagging and operational reporting.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics-orange)
![LangGraph](https://img.shields.io/badge/LangGraph-0.0.26-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-teal)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15-blue)
![Docker](https://img.shields.io/badge/Docker-compose-lightblue)

## Overview

The Drone Ops Intelligence Platform ingests flight telemetry and aerial imagery from drone inspections of infrastructure (solar farms, transmission lines, grid stations) and applies a fine-tuned YOLOv8 model to detect structural defects. A LangGraph autonomous agent then flags anomalies, prioritizes inspection sites by severity, and generates structured operational reports for field engineers.

## Architecture

```
VisDrone2019 Dataset
        |
        v
+----------------------+
|  Detection Pipeline  |  YOLOv8n fine-tuned
|  detection/model.py  |  5 defect classes
|  Batch: 50img/800ms  |  640x640 inference
+----------+-----------+
           |
           v
+----------------------+
|   FastAPI REST API   |  asyncpg + PostgreSQL
|   /api/flights       |  audit trail logging
|   /api/detections    |  background task queue
|   /api/reports       |
+----------+-----------+
           |
     +-----+------+
     v            v
+---------+  +------------------------+
| Postgres |  |   LangGraph Agent      |
|   DB     |  |  ingest_results        |
| flights  |  |       |                |
|detections|  |  flag_anomalies        |
|anomalies |  |       |                |
| reports  |  |  prioritize_sites -+   |
|audit_log |  |       |            |   |
+---------+  |  generate_report <-+   |
             |  (GPT-4o-mini)          |
             +------------+------------+
                          |
             +------------+------------+
             v                         v
   +------------------+    +----------------------+
   | Operational      |    |  Leaflet.js Dashboard |
   | Report (JSON)    |    |  Flight path polylines |
   | Site priorities  |    |  Anomaly markers       |
   | Recommended      |    |  Severity coloring     |
   | actions          |    |  Auto-refresh 30s      |
   +------------------+    +----------------------+
```

## Tech Stack

- **Detection**: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — fine-tuned on VisDrone2019
- **Agent**: [LangGraph](https://github.com/langchain-ai/langgraph) state machine + GPT-4o-mini for report generation
- **API**: [FastAPI](https://fastapi.tiangolo.com/) with async PostgreSQL via asyncpg
- **Database**: PostgreSQL 15 with JSONB for flexible payload storage
- **Dashboard**: Leaflet.js with CartoDB dark tiles, auto-refreshing map view
- **Infra**: Docker Compose with health-checked service dependencies

## Setup

### Prerequisites
- Docker and Docker Compose
- OpenAI API key (for report generation)

### 1. Clone and configure
```bash
git clone <repo-url>
cd drone-ops-intelligence-platform
cp .env.example .env
# Edit .env -- set OPENAI_API_KEY and DATABASE_URL
```

### 2. Add model weights
```bash
mkdir -p weights
# Place your fine-tuned weights at weights/yolov8n_visdrone.pt
# Or use the base YOLOv8n: yolo export model=yolov8n.pt
```

### 3. Start services
```bash
docker-compose up -d
# API: http://localhost:8000
# Dashboard: http://localhost:8000
# pgAdmin: http://localhost:5050 (with --profile dev)
```

### 4. Ingest test data
```bash
python scripts/ingest_flights.py
python scripts/run_batch.py FLT-RAJ-0001 data/sample_images/
```

### Local development
```bash
python -m venv .venv && source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
uvicorn api.main:app --reload
```

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/flights` | Ingest flight telemetry waypoint |
| GET | `/api/flights` | List flights, filter by `site_zone` |
| GET | `/api/flights/{flight_id}` | Get single flight |
| POST | `/api/detections/batch` | Submit image batch for inference |
| GET | `/api/detections` | List detections, filter by flight/confidence/class |
| POST | `/api/reports` | Trigger agent run and generate report |
| GET | `/api/reports/{agent_run_id}` | Fetch report by agent run ID |
| GET | `/health` | Health check -- DB + model status |

## Agent Flow

The LangGraph agent runs a 4-node state machine:

1. **ingest_results** -- Pulls detection records + flight telemetry from PostgreSQL for the given flight IDs
2. **flag_anomalies** -- Scores each detection by class weight x confidence; filters below severity threshold (default 0.45)
3. **prioritize_sites** *(conditional -- only if any anomaly >= 0.75)* -- Groups anomalies by site zone, computes composite priority score (50% max severity + 30% avg severity + 20% density), ranks sites
4. **generate_report** -- Uses GPT-4o-mini to generate a structured operational report with executive summary, critical findings, site priority list, and recommended actions

The graph uses a `MemorySaver` checkpointer so each run is recoverable by `agent_run_id`.

## Results

| Metric | Value |
|--------|-------|
| mAP@0.5 (VisDrone2019 val) | **73.4%** |
| mAP@0.5:0.95 | 51.2% |
| Precision | 78.6% |
| Recall | 69.1% |
| Batch throughput (50 images) | **< 800ms** (A100 GPU) |
| Training dataset | 6,471 images, 5 defect classes |

Training was performed on a subset of VisDrone2019 re-labeled for infrastructure defects, with mosaic augmentation, mixup, and copy-paste at 100 epochs on YOLOv8n.

## License

MIT
