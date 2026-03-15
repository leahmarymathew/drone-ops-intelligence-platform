from __future__ import annotations
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    from api.database import create_pool
    db_url = os.getenv("DATABASE_URL", "postgresql://drone_user:drone_pass@localhost:5432/drone_ops")
    app.state.db_pool = await create_pool(db_url)

    weights_path = os.getenv("MODEL_WEIGHTS_PATH", "weights/yolov8n_visdrone.pt")
    try:
        from detection.model import DroneDefectDetector
        detector = DroneDefectDetector(
            weights_path=weights_path,
            confidence_threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.25")),
            nms_threshold=float(os.getenv("NMS_THRESHOLD", "0.45")),
        )
        if os.path.exists(weights_path):
            detector.load_model()
            detector.warmup()
        app.state.detector = detector
    except Exception:
        app.state.detector = None

    try:
        from langchain_openai import ChatOpenAI
        from agent.graph import build_graph
        llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.2,
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        graph = build_graph(app.state.db_pool, llm)
        app.state.agent_graph = graph
        app.state.llm = llm
    except Exception:
        app.state.agent_graph = None
        app.state.llm = None

    yield

    await app.state.db_pool.close()


app = FastAPI(
    title="Drone Ops Intelligence Platform",
    description="YOLOv8 aerial defect detection + LangGraph autonomous reporting",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from api.routes.flights import router as flights_router
from api.routes.detections import router as detections_router
from api.routes.reports import router as reports_router

app.include_router(flights_router)
app.include_router(detections_router)
app.include_router(reports_router)


@app.get("/health")
async def health(request: Request):
    db_ok = False
    try:
        async with request.app.state.db_pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        db_ok = True
    except Exception:
        pass
    return {
        "status": "ok" if db_ok else "degraded",
        "db": "connected" if db_ok else "disconnected",
        "model_loaded": request.app.state.detector is not None and getattr(request.app.state.detector, "_loaded", False),
        "version": "1.0.0",
    }


try:
    app.mount("/", StaticFiles(directory="dashboard", html=True), name="dashboard")
except Exception:
    pass
