from __future__ import annotations
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient


def make_mock_pool():
    pool = AsyncMock()
    conn = AsyncMock()
    pool.acquire.return_value.__aenter__ = AsyncMock(return_value=conn)
    pool.acquire.return_value.__aexit__ = AsyncMock(return_value=False)
    conn.fetchrow = AsyncMock(return_value=None)
    conn.fetch = AsyncMock(return_value=[])
    conn.fetchval = AsyncMock(return_value=1)
    conn.execute = AsyncMock(return_value=None)
    return pool, conn


@pytest.fixture
def client():
    from api.main import app
    mock_pool, mock_conn = make_mock_pool()
    mock_detector = MagicMock()
    mock_detector._loaded = True
    app.state.db_pool = mock_pool
    app.state.detector = mock_detector
    app.state.agent_graph = None
    app.state.llm = None
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c, mock_conn


def test_health_endpoint(client):
    c, conn = client
    conn.fetchval = AsyncMock(return_value=1)
    resp = c.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "status" in data
    assert "version" in data


def test_list_flights_empty(client):
    c, conn = client
    conn.fetch = AsyncMock(return_value=[])
    resp = c.get("/api/flights")
    assert resp.status_code == 200
    assert resp.json() == []


def test_list_detections_empty(client):
    c, conn = client
    conn.fetch = AsyncMock(return_value=[])
    resp = c.get("/api/detections")
    assert resp.status_code == 200


def test_list_reports_empty(client):
    c, conn = client
    conn.fetch = AsyncMock(return_value=[])
    resp = c.get("/api/reports")
    assert resp.status_code == 200
    assert resp.json() == []


def test_get_flight_not_found(client):
    c, conn = client
    conn.fetchrow = AsyncMock(return_value=None)
    resp = c.get("/api/flights/FLT-NOTEXIST")
    assert resp.status_code == 404


def test_get_report_not_found(client):
    c, conn = client
    conn.fetchrow = AsyncMock(return_value=None)
    resp = c.get("/api/reports/nonexistent-run-id")
    assert resp.status_code == 404
