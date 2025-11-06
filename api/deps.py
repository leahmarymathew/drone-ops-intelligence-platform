from __future__ import annotations
from typing import AsyncGenerator
import asyncpg
from fastapi import Request, Depends


async def get_db(request: Request) -> asyncpg.Pool:
    return request.app.state.db_pool


async def get_detector(request: Request):
    return request.app.state.detector


async def get_agent_graph(request: Request):
    return request.app.state.agent_graph


async def get_llm(request: Request):
    return request.app.state.llm
