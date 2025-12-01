from __future__ import annotations
import uuid
import functools
from typing import Any, Optional

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from .state import AgentState

ANOMALY_CONFIDENCE_THRESHOLD = 0.75


def build_graph(db_pool, llm, severity_threshold: float = 0.45) -> Any:
    """Placeholder — full graph wiring coming in next iteration."""
    workflow = StateGraph(AgentState)
    # Nodes and edges will be wired once all nodes are implemented
    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)


async def run_agent(
    graph,
    flight_ids: list[str],
    db_pool,
    agent_run_id: Optional[str] = None,
) -> AgentState:
    run_id = agent_run_id or str(uuid.uuid4())
    initial_state: AgentState = {
        "agent_run_id": run_id,
        "flight_ids": flight_ids,
        "raw_detections": [],
        "anomalies": [],
        "site_priorities": [],
        "report_text": "",
        "recommended_actions": [],
        "error": None,
        "metadata": {"started_at": str(uuid.uuid4())},
    }
    config = {"configurable": {"thread_id": run_id}}
    final_state = await graph.ainvoke(initial_state, config=config)
    return final_state
