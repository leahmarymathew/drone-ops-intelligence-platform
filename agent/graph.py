from __future__ import annotations
import uuid
import functools
from typing import Any, Optional

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from .state import AgentState
from .nodes import (
    ingest_results_node,
    flag_anomalies_node,
    prioritize_sites_node,
    generate_report_node,
)

ANOMALY_CONFIDENCE_THRESHOLD = 0.75


def should_prioritize(state: AgentState) -> str:
    anomalies = state.get("anomalies", [])
    high_conf = [a for a in anomalies if a.get("severity", 0) >= ANOMALY_CONFIDENCE_THRESHOLD]
    if high_conf:
        return "prioritize_sites"
    return "generate_report"


def build_graph(db_pool, llm, severity_threshold: float = 0.45) -> Any:
    workflow = StateGraph(AgentState)

    workflow.add_node(
        "ingest_results",
        functools.partial(ingest_results_node, db_pool=db_pool),
    )
    workflow.add_node(
        "flag_anomalies",
        functools.partial(flag_anomalies_node, severity_threshold=severity_threshold),
    )
    workflow.add_node("prioritize_sites", prioritize_sites_node)
    workflow.add_node(
        "generate_report",
        functools.partial(generate_report_node, llm=llm),
    )

    workflow.set_entry_point("ingest_results")
    workflow.add_edge("ingest_results", "flag_anomalies")
    workflow.add_conditional_edges(
        "flag_anomalies",
        should_prioritize,
        {
            "prioritize_sites": "prioritize_sites",
            "generate_report": "generate_report",
        },
    )
    workflow.add_edge("prioritize_sites", "generate_report")
    workflow.add_edge("generate_report", END)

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
