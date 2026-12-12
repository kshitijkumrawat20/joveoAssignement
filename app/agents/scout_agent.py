"""Explicit LangGraph StateGraph orchestration and conditional routing for TalentScout."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send
from PIL import Image, ImageDraw, ImageFont

from app.agents.nodes import (
    GraphDeps,
    make_aggregate_results_node,
    make_analyze_batch_node,
    make_assess_posting_count_node,
    make_assess_request_node,
    make_broaden_search_node,
    make_clarify_request_node,
    make_dispatch_analysis_node,
    make_execute_tools_node,
    make_fetch_agent_node,
    make_generate_brief_node,
    make_intake_node,
    make_optional_plan_approval_node,
    make_plan_search_node,
    make_process_postings_node,
    make_validate_brief_node,
)
from app.config import Settings
from app.logging_config import get_logger
from app.schemas.agent_state import ScoutState
from app.schemas.job import JobPosting

logger = get_logger(__name__)
DEFAULT_GRAPH_IMAGE_PATH = Path("docs/scout_graph.png")


def route_after_assess_request(state: dict[str, Any]) -> str:
    """Conditional edge #1: clarify ambiguous input, halt if still insufficient, or plan search."""
    if state.get("status") == "needs_input":
        return "needs_input"
    if state.get("is_ambiguous"):
        return "clarify_request"
    return "plan_search"


def route_after_plan_approval(state: dict[str, Any]) -> str:
    """Stop run before API calls if user cancelled the search plan."""
    if state.get("plan_cancelled") or state.get("status") == "cancelled":
        return "cancelled"
    return "fetch_agent"


def route_after_fetch_agent(state: dict[str, Any], settings: Settings) -> str:
    """Execute model tool calls while within budget, otherwise process collected postings."""
    messages = state.get("messages") or []
    if not messages:
        return "process_postings"
    last_msg = messages[-1]
    tool_calls = getattr(last_msg, "tool_calls", None) if isinstance(last_msg, AIMessage) else None
    if (
        tool_calls
        and state.get("tool_call_count", 0) < settings.max_tool_calls
        and not state.get("errors")
    ):
        return "execute_tools"
    return "process_postings"


def route_after_assess_posting_count(state: dict[str, Any], settings: Settings) -> str:
    """Conditional edge #2: broaden search if relevant postings are below threshold and retries remain."""
    if state.get("errors"):
        return "dispatch_analysis"

    plan = state.get("search_plan") or {}
    min_relevant = int(plan.get("min_relevant_postings", settings.min_relevant_postings))
    relevant_count = len(state.get("relevant_postings") or [])
    broadening_count = int(state.get("search_broadening_count", 0))
    tool_budget_remaining = state.get("tool_call_count", 0) < settings.max_tool_calls

    if (
        relevant_count < min_relevant
        and broadening_count < settings.max_search_retries
        and tool_budget_remaining
    ):
        return "broaden_search"
    return "dispatch_analysis"


def _chunk_postings_by_budget(
    postings: list[dict[str, Any]],
    *,
    batch_size: int,
    max_batch_chars: int,
) -> list[list[dict[str, Any]]]:
    """Split postings into batches bounded by both item count and character/token budget."""
    chunks: list[list[dict[str, Any]]] = []
    current_chunk: list[dict[str, Any]] = []
    current_chars = 0

    for item in postings:
        approx_chars = (
            len(str(item.get("description") or "")) + len(str(item.get("title") or "")) + 200
        )
        if current_chunk and (
            len(current_chunk) >= batch_size or (current_chars + approx_chars) > max_batch_chars
        ):
            chunks.append(current_chunk)
            current_chunk = []
            current_chars = 0
        current_chunk.append(item)
        current_chars += approx_chars

    if current_chunk:
        chunks.append(current_chunk)
    return chunks


def route_dispatch_analysis(state: dict[str, Any], settings: Settings) -> list[Send] | str:
    """Fan out parallel Send tasks for batch extraction, or skip directly to aggregation if empty."""
    relevant = state.get("relevant_postings") or []
    if not relevant:
        return "aggregate_results"

    valid_dicts = [JobPosting.model_validate(p).model_dump() for p in relevant]
    chunks = _chunk_postings_by_budget(
        valid_dicts,
        batch_size=settings.batch_size,
        max_batch_chars=settings.max_batch_chars,
    )
    role = state.get("normalized_role") or state.get("raw_request") or ""
    location = state.get("location") or ""
    return [
        Send(
            "analyze_batch",
            {
                "batch_id": f"batch-{idx + 1}",
                "batch_postings": chunk,
                "normalized_role": role,
                "location": location,
            },
        )
        for idx, chunk in enumerate(chunks)
    ]


def route_after_validate_brief(state: dict[str, Any]) -> str:
    """Retry brief generation on validation failures up to bounded attempts, else end."""
    if state.get("final_brief") is not None:
        return END
    if state.get("brief_validation_attempts", 0) < 2 and state.get("validation_errors"):
        return "generate_brief"
    return END


def build_scout_graph(
    deps: GraphDeps | None = None,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
    save_image_if_missing: bool = True,
    graph_image_path: str | Path = DEFAULT_GRAPH_IMAGE_PATH,
):
    """Compile the explicit TalentScout StateGraph with checkpointing and preference store."""
    runtime_deps = deps or GraphDeps()
    cp = checkpointer if checkpointer is not None else InMemorySaver()
    mem_store = store if store is not None else runtime_deps.store or InMemoryStore()
    runtime_deps.store = mem_store

    builder = StateGraph(ScoutState)

    builder.add_node("intake", make_intake_node(runtime_deps))
    builder.add_node("assess_request", make_assess_request_node(runtime_deps))
    builder.add_node("clarify_request", make_clarify_request_node())
    builder.add_node("plan_search", make_plan_search_node(runtime_deps))
    builder.add_node("optional_plan_approval", make_optional_plan_approval_node(runtime_deps))
    builder.add_node("fetch_agent", make_fetch_agent_node(runtime_deps))
    builder.add_node("execute_tools", make_execute_tools_node(runtime_deps))
    builder.add_node("process_postings", make_process_postings_node())
    builder.add_node("assess_posting_count", make_assess_posting_count_node())
    builder.add_node("broaden_search", make_broaden_search_node(runtime_deps))
    builder.add_node("dispatch_analysis", make_dispatch_analysis_node())
    builder.add_node("analyze_batch", make_analyze_batch_node(runtime_deps))
    builder.add_node("aggregate_results", make_aggregate_results_node(runtime_deps))
    builder.add_node("generate_brief", make_generate_brief_node(runtime_deps))
    builder.add_node("validate_brief", make_validate_brief_node())

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess_request")
    builder.add_conditional_edges(
        "assess_request",
        route_after_assess_request,
        {
            "clarify_request": "clarify_request",
            "plan_search": "plan_search",
            "needs_input": END,
        },
    )
    builder.add_edge("clarify_request", "assess_request")

    builder.add_edge("plan_search", "optional_plan_approval")
    builder.add_conditional_edges(
        "optional_plan_approval",
        route_after_plan_approval,
        {
            "fetch_agent": "fetch_agent",
            "cancelled": END,
        },
    )

    builder.add_conditional_edges(
        "fetch_agent",
        partial(route_after_fetch_agent, settings=runtime_deps.settings),
        {
            "execute_tools": "execute_tools",
            "process_postings": "process_postings",
        },
    )
    builder.add_edge("execute_tools", "fetch_agent")

    builder.add_edge("process_postings", "assess_posting_count")
    builder.add_conditional_edges(
        "assess_posting_count",
        partial(route_after_assess_posting_count, settings=runtime_deps.settings),
        {
            "broaden_search": "broaden_search",
            "dispatch_analysis": "dispatch_analysis",
        },
    )
    builder.add_edge("broaden_search", "fetch_agent")

    builder.add_conditional_edges(
        "dispatch_analysis",
        partial(route_dispatch_analysis, settings=runtime_deps.settings),
        ["analyze_batch", "aggregate_results"],
    )
    builder.add_edge("analyze_batch", "aggregate_results")
    builder.add_edge("aggregate_results", "generate_brief")
    builder.add_edge("generate_brief", "validate_brief")
    builder.add_conditional_edges(
        "validate_brief",
        route_after_validate_brief,
        {
            "generate_brief": "generate_brief",
            END: END,
        },
    )

    compiled = builder.compile(checkpointer=cp, store=mem_store)
    if save_image_if_missing:
        save_graph_image_if_missing(compiled, output_path=graph_image_path)
    return compiled


def get_graph_mermaid(graph=None) -> str:
    """Generate a Mermaid diagram directly from the compiled StateGraph."""
    compiled = graph if graph is not None else build_scout_graph()
    return compiled.get_graph().draw_mermaid()
