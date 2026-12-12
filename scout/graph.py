"""Explicit LangGraph StateGraph assembly for TalentScout AI."""

from __future__ import annotations

from functools import partial

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from scout.nodes import (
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
from scout.routing import (
    route_after_assess_posting_count,
    route_after_assess_request,
    route_after_fetch_agent,
    route_after_plan_approval,
    route_after_validate_brief,
    route_dispatch_analysis,
)
from scout.state import ScoutState


def build_scout_graph(
    deps: GraphDeps | None = None,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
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

    # Entry & clarification loop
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

    # Search planning & optional plan approval
    builder.add_edge("plan_search", "optional_plan_approval")
    builder.add_conditional_edges(
        "optional_plan_approval",
        route_after_plan_approval,
        {
            "fetch_agent": "fetch_agent",
            "cancelled": END,
        },
    )

    # Tool-calling loop
    builder.add_conditional_edges(
        "fetch_agent",
        partial(route_after_fetch_agent, settings=runtime_deps.settings),
        {
            "execute_tools": "execute_tools",
            "process_postings": "process_postings",
        },
    )
    builder.add_edge("execute_tools", "fetch_agent")

    # Posting assessment & bounded broadening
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

    # Parallel Send map-reduce batch analysis -> deterministic aggregation -> brief validation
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

    return builder.compile(checkpointer=cp, store=mem_store)


def get_graph_mermaid(graph=None) -> str:
    """Generate a Mermaid diagram directly from the compiled StateGraph."""
    compiled = graph if graph is not None else build_scout_graph()
    return compiled.get_graph().draw_mermaid()
