"""Typed LangGraph state definition and reducers for TalentScout AI."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def merge_batches(
    existing: list[dict[str, Any]] | None,
    updates: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Merge parallel BatchAnalysis records deterministically by batch_id.

    Using a keyed merge ensures parallel Send workers never lose updates and
    re-executions or retries overwrite the same batch_id rather than duplicating.
    """
    merged: dict[str, dict[str, Any]] = {}
    for item in existing or []:
        batch_id = item.get("batch_id")
        if batch_id:
            merged[batch_id] = item
    for item in updates or []:
        batch_id = item.get("batch_id")
        if batch_id:
            merged[batch_id] = item
    return list(merged.values())


def merge_postings(
    existing: list[dict[str, Any]] | None,
    updates: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Merge JobPosting dicts by posting_id to preserve idempotency across retries."""
    merged: dict[str, dict[str, Any]] = {}
    for item in existing or []:
        pid = item.get("posting_id")
        if pid:
            merged[pid] = item
    for item in updates or []:
        pid = item.get("posting_id")
        if pid and pid not in merged:
            merged[pid] = item
    return list(merged.values())


class ScoutState(TypedDict, total=False):
    """Explicit graph state for the TalentScout AI market scout workflow.

    Note: Credentials and environment settings are intentionally excluded from
    graph state so checkpoints remain safe to inspect and serialize.
    """

    # Identity & user request context
    thread_id: str  # Unique conversation/run identifier for checkpointing
    user_id: str  # User namespace key for cross-thread preference memory
    raw_request: str  # Original natural-language hiring request

    # Optional user-supplied initial hints (from API/UI)
    preferred_location_hint: str | None
    seniority_hint: str | None
    preferred_currency_hint: str | None
    enable_plan_approval: bool  # Whether optional search-plan interrupt is active

    # Normalized hiring requirements
    normalized_role: str | None
    location: str | None
    country_code: str
    seniority: str | None
    work_arrangement: str
    preferred_currency: str | None

    # Clarification tracking (HITL interrupt #1)
    is_ambiguous: bool
    ambiguity_reasons: list[str]
    pending_questions: list[str]
    clarifications: Annotated[list[dict[str, Any]], operator.add]
    clarification_attempts: int
    needs_input_reason: str | None

    # Search planning & approval (HITL interrupt #2)
    search_plan: dict[str, Any] | None
    search_plan_history: Annotated[list[dict[str, Any]], operator.add]
    plan_cancelled: bool

    # Tool-calling fetch loop
    messages: Annotated[list[AnyMessage], add_messages]  # LLM <-> ToolMessage history
    tool_call_count: int  # Bounded tool execution guard
    search_attempts: Annotated[list[dict[str, Any]], operator.add]
    search_broadening_count: int  # Bounded to <= max_search_retries (default 2)
    raw_postings: Annotated[list[dict[str, Any]], merge_postings]

    # Deduplicated & filtered postings ready for analysis
    relevant_postings: list[dict[str, Any]]
    dedupe_stats: dict[str, Any]

    # Parallel map-reduce batch analysis
    batch_id: str  # Worker-scoped ID passed via Send
    batch_postings: list[dict[str, Any]]  # Worker-scoped chunk passed via Send
    batch_results: Annotated[list[dict[str, Any]], merge_batches]

    # Deterministic aggregation & final narrative validation
    market_statistics: dict[str, Any] | None
    hiring_outlook: dict[str, Any] | None
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    draft_brief: dict[str, Any] | None
    validation_errors: list[str]
    brief_validation_attempts: int
    final_brief: dict[str, Any] | None

    # Terminal execution status & stage tracking for UI/API
    current_stage: str
    status: str
