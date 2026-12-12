"""Conditional edge routing functions for the TalentScout StateGraph."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.graph import END
from langgraph.types import Send

from scout.config import Settings
from scout.schemas import JobPosting


def route_after_assess_request(state: dict[str, Any]) -> str:
    """Conditional edge #1: decide whether request needs clarification, fails input, or proceeds."""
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
    """Route to tool execution when model emitted tool calls within budget, else process postings."""
    messages = state.get("messages") or []
    if not messages:
        return "process_postings"
    last_msg = messages[-1]
    tool_calls = getattr(last_msg, "tool_calls", None) if isinstance(last_msg, AIMessage) else None
    budget_ok = state.get("tool_call_count", 0) < settings.max_tool_calls
    if tool_calls and budget_ok and not state.get("errors"):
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
        desc_len = len(str(item.get("description") or ""))
        title_len = len(str(item.get("title") or ""))
        approx_chars = desc_len + title_len + 200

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

    # Normalize via JobPosting once to verify shape before batching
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
