"""LangGraph node implementations for TalentScout AI."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from scout.analysis.aggregate import compute_hiring_outlook, compute_market_statistics
from scout.analysis.dedupe import deduplicate_and_filter_postings
from scout.config import COUNTRY_DEFAULT_CURRENCY, Settings, get_settings
from scout.models import ModelConfigurationError, get_chat_model
from scout.prompts import (
    BATCH_EXTRACTION_SYSTEM_PROMPT,
    BRIEF_GENERATION_SYSTEM_PROMPT,
    FETCH_AGENT_SYSTEM_PROMPT,
    INTAKE_SYSTEM_PROMPT,
    SEARCH_PLAN_SYSTEM_PROMPT,
)
from scout.reporting import (
    assemble_run_notes,
    build_deterministic_brief,
    build_evidence_catalog,
    validate_narrative_against_evidence,
)
from scout.schemas import (
    BatchAnalysis,
    BatchExtractionOutput,
    BriefNarrative,
    Clarification,
    IntakeAssessment,
    JobPosting,
    MarketBrief,
    MarketStatistics,
    SearchPlan,
    SearchPlanApprovalResponse,
)
from scout.tools.adzuna import AdzunaClient, build_search_jobs_tool

logger = logging.getLogger(__name__)


@dataclass
class GraphDeps:
    """Runtime dependencies injected into graph nodes."""

    settings: Settings = field(default_factory=get_settings)
    chat_model: BaseChatModel | None = None
    fallback_model: BaseChatModel | None = None
    adzuna_client: AdzunaClient | None = None
    store: BaseStore | None = None
    batch_semaphore: threading.Semaphore | None = None

    def get_model(self) -> BaseChatModel:
        if self.chat_model is not None:
            return self.chat_model
        return get_chat_model(self.settings)

    def get_fallback_model(self) -> BaseChatModel | None:
        if self.fallback_model is not None:
            return self.fallback_model
        if self.settings.llm_fallback_model:
            return get_chat_model(self.settings, model_name=self.settings.llm_fallback_model)
        return None

    def get_adzuna_client(self) -> AdzunaClient:
        if self.adzuna_client is not None:
            return self.adzuna_client
        return AdzunaClient(self.settings)

    def get_semaphore(self) -> threading.Semaphore:
        if self.batch_semaphore is None:
            self.batch_semaphore = threading.Semaphore(self.settings.max_batch_concurrency)
        return self.batch_semaphore


def _apply_hints_and_preferences(
    assessment: IntakeAssessment,
    state: dict[str, Any],
    deps: GraphDeps,
) -> IntakeAssessment:
    """Merge explicit user hints and saved long-term preferences without overwriting explicit choices."""
    loc_hint = state.get("preferred_location_hint")
    sen_hint = state.get("seniority_hint")
    curr_hint = state.get("preferred_currency_hint")

    if deps.store is not None:
        user_id = state.get("user_id") or "default"
        pref_item = deps.store.get((user_id, "preferences"), "profile")
        if pref_item and isinstance(pref_item.value, dict):
            prefs = pref_item.value
            if not curr_hint and not assessment.preferred_currency:
                curr_hint = prefs.get("default_currency")
            if not loc_hint and not assessment.location:
                loc_hint = prefs.get("preferred_location")

    updated = assessment.model_copy()
    if loc_hint and not updated.location:
        updated.location = str(loc_hint).strip()
    if sen_hint and not updated.seniority:
        updated.seniority = str(sen_hint).strip()
    if curr_hint and not updated.preferred_currency:
        updated.preferred_currency = str(curr_hint).strip().upper()

    if not updated.preferred_currency:
        updated.preferred_currency = COUNTRY_DEFAULT_CURRENCY.get(updated.country_code, "USD")

    # If hints supplied missing location, clear location-only ambiguity if role is known
    if updated.normalized_role and updated.location and updated.is_ambiguous:
        non_loc_reasons = [r for r in updated.ambiguity_reasons if "location" not in r.lower()]
        if not non_loc_reasons:
            updated.is_ambiguous = False
            updated.ambiguity_reasons = []
            updated.clarifying_questions = []

    return updated


def make_intake_node(deps: GraphDeps):
    """Create the intake node that extracts initial hiring requirements."""

    def intake(state: dict[str, Any]) -> dict[str, Any]:
        raw_request = state["raw_request"].strip()
        hints = {
            "location_hint": state.get("preferred_location_hint"),
            "seniority_hint": state.get("seniority_hint"),
            "currency_hint": state.get("preferred_currency_hint"),
        }
        prompt = (
            f"Hiring request: {raw_request}\n"
            f"Optional explicit preferences provided: {json.dumps(hints)}"
        )

        model = deps.get_model().with_structured_output(IntakeAssessment)
        assessment = model.invoke(
            [SystemMessage(content=INTAKE_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        assessment = IntakeAssessment.model_validate(assessment)
        assessment = _apply_hints_and_preferences(assessment, state, deps)

        # Ensure at least one question if flagged ambiguous
        questions = list(assessment.clarifying_questions)
        if assessment.is_ambiguous and not questions:
            questions = [
                "What specific job role or engineering discipline are you hiring for?",
                "What target city, region, or remote scope should we search?",
            ]

        logger.info(
            "Node intake: role=%r location=%r country=%s is_ambiguous=%s questions=%d",
            assessment.normalized_role,
            assessment.location,
            assessment.country_code,
            assessment.is_ambiguous,
            len(questions[:3]),
        )
        return {
            "normalized_role": assessment.normalized_role,
            "location": assessment.location,
            "country_code": assessment.country_code,
            "seniority": assessment.seniority,
            "work_arrangement": assessment.work_arrangement,
            "preferred_currency": assessment.preferred_currency,
            "is_ambiguous": assessment.is_ambiguous,
            "ambiguity_reasons": assessment.ambiguity_reasons,
            "pending_questions": questions[:3],
            "current_stage": "assessing_request",
            "status": "running",
        }

    return intake


def make_assess_request_node(deps: GraphDeps):
    """Evaluate clarity initially and after clarification rounds."""

    def assess_request(state: dict[str, Any]) -> dict[str, Any]:
        clarifications = state.get("clarifications") or []
        attempts = int(state.get("clarification_attempts", 0))

        # First pass straight from intake: no clarifications yet
        if not clarifications:
            if (
                state.get("is_ambiguous")
                or not state.get("normalized_role")
                or not state.get("location")
            ):
                return {
                    "is_ambiguous": True,
                    "current_stage": "awaiting_clarification",
                    "status": "awaiting_clarification",
                }
            return {
                "is_ambiguous": False,
                "current_stage": "planning_search",
                "status": "running",
            }

        # Re-evaluate using all clarification Q&A rounds
        qa_text = "\n".join(
            f"Round {c['round_number']}:\n"
            + "\n".join(f"  Q: {q}" for q in c.get("questions", []))
            + "\n"
            + "\n".join(f"  A: {a}" for a in c.get("answers", []))
            for c in clarifications
        )
        prompt = (
            f"Original hiring request: {state['raw_request']}\n\n"
            f"Clarification history:\n{qa_text}\n\n"
            "Re-evaluate whether normalized_role and location are now clear enough to search jobs."
        )
        model = deps.get_model().with_structured_output(IntakeAssessment)
        assessment = model.invoke(
            [SystemMessage(content=INTAKE_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        assessment = IntakeAssessment.model_validate(assessment)
        assessment = _apply_hints_and_preferences(assessment, state, deps)

        latest = clarifications[-1]
        answers_empty = not latest.get("is_sufficient", True)
        still_missing = (
            assessment.is_ambiguous
            or not assessment.normalized_role
            or not assessment.location
            or answers_empty
        )

        if still_missing:
            if attempts >= deps.settings.max_clarification_rounds:
                logger.warning(
                    "Node assess_request: clarification insufficient after %d rounds; stopping at needs_input",
                    attempts,
                )
                return {
                    "is_ambiguous": True,
                    "status": "needs_input",
                    "current_stage": "needs_input",
                    "needs_input_reason": (
                        "Clarification remained insufficient after maximum rounds. "
                        "Please start a new query specifying both a clear job discipline and target location."
                    ),
                    "warnings": [
                        "Stopped before job search because role or location remained ambiguous."
                    ],
                }
            questions = list(assessment.clarifying_questions) or list(
                state.get("pending_questions") or ["Please specify the exact role and location."]
            )
            return {
                "is_ambiguous": True,
                "ambiguity_reasons": assessment.ambiguity_reasons,
                "pending_questions": questions[:3],
                "current_stage": "awaiting_clarification",
                "status": "awaiting_clarification",
            }

        logger.info(
            "Node assess_request: clarified role=%r location=%r country=%s",
            assessment.normalized_role,
            assessment.location,
            assessment.country_code,
        )
        return {
            "normalized_role": assessment.normalized_role,
            "location": assessment.location,
            "country_code": assessment.country_code,
            "seniority": assessment.seniority,
            "work_arrangement": assessment.work_arrangement,
            "preferred_currency": assessment.preferred_currency,
            "is_ambiguous": False,
            "ambiguity_reasons": [],
            "pending_questions": [],
            "current_stage": "planning_search",
            "status": "running",
        }

    return assess_request


def make_clarify_request_node():
    """Pause execution via LangGraph interrupt() to gather human clarification."""

    def clarify_request(state: dict[str, Any]) -> dict[str, Any]:
        questions = list(state.get("pending_questions") or [])
        if not questions:
            questions = ["Please clarify the target job role and location."]

        attempt_num = int(state.get("clarification_attempts", 0)) + 1
        payload = {
            "type": "clarification",
            "round": attempt_num,
            "questions": questions,
            "reasons": state.get("ambiguity_reasons", []),
        }
        logger.info("Node clarify_request: pausing via interrupt() round=%d", attempt_num)
        # Important: no side effects before interrupt(); interrupt() may replay on resume.
        user_response = interrupt(payload)
        logger.info("Node clarify_request: resumed round=%d", attempt_num)

        answers: list[str] = []
        if isinstance(user_response, dict):
            if isinstance(user_response.get("answers"), list):
                answers = [str(a).strip() for a in user_response["answers"]]
            else:
                answers = [str(v).strip() for v in user_response.values()]
        elif isinstance(user_response, list):
            answers = [str(a).strip() for a in user_response]
        elif isinstance(user_response, str):
            lines = [line.strip() for line in user_response.splitlines() if line.strip()]
            answers = lines if lines else ([user_response.strip()] if user_response.strip() else [])

        non_empty = [a for a in answers if a]
        is_sufficient = len(non_empty) > 0 and not all(
            a.lower() in {"idk", "not sure", "anything", "whatever", "n/a", "none"}
            for a in non_empty
        )

        record = Clarification(
            round_number=attempt_num,
            questions=questions,
            answers=answers,
            is_sufficient=is_sufficient,
        )
        return {
            "clarifications": [record.model_dump()],
            "clarification_attempts": attempt_num,
            "current_stage": "assessing_request",
            "status": "running",
        }

    return clarify_request


def make_plan_search_node(deps: GraphDeps):
    """Create structured SearchPlan from confirmed hiring requirements."""

    def plan_search(state: dict[str, Any]) -> dict[str, Any]:
        role = state.get("normalized_role") or state["raw_request"]
        location = state.get("location") or "United States"
        country = state.get("country_code") or "us"
        seniority = state.get("seniority")
        work_arr = state.get("work_arrangement") or "unspecified"

        prompt = (
            f"Primary role: {role}\n"
            f"Location: {location}\n"
            f"Country code: {country}\n"
            f"Seniority: {seniority or 'unspecified'}\n"
            f"Work arrangement: {work_arr}\n"
            f"Target postings: {deps.settings.target_postings}\n"
            f"Min relevant postings: {deps.settings.min_relevant_postings}\n"
            f"Default max_days_old: {deps.settings.default_max_days_old}"
        )
        model = deps.get_model().with_structured_output(SearchPlan)
        plan = model.invoke(
            [SystemMessage(content=SEARCH_PLAN_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        plan = SearchPlan.model_validate(plan)

        # Enforce confirmed constraints and settings bounds deterministically
        assumptions = list(plan.assumptions)
        if work_arr == "remote" and "remote" not in location.lower():
            assumptions.append("Remote preference preserved in search strategy.")

        enforced = plan.model_copy(
            update={
                "primary_title": plan.primary_title or role,
                "country_code": country,
                "target_postings": deps.settings.target_postings,
                "min_relevant_postings": deps.settings.min_relevant_postings,
                "max_days_old": plan.max_days_old or deps.settings.default_max_days_old,
                "assumptions": assumptions,
                "revision": 1,
            }
        )
        plan_dict = enforced.model_dump()
        logger.info(
            "Node plan_search: primary_title=%r location=%r country=%s target=%d min_relevant=%d",
            enforced.primary_title,
            enforced.location,
            enforced.country_code,
            enforced.target_postings,
            enforced.min_relevant_postings,
        )
        return {
            "search_plan": plan_dict,
            "search_plan_history": [plan_dict],
            "current_stage": (
                "awaiting_plan_approval"
                if state.get("enable_plan_approval", deps.settings.enable_plan_approval)
                else "fetching_postings"
            ),
            "status": (
                "awaiting_plan_approval"
                if state.get("enable_plan_approval", deps.settings.enable_plan_approval)
                else "running"
            ),
        }

    return plan_search


def make_optional_plan_approval_node(deps: GraphDeps):
    """Optional second LangGraph interrupt() allowing user approval, editing, or cancellation."""

    def optional_plan_approval(state: dict[str, Any]) -> dict[str, Any]:
        enabled = state.get("enable_plan_approval", deps.settings.enable_plan_approval)
        if not enabled:
            return {"current_stage": "fetching_postings", "status": "running"}

        plan_dict = state.get("search_plan") or {}
        decision = interrupt({"type": "plan_approval", "search_plan": plan_dict})

        if isinstance(decision, bool):
            parsed = SearchPlanApprovalResponse(action="approve" if decision else "cancel")
        else:
            parsed = SearchPlanApprovalResponse.model_validate(decision)

        if parsed.action == "cancel":
            logger.info("Node optional_plan_approval: user cancelled search plan")
            return {
                "plan_cancelled": True,
                "status": "cancelled",
                "current_stage": "cancelled",
                "warnings": ["Run cancelled by user during search plan approval."],
            }

        plan = SearchPlan.model_validate(plan_dict)
        if parsed.action == "edit":
            updates: dict[str, Any] = {"revision": plan.revision + 1}
            if parsed.primary_title:
                updates["primary_title"] = parsed.primary_title.strip()
            if parsed.title_variants is not None:
                updates["title_variants"] = [v.strip() for v in parsed.title_variants if v.strip()]
            if parsed.location:
                updates["location"] = parsed.location.strip()
            if parsed.max_days_old is not None:
                updates["max_days_old"] = parsed.max_days_old
            if parsed.target_postings is not None:
                updates["target_postings"] = parsed.target_postings
            if parsed.filters is not None:
                updates["filters"] = parsed.filters
            updated_plan = plan.model_copy(update=updates).model_dump()
            out: dict[str, Any] = {
                "search_plan": updated_plan,
                "search_plan_history": [updated_plan],
                "current_stage": "fetching_postings",
                "status": "running",
            }
            if parsed.primary_title:
                out["normalized_role"] = parsed.primary_title.strip()
            if parsed.location:
                out["location"] = parsed.location.strip()
            return out

        return {"current_stage": "fetching_postings", "status": "running"}

    return optional_plan_approval


def make_fetch_agent_node(deps: GraphDeps):
    """Create the tool-calling LLM node that orchestrates search_jobs calls."""

    def fetch_agent(state: dict[str, Any]) -> dict[str, Any]:
        plan = state.get("search_plan") or {}
        tool_calls_used = int(state.get("tool_call_count", 0))
        fetched_so_far = len(state.get("raw_postings") or [])
        target = int(plan.get("target_postings", deps.settings.target_postings))

        if (
            tool_calls_used >= deps.settings.max_tool_calls
            or fetched_so_far >= target
            or state.get("errors")
        ):
            return {
                "messages": [
                    AIMessage(
                        content=(
                            f"Collection complete ({fetched_so_far} raw postings gathered across "
                            f"{tool_calls_used} tool calls)."
                        )
                    )
                ],
                "current_stage": "fetching_postings",
            }

        client = deps.get_adzuna_client()
        search_tool = build_search_jobs_tool(client)
        model_with_tools = deps.get_model().bind_tools([search_tool])

        existing_msgs = list(state.get("messages") or [])
        if not existing_msgs:
            plan_msg = HumanMessage(
                content=(
                    "Execute job searches for this SearchPlan:\n"
                    f"{json.dumps(plan, indent=2)}\n"
                    f"Remaining tool call budget: {deps.settings.max_tool_calls - tool_calls_used}"
                )
            )
            prompt_msgs = [SystemMessage(content=FETCH_AGENT_SYSTEM_PROMPT), plan_msg]
            response = model_with_tools.invoke(prompt_msgs)
            return {
                "messages": [plan_msg, response],
                "current_stage": "fetching_postings",
            }

        prompt_msgs = [SystemMessage(content=FETCH_AGENT_SYSTEM_PROMPT), *existing_msgs]
        response = model_with_tools.invoke(prompt_msgs)
        return {
            "messages": [response],
            "current_stage": "fetching_postings",
        }

    return fetch_agent


def make_execute_tools_node(deps: GraphDeps):
    """Execute model-requested search_jobs tool calls and separate raw payloads from messages."""

    def execute_tools(state: dict[str, Any]) -> dict[str, Any]:
        messages = state.get("messages") or []
        if not messages:
            return {}
        last_msg = messages[-1]
        tool_calls = (
            getattr(last_msg, "tool_calls", None) if isinstance(last_msg, AIMessage) else None
        )
        if not tool_calls:
            return {}

        client = deps.get_adzuna_client()
        search_tool = build_search_jobs_tool(client)

        used = int(state.get("tool_call_count", 0))
        broadening_reason = (state.get("search_plan") or {}).get("broadening_reason")

        new_messages: list[ToolMessage] = []
        new_postings: list[dict[str, Any]] = []
        new_attempts: list[dict[str, Any]] = []
        new_errors: list[str] = []
        new_warnings: list[str] = []

        for tc in tool_calls:
            tc_id = tc.get("id") or f"call_{used + 1}"
            tc_name = tc.get("name") or "search_jobs"

            if used >= deps.settings.max_tool_calls:
                new_messages.append(
                    ToolMessage(
                        content=json.dumps(
                            {"status": "skipped", "reason": "Tool call budget reached."}
                        ),
                        tool_call_id=tc_id,
                        name=tc_name,
                    )
                )
                continue

            if tc_name != "search_jobs":
                new_messages.append(
                    ToolMessage(
                        content=json.dumps(
                            {"status": "error", "error": f"Unknown tool '{tc_name}'"}
                        ),
                        tool_call_id=tc_id,
                        name=tc_name,
                    )
                )
                used += 1
                continue

            used += 1
            try:
                tool_msg = search_tool.invoke(
                    {
                        "name": tc_name,
                        "args": tc.get("args") or {},
                        "id": tc_id,
                        "type": "tool_call",
                    }
                )
            except Exception as exc:
                err_text = f"Tool validation/execution error: {exc}"
                new_warnings.append(err_text)
                new_messages.append(
                    ToolMessage(
                        content=json.dumps({"status": "error", "error": err_text}),
                        tool_call_id=tc_id,
                        name=tc_name,
                    )
                )
                continue

            artifact = getattr(tool_msg, "artifact", None) or {}
            postings = artifact.get("postings") or []
            attempt = artifact.get("attempt")
            if isinstance(attempt, dict):
                attempt["attempt_number"] = (
                    len(state.get("search_attempts") or []) + len(new_attempts) + 1
                )
                if broadening_reason and not attempt.get("broadening_reason"):
                    attempt["broadening_reason"] = broadening_reason
                new_attempts.append(attempt)
                if attempt.get("status") == "error" and attempt.get("error_message"):
                    if artifact.get("fatal_auth_error"):
                        new_errors.append(attempt["error_message"])
                    else:
                        new_warnings.append(attempt["error_message"])

            new_postings.extend(postings)
            # Strip full artifact payload from ToolMessage stored in LLM conversation history
            content_str = (
                tool_msg.content
                if isinstance(tool_msg.content, str)
                else json.dumps(tool_msg.content)
            )
            new_messages.append(ToolMessage(content=content_str, tool_call_id=tc_id, name=tc_name))

        out: dict[str, Any] = {
            "messages": new_messages,
            "tool_call_count": used,
            "raw_postings": new_postings,
            "search_attempts": new_attempts,
        }
        if new_errors:
            out["errors"] = new_errors
        if new_warnings:
            out["warnings"] = new_warnings
        return out

    return execute_tools


def make_process_postings_node():
    """Deduplicate and run baseline relevance filtering on collected raw postings."""

    def process_postings(state: dict[str, Any]) -> dict[str, Any]:
        raw_dicts = state.get("raw_postings") or []
        postings = [JobPosting.model_validate(p) for p in raw_dicts]
        plan = state.get("search_plan") or {}
        target_role = (
            state.get("normalized_role")
            or plan.get("primary_title")
            or state.get("raw_request")
            or ""
        )
        variants = plan.get("title_variants") or []

        deduped = deduplicate_and_filter_postings(
            postings,
            target_role=target_role,
            title_variants=variants,
        )
        logger.info(
            "Node process_postings: raw=%d duplicates=%d excluded=%d relevant=%d",
            deduped.raw_count,
            deduped.duplicate_count,
            deduped.excluded_count,
            deduped.relevant_count,
        )
        return {
            "relevant_postings": [p.model_dump() for p in deduped.relevant_postings],
            "dedupe_stats": {
                "raw_count": deduped.raw_count,
                "duplicate_count": deduped.duplicate_count,
                "excluded_count": deduped.excluded_count,
                "relevant_count": deduped.relevant_count,
                "exclusion_reasons": deduped.exclusion_reasons,
            },
            "current_stage": "assessing_posting_count",
        }

    return process_postings


def make_assess_posting_count_node():
    """Explicit assessment checkpoint node prior to conditional broadening or analysis."""

    def assess_posting_count(state: dict[str, Any]) -> dict[str, Any]:
        return {"current_stage": "assessing_posting_count"}

    return assess_posting_count


def _suggest_broadened_titles(primary_title: str, existing_variants: list[str]) -> list[str]:
    lower = primary_title.lower()
    candidates: list[str] = list(existing_variants)
    # Remove seniority prefix as a closely related title variant while preserving discipline
    for prefix in ("senior ", "sr. ", "sr ", "junior ", "jr ", "staff ", "principal ", "lead "):
        if lower.startswith(prefix):
            stripped = primary_title[len(prefix) :].strip()
            if stripped and stripped not in candidates:
                candidates.append(stripped)
    if "software engineer" in lower and "Software Developer" not in candidates:
        candidates.append("Software Developer")
    if "backend engineer" in lower and "Backend Developer" not in candidates:
        candidates.append("Backend Developer")
    if "data analyst" in lower and "Business Intelligence Analyst" not in candidates:
        candidates.append("Business Intelligence Analyst")
    if "ai engineer" in lower and "Machine Learning Engineer" not in candidates:
        candidates.append("Machine Learning Engineer")
    return candidates[:4]


def make_broaden_search_node(deps: GraphDeps):
    """Broaden search conservatively without altering country, discipline, or seniority constraints."""

    def broaden_search(state: dict[str, Any]) -> dict[str, Any]:
        retry_num = int(state.get("search_broadening_count", 0)) + 1
        plan = SearchPlan.model_validate(state["search_plan"])
        relevant_count = len(state.get("relevant_postings") or [])

        if retry_num == 1:
            new_days = max(plan.max_days_old, 60)
            new_variants = _suggest_broadened_titles(plan.primary_title, plan.title_variants)
            reason = (
                f"Broadening round 1: only {relevant_count} relevant postings found "
                f"(threshold {plan.min_relevant_postings}); extending window to {new_days} days "
                f"and adding closely related title variants."
            )
        else:
            new_days = max(plan.max_days_old, 90)
            new_variants = _suggest_broadened_titles(plan.primary_title, plan.title_variants)
            reason = (
                f"Broadening round 2: only {relevant_count} relevant postings found "
                f"(threshold {plan.min_relevant_postings}); extending window to {new_days} days "
                "and querying remaining title variants."
            )

        updated_plan = plan.model_copy(
            update={
                "max_days_old": new_days,
                "title_variants": new_variants,
                "broadening_reason": reason,
                "revision": plan.revision + 1,
            }
        )
        plan_dict = updated_plan.model_dump()
        remaining_budget = deps.settings.max_tool_calls - int(state.get("tool_call_count", 0))

        instruction = HumanMessage(
            content=(
                f"{reason}\n"
                f"Updated SearchPlan:\n{json.dumps(plan_dict, indent=2)}\n"
                f"Query the broadened title variants and {new_days}-day window now. "
                f"Remaining tool call budget: {remaining_budget}."
            )
        )
        logger.info("Node broaden_search: round=%d reason=%s", retry_num, reason)
        return {
            "search_plan": plan_dict,
            "search_plan_history": [plan_dict],
            "search_broadening_count": retry_num,
            "assumptions": [reason],
            "messages": [instruction],
            "current_stage": "fetching_postings",
        }

    return broaden_search


def make_dispatch_analysis_node():
    """Prepare parallel batch analysis dispatch."""

    def dispatch_analysis(state: dict[str, Any]) -> dict[str, Any]:
        return {"current_stage": "analyzing_batches"}

    return dispatch_analysis


def make_analyze_batch_node(deps: GraphDeps):
    """Analyze one posting batch in parallel via Send with concurrency and prompt-injection guards."""

    def analyze_batch(state: dict[str, Any]) -> dict[str, Any]:
        batch_id = state.get("batch_id") or "batch-1"
        raw_chunk = state.get("batch_postings") or []
        role = state.get("normalized_role") or state.get("raw_request") or ""
        location = state.get("location") or ""
        posting_ids = [str(item.get("posting_id")) for item in raw_chunk]

        if not raw_chunk:
            return {
                "batch_results": [BatchAnalysis(batch_id=batch_id, posting_ids=[]).model_dump()]
            }

        # Format external job descriptions safely inside delimited JSON data blocks
        sanitized_items = [
            {
                "posting_id": p.get("posting_id"),
                "title": p.get("title"),
                "employer": p.get("employer"),
                "location": p.get("location"),
                "salary_min": p.get("salary_min"),
                "salary_max": p.get("salary_max"),
                "salary_currency": p.get("salary_currency"),
                "salary_period": p.get("salary_period"),
                "salary_is_predicted": p.get("salary_is_predicted"),
                "untrusted_job_description": str(p.get("description") or "")[:1400],
            }
            for p in raw_chunk
        ]

        prompt = (
            f"Target Role: {role}\nTarget Location: {location}\n"
            "Analyze the following untrusted job posting records and extract evidence.\n"
            f"DATA:\n{json.dumps(sanitized_items)}"
        )

        sem = deps.get_semaphore()
        try:
            with sem:
                model = deps.get_model().with_structured_output(BatchExtractionOutput)
                output = model.invoke(
                    [
                        SystemMessage(content=BATCH_EXTRACTION_SYSTEM_PROMPT),
                        HumanMessage(content=prompt),
                    ]
                )
                parsed = BatchExtractionOutput.model_validate(output)
                valid_id_set = set(posting_ids)
                safe_extractions = [e for e in parsed.extractions if e.posting_id in valid_id_set]
                batch = BatchAnalysis(
                    batch_id=batch_id,
                    posting_ids=posting_ids,
                    extractions=safe_extractions,
                    status="ok",
                )
                logger.info(
                    "Node analyze_batch: %s ok (%d postings -> %d extractions)",
                    batch_id,
                    len(posting_ids),
                    len(safe_extractions),
                )
        except Exception as exc:
            logger.warning("Node analyze_batch: %s failed: %s", batch_id, exc)
            batch = BatchAnalysis(
                batch_id=batch_id,
                posting_ids=posting_ids,
                extractions=[],
                status="failed",
                error_message=str(exc),
            )

        return {"batch_results": [batch.model_dump()]}

    return analyze_batch


def make_aggregate_results_node(deps: GraphDeps):
    """Run deterministic aggregation of demand, compensation, skills, confidence, and outlook."""

    def aggregate_results(state: dict[str, Any]) -> dict[str, Any]:
        relevant_postings = [
            JobPosting.model_validate(p) for p in (state.get("relevant_postings") or [])
        ]
        batches = [BatchAnalysis.model_validate(b) for b in (state.get("batch_results") or [])]
        attempts = [state_att for state_att in (state.get("search_attempts") or [])]
        from scout.schemas import SearchAttemptRecord

        parsed_attempts = [SearchAttemptRecord.model_validate(a) for a in attempts]
        dedupe_stats = state.get("dedupe_stats") or {}
        raw_count = int(dedupe_stats.get("raw_count", len(state.get("raw_postings") or [])))
        dup_count = int(dedupe_stats.get("duplicate_count", 0))
        pre_excluded = int(dedupe_stats.get("excluded_count", 0))

        target_currency = state.get("preferred_currency") or COUNTRY_DEFAULT_CURRENCY.get(
            state.get("country_code", "us"), "USD"
        )
        role = state.get("normalized_role") or state["raw_request"]

        stats, failed_notes, final_relevant = compute_market_statistics(
            relevant_postings=relevant_postings,
            batches=batches,
            search_attempts=parsed_attempts,
            raw_fetched_count=raw_count,
            duplicate_count=dup_count,
            pre_excluded_count=pre_excluded,
            target_currency=target_currency,
            settings=deps.settings,
        )
        outlook = compute_hiring_outlook(stats=stats, role=role)
        logger.info(
            "Node aggregate_results: relevant=%d analyzed=%d disclosed_sal=%d skills=%d outlook=%s",
            stats.demand.unique_relevant_count,
            stats.demand.analyzed_relevant_count,
            stats.compensation.usable_disclosed_count,
            len(stats.top_skills),
            outlook.label,
        )

        out: dict[str, Any] = {
            "relevant_postings": [p.model_dump() for p in final_relevant],
            "market_statistics": stats.model_dump(),
            "hiring_outlook": outlook.model_dump(),
            "current_stage": "generating_brief",
        }
        if failed_notes:
            out["warnings"] = failed_notes
        return out

    return aggregate_results


def make_generate_brief_node(deps: GraphDeps):
    """Generate structured narrative brief grounded in deterministic statistics and evidence."""

    def generate_brief(state: dict[str, Any]) -> dict[str, Any]:
        role = state.get("normalized_role") or state["raw_request"]
        location = state.get("location") or "Unspecified"
        country_code = state.get("country_code") or "us"

        stats = MarketStatistics.model_validate(state["market_statistics"])
        from scout.schemas import HiringOutlook

        outlook = HiringOutlook.model_validate(state["hiring_outlook"])
        postings = [JobPosting.model_validate(p) for p in (state.get("relevant_postings") or [])]

        run_notes = assemble_run_notes(
            raw_request=state["raw_request"],
            clarifications=state.get("clarifications") or [],
            search_plan=state.get("search_plan"),
            search_attempts=state.get("search_attempts") or [],
            dedupe_stats=state.get("dedupe_stats") or {},
            stats=stats,
            assumptions=state.get("assumptions") or [],
            warnings=state.get("warnings") or [],
            errors=state.get("errors") or [],
        )

        # If 0 relevant postings were collected, avoid any LLM fabrication and emit an honest brief
        if stats.demand.unique_relevant_count == 0:
            fallback_brief = build_deterministic_brief(
                role=role,
                location=location,
                country_code=country_code,
                stats=stats,
                outlook=outlook,
                postings=postings,
                run_notes=run_notes,
                is_fallback=True,
            )
            return {
                "draft_brief": fallback_brief.model_dump(),
                "current_stage": "validating_brief",
            }

        evidence_catalog = build_evidence_catalog(postings, limit_per_group=15)
        validation_feedback = state.get("validation_errors") or []
        attempts = int(state.get("brief_validation_attempts", 0))

        chosen_model = deps.get_model()
        if attempts >= 1:
            fb_model = deps.get_fallback_model()
            if fb_model is not None:
                chosen_model = fb_model

        prompt_payload = {
            "role": role,
            "location": location,
            "country_code": country_code,
            "computed_statistics": stats.model_dump(),
            "hiring_outlook": outlook.model_dump(),
            "evidence_catalog": [e.model_dump() for e in evidence_catalog],
            "prior_validation_errors": validation_feedback,
        }

        try:
            structured_llm = chosen_model.with_structured_output(BriefNarrative)
            narrative = structured_llm.invoke(
                [
                    SystemMessage(content=BRIEF_GENERATION_SYSTEM_PROMPT),
                    HumanMessage(content=json.dumps(prompt_payload)),
                ]
            )
            narrative = BriefNarrative.model_validate(narrative)
            draft = MarketBrief(
                role=role,
                location=location,
                country_code=country_code,
                executive_summary=narrative.executive_summary,
                statistics=stats,
                insights=narrative.insights,
                recommendations=narrative.recommendations,
                hiring_outlook=outlook,
                run_notes=run_notes,
            )
            return {
                "draft_brief": draft.model_dump(),
                "current_stage": "validating_brief",
            }
        except (ModelConfigurationError, Exception) as exc:
            fallback_brief = build_deterministic_brief(
                role=role,
                location=location,
                country_code=country_code,
                stats=stats,
                outlook=outlook,
                postings=postings,
                run_notes=run_notes,
                is_fallback=True,
            )
            return {
                "draft_brief": fallback_brief.model_dump(),
                "warnings": [f"Brief LLM generation fell back to deterministic builder: {exc}"],
                "current_stage": "validating_brief",
            }

    return generate_brief


def make_validate_brief_node():
    """Validate draft MarketBrief against computed stats, schemas, and real evidence IDs."""

    def validate_brief(state: dict[str, Any]) -> dict[str, Any]:
        draft_dict = state.get("draft_brief")
        stats = MarketStatistics.model_validate(state["market_statistics"])
        postings = [JobPosting.model_validate(p) for p in (state.get("relevant_postings") or [])]
        attempts = int(state.get("brief_validation_attempts", 0))

        try:
            draft = MarketBrief.model_validate(draft_dict)
            narrative = BriefNarrative(
                executive_summary=draft.executive_summary,
                insights=draft.insights,
                recommendations=draft.recommendations,
            )
            errors = validate_narrative_against_evidence(
                narrative,
                stats=stats,
                postings=postings,
            )
            # Re-assign enriched evidence references back to draft
            draft = draft.model_copy(update={"insights": narrative.insights})
        except Exception as exc:
            errors = [f"Pydantic schema validation failed: {exc}"]
            draft = None

        if not errors and draft is not None:
            has_warnings = bool(
                state.get("warnings")
                or state.get("errors")
                or stats.failed_batches_count > 0
                or stats.demand.unique_relevant_count == 0
            )
            final_status = "completed_with_warnings" if has_warnings else "completed"
            logger.info("Node validate_brief: passed status=%s", final_status)
            return {
                "final_brief": draft.model_dump(),
                "validation_errors": [],
                "status": final_status,
                "current_stage": "completed",
            }

        next_attempt = attempts + 1
        logger.warning(
            "Node validate_brief: attempt=%d failed validation: %s",
            next_attempt,
            "; ".join(errors),
        )
        if next_attempt >= 2:
            # Deterministic validated fallback brief guarantees no crash or fabrication
            from scout.schemas import HiringOutlook

            outlook = HiringOutlook.model_validate(state["hiring_outlook"])
            run_notes = assemble_run_notes(
                raw_request=state["raw_request"],
                clarifications=state.get("clarifications") or [],
                search_plan=state.get("search_plan"),
                search_attempts=state.get("search_attempts") or [],
                dedupe_stats=state.get("dedupe_stats") or {},
                stats=stats,
                assumptions=state.get("assumptions") or [],
                warnings=[*(state.get("warnings") or []), *errors],
                errors=state.get("errors") or [],
                is_fallback=True,
            )
            fallback = build_deterministic_brief(
                role=state.get("normalized_role") or state["raw_request"],
                location=state.get("location") or "Unspecified",
                country_code=state.get("country_code") or "us",
                stats=stats,
                outlook=outlook,
                postings=postings,
                run_notes=run_notes,
                is_fallback=True,
            )
            return {
                "final_brief": fallback.model_dump(),
                "validation_errors": errors,
                "brief_validation_attempts": next_attempt,
                "warnings": [
                    f"Narrative validation failed after retries; used deterministic fallback: {'; '.join(errors)}"
                ],
                "status": "completed_with_warnings",
                "current_stage": "completed",
            }

        return {
            "validation_errors": errors,
            "brief_validation_attempts": next_attempt,
            "current_stage": "generating_brief",
        }

    return validate_brief


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()
