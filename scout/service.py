"""Application service managing compiled graph execution, thread locks, and preferences."""

from __future__ import annotations

import logging
import threading
import uuid
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel, Field

from scout.config import Settings, get_settings
from scout.graph import build_scout_graph, get_graph_mermaid
from scout.logging_config import configure_logging
from scout.nodes import GraphDeps
from scout.reporting import render_brief_json, render_brief_markdown
from scout.schemas import MarketBrief, RunStatus, SearchPlan, UserPreferences

logger = logging.getLogger(__name__)


class RunConflictError(RuntimeError):
    """Raised when a thread is already running or not awaiting resume."""


class RunNotFoundError(KeyError):
    """Raised when a requested thread_id has no checkpoint state."""


class RunStateView(BaseModel):
    """Serialized state snapshot returned by API, CLI, and UI layers."""

    thread_id: str
    status: RunStatus
    current_stage: str
    pending_interrupt: dict[str, Any] | None = None
    search_plan: SearchPlan | None = None
    final_brief: MarketBrief | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    needs_input_reason: str | None = None


class ScoutService:
    """Thread-safe service wrapping the compiled LangGraph StateGraph and stores."""

    def __init__(
        self,
        deps: GraphDeps | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or (deps.settings if deps else get_settings())
        configure_logging(self.settings)
        self.checkpointer = InMemorySaver()
        self.store = InMemoryStore()
        self.deps = deps or GraphDeps(settings=self.settings, store=self.store)
        if self.deps.store is None:
            self.deps.store = self.store
        else:
            self.store = self.deps.store  # type: ignore[assignment]
        self.graph = build_scout_graph(
            self.deps,
            checkpointer=self.checkpointer,
            store=self.store,
        )
        self._locks_guard = threading.Lock()
        self._thread_locks: dict[str, threading.Lock] = {}
        self._known_threads: set[str] = set()

    def _get_lock(self, thread_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._thread_locks.get(thread_id)
            if lock is None:
                lock = threading.Lock()
                self._thread_locks[thread_id] = lock
            return lock

    def _extract_interrupt(
        self, state_snapshot: Any, raw_result: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        if raw_result and "__interrupt__" in raw_result and raw_result["__interrupt__"]:
            first = raw_result["__interrupt__"][0]
            return getattr(first, "value", first)
        tasks = getattr(state_snapshot, "tasks", None) or ()
        for task in tasks:
            interrupts = getattr(task, "interrupts", None) or ()
            if interrupts:
                first = interrupts[0]
                return getattr(first, "value", first)
        return None

    def _build_view(
        self,
        thread_id: str,
        values: dict[str, Any],
        pending_interrupt: dict[str, Any] | None,
    ) -> RunStateView:
        raw_status = values.get("status") or "running"
        stage = values.get("current_stage") or raw_status

        if pending_interrupt is not None:
            itype = pending_interrupt.get("type")
            if itype == "clarification":
                raw_status = "awaiting_clarification"
                stage = "awaiting_clarification"
            elif itype == "plan_approval":
                raw_status = "awaiting_plan_approval"
                stage = "awaiting_plan_approval"

        plan_dict = values.get("search_plan")
        plan = SearchPlan.model_validate(plan_dict) if plan_dict else None
        brief_dict = values.get("final_brief")
        brief = MarketBrief.model_validate(brief_dict) if brief_dict else None

        return RunStateView(
            thread_id=thread_id,
            status=raw_status,  # type: ignore[arg-type]
            current_stage=stage,
            pending_interrupt=pending_interrupt,
            search_plan=plan,
            final_brief=brief,
            warnings=list(values.get("warnings") or []),
            errors=list(values.get("errors") or []),
            needs_input_reason=values.get("needs_input_reason"),
        )

    def start_run(
        self,
        *,
        raw_request: str,
        user_id: str = "default",
        location_hint: str | None = None,
        seniority_hint: str | None = None,
        currency_hint: str | None = None,
        enable_plan_approval: bool | None = None,
        thread_id: str | None = None,
    ) -> RunStateView:
        """Start a new market scout execution on a unique thread_id."""
        tid = thread_id or uuid.uuid4().hex
        lock = self._get_lock(tid)
        if not lock.acquire(blocking=False):
            logger.warning("Run conflict on start_run for thread_id=%s", tid)
            raise RunConflictError(f"Thread '{tid}' is already executing.")

        try:
            self._known_threads.add(tid)
            prefs = self.get_preferences(user_id)
            plan_approval = (
                enable_plan_approval
                if enable_plan_approval is not None
                else (
                    prefs.enable_plan_approval
                    if prefs.enable_plan_approval is not None
                    else self.settings.enable_plan_approval
                )
            )
            logger.info(
                "Starting run thread_id=%s user_id=%s plan_approval=%s request=%r",
                tid,
                user_id,
                plan_approval,
                raw_request.strip()[:120],
            )
            initial_state: dict[str, Any] = {
                "thread_id": tid,
                "user_id": user_id,
                "raw_request": raw_request.strip(),
                "preferred_location_hint": location_hint,
                "seniority_hint": seniority_hint,
                "preferred_currency_hint": currency_hint,
                "enable_plan_approval": plan_approval,
                "clarification_attempts": 0,
                "tool_call_count": 0,
                "search_broadening_count": 0,
                "brief_validation_attempts": 0,
                "current_stage": "understanding_request",
                "status": "running",
            }
            config = {"configurable": {"thread_id": tid}}
            result = self.graph.invoke(initial_state, config=config)
            snapshot = self.graph.get_state(config)
            pending = self._extract_interrupt(snapshot, result)
            view = self._build_view(tid, dict(snapshot.values), pending)
            logger.info(
                "Run paused/finished thread_id=%s status=%s stage=%s warnings=%d errors=%d",
                tid,
                view.status,
                view.current_stage,
                len(view.warnings),
                len(view.errors),
            )
            return view
        except Exception as exc:
            logger.exception("Run failed unexpectedly thread_id=%s: %s", tid, exc)
            return RunStateView(
                thread_id=tid,
                status="failed",
                current_stage="failed",
                errors=[str(exc)],
            )
        finally:
            lock.release()

    def get_run(self, thread_id: str) -> RunStateView:
        """Fetch current checkpointed state for an existing run."""
        if thread_id not in self._known_threads:
            raise RunNotFoundError(f"Unknown thread_id: {thread_id}")
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise RunNotFoundError(f"No checkpoint state found for thread_id: {thread_id}")
        pending = self._extract_interrupt(snapshot)
        return self._build_view(thread_id, dict(snapshot.values), pending)

    def resume_run(self, thread_id: str, resume_payload: Any) -> RunStateView:
        """Resume an interrupted run on the same thread_id with validation and concurrency lock."""
        if thread_id not in self._known_threads:
            raise RunNotFoundError(f"Unknown thread_id: {thread_id}")

        lock = self._get_lock(thread_id)
        if not lock.acquire(blocking=False):
            logger.warning("Concurrent resume rejected for thread_id=%s", thread_id)
            raise RunConflictError(f"Thread '{thread_id}' already has a resume in progress.")

        try:
            config = {"configurable": {"thread_id": thread_id}}
            snapshot = self.graph.get_state(config)
            pending = self._extract_interrupt(snapshot)
            if pending is None:
                logger.warning("Resume attempted on non-interrupted thread_id=%s", thread_id)
                raise RunConflictError(
                    f"Thread '{thread_id}' is not paused at an interrupt and cannot be resumed."
                )

            logger.info(
                "Resuming thread_id=%s interrupt_type=%s",
                thread_id,
                pending.get("type"),
            )
            result = self.graph.invoke(Command(resume=resume_payload), config=config)
            updated_snapshot = self.graph.get_state(config)
            next_pending = self._extract_interrupt(updated_snapshot, result)
            view = self._build_view(thread_id, dict(updated_snapshot.values), next_pending)
            logger.info(
                "Resumed thread_id=%s status=%s stage=%s warnings=%d errors=%d",
                thread_id,
                view.status,
                view.current_stage,
                len(view.warnings),
                len(view.errors),
            )
            return view
        except RunConflictError:
            raise
        except Exception as exc:
            logger.exception("Resume failed unexpectedly thread_id=%s: %s", thread_id, exc)
            return RunStateView(
                thread_id=thread_id,
                status="failed",
                current_stage="failed",
                errors=[str(exc)],
            )
        finally:
            lock.release()

    def get_brief(self, thread_id: str) -> MarketBrief:
        """Return validated MarketBrief for a completed run."""
        view = self.get_run(thread_id)
        if view.final_brief is None:
            raise RunConflictError(
                f"Run '{thread_id}' does not have a completed brief (status={view.status})."
            )
        return view.final_brief

    def get_brief_json(self, thread_id: str) -> str:
        return render_brief_json(self.get_brief(thread_id))

    def get_brief_markdown(self, thread_id: str) -> str:
        return render_brief_markdown(self.get_brief(thread_id))

    def get_mermaid(self) -> str:
        return get_graph_mermaid(self.graph)

    # Long-term cross-thread preference memory (InMemoryStore)
    def get_preferences(self, user_id: str = "default") -> UserPreferences:
        item = self.store.get((user_id, "preferences"), "profile")
        if item and isinstance(item.value, dict):
            return UserPreferences.model_validate({"user_id": user_id, **item.value})
        return UserPreferences(user_id=user_id)

    def save_preferences(self, prefs: UserPreferences) -> UserPreferences:
        self.store.put(
            (prefs.user_id, "preferences"),
            "profile",
            {
                "default_currency": prefs.default_currency,
                "preferred_location": prefs.preferred_location,
                "enable_plan_approval": prefs.enable_plan_approval,
            },
        )
        return prefs

    def reset_preferences(self, user_id: str = "default") -> UserPreferences:
        self.store.delete((user_id, "preferences"), "profile")
        return UserPreferences(user_id=user_id)
