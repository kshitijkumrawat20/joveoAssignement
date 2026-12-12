"""FastAPI backend exposing TalentScout runs, HITL resume, briefs, and graph topology."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from scout.schemas import MarketBrief, UserPreferences
from scout.service import RunConflictError, RunNotFoundError, RunStateView, ScoutService


class StartRunRequest(BaseModel):
    """Payload to start a new talent market scout run."""

    request: str = Field(min_length=2, max_length=1000)
    user_id: str = Field(default="default", min_length=1, max_length=64)
    location: str | None = None
    seniority: str | None = None
    currency: str | None = None
    enable_plan_approval: bool | None = None


class ResumeRunRequest(BaseModel):
    """Payload to resume an interrupted run."""

    resume: Any


class PreferencesUpdateRequest(BaseModel):
    """Payload to update cross-thread user preferences."""

    default_currency: str | None = None
    preferred_location: str | None = None
    enable_plan_approval: bool | None = None


def create_app(service: ScoutService | None = None) -> FastAPI:
    """Build the FastAPI application with an application-lifetime ScoutService."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if not hasattr(application.state, "scout_service"):
            application.state.scout_service = service or ScoutService()
        yield

    application = FastAPI(
        title="TalentScout AI API",
        version="0.1.0",
        description="Evidence-backed Talent Market Scout Agent powered by LangGraph and Adzuna.",
        lifespan=lifespan,
    )
    if service is not None:
        application.state.scout_service = service

    def get_svc(req: Request) -> ScoutService:
        svc = getattr(req.app.state, "scout_service", None)
        if svc is None:
            svc = ScoutService()
            req.app.state.scout_service = svc
        return svc

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/graph")
    def graph_info(req: Request) -> dict[str, str]:
        svc = get_svc(req)
        return {"mermaid": svc.get_mermaid()}

    @application.post("/runs", response_model=RunStateView)
    def start_run(body: StartRunRequest, req: Request) -> RunStateView:
        svc = get_svc(req)
        return svc.start_run(
            raw_request=body.request,
            user_id=body.user_id,
            location_hint=body.location,
            seniority_hint=body.seniority,
            currency_hint=body.currency,
            enable_plan_approval=body.enable_plan_approval,
        )

    @application.get("/runs/{thread_id}", response_model=RunStateView)
    def get_run(thread_id: str, req: Request) -> RunStateView:
        svc = get_svc(req)
        try:
            return svc.get_run(thread_id)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.post("/runs/{thread_id}/resume", response_model=RunStateView)
    def resume_run(thread_id: str, body: ResumeRunRequest, req: Request) -> RunStateView:
        svc = get_svc(req)
        try:
            return svc.resume_run(thread_id, body.resume)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RunConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.get("/runs/{thread_id}/brief", response_model=MarketBrief)
    def get_brief(thread_id: str, req: Request) -> MarketBrief:
        svc = get_svc(req)
        try:
            return svc.get_brief(thread_id)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RunConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.get("/runs/{thread_id}/brief.md", response_class=PlainTextResponse)
    def get_brief_markdown(thread_id: str, req: Request) -> PlainTextResponse:
        svc = get_svc(req)
        try:
            md = svc.get_brief_markdown(thread_id)
            return PlainTextResponse(content=md, media_type="text/markdown")
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RunConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.get("/preferences/{user_id}", response_model=UserPreferences)
    def get_preferences(user_id: str, req: Request) -> UserPreferences:
        return get_svc(req).get_preferences(user_id)

    @application.put("/preferences/{user_id}", response_model=UserPreferences)
    def save_preferences(
        user_id: str, body: PreferencesUpdateRequest, req: Request
    ) -> UserPreferences:
        prefs = UserPreferences(
            user_id=user_id,
            default_currency=body.default_currency,
            preferred_location=body.preferred_location,
            enable_plan_approval=body.enable_plan_approval,
        )
        return get_svc(req).save_preferences(prefs)

    @application.delete("/preferences/{user_id}", response_model=UserPreferences)
    def reset_preferences(user_id: str, req: Request) -> UserPreferences:
        return get_svc(req).reset_preferences(user_id)

    return application


app = create_app()
