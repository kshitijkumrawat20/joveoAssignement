"""Graph routing, tool-calling, broadening, batching, and long-term memory tests."""

from __future__ import annotations

import json
from typing import Any

import httpx
from langchain_core.messages import AIMessage, BaseMessage

from app.agents.nodes import GraphDeps
from app.schemas.hiring import UserPreferences
from app.schemas.job import BatchExtractionOutput, PostingExtraction
from app.services.scout_service import ScoutService
from tests.conftest import (
    FakeChatModel,
    default_structured_handler,
    make_adzuna_results,
    make_mock_adzuna_client,
    make_test_settings,
)


def test_clear_request_skips_clarification_and_executes_tool_call() -> None:
    settings = make_test_settings(min_relevant_postings=5)
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "count": 120,
                "results": make_adzuna_results(8, title="Data Analyst", location="Bangalore"),
            },
        )

    svc = ScoutService(
        deps=GraphDeps(
            settings=settings,
            chat_model=FakeChatModel(),
            adzuna_client=make_mock_adzuna_client(settings, handler),
        )
    )
    view = svc.start_run(raw_request="Data Analyst, Bangalore")

    assert view.status == "completed"
    assert len(seen_urls) == 1
    assert "/jobs/in/search/1" in seen_urls[0]
    assert view.final_brief is not None
    assert view.final_brief.statistics.demand.unique_relevant_count == 8
    assert view.final_brief.run_notes.clarifications == []


def test_insufficient_postings_triggers_at_most_two_broadening_retries() -> None:
    settings = make_test_settings(min_relevant_postings=50, max_search_retries=2)
    call_counter = {"count": 0}

    def http_handler(request: httpx.Request) -> httpx.Response:
        call_counter["count"] += 1
        return httpx.Response(
            200,
            json={
                "count": 3,
                "results": make_adzuna_results(
                    2,
                    title="Data Analyst",
                    location="Bangalore",
                    start_id=call_counter["count"] * 10,
                ),
            },
        )

    def tool_handler(messages: list[BaseMessage]) -> AIMessage:
        if messages[-1].type == "tool":
            return AIMessage(content="Search turn done.")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": f"tc_{len(messages)}",
                    "name": "search_jobs",
                    "args": {
                        "title": "Data Analyst",
                        "location": "Bangalore",
                        "country": "in",
                        "page": 1,
                        "max_days_old": 30,
                    },
                    "type": "tool_call",
                }
            ],
        )

    svc = ScoutService(
        deps=GraphDeps(
            settings=settings,
            chat_model=FakeChatModel(tool_handler=tool_handler),
            adzuna_client=make_mock_adzuna_client(settings, http_handler),
        )
    )
    view = svc.start_run(raw_request="Data Analyst, Bangalore")

    assert view.final_brief is not None
    assert call_counter["count"] == 3
    assert len(view.final_brief.run_notes.search_attempts) == 3


def test_zero_results_produces_honest_brief_without_fabrication() -> None:
    settings = make_test_settings(min_relevant_postings=5, max_search_retries=1)

    def http_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"count": 0, "results": []})

    svc = ScoutService(
        deps=GraphDeps(
            settings=settings,
            chat_model=FakeChatModel(),
            adzuna_client=make_mock_adzuna_client(settings, http_handler),
        )
    )
    view = svc.start_run(raw_request="Data Analyst, Bangalore")

    assert view.status == "completed_with_warnings"
    assert view.final_brief is not None
    assert view.final_brief.statistics.demand.unique_relevant_count == 0
    assert view.final_brief.recommendations.suggested_salary_min is None
    assert view.final_brief.hiring_outlook.label == "Competitive"
    assert view.final_brief.hiring_outlook.confidence == "Low"
    assert view.final_brief.run_notes.is_deterministic_fallback is True


def test_over_200_postings_batching_parallel_aggregation_and_failed_batch_reporting() -> None:
    settings = make_test_settings(
        target_postings=250,
        min_relevant_postings=10,
        batch_size=40,
        max_batch_concurrency=3,
    )
    page_counter = {"page": 0}

    def http_handler(request: httpx.Request) -> httpx.Response:
        page_counter["page"] += 1
        p = page_counter["page"]
        return httpx.Response(
            200,
            json={
                "count": 225,
                "results": make_adzuna_results(
                    45,
                    title="Data Analyst",
                    location="Bangalore",
                    start_id=(p - 1) * 45 + 1,
                ),
            },
        )

    def tool_handler(messages: list[BaseMessage]) -> AIMessage:
        if messages[-1].type == "tool":
            if page_counter["page"] >= 5:
                return AIMessage(content="All 5 pages retrieved.")
            next_page = page_counter["page"] + 1
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"tc_page_{next_page}",
                        "name": "search_jobs",
                        "args": {
                            "title": "Data Analyst",
                            "location": "Bangalore",
                            "country": "in",
                            "page": next_page,
                            "max_days_old": 30,
                        },
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "tc_page_1",
                    "name": "search_jobs",
                    "args": {
                        "title": "Data Analyst",
                        "location": "Bangalore",
                        "country": "in",
                        "page": 1,
                        "max_days_old": 30,
                    },
                    "type": "tool_call",
                }
            ],
        )

    batch_calls = {"n": 0}

    def structured_with_one_batch_failure(schema: type[Any], messages: list[BaseMessage]) -> Any:
        if schema is BatchExtractionOutput:
            batch_calls["n"] += 1
            if batch_calls["n"] == 2:
                raise RuntimeError("Simulated LLM rate limit on batch 2")
            content = "\n".join(str(m.content) for m in messages)
            items = json.loads(content.split("DATA:\n", 1)[1])
            return BatchExtractionOutput(
                extractions=[
                    PostingExtraction(
                        posting_id=item["posting_id"],
                        is_relevant=True,
                        relevance_reason="Relevant",
                        normalized_title_family="Data Analyst",
                        employer_name=item["employer"],
                        required_skills=["SQL", "Python"],
                    )
                    for item in items
                ]
            )
        return default_structured_handler(schema, messages)

    svc = ScoutService(
        deps=GraphDeps(
            settings=settings,
            chat_model=FakeChatModel(
                structured_handler=structured_with_one_batch_failure,
                tool_handler=tool_handler,
            ),
            adzuna_client=make_mock_adzuna_client(settings, http_handler),
        )
    )
    view = svc.start_run(raw_request="Data Analyst, Bangalore")

    assert view.status == "completed_with_warnings"
    assert view.final_brief is not None
    stats = view.final_brief.statistics
    assert stats.total_batches_count == 6
    assert stats.failed_batches_count == 1
    assert stats.demand.unique_relevant_count == 225
    assert stats.demand.analyzed_relevant_count == 185
    assert any("failed" in w.lower() for w in view.final_brief.run_notes.failures_and_warnings)


def test_long_term_memory_preferences_persist_across_threads() -> None:
    settings = make_test_settings(min_relevant_postings=2)

    def http_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "count": 5,
                "results": make_adzuna_results(4, title="Data Analyst", location="Bangalore"),
            },
        )

    svc = ScoutService(
        deps=GraphDeps(
            settings=settings,
            chat_model=FakeChatModel(),
            adzuna_client=make_mock_adzuna_client(settings, http_handler),
        )
    )
    svc.save_preferences(
        UserPreferences(
            user_id="csm_alice",
            default_currency="USD",
            preferred_location="Bangalore",
            enable_plan_approval=True,
        )
    )

    view = svc.start_run(raw_request="Data Analyst, Bangalore", user_id="csm_alice")
    assert view.status == "awaiting_plan_approval"

    reset_prefs = svc.reset_preferences("csm_alice")
    assert reset_prefs.enable_plan_approval is None


def test_graph_image_saved_once_when_missing_and_skipped_when_present(
    tmp_path, monkeypatch
) -> None:
    from app.agents.scout_agent import build_scout_graph

    img_path = tmp_path / "scout_graph.png"
    calls = {"n": 0}

    class FakeDrawableGraph:
        def draw_mermaid_png(self, **kwargs):
            calls["n"] += 1
            return b"\x89PNG\r\n\x1a\nfake-png"

    compiled = build_scout_graph(save_image_if_missing=False)
    monkeypatch.setattr(compiled, "get_graph", lambda: FakeDrawableGraph())

    from app.agents.scout_agent import save_graph_image_if_missing

    # First time: file does not exist -> saves it
    saved = save_graph_image_if_missing(compiled, output_path=img_path)
    assert saved == img_path
    assert img_path.exists()
    assert calls["n"] == 1

    # Second time: file already exists -> skips regeneration
    saved_again = save_graph_image_if_missing(compiled, output_path=img_path)
    assert saved_again == img_path
    assert calls["n"] == 1
