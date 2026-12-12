"""Tests for backend logging configuration, HTTP middleware logs, and secret redaction."""

from __future__ import annotations

import io
import json
import logging

import httpx
from fastapi.testclient import TestClient

from app.agents.nodes import GraphDeps
from app.logging_config import SecretRedactingFilter, setup_logging
from app.main import create_app
from app.services.scout_service import ScoutService
from tests.conftest import (
    FakeChatModel,
    make_adzuna_results,
    make_mock_adzuna_client,
    make_test_settings,
)


def test_secret_redacting_filter_masks_credentials() -> None:
    flt = SecretRedactingFilter(["secret-google-123", "secret-adzuna-456"])
    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Calling key=%s and id=%s",
        args=("secret-google-123", "secret-adzuna-456"),
        exc_info=None,
    )
    assert flt.filter(record) is True
    rendered = record.getMessage()
    assert "secret-google-123" not in rendered
    assert "secret-adzuna-456" not in rendered
    assert "***" in rendered


def test_setup_logging_json_format_and_secret_redaction() -> None:
    settings = make_test_settings(
        google_api_key="my-secret-google",
        adzuna_app_id="my-secret-id",
        adzuna_app_key="my-secret-key",
        log_level="INFO",
        log_format="json",
    )
    buf = io.StringIO()
    logger = setup_logging(settings)
    handler = logger.handlers[-1]
    handler.setStream(buf)  # type: ignore[attr-defined]

    test_logger = logging.getLogger("app.logging_test")
    test_logger.info("Attempted call with my-secret-google and my-secret-key")

    output = buf.getvalue().strip()
    parsed = json.loads(output)
    assert parsed["level"] == "INFO"
    assert "my-secret-google" not in parsed["message"]
    assert "my-secret-key" not in parsed["message"]
    assert "***" in parsed["message"]


def test_backend_emits_api_service_node_and_adzuna_logs(caplog) -> None:
    settings = make_test_settings(min_relevant_postings=2)

    def http_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "count": 4,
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
    fastapi_app = create_app(svc)
    client = TestClient(fastapi_app)

    with caplog.at_level(logging.INFO, logger="app"):
        resp = client.post("/api/v1/runs", json={"request": "Data Analyst, Bangalore"})
        assert resp.status_code == 200

    messages = [rec.getMessage() for rec in caplog.records]
    assert any("HTTP POST /api/v1/runs -> 200" in m for m in messages)
    assert any("Starting run thread_id=" in m for m in messages)
    assert any("Node intake:" in m for m in messages)
    assert any("Adzuna search request:" in m for m in messages)
    assert any("Node validate_brief: passed" in m for m in messages)
