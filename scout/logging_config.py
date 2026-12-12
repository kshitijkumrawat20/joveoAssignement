"""Centralized backend logging configuration with automatic secret redaction."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scout.config import Settings


class SecretRedactingFilter(logging.Filter):
    """Mask configured secret values if they ever appear in log messages or args."""

    def __init__(self, secrets: list[str] | None = None) -> None:
        super().__init__()
        self._secrets = [s for s in (secrets or []) if s]

    def _redact(self, text: str) -> str:
        cleaned = text
        for secret in self._secrets:
            if secret in cleaned:
                cleaned = cleaned.replace(secret, "***")
        return cleaned

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._secrets:
            return True
        if isinstance(record.msg, str):
            record.msg = self._redact(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: self._redact(v) if isinstance(v, str) else v for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    self._redact(a) if isinstance(a, str) else a for a in record.args
                )
        return True


class JsonLogFormatter(logging.Formatter):
    """Compact single-line JSON formatter for structured log ingestion."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def _collect_secrets(settings: Settings | None) -> list[str]:
    if settings is None:
        return []
    secrets: list[str] = []
    for field in (
        settings.google_api_key,
        settings.adzuna_app_id,
        settings.adzuna_app_key,
        settings.langsmith_api_key,
    ):
        if field is not None:
            val = field.get_secret_value().strip()
            if val:
                secrets.append(val)
    return secrets


def configure_logging(
    settings: Settings | None = None,
    *,
    level: str | None = None,
    log_format: str | None = None,
) -> logging.Logger:
    """Configure the 'scout' package logger without duplicating handlers."""
    chosen_level_name = (level or (settings.log_level if settings else "INFO")).strip().upper()
    chosen_level = getattr(logging, chosen_level_name, logging.INFO)
    chosen_format = (log_format or (settings.log_format if settings else "text")).strip().lower()

    scout_logger = logging.getLogger("scout")
    scout_logger.setLevel(chosen_level)

    # Replace existing TalentScout handler so repeated calls remain idempotent
    for existing in list(scout_logger.handlers):
        if getattr(existing, "_talentscout_handler", False):
            scout_logger.removeHandler(existing)

    handler = logging.StreamHandler(sys.stdout)
    handler._talentscout_handler = True  # type: ignore[attr-defined]
    handler.setLevel(chosen_level)
    if chosen_format == "json":
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
    handler.addFilter(SecretRedactingFilter(_collect_secrets(settings)))
    scout_logger.addHandler(handler)

    # Keep third-party HTTP libraries quiet unless debugging
    if chosen_level > logging.DEBUG:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)

    return scout_logger
