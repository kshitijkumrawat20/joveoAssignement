"""LLM initialization helper."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from scout.config import Settings, get_settings


class ModelConfigurationError(RuntimeError):
    """Raised when the configured LLM provider or credentials are invalid."""


def get_chat_model(
    settings: Settings | None = None,
    *,
    model_name: str | None = None,
    temperature: float | None = None,
) -> BaseChatModel:
    """Initialize the configured chat model cleanly without redundant wrappers."""
    cfg = settings or get_settings()
    provider = cfg.llm_provider.strip().lower()
    chosen_model = model_name or cfg.llm_model
    chosen_temp = cfg.llm_temperature if temperature is None else temperature

    if provider == "google":
        if not cfg.google_api_key or not cfg.google_api_key.get_secret_value().strip():
            raise ModelConfigurationError(
                "GOOGLE_API_KEY is not configured. Set it in .env before calling the LLM."
            )
        return ChatGoogleGenerativeAI(
            model=chosen_model,
            google_api_key=cfg.google_api_key.get_secret_value(),
            temperature=chosen_temp,
            max_retries=2,
            timeout=60,
        )

    raise ModelConfigurationError(
        f"Unsupported LLM_PROVIDER '{cfg.llm_provider}'. Supported providers: ['google']."
    )
