# Architecture Overview

## Layer-Based Design

TalentScout AI separates HTTP transport, LangGraph orchestration, domain schemas, deterministic analytics, external tool integration, and frontend presentation:

- `app/main.py` & `app/api/v1/endpoints/`: FastAPI app, lifespan, middleware, and versioned `APIRouter`s (`/api/v1/runs`, `/api/v1/preferences`, `/api/v1/graph`).
- `app/agents/scout_agent.py`: Explicit 15-node `StateGraph` with visible conditional routing (`route_after_assess_request`, `route_after_plan_approval`, `route_after_fetch_agent`, `route_after_assess_posting_count`, `route_dispatch_analysis`, `route_after_validate_brief`).
- `app/agents/nodes.py` & `app/agents/prompts.py`: Single-responsibility nodes and centralized prompts.
- `app/services/scout_service.py`: Owns compiled graph, `InMemorySaver`, `InMemoryStore`, and per-`thread_id` concurrency locks.
- `app/services/market_analysis.py`, `app/utils/salary.py`, `app/utils/skills.py`: Deterministic deduplication, relevance filtering, pooled salary percentiles, alias-normalized skill counts, confidence tags, and proxy hiring outlook.
- `app/services/report_service.py`: Evidence verification, bounded validation retries, deterministic fallback briefs, and single-source JSON/Markdown rendering.
- `app/tools/adzuna_tools.py`: Bounded `AdzunaClient` and `@tool(response_format="content_and_artifact")` keeping raw job payloads out of LLM message history.
- `app/frontend/`: Independent Streamlit UI (`streamlit_app.py`) calling FastAPI exclusively via `api_client.py`.

## State & Reducers (`app/schemas/agent_state.py`)

`ScoutState` is a `TypedDict` storing hiring constraints, HITL clarification/plan state, `messages` (`add_messages`), `raw_postings` (`merge_postings` keyed by `posting_id`), `batch_results` (`merge_batches` keyed by `batch_id`), and `search_attempts` / `warnings` / `errors` (`operator.add`). Secrets and settings are never stored in state.

## Checkpointing, HITL & Parallel Batching

`clarify_request` and `optional_plan_approval` execute no non-idempotent side effects before `interrupt(...)` and resume deterministically on the same `thread_id` via `Command(resume=...)`. `dispatch_analysis` chunks postings by `BATCH_SIZE` and `MAX_BATCH_CHARS` via LangGraph `Send("analyze_batch", ...)`, bounded by a `threading.Semaphore(max_batch_concurrency)`.
