# TalentScout AI — Technical Assessment Write-Up

## 1. Architecture and Design Rationale

TalentScout AI is structured as a modular FastAPI + LangGraph application (`app/`) centered around an explicit 15-node `StateGraph` (`app/agents/scout_agent.py`) separating LLM semantic tasks from deterministic market calculations:

- **Intake & Ambiguity Gate**: `intake` and `assess_request` extract structured hiring parameters (`IntakeAssessment`) and halt execution at `clarify_request` before any external job search occurs if discipline or actionable location is missing.
- **Bounded Tool Execution**: `fetch_agent` binds the typed `@tool` `search_jobs` (`app/tools/adzuna_tools.py`), while `execute_tools` enforces `MAX_TOOL_CALLS`, separates full job payloads into `ScoutState["raw_postings"]`, and returns compact summaries in `ToolMessage.content`.
- **Map-Reduce Evidence Extraction**: `dispatch_analysis` shards deduplicated relevant postings into size- and character-bounded chunks via LangGraph `Send` (`analyze_batch`), guarded by a concurrency semaphore and untrusted-data delimiters.
- **Deterministic Source of Truth**: Deduplication and demand/confidence/outlook aggregation (`app/services/market_analysis.py`), compensation percentiles (`app/utils/salary.py`), and skill frequency counts (`app/utils/skills.py`) run purely in Python. `app/services/report_service.py` verifies `posting_id` references, confidence tags, and salary bounds against computed statistics.

## 2. Human-in-the-Loop and Resume Behavior

Both HITL checkpoints use LangGraph `interrupt()` and `Command(resume=...)` over `InMemorySaver` checkpoints managed by `ScoutService` (`app/services/scout_service.py`):

1. **Mandatory Clarification (`clarify_request`)**: Triggered only when critical search fields are genuinely ambiguous (e.g. `"Engineer, Texas"`), bounded by `MAX_CLARIFICATION_ROUNDS` (default 2) so vague answers exit cleanly into `needs_input` rather than looping or inventing constraints.
2. **Optional Search Plan Approval (`optional_plan_approval`)**: Disabled by default (`ENABLE_PLAN_APPROVAL=false`) and toggleable per run or via `InMemoryStore` user preferences; users can approve, edit titles/targets, or cancel before any API call.

`ScoutService` protects each `thread_id` with a non-blocking lock, returning HTTP `409` on conflicting resumes.

## 3. Failure Modes and Honest Limitations

- **API and LLM Faults**: `AdzunaClient` retries HTTP 429 (`Retry-After`) and 5xx/timeouts with bounded backoff, fails fast on 401/403, redacts credentials from logs/errors (`app/logging_config.py`), and preserves partial coverage. Failed `analyze_batch` chunks are recorded in `RunNotes` and downgrade confidence.
- **Data & Supply Blindness**: Adzuna reflects posted employer demand rather than candidate supply or time-to-hire; hiring outlook is explicitly labeled directional and posting-side only.
- **Process-Scoped Persistence & Auth**: `InMemorySaver` and `InMemoryStore` reset on restart, and live Adzuna/Gemini sample capture awaits real credentials in `.env`.

## 4. Next Steps with Additional Time

1. Swap `InMemorySaver`/`InMemoryStore` for PostgreSQL-backed checkpointer/store (`langgraph-checkpoint-postgres`) and add API auth/rate-limiting.
2. Add a verified FX rate source with timestamped caching for multi-currency briefs.
3. Stream live `graph.stream(..., version="v2")` stage events to the Streamlit UI over SSE.
