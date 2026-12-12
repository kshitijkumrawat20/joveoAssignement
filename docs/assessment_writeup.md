# TalentScout AI — Technical Assessment Write-Up

## 1. Architecture and Design Rationale

TalentScout AI is structured as an explicit 15-node LangGraph `StateGraph` (`scout/graph.py`) separating LLM semantic tasks from deterministic market analytics. Rather than delegating the entire workflow to an unstructured autonomous loop, the graph enforces clear architectural boundaries:

- **Intake & Ambiguity Gate**: `intake` and `assess_request` extract structured hiring parameters (`IntakeAssessment`) and halt execution at `clarify_request` before any external job search occurs if role discipline or actionable location is missing.
- **Bounded Tool Execution**: `fetch_agent` binds the typed `@tool` `search_jobs` (`scout/tools/adzuna.py`), while `execute_tools` enforces `MAX_TOOL_CALLS`, strips full job payloads into `ScoutState["raw_postings"]`, and returns compact summaries in `ToolMessage.content` to keep token usage low.
- **Map-Reduce Evidence Extraction**: `dispatch_analysis` splits deduplicated relevant postings into token- and size-bounded chunks using LangGraph `Send` (`analyze_batch`), guarded by a concurrency semaphore and prompt-injection delimiters.
- **Deterministic Source of Truth**: Deduplication (`scout/analysis/dedupe.py`), annual compensation normalization and pooled quartiles (`scout/analysis/compensation.py`), skill alias counting (`scout/analysis/skills.py`), confidence tags, and directional hiring outlook (`scout/analysis/aggregate.py`) are computed exclusively in Python. `generate_brief` and `validate_brief` ensure the narrative aligns with those figures and cites only retrieved `posting_id`s.

## 2. Human-in-the-Loop and Resume Behavior

Both human-in-the-loop checkpoints use genuine LangGraph `interrupt()` and `Command(resume=...)` over `InMemorySaver` checkpoints keyed by `thread_id`:

1. **Mandatory Clarification (`clarify_request`)**: Triggered only when critical search inputs are genuinely ambiguous (e.g., `"Engineer, Texas"`), not when optional preferences are omitted. `intake` prepares targeted questions prior to the interrupt node so `clarify_request` stays idempotent on replay. Vague responses are bounded by `MAX_CLARIFICATION_ROUNDS` (default 2) and exit honestly into `needs_input` rather than looping or inventing constraints.
2. **Optional Search Plan Approval (`optional_plan_approval`)**: Disabled by default (`ENABLE_PLAN_APPROVAL=false`) so clear requests run uninterrupted, and toggleable per run or via `InMemoryStore` user preferences. Users can approve, edit titles/filters/targets (propagated back to target role matching), or cancel prior to any API call.

`ScoutService` (`scout/service.py`) protects each `thread_id` with a non-blocking lock, rejecting conflicting concurrent resumes with HTTP `409`.

## 3. Failure Modes and Honest Limitations

- **API and LLM Faults**: `AdzunaClient` retries HTTP 429 (`Retry-After`) and 5xx/timeouts with backoff, never retries 401/403, redacts credentials from exceptions, and preserves partial results. Failed `analyze_batch` chunks are flagged in `RunNotes` and downgrade confidence rather than being dropped silently. When 0 postings return or validation retries fail, a deterministic validated fallback brief is produced without fabricated claims.
- **Data & Supply Blindness**: Adzuna postings reflect active advertised employer demand, not active candidate supply, applicant quality, or time-to-hire. Accordingly, hiring outlook is framed strictly as a directional posting-side signal, and cross-currency compensation records without configured `FX_RATES_JSON` are excluded and disclosed.
- **Process-Scoped Persistence & Auth**: `InMemorySaver` and `InMemoryStore` reset on process restart, and the local FastAPI demo has no authentication/tenant isolation; live API smoke tests and live `samples/` capture remain pending external API credentials in the local build environment.

## 4. Next Steps with Additional Time

1. Replace `InMemorySaver` and `InMemoryStore` with durable PostgreSQL checkpointer/store backends (`langgraph-checkpoint-postgres`) and add user authentication/CORS controls on FastAPI.
2. Integrate a verified FX rates provider or scheduled rate cache for multi-currency briefs.
3. Add streaming server-sent events (SSE) from `graph.stream(..., version="v2")` to update the Streamlit stage indicator live during multi-page fetches and parallel batch analysis.
