# Architecture Overview

## Why an Explicit `StateGraph`

TalentScout AI uses an explicit LangGraph `StateGraph` (`scout/graph.py`) rather than an opaque `create_agent` loop because recruiting intelligence workflows require:

1. **Deterministic gating before external spend**: Ambiguous requests (`"Engineer, Texas"`) must pause via `interrupt()` before any jobs API request is executed.
2. **Bounded retries & loops**: Tool calling (`fetch_agent <-> execute_tools`) and search broadening (`assess_posting_count -> broaden_search`) are explicitly bounded by `MAX_TOOL_CALLS` and `MAX_SEARCH_RETRIES`.
3. **Hybrid LLM + Python separation**: The LLM handles semantic extraction, tool orchestration, and narrative synthesis; Python handles deduplication, compensation percentiles, skill counting, confidence scoring, and output validation.

## State Fields and Reducers (`scout/state.py`)

`ScoutState` is a `TypedDict` containing normalized requirements, HITL state, search plan history, tool messages, raw/relevant postings, parallel batch results, computed stats, and run status. Credentials and `Settings` are never placed in state.

- `messages`: `add_messages` reducer for the `fetch_agent <-> execute_tools` loop.
- `raw_postings`: custom `merge_postings` reducer keyed by `posting_id` so retries or overlapping pages remain idempotent.
- `batch_results`: custom `merge_batches` reducer keyed by `batch_id` so parallel `Send` invocations never drop or duplicate updates.
- `clarifications`, `search_plan_history`, `search_attempts`, `assumptions`, `warnings`, `errors`: `operator.add` append reducers.

## Conditional Routing (`scout/routing.py`)

1. `route_after_assess_request`: routes to `clarify_request`, `plan_search`, or `END` (`needs_input` after bounded vague rounds).
2. `route_after_plan_approval`: routes to `fetch_agent` or `END` (`cancelled`).
3. `route_after_fetch_agent`: routes to `execute_tools` when `AIMessage.tool_calls` is present and budget remains, else `process_postings`.
4. `route_after_assess_posting_count`: routes to `broaden_search` when relevant postings `< min_relevant_postings` and retries `< max_search_retries`, else `dispatch_analysis`.
5. `route_dispatch_analysis`: fans out `[Send("analyze_batch", ...)]` chunks bounded by `BATCH_SIZE` and `MAX_BATCH_CHARS`, or jumps to `aggregate_results` when 0 postings exist.
6. `route_after_validate_brief`: retries `generate_brief` up to 2 times with validation errors, falling back to a deterministic validated brief if needed.

## Checkpointing & HITL Resumption

The graph compiles with `InMemorySaver` and `InMemoryStore`. `clarify_request` and `optional_plan_approval` execute no non-idempotent side effects prior to `interrupt(...)`. On `Command(resume=...)`, `ScoutService` acquires a per-`thread_id` lock and resumes the exact checkpointed thread.

## Parallel Batch Processing & Deterministic Aggregation

`analyze_batch` wraps each LLM extraction call with a `threading.Semaphore(max_batch_concurrency)` and treats job descriptions inside delimited JSON (`DATA:`) as untrusted external text. Batch failures are recorded as `BatchAnalysis(status="failed")` and surfaced in `RunNotes` rather than silently ignored. `aggregate_results` merges extractions globally by `posting_id` and runs deterministic compensation, skill, demand, confidence, and outlook calculations.

## Failure Handling & Trade-Offs

- **Transport vs. broadening retries**: `AdzunaClient` performs bounded HTTP retries on 429/5xx/timeouts while failing fast on 401/403 and host validation errors; broadening retries are tracked separately in graph state.
- **In-memory persistence trade-off**: `InMemorySaver` and `InMemoryStore` keep setup zero-dependency for assessment evaluation, at the cost of losing threads/preferences on restart (swappable to `PostgresSaver`/`PostgresStore` in production).
