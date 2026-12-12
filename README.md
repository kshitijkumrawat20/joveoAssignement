# TalentScout AI — Talent Market Scout Agent

TalentScout AI converts natural-language hiring requests into evidence-backed talent market briefs using an explicit LangGraph `StateGraph`, LangChain structured outputs and tool calling, real job advertisements from the Adzuna Jobs API, and deterministic market statistics.

## Features

- **Explicit LangGraph StateGraph**: Visible conditional routing for ambiguity detection, optional plan approval, tool calling, bounded search broadening, parallel batch analysis (`Send`), and brief validation.
- **Genuine Human-in-the-Loop (HITL)**: Uses LangGraph `interrupt()` and `Command(resume=...)` backed by `InMemorySaver` to pause and resume the same `thread_id` before any external jobs API request occurs.
- **Real Tool Calling**: LLM invokes a bounded `@tool` (`search_jobs`) backed by `AdzunaClient` (`httpx`) with retry/backoff, secret redaction, and host allowlisting.
- **Deterministic Analytics Engine**: Deduplication by provider ID and conservative description fingerprints, pooled compensation percentile calculation, alias-normalized skill frequencies, and heuristic confidence scoring are computed in Python.
- **Validated Structured Outputs**: Generates consistent JSON and Markdown `MarketBrief` artifacts from the same Pydantic v2 model, rejecting ungrounded numbers or fabricated posting IDs.
- **FastAPI + Streamlit + CLI + Cross-Thread Preferences**: REST API, lightweight Streamlit UI, terminal CLI, and optional `InMemoryStore` user preferences.

## Compiled Graph Architecture

Generated directly from `build_scout_graph().get_graph().draw_mermaid()`:

```mermaid
graph TD;
	__start__([__start__])
	intake(intake)
	assess_request(assess_request)
	clarify_request(clarify_request)
	plan_search(plan_search)
	optional_plan_approval(optional_plan_approval)
	fetch_agent(fetch_agent)
	execute_tools(execute_tools)
	process_postings(process_postings)
	assess_posting_count(assess_posting_count)
	broaden_search(broaden_search)
	dispatch_analysis(dispatch_analysis)
	analyze_batch(analyze_batch)
	aggregate_results(aggregate_results)
	generate_brief(generate_brief)
	validate_brief(validate_brief)
	__end__([__end__])
	__start__ --> intake;
	intake --> assess_request;
	assess_request -. needs_input .-> __end__;
	assess_request -.-> clarify_request;
	assess_request -.-> plan_search;
	clarify_request --> assess_request;
	plan_search --> optional_plan_approval;
	optional_plan_approval -. cancelled .-> __end__;
	optional_plan_approval -.-> fetch_agent;
	fetch_agent -.-> execute_tools;
	fetch_agent -.-> process_postings;
	execute_tools --> fetch_agent;
	process_postings --> assess_posting_count;
	assess_posting_count -.-> broaden_search;
	assess_posting_count -.-> dispatch_analysis;
	broaden_search --> fetch_agent;
	dispatch_analysis -.-> aggregate_results;
	dispatch_analysis -.-> analyze_batch;
	analyze_batch --> aggregate_results;
	aggregate_results --> generate_brief;
	generate_brief --> validate_brief;
	validate_brief -.-> __end__;
	validate_brief -.-> generate_brief;
```

### Key Nodes & State

- `intake` & `assess_request`: Extracts structured `HiringRequest` fields (`normalized_role`, `location`, `country_code`, `seniority`, `work_arrangement`, `preferred_currency`) and routes ambiguous inputs to `clarify_request` (max `MAX_CLARIFICATION_ROUNDS` rounds, terminating at `needs_input` if still vague).
- `clarify_request`: Calls LangGraph `interrupt()` with 1–3 targeted questions; resumes on the same `thread_id`.
- `plan_search` & `optional_plan_approval`: Builds a `SearchPlan` and optionally pauses for user approval, editing, or cancellation (`ENABLE_PLAN_APPROVAL=true`).
- `fetch_agent` & `execute_tools`: Model emits `search_jobs` tool calls; `execute_tools` validates arguments, executes `AdzunaClient`, stores full `JobPosting` objects in `ScoutState["raw_postings"]`, and returns compact summaries in `ToolMessage.content`.
- `process_postings`, `assess_posting_count`, `broaden_search`: Deduplicates and filters postings; triggers up to `MAX_SEARCH_RETRIES` (default `2`) broadening rounds if relevant postings fall below `MIN_RELEVANT_POSTINGS`.
- `dispatch_analysis` & `analyze_batch`: Fans out batches (`BATCH_SIZE`, `MAX_BATCH_CHARS`) in parallel using LangGraph `Send` and merges results by `batch_id`.
- `aggregate_results`, `generate_brief`, `validate_brief`: Computes deterministic stats, outlook, and confidence; generates narrative; validates posting IDs, confidence tags, and salary bounds with bounded retries and deterministic fallback.

## Installation (uv)

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --locked
```

## Credentials & Configuration

Copy `.env.example` to `.env` and set:

- `GOOGLE_API_KEY`: Google Gemini API key (`LLM_MODEL` defaults to `gemini-2.5-flash`).
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`: Credentials from the [Adzuna Developer Portal](https://developer.adzuna.com/).

Key environment variables (see [`.env.example`](.env.example)):

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` / `LLM_MODEL` | `google` / `gemini-2.5-flash` | Chat model configuration |
| `TARGET_POSTINGS` | `100` | Target raw postings per search run |
| `MIN_RELEVANT_POSTINGS` | `30` | Threshold below which broadening triggers |
| `MAX_SEARCH_RETRIES` | `2` | Maximum broadening attempts after initial search |
| `MAX_TOOL_CALLS` | `15` | Hard cap on tool calls per run |
| `BATCH_SIZE` / `MAX_BATCH_CONCURRENCY` | `40` / `3` | Parallel `Send` batch size and concurrency cap |
| `ENABLE_PLAN_APPROVAL` | `false` | Enable optional second HITL interrupt on search plan |
| `FX_RATES_JSON` | `{}` | Optional explicit FX rates (`{"GBP_USD": 1.27}`) |
| `LOG_LEVEL` / `LOG_FORMAT` | `INFO` / `text` | Backend logging verbosity and format (`text` or `json`) |

## Running the Application

**FastAPI backend:**
```bash
uv run uvicorn scout.api:app --reload
```

**Streamlit UI (in-process by default, or set `SCOUT_API_URL=http://localhost:8000`):**
```bash
uv run streamlit run app.py
```

**CLI:**
```bash
uv run python -m scout.cli "Data Analyst, Bangalore" --json-out brief.json --md-out brief.md
uv run python -m scout.cli --mermaid
```

**Docker Compose:**
```bash
docker compose up --build
```

## Testing & Quality Checks

Offline tests use mocked LLM responses and `httpx.MockTransport` so no external API calls or credentials are required:

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Opt-in live smoke test (requires real `.env` credentials):
```bash
uv run pytest -m live -q
```

## Methodologies

- **Confidence Heuristics**:
  - Demand & Skills: `High` (`>= 60` postings, `>= 80%` analysis coverage, `<= 10%` failed batches), `Medium` (`>= 20`), `Low` (`< 20` or materially incomplete).
  - Compensation: `High` (`>= 30` usable employer-disclosed salaries, `>= 25%` disclosure rate), `Medium` (`>= 10`), `Low` (`< 10`).
- **Salary Normalization**: Annual, monthly (`* 12`), weekly (`* 52`), and full-time hourly (`* 2080`, excluding part-time/contract) midpoints are pooled in the target currency. Provider-predicted salaries, invalid ranges, and currencies without explicit `FX_RATES_JSON` entries are excluded and disclosed.
- **Hiring Outlook**: Directional posting-side proxy (`Favourable`, `Competitive`, `Hard to fill`) derived from unique relevant postings, distinct employers, and multi-skill concentration. Defaults to `Competitive` (`Low` confidence) when evidence is insufficient.

## Sample Runs

See [`samples/README.md`](samples/README.md). Live sample runs (`samples/clear_request/` and `samples/ambiguous_request/`) are pending live API credentials in this environment; synthetic offline fixtures are kept separately under [`tests/fixtures/`](tests/fixtures/).

## Known Limitations

- `InMemorySaver` checkpoints and `InMemoryStore` preferences are lost when the server process restarts.
- Adzuna postings reflect advertised employer demand, not active candidate supply or time-to-hire.
- Single-process in-memory locking is suited for local/demo assessment usage rather than multi-tenant production deployment without authentication, rate limiting, and persistent database backing.
