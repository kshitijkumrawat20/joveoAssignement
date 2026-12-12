# TalentScout AI — Talent Market Scout Agent

TalentScout AI converts natural-language hiring requests into evidence-backed talent market briefs using an explicit LangGraph `StateGraph`, LangChain structured outputs and tool calling, real job advertisements from the Adzuna Jobs API, and deterministic market statistics.

## Architecture

The codebase follows a clean layer-based FastAPI + LangGraph structure:

- `app/main.py`: FastAPI entry point, CORS, request logging middleware, `/health`, and `/api/v1` router registration.
- `app/config.py` & `app/logging_config.py`: Centralized `Settings`, `get_chat_model()`, and secret-redacting logging.
- `app/agents/`: Explicit `StateGraph` (`scout_agent.py`), focused node functions (`nodes.py`), and centralized prompts (`prompts.py`).
- `app/schemas/`: Typed graph state (`agent_state.py`) and Pydantic v2 models (`hiring.py`, `job.py`, `market_brief.py`).
- `app/services/`: Graph lifecycle & HITL manager (`scout_service.py`), deterministic market aggregation (`market_analysis.py`), and brief validation/rendering (`report_service.py`).
- `app/tools/`: Bounded Adzuna API client and `@tool` wrapper (`adzuna_tools.py`).
- `app/utils/`: Pure salary normalization (`salary.py`) and skill alias aggregation (`skills.py`).
- `app/api/v1/endpoints/`: Versioned FastAPI routers (`scout.py`, `preferences.py`).
- `app/frontend/`: Independent Streamlit UI (`streamlit_app.py`) communicating over HTTP via `api_client.py`.

## Compiled Graph Diagram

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

## Installation (`uv`)

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --locked
```

## Credentials & Configuration

Copy `.env.example` to `.env` and set:

- `GOOGLE_API_KEY`: Google Gemini API key (`LLM_MODEL` defaults to `gemini-3.5-flash`).
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`: Credentials from the [Adzuna Developer Portal](https://developer.adzuna.com/).

Key environment variables (see [`.env.example`](.env.example)):

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` / `LLM_MODEL` | `google` / `gemini-3.5-flash` | Chat model configuration |
| `TARGET_POSTINGS` | `100` | Target raw postings per search run |
| `MIN_RELEVANT_POSTINGS` | `30` | Threshold below which broadening triggers |
| `MAX_SEARCH_RETRIES` | `2` | Maximum broadening attempts after initial search |
| `MAX_TOOL_CALLS` | `15` | Hard cap on tool calls per run |
| `BATCH_SIZE` / `MAX_BATCH_CONCURRENCY` | `40` / `3` | Parallel `Send` batch size and concurrency cap |
| `ENABLE_PLAN_APPROVAL` | `false` | Enable optional second HITL interrupt on search plan |
| `FX_RATES_JSON` | `{}` | Optional explicit FX rates (`{"GBP_USD": 1.27}`) |
| `LOG_LEVEL` / `LOG_FORMAT` | `INFO` / `text` | Backend logging verbosity and format (`text` or `json`) |

## Running the Application

**1. Start the FastAPI backend:**
```bash
uv run uvicorn app.main:app --reload
```

**2. Start the Streamlit frontend (in a second terminal):**
```bash
uv run streamlit run app/frontend/streamlit_app.py
```

By default `ScoutApiClient` connects to `http://localhost:8000` (configurable via `SCOUT_API_URL`).

**Docker Compose:**
```bash
docker compose up --build
```

## API Endpoints (`/api/v1`)

- `GET /health`
- `GET /api/v1/graph`
- `POST /api/v1/runs`
- `GET /api/v1/runs/{thread_id}`
- `POST /api/v1/runs/{thread_id}/resume`
- `GET /api/v1/runs/{thread_id}/brief`
- `GET /api/v1/runs/{thread_id}/brief.md`
- `GET / PUT / DELETE /api/v1/preferences/{user_id}`

## Testing & Quality Checks

Offline tests use mocked LLM responses and `httpx.MockTransport` so no external API calls or credentials are required:

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Opt-in live smoke test and sample capture (requires `.env` credentials):
```bash
uv run pytest -m live -q
uv run python -m scripts.capture_samples
```

## Methodologies & Limitations

- **Confidence Heuristics**: Demand/Skills `High` (`>= 60` postings, `>= 80%` coverage, `<= 10%` failed batches), `Medium` (`>= 20`), `Low` (`< 20`); Compensation `High` (`>= 30` usable employer-disclosed salaries, `>= 25%` disclosure rate), `Medium` (`>= 10`), `Low` (`< 10`).
- **Salary Normalization**: Annual, monthly (`* 12`), weekly (`* 52`), and full-time hourly (`* 2080`) midpoints are pooled in target currency; predicted salaries and unconfigured FX currencies are excluded and disclosed.
- **Hiring Outlook**: Directional posting-side proxy (`Favourable`, `Competitive`, `Hard to fill`) with explicit supply-blindness disclosure.
- **Persistence**: `InMemorySaver` and `InMemoryStore` reset on backend restart. See [`samples/README.md`](samples/README.md) regarding pending live sample runs.
