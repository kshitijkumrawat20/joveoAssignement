# TalentScout AI — 2–3 Minute Demo Walkthrough Script

## 0:00–0:20 | Problem & Solution
- Introduce TalentScout AI: transforms a natural-language hiring request into a client-ready, evidence-backed talent market brief for Customer Success Managers.
- Highlight core guarantee: every number, salary quartile, and skill frequency is deterministically calculated from real retrieved job postings with traceable posting IDs—never guessed by an LLM.

## 0:20–0:50 | Graph & Typed State
- Open `README.md` / `GET /graph` Mermaid diagram and `scout/state.py`.
- Point out the explicit LangGraph `StateGraph` and its two primary conditional gates:
  1. `assess_request` (clear vs. ambiguous -> `clarify_request`).
  2. `assess_posting_count` (sufficient vs. `< min_relevant_postings` -> bounded `broaden_search`, max 2 retries).
- Explain `merge_postings` and `merge_batches` reducers in `ScoutState` preventing lost updates or duplicate counts across parallel `Send` workers.

## 0:50–1:25 | Clear vs. Ambiguous Request Behavior (HITL)
- Run/show `"Data Analyst, Bangalore"` in Streamlit: proceeds straight past `assess_request` to `plan_search` and tool calling with zero interruptions.
- Run/show `"Engineer, Texas"`: pauses at `clarify_request` via LangGraph `interrupt()`, renders 3 targeted questions, and makes **zero** Adzuna API calls while waiting.
- Submit answers (`"Software Engineer"`, `"Austin, Texas"`, `"Mid-level"`): resumes the **same** `thread_id` via `Command(resume=...)` and completes the brief.

## 1:25–1:55 | Evidence-Backed Market Brief
- Walk through the rendered brief in Streamlit (`app.py`) and downloadable JSON/Markdown:
  - Executive summary + directional Hiring Outlook (`Favourable` / `Competitive` / `Hard to fill`) with supply uncertainty disclosure.
  - Compensation median & IQR (disclosed employer pay only; predicted salaries excluded and reported separately).
  - Top skills table & chart with normalized aliases (`Postgres -> PostgreSQL`), denominators, and expandable `EvidenceReference` links (`posting_id` + `source_url`).

## 1:55–2:25 | Tool Calling, Batching & Validation
- Show `scout/tools/adzuna.py` (`@tool(response_format="content_and_artifact")`) keeping raw posting payloads out of LLM message history while populating `ScoutState["raw_postings"]`.
- Show `route_dispatch_analysis` (`Send`) chunking >200 postings into bounded parallel batches and `scout/reporting.py` validating every cited `posting_id`, confidence tag, and salary bound against computed stats.

## 2:25–2:50 | Failure Handling & Honest Limitations
- Highlight `tests/` offline verification (`24 passed`), HTTP 429/5xx/401 handling, prompt-injection delimiters in `analyze_batch`, and deterministic fallback briefs on zero results or validation failure.
- State honest limitations: in-memory checkpoints/preferences reset on restart, and posting data measures advertised demand rather than candidate supply.
