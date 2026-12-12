# Sample Runs Status

Live sample runs (`samples/clear_request/` and `samples/ambiguous_request/`) are **pending** because real `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` credentials were not present in the build environment.

Per assessment policy, no synthetic postings are labeled as live Adzuna results.

## Generating Live Samples Once Credentials Are Configured

1. Copy `.env.example` to `.env` and populate `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY`.
2. Run the sample capture script:

```bash
uv run python -m scripts.capture_samples
```

This executes both required scenarios against the real compiled graph and writes `request.json`, `questions_and_answers.json`, `search_plan.json`, `run_metadata.json`, `brief.json`, `brief.md`, and `evidence.json` into:

- `samples/clear_request/` (`Data Analyst, Bangalore`)
- `samples/ambiguous_request/` (`Engineer, Texas` -> `Software Engineer.`, `Austin, Texas.`, `Mid-level.`)

Offline synthetic test fixtures used by the automated test suite live separately under `tests/fixtures/`.
