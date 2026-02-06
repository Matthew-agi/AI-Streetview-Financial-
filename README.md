# Quick Notes
This repository was an old project to prove to a friend how powerful LLMs could be and that many tasks require a harness. It has been refactored recently and should be functional. I do not guarantee bug free execution. I intend to continue development to implement RLM, backtests and RL env functionality.

# SEC Reporting Pipeline

Refactored workspace for generating equity research reports from SEC filings and market data.

## Layout

- `src/sec_report/` core package
- `src/sec_report/cli.py` CLI entry point
- `src/sec_report/pipeline.py` consolidated pipeline (think + non-thinking)
- `outputs/reports/` generated report Markdown
- `outputs/tables/` extracted tables HTML
- `data/cache/` API caches
- `data/snapshots/` frozen snapshots for backtests (Phase 3)
- `legacy/` prior scripts retained for reference

## Setup

Create a virtual env and install deps:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Populate a single repo-root `.env` file (copy from `.env.example`) or export
env vars. The CLI and `run_report` auto-load `sec-reporting/.env` before
resolving configuration.

- `OPENAI_API_KEY` (LLM calls for financial sections and non-thinking macro)
- `HYPERBOLIC_API_TOKEN` (Hyperbolic LLM calls)
- `ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY`
- `FRED_API_KEY`, `BLS_API_KEY`
- `SEC_USER_AGENT` (required by SEC; set to something like `YourName your_email@example.com`)
- Optional global overrides: `LLM_BASE_URL`, `LLM_MODEL`, `OPENAI_BASE_URL`, `OPENAI_MODEL`, `HYPERBOLIC_BASE_URL`, `HYPERBOLIC_MODEL`
- Optional thinking controls: `LLM_THINKING_MODE` (`on`/`off` for DeepSeek R1-style APIs), `LLM_REASONING_EFFORT` (`low`/`medium`/`high` when supported)
- Model selection is required via `LLM_MODEL` or provider-specific `OPENAI_MODEL`/`HYPERBOLIC_MODEL`.

## Run

From repo root:

```bash
PYTHONPATH=src python -m sec_report.cli --ticker GOOG
```

Outputs land in `outputs/reports/` and `outputs/tables/` by default.

## Security

Run a local secret scan before pushing:

```bash
./scripts/secret_scan.sh
```

A GitHub Actions workflow (`Secret Scan`) also runs on all PRs and pushes.

## Notes

- The pipeline currently targets the most recent filing for each ticker.
- Backtesting and as-of date controls are planned in Phase 3.
