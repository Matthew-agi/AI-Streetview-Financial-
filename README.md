# SEC Reporting Pipeline

Generate equity research-style Markdown reports by combining:

- SEC EDGAR filings (10-K / 10-Q parsing)
- Table extraction + normalization
- Market data + basic valuation models
- LLM-written narrative sections (executive summary, risks, valuation writeups, macro framing)

This codebase is still evolving. Expect rough edges and breaking changes.

## What You Get

- A single command that builds a report for a ticker (example output: `example/`)
- Extracted financial tables saved as HTML
- A report Markdown file with charts rendered to `png` and embedded in the Markdown

## Repo Layout

- `src/sec_report/` core package
- `src/sec_report/cli.py` CLI entry point
- `src/sec_report/pipeline.py` main report pipeline
- `src/sec_report/sec/` SEC download/parsing helpers
- `src/sec_report/tables/` table extraction + metrics
- `src/sec_report/market/` market/price lookups
- `src/sec_report/macro/` macro metrics (FRED/BLS)
- `outputs/reports/` generated report Markdown + charts (gitignored)
- `outputs/tables/` extracted tables HTML (gitignored)
- `data/cache/` API caches (gitignored)

## Quickstart (Clone → Install → Run)

1) Clone the repo:

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd sec-reporting
```

2) Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

3) Create a repo-root `.env` file:

```bash
cp .env.example .env
```

4) Fill in `.env` with the required keys (see **API Keys & Environment Variables** below).

5) Run a report:

```bash
PYTHONPATH=src python -m sec_report.cli --ticker AAPL
```

If you want to see all CLI flags:

```bash
PYTHONPATH=src python -m sec_report.cli --help
```

### Windows Note

If `PYTHONPATH=src ...` does not work on your shell, set it explicitly:

```bash
# PowerShell
$env:PYTHONPATH="src"
python -m sec_report.cli --ticker AAPL
```

## API Keys & Environment Variables

The CLI auto-loads a single `.env` file at the repo root (`./.env`) via `src/sec_report/env.py`.

- Keys in your shell environment are not overridden by `.env` (if you already exported `OPENAI_API_KEY`, `.env` will not replace it).
- `.env` is gitignored by default; do not commit secrets.

### Required (Typical Run)

These are required for the pipeline as written today:

- **SEC requests**
  - `SEC_USER_AGENT`
    - What it is: a contact string for SEC EDGAR requests.
    - Why you need it: SEC requires identifying user agents for automated access.
    - Format suggestion: `Your Name your_email@example.com` or `Company Name (your_email@example.com)`.

- **LLM provider (choose one)**
  - Option A: OpenAI
    - `OPENAI_API_KEY`
    - `OPENAI_MODEL` (or set `LLM_MODEL`)
    - Where to get it: OpenAI API dashboard (create an API key; ensure billing is set up).
  - Option B: Hyperbolic
    - `HYPERBOLIC_API_TOKEN`
    - `HYPERBOLIC_MODEL` (or set `LLM_MODEL`)
    - Where to get it: Hyperbolic account dashboard (create a token; pick a model name).

- **Market data (Alpaca)**
  - `ALPACA_API_KEY_ID`
  - `ALPACA_API_SECRET_KEY`
  - Where to get it: Alpaca dashboard (create API keys).
  - Note: some endpoints require a market data subscription; if you see 401/403 errors, check your subscription and key permissions.

### Optional (Improves Macro Section)

- `FRED_API_KEY`
  - Where to get it: FRED API key page (free key).
- `BLS_API_KEY`
  - Where to get it: U.S. Bureau of Labor Statistics (BLS) API registration key.

If `FRED_API_KEY` / `BLS_API_KEY` are not set, the pipeline will still run but macro data and prompts may be thinner (you will see warnings).

### Provider/Model Overrides

You can control the LLM endpoint/model selection with these variables:

- `LLM_BASE_URL` (overrides which chat-completions-compatible endpoint to call)
- `LLM_MODEL` (global model override)
- `OPENAI_BASE_URL`, `OPENAI_MODEL` (provider-specific)
- `HYPERBOLIC_BASE_URL`, `HYPERBOLIC_MODEL` (provider-specific)

Thinking controls (only used when the target API/model supports them):

- `LLM_THINKING_MODE` (`on` / `off`)
- `LLM_REASONING_EFFORT` (`low` / `medium` / `high`)

### Example `.env`

```bash
# SEC requests
SEC_USER_AGENT="Matt Lund matt@example.com"

# LLM (OpenAI example)
OPENAI_API_KEY="sk-...redacted..."
OPENAI_MODEL="gpt-4o-mini"

# Market data (Alpaca)
ALPACA_API_KEY_ID="...redacted..."
ALPACA_API_SECRET_KEY="...redacted..."

# Macro (optional)
FRED_API_KEY="...redacted..."
BLS_API_KEY="...redacted..."
```

## Running The Pipeline

Basic run:

```bash
PYTHONPATH=src python -m sec_report.cli --ticker GOOG
```

Custom output locations:

```bash
PYTHONPATH=src python -m sec_report.cli \
  --ticker GOOG \
  --output-dir outputs/reports \
  --tables-dir outputs/tables
```

## Outputs

Default output directories:

- Reports: `outputs/reports/`
- Tables: `outputs/tables/`

Generated artifacts typically include:

- `outputs/reports/<TICKER>_report_<YYYYMMDD>_<model>.md`
- `outputs/reports/<TICKER>_report_<YYYYMMDD>_<model>_data_context.md` (when enabled/available)
- `outputs/reports/charts/<report_slug>/chart_XX_<type>.png`
- `outputs/tables/<TICKER>_extracted_tables.html`

Note: `outputs/` and `data/cache/` are gitignored so you don’t accidentally commit generated reports or cached API responses.

## Security / Secret Hygiene

Before pushing changes, run:

```bash
./scripts/secret_scan.sh
```

If `gitleaks` is installed, the script uses it; otherwise it falls back to a regex scan. A GitHub Actions workflow (`Secret Scan`) runs this on pushes and PRs.

## Troubleshooting

- `RuntimeError: LLM model is required...`
  - Fix: set `LLM_MODEL` or set the provider-specific `OPENAI_MODEL` / `HYPERBOLIC_MODEL`.

- `[WARNING] OPENAI_API_KEY is not set` (or `HYPERBOLIC_API_TOKEN is not set`)
  - Fix: add the correct token to `.env` for the provider you are using.

- `ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are required...`
  - Fix: set Alpaca keys in `.env`. Some valuations depend on historical price lookups.

- SEC requests returning 403/429
  - Fix: set a real `SEC_USER_AGENT`, slow down your runs, and avoid hammering EDGAR endpoints.

## Disclaimer

This repository is for research/education. Outputs are not investment advice.
