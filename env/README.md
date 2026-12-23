# Running Streetview

Run these commands from `env/` in the checkout. `uv sync --locked --extra ingest` installs the preparation and scoring dependencies. Use `.venv/bin/python` for these commands. All paths beginning with `outputs/` are local and ignored. Keep that directory and the full data lake outside the analyst’s evidence mount.

## Evidence and outcomes

A case has one issuer, one exchange timestamp and one fixed evidence view. At submission time the analyst can still change any part of its work. The analyst sees original archive rows with their supplied fields, including close and adjusted close where provided. It can inspect the full eligible filing text and HTML and write code and figures. Return calculations and calibration run privately on the host.

The original June experiment used Apple, Alphabet, Microsoft, HP and Dell. It included SPY for the market benchmark. These tickers are an example. The reference builder for that experiment uses a later sector roster, resolved price histories, historical June origins, and an equal-dollar basket of the other four names at scoring time. It does not establish point-in-time sector membership or account for every exit.

The [download inventory](download-plan.json) records the exact market and filing snapshots. For the June reproduction put the three market Parquet files in `../data/cache/edgar-audit/` and the S&P 500 constituent HTML table at `../data/cache/sp500.html`. The saved roster used SHA-256 `c9468cd8d17c1eb19165f1d48dd6de37dc2983ae12faddcea2497e9a50f6159c`. The market builder verifies the Parquet hashes. Public release assets and the live roster can change. The repository excludes these large files.

The following commands use previously collected accession directories. Each has a meta.json with document paths under the issuer and accession. The dated library is shared across runs and requires the same filesystem for hard links. Original dates determine eligibility. The latest five years are visible for filings and market data, three for governance and two for insider filings. A source without a reliable publication time becomes eligible the next local day.

```sh
view=outputs/market21
cases=outputs/private21
.venv/bin/python -m streetview_env.lake ../data/cache/pilot21/raw "$view" 2021-06-30T16:00:00-04:00
.venv/bin/python -m research_run.market_case "$view" research_run/pilot_sectors.json 2026-09-30 "$cases"
```

To prepare accession directories from scratch, the index and feed helpers below require network access. The annual header lookup uses the 10-K metadata index in the [SEC archive audit](../research/edgar-audit.md). The dates passed to the index helper select overlapping shards. The catalog narrows the selection by date, filing form and CIK. The feed helper downloads matching records and reports unresolved accessions. Partial acquisitions and source coverage need review before reproducing a case.

```sh
.venv/bin/python ../research/teraflop.py index 10-K
.venv/bin/python -m research_run.get_index 2016 2021
.venv/bin/python -m research_run.catalog ../data/cache/pilot21 research_run/five.json ../data/cache/pilot21 2016-07-01 2021-06-30
.venv/bin/python -m research_run.fetch
```

## Calibration with financial statements

The June market-only case above has no financial-driver history. The alternative build command below takes private JSONL files of dated return observations and reconciled trailing-four-quarter financial observations. It matches fiscal periods, builds driver labels and fits A, B and C and their historical loss scales automatically. Raw filing HTML alone is insufficient. Cross-tag accounting reconciliation and preparation of comparable share units are upstream data work.

```sh
.venv/bin/python -m research_run.financial_case "$view" config.json returns.jsonl statements.jsonl outputs/private-financial
```

- The configuration contains `targets` mapping issuer to sector, volatility bucket (`vol`), benchmark description and `classification_available`, plus `split`, `calibration_cutoff`, `label_asof`, and optional `drivers` and `minimum`. The evaluation date comes from the evidence cutoff. Use YYYY-MM-DD for trading and availability dates. A disclosure after the decision time must carry the next eligible date.
- Each return record contains issuer, origin, horizon, endpoint, market_available, classification_available, sector, vol, benchmark, stock, industry and market. The last three are cumulative total returns, in decimals. For the per-share and valuation targets supply origin `price`, origin `market_cap` and `end_market_cap`.
- Each statement contains issuer, fiscal_year, quarter (1–4), period, available and values. Values include sales, gross_profit, operating_income, eps, cfo, positive cash capex and period-end shares. Use consistent currency, scale and share basis throughout each comparison.
- The builder uses the first disclosure per fiscal period. It locates the latest available starting quarter and matches 1, 2, 4 or 20 fiscal quarters forward. Missing quarters are never filled by the next observation. For price-to-sales the denominator uses the latest sales disclosed by the market endpoint. Unavailable outcomes drop out of grading. Insufficient reference history raises an error.

The [worked fixture](tests/test_financial_case.py) exercises the seven drivers, four horizons, separate calibration interval and revision handling. It uses scripted observations.

## Analyst

The analyst and its children share 100 model work turns and 480 seconds. Each agent has 65,536 generated tokens including reasoning. IPython defaults to a 32-second timeout per call. The CLI accepts `--turns` and `--python-timeout`. An analyst can request a different cell timeout within the remaining rollout. An interrupted session retains partial work without a final grade.

For policy training use the [Prime RL adapter](prime.md). The following standalone instructions run a hosted analyst.

The tested clean worker image uses a pinned [nano-RLM revision](https://github.com/PrimeIntellect-ai/nano-rlm/tree/b0e934c3262c84682667293c31f4978d7bc4d51e). The build copies its source inside the image so it works with a separate Docker VM. The host runtime uses the same checkout.

```sh
mkdir -p outputs
nano="$PWD/outputs/nano-rlm"
git clone https://github.com/PrimeIntellect-ai/nano-rlm.git "$nano"
git -C "$nano" checkout b0e934c3262c84682667293c31f4978d7bc4d51e
uv sync --project "$nano" --locked --no-dev
docker build -f Dockerfile -t streetview-worker:local "$nano"
```

Export OPENROUTER_API_KEY and ANALYST_MODEL in the host shell. Each execution below runs one paid trajectory. Change the output directory for every run. The analyst receives only the assignment and dated evidence. For report-only tasks the case needs just target and cutoff.

```sh
"$nano/.venv/bin/python" research_run/analyst.py "$view" "$cases/AAPL.json" outputs/apple1 \
  --image streetview-worker:local --model "$ANALYST_MODEL"
```

The [scripted worker test](tests/mock_analyst.py) serves local responses at http://127.0.0.1:18764/v1 and expects the particular 633-record pilot view. Use a dummy key, `--endpoint http://127.0.0.1:18764/v1 --model fixture` and a separate output path for that test.

## Grading

A caller can obtain the financial subtotal for one submission immediately with [score_forecast](streetview_env/scoring.py). The combined CLI accepts a mapping of run IDs to issuer paths, including sparse batches. Each issuer is independent. With only one report for an issuer it returns the financial subtotal with status awaiting_comparison. The CLI grades different issuers concurrently and returns one combined file. All use a shared connection pool limited by `--judge-concurrency` (default 3). Prime returns each episode independently.

```json
{"first":{"AAPL":"outputs/apple1"},"second":{"AAPL":"outputs/apple2"}}
```

Save that mapping as runs.json after producing both runs. Export the host judge URL, model and key shown in [.env.example](../.env.example). The URL is the OpenAI-compatible base through /v1. A multimodal endpoint is needed for charts. No model is selected automatically. Each unordered pair incurs ten paid judge calls. Omit both packet and hidden for report-only grading.

```sh
.venv/bin/python -m streetview_env.group "$view" runs.json outputs/grades.json \
  --packet "$cases/packet.json" --hidden "$cases/hidden.json"
```

To enable conditional verification, set STREETVIEW_VERIFIER_URL, STREETVIEW_VERIFIER_MODEL and the corresponding key, then append `--fact-check` to the command. The default is off. Only the flagged passages, date, ticker and search excerpts go to the verifier. No verification request runs without a conflict and source matches. Both roles request low reasoning by default. Setting their respective `STREETVIEW_JUDGE_EFFORT` or `STREETVIEW_VERIFIER_EFFORT` to `default` omits the parameter.

See [full scores and pending cases](research_run/rewards.md), [current settings](research_run/defaults.md) and [exact messages](research_run/prompts.md). Reproduce the prompt export for a prepared case with `.venv/bin/python -m research_run.prompts "$cases/AAPL.json"`.
