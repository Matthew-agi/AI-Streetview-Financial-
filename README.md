# Streetview

Streetview is a historical equity research environment. An analyst studies a dated collection of filings and market records, chooses its valuation methods, writes code and charts, and submits a report and forecasts. The same persistent workspace stays available until the analyst finishes.

Each trajectory covers **one company at one cutoff**. The host scores stock returns, peer and market spreads, scenario probabilities and available financial drivers at three months, six months, one year and five years. An investment report can be compared with other reports for that same case. There is no cross-company rollout requirement.

| Component | Share with full labels | Dependency |
|---|---:|---|
| Financial forecasts | 60% | This submission and already prepared historical labels |
| Report | 40% | At least two reports on the same case, compared on ten topics including relevant charts |

The optional `--fact-check` flag sends only disputed passages for verification against the dated evidence. The host keeps the report reward pending until the dispute is resolved.

## Offline tests

From the repository root, with [uv](https://docs.astral.sh/uv/) installed, run the following.

```sh
cd env
uv sync --locked --extra ingest
uv run --locked --extra ingest python -m unittest discover -s tests
uv run --locked --extra ingest python -m unittest discover -s ../research
```

The tests use fixtures and scripted responses. They require no paid model calls. A live analyst additionally needs Docker, nano-RLM, evidence and a model endpoint. The grading CLI works with completed local runs. The Prime RL adapter has passed a scripted CPU replay through training batch assembly. A live GPU optimizer step remains unverified.

- [Prime RL setup and throughput checks](env/prime.md)
- [Running the environment and grading](env/README.md)
- [Exact analyst, comparison and verifier prompts](env/research_run/prompts.md)
- [Rewards and unresolved cases](env/research_run/rewards.md)
- [Execution settings and supporting evidence](env/research_run/defaults.md)
- [Pilot results and reasons for changes](history.md)
- [SEC archive coverage](research/edgar-audit.md)

The [original Apple example](example/AAPL_report_20260205_moonshotai-Kimi-K2-Instruct.md) and its charts are preserved. The [previous generator](https://github.com/Matthew-agi/AI-Streetview-Financial-/tree/175c30583bc0a9950a2ed6ba40470ec1829bcdc9) is available in Git history. Data caches, model credentials, private labels and run outputs stay outside version control.
