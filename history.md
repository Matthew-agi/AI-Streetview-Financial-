# How Streetview changed

## Original generator

The [original application](https://github.com/Matthew-agi/AI-Streetview-Financial-/tree/175c30583bc0a9950a2ed6ba40470ec1829bcdc9) combined model-written sections with programmed valuations, plots and report assembly. The [preserved Apple report](example/AAPL_report_20260205_moonshotai-Kimi-K2-Instruct.md) contains 64,842 bytes of Markdown and seven PNGs totaling another 319,920 bytes. One example cannot establish a typical report length. Its text alone would have fit the pilot's 64 KiB ceiling by just 694 bytes.

The current assignment gives the analyst the underlying records and control over valuation, calculations, charts, revisions and submission. There is no automatic DCF, DDM, EVA or multiples analysis. Historical data can extend beyond the analyst's five-year view so the host can assemble labels and reference forecasts separately.

## June 30, 2021 pilot

Two independent attempts per company and model produced eight research traces. Every attempt reached the 20-call ceiling. Four complete original memos remained before subsequent supplemental generations. The surviving Markdown files ranged from 8,093 to 18,264 bytes. These traces cannot estimate how many calls analysts would take if allowed to finish. The experiment also forced report delivery into a single final response.

The original scoring rules could discard a report over a rendering error or one missing valuation citation. The Apple attempts showed both problems. The previous whole-report judge used GPT-5.4 mini. The pilot recorded $0.13007771 for analysts, $0.01958634 for supplements and $0.125508 for judging. These historical costs include ten supplemental calls. No supplemental generation is part of the current workflow.

The replacement uses a persistent research process and a comparative judge for ten topics. Charts accompany the discussion they explain. Each pair gets one judgment per topic. Optional verification can resolve a disputed factual claim before the preference enters the fit. The [prompts](env/research_run/prompts.md) and [reward definitions](env/research_run/rewards.md) give the current contracts.

## Preview replay

Of 160 replayed Python results, five exceeded the inherited 20,000-byte display setting. All were prints of a filing inventory. Keeping later requests fixed gives these estimates across the eight traces, including repeated input. Prices use historical billing and a common reference tokenizer. They exclude changes in model behavior, timing and compaction.

| Display bytes | Clipped results | Extra input tokens vs 20,000 | Extra input cost, cached repeats to uncached |
|---:|---:|---:|---:|
| 20,000 | 5 | 0 | $0 |
| 32,000 | 3 | 423,207 | $0.0077–0.0320 |
| 64,000 | 2 | 1,305,207 | $0.0239–0.0982 |
| 256,000 | 0 | 3,612,375 | $0.0662–0.2712 |

No alternative preview size was tested for reward. See [execution settings](env/research_run/defaults.md) for the other limits and their evidence.

## Forecast replay

The original cross-company ranking term was 50%, later 5%. With just Apple and Google, the order of one pair per horizon affected both rewards. Removing it allows each company's forecasts to settle independently. The report comparison still needs another submission for the same case.

The table gives the weighted financial contribution from replaying saved predictions under the independent scorer, before report comparison. The pilot used the other companies as a peer proxy and did not have historical fundamental calibration. These scores exclude drivers. They do not establish the performance of a new analyst, judge or data source.

| Historical analyst | Company | Attempt 1 | Attempt 2 |
|---|---|---:|---:|
| thinkingmachines/inkling-2-mini | AAPL | +0.023927 | −0.009762 |
| thinkingmachines/inkling-2-mini | GOOG | +0.034277 | +0.122210 |
| prime-intellect/intellect-4 | AAPL | −0.036086 | +0.002229 |
| prime-intellect/intellect-4 | GOOG | +0.015277 | +0.007790 |

Original outputs, traces, audit notes and private labels remain in the local archive. They contain data outside the public code distribution.
