# Execution settings

The analyst controls editing, valuation, research order and submission. The numerical settings below describe the implementation. No experiment has established the reward-maximizing values.

| Setting | Value | Basis or limitation |
|---|---|---|
| Model turns | 100 shared across analyst and children | Approved research allowance. A turn is a model work turn, independent of how many tool calls it emits. Native compaction is separate. |
| Child launches | No separate count | Children share the turn and time limits. |
| Generated tokens | 65,536 per agent including reasoning | Twice the largest previous generation of 32,340, rounded up. Each child has its own allowance. Checked after responses. |
| Aggregate prompt and completion limit | None unless --tokens is set | Cached prompt billing varies between endpoints. |
| Session time | 480 seconds shared by root and children | Approximate previous slowest throughput of 144 tokens per second would need 455 seconds for the full allowance. Timing mixed provider and local timestamps. |
| Python | Persistent IPython, ordinary timeout 32 seconds | Includes the engine’s 30-second child wait and about two seconds for work. The old slowest cell took 1.59 seconds. The analyst may request a different timeout per cell, up to the nano-RLM ceiling of 600 seconds and bounded by the remaining rollout clock. There is no separate CPU timeout. |
| Displayed tool result | 20,000 UTF-8 bytes plus an omission notice for clipped output | Inherited from nano-RLM. First and last 10,000 bytes. Only five of 160 [replayed results](../../history.md#preview-replay) were clipped, all inventories. Separate stdout capture of up to 1 MiB. Variables and files retain what the analyst stores. |
| Search | Ten matches, 200 characters each side, adjustable | Library defaults. Verifier uses those same defaults per literal query. |
| Delegation | Depth 1, two concurrent inference calls across the tree | Permits the root and one researcher to overlap. No comparative quality measurement. |
| Compaction | Automatic at the larger of half the known context and context minus 32,768 tokens | nano-RLM allows 24,576 tokens for summarization and 8,192 for overshoot. Explicit --context uses half the supplied value. |
| Per-response generation | Clean client and provider defaults | A previously patched local client had per-response limits of 65,536 for ordinary Inkling calls and 32,768 otherwise. Those patches are absent from the published worker. |
| Analyst reasoning, sampling, vision | Client or provider settings, vision opt-in | No selected temperature or reasoning override. Chart creation uses Python. |
| Analyst access | Read-only dated view, networking disabled | Keeps the rest of the lake and private rewards outside the research process. |
| Worker CPU and memory | 1 CPU and 2 GiB | Four scripted runs per CPU configuration took a median 2.35 s with one core and 2.06 s with two. Earlier scripted root and child peaked at 442 MiB. |
| Workspace, temporary storage and processes | 512 MiB each, 256 tasks | Memory-backed mounts. Scripted peak of 50 tasks. No live analyst saturation measurement. |
| Judge | Low reasoning, three concurrent requests, 180-second request timeout | One orientation per pair per topic. Endpoint controls actual reasoning. |
| Charts supplied to judge | Each image scaled to fit 1,600 × 1,600 pixels | Input size control. Submitted originals stay intact. |
| Bradley–Terry | Ridge 0.5, ten equally weighted subjects | Finite scores for unanimous preferences. No separate chart term. |
| Conditional verifier | Off, low reasoning when enabled, 180-second request timeout | One additional call per flagged comparison with matching evidence. |
| Financial calibration | 30 resolved observations per group, 20 in the June market reproduction | Support threshold before fallback to a broader group. These cutoffs have no measured optimum. |
| Scenario boundaries | 25th and 75th percentiles of historical peer spreads by horizon and volatility | The middle half forms the base class in continuous historical data. |
| Financial weights after removing ranking | 60% shared proportionally across eligible forecasts | Preserves the 40% report allocation. See [scoring](rewards.md) for exact proportions and penalties. |

Run settings are recorded separately from model outputs. Timeouts stop the run and preserve partial work. Incomplete sessions cannot receive a combined reward.
