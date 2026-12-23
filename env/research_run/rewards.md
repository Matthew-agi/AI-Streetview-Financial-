# Grading a single company

Every forecast is scored against its own historical outcomes. In a combined evaluation the report carries 40% and financial predictions share 60%. The original pointwise weights sum to 55 after removing the five ranking points. The scorer normalizes the eligible financial weights to 60. Percentages below are rounded.

| Component | All labels | No driver labels | Loss |
|---|---:|---:|---|
| Stock | 10.909% | 15% | Mean pinball loss for p10, p50 and p90 cumulative shareholder return |
| Industry | 16.364% | 22.5% | Same loss for stock return minus the stated peer return |
| Market | 10.909% | 15% | Same loss for stock return minus the stated market return |
| Bear, base, bull | 5.455% | 7.5% | Ranked probability loss for the realized peer spread class |
| Fundamentals | 16.364% | 0% | Per-driver absolute error of the median prediction |
| Report | 40% | 40% | Mean of ten same-case Bradley–Terry preference probabilities |

[Scoring](../streetview_env/scoring.py) computes each signed financial score as (baseline C loss on this outcome − forecast loss on this outcome) / historical mean C loss. Equal loss earns zero. Worse loss earns a negative score. The total can be negative or exceed one. There is no pairwise stock reward or missing-pair penalty.

[A, B and C](../streetview_env/baselines.py) use historical data resolved before the evaluation. A predicts zero change and puts scenario mass on the class containing zero. B uses pooled empirical forecasts by horizon. C matches by sector and volatility, falling back to volatility then the horizon pool. A later, disjoint period measures C’s loss by horizon, target and volatility, with pooled fallback and a scale floor of 0.000001. Preparation fails on insufficient history. All three are frozen before scoring.

For probabilities the host evaluates half the sum of squared errors for the bear and bull indicators. Bear is below the lower historical industry-spread quartile, bull above the upper quartile and base includes both boundaries. The optional [calibration summary](../streetview_env/calibration.py) reads scored records offline. It adds no training reward.

Within each horizon, available drivers are averaged after scaling individually. The scorer then averages the eligible horizons for each component. Without a realized label, the corresponding prediction is excluded. If an entire component lacks labels, its share moves to the other financial components. For known truth a missing or invalid forecast gets the smaller of −2 and the worst of A/B/C’s signed skills minus one, before weighting. Unreadable or duplicate-key JSON invalidates the forecast. An unexpected row field invalidates that horizon. The [parser](../streetview_env/reward.py) checks quantile order, probability normalization, requested driver keys and numeric values.

## Reports

The judge receives both submissions and their images for each topic. Only reconciliation includes forecast JSON. Ten independent draws determine which submission gets label A. The host maps decisions back to their original identities. It fits a regularized Bradley–Terry model by subject with a ridge coefficient of 0.5. For each subject a report earns the mean fitted win probability against its opponents. The ten subjects contribute equally. A tie or both inadequate contributes half a win. A two-report win gives approximately 0.739 versus 0.261. There is no explicit chart grade, chart count requirement, filename veto or automatic negative report reward.

Comparisons require at least two completed reports for the same issuer, timestamp, instructions and evidence version. A single run exposes financial_reward immediately. Its status is awaiting_comparison and it has no combined reward. A report-only evaluation returns the unweighted preference score.

With verification enabled, the ordinary judge can return a dispute instead of a verdict. The host checks both quotes against the submissions, searches the dated view for the requested literal phrases and passes matching excerpts to a separate verifier. The factually correct side wins the disputed topic. The host checks that the returned source IDs and quotes exist in those excerpts. The verifier is responsible for interpreting the source. The host never sends the realized outcome to either judge.

A missing match, unsupported citation or unresolved verdict leaves the same-company comparison pending_verification. No report points or final reward are issued. The financial subtotal remains available. The whole same-company fit waits for every required edge. Other companies can be graded separately. Invalid service responses, interruptions, changed evidence and malformed submissions raise errors rather than supplying synthetic scores.
