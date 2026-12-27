# Review plan and acceptance criteria

Baseline [0b4fe73](https://github.com/NikshayGoyal/Hybrid-Numerical-Neural-Network/commit/0b4fe73a94d65512de740586a55e64e59eb9930b) · 27 December 2026

**Decision to make.** Is the additional complexity of Adam followed by Levenberg–Marquardt (LM) justified for small, full-batch regression? The practical user is an engineer comparing CPU training schedules on modest data. The evidence covers offline benchmarking. No plant operator, structural engineer or production service has validated operational value.

## Implementation order

| Priority | Work, rationale and dependencies | Resource estimate | Exit criterion |
| --- | --- | --- | --- |
| P0.1 | Reproduce the original artifacts, try invalid shapes, altered budgets and removed optimizer logs on disposable copies. Fix state ownership and validation before measuring new performance. | Existing CPU environment, seconds to minutes | Reject those faults in regression tests. Preserve valid vector and column metrics. |
| P0.2 | Check the selected configuration against frozen choices or the parent tuning study. Reuse the LM acceptance checks. Compare replay scores with the checked-in reference in CI. | Existing CSVs, Python 3.12, one thread | Both complete replays verify. Compare all 54 summary values at their published precision with the original. |
| P1.1 | Isolate the effect of ten Adam updates on five and twenty LM steps. Add a common elapsed budget, shared starts, simple controls and failure accounting. Restrict new experiments to development rows. | Same splits and data, one CPU thread, several minutes | Record all scheduled fits, progress and cost. Report both outcomes even if rankings reverse. No model selection on the two existing test sets. |
| P1.2 | Accumulate LM curvature in row blocks to reduce memory. Keep dense behavior as the default. Compare a full training step against dense LM and an independent least-squares solution. | One CPU thread, 512-row blocks, no new packages | Require numerical agreement, correct last partial block and at least 50% less peak traced allocation on the plant development workload. Report elapsed cost. |
| P1.3 | Analyze tail errors and age subgroups on frozen predictions. Publish conclusions, methods, limits and exact commands. | Saved predictions, seconds | Trace each headline to a table. Mark timing and error slices exploratory. Verify on Linux and Windows. |
| P2 | Only after a real deployment question, collect fresh chronological or site-separated data with a domain owner. Freeze relevant error and latency limits before evaluation. | Requires permission, dated data, domain review and a deployment target | Evaluate once on independent sites or time periods. Without that evidence, restrict scope to offline comparisons. |

## Development analysis plan

Use the existing five grouped folds on each development partition and three new paired initializations per fold. Discard warm-ups. Shuffle execution order per block and use one numerical thread. Evaluate LM 20, Adam 10 then LM 20, Adam 100 and L-BFGS 35. Recover the LM 5 endpoints from the first two paths. Fixed learning rate and starting damping are 0.01. Include validation monitoring and rejected proposals in elapsed cost. Compare the last complete checkpoint by 50 ms for concrete and 500 ms for plant. The deadlines reflect earlier workload timings and are exploratory. A finished method keeps its last value. Use the common initialization if no step fits. Never pick the best validation checkpoint. Record failures separately and withhold aggregate ranking on incomplete data.

Use paired within-fold comparisons, pool squared errors by validation row count, then average over starts. Training folds overlap. Do not present 15 starts as 15 independent datasets. A useful warm-up must improve both endpoint and time-constrained error consistently across tasks to warrant a default change. These development measurements cannot confirm general superiority.

## Completion record

P0.1 and P0.2 passed regression and replay checks. P1.1 completed 120/120 planned fits with no basis for changing the default. P1.2 passed the numerical and memory criteria. P1.3 produced 32 error rows and an automated comparison with the reference tables. The [engineering review](REVIEW.md) explains all results. P2 is conditional and outside the present data.

## Scope limits

Keep the original dense path, historical figures with warnings, time-to-target studies and grouped holdouts. Defer large networks, another optimizer sweep, a hosted service, database, GPU port and dashboard. None is required by the measured bottleneck or the comparison.
