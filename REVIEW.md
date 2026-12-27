# Engineering review and decision record

27 December 2026 · [Starting version](https://github.com/NikshayGoyal/Hybrid-Numerical-Neural-Network/commit/0b4fe73a94d65512de740586a55e64e59eb9930b) · [Priorities and exit criteria](ROADMAP.md) · [Original results](benchmarks/README.md)

## Decision

Keep this as a small-network optimization benchmark. The original project compared update rules on a synthetic curve. The strongest question that survived review was how much accuracy, compute and memory a switch from Adam to Levenberg–Marquardt (LM) buys on a fixed regression network.

The evidence favors a guarded step when monotonic training progress matters. The decision to stop training matters at least as much as the handoff in the concrete study. The loss-triggered switch rarely changes weights on the plant split. Keep it as an ablation, with no default promotion. For a user focused only on prediction error, try the boosted-tree baseline first on these two tasks.

### What the evidence supports

| Area | Retain | Limit or correction |
| --- | --- | --- |
| Problem | Predict concrete strength for unseen recipe groups and power under observed plant conditions. These are measurable engineering regression tasks. | No user study, deployment, monetary impact, forecast or safety validation. A project about optimizers cannot claim a production process improvement. |
| Data | Exact deduplication, grouped recipe splits, one plant worksheet, train-only scaling, pinned source hashes. | Grouping uses a chosen ingredient tolerance and transitive closure. The plant worksheet lacks a time-based holdout. Similar conditions can cross partitions. |
| Models | Handwritten derivatives in NumPy, SciPy linear solves and L-BFGS, scikit-learn baselines. Shared architecture isolates the optimizer. | Only small full-batch networks. Stronger tuned estimators could change the model ranking. No pretrained weights or fine-tuning stage is required. |
| Architecture | Keep network state, optimizers, data preparation, experiments and tests separate. Centralize shared acceptance checks and reuse the refit function through an initialization factory. | The older synthetic and real-data layouts still differ. A pooled framework rewrite would risk changing historical scores. No online consumers justify an API, database, orchestration platform or persistent service. |
| Process | Compare paired starts. Preserve failures, retries and clocks. Separate validation, refit and replay. | The initial plots included a time-versus-accuracy proxy. Keep [the warning](results/README.md) and use checkpoint metrics. Existing holdouts are now reporting sets. |
| Evaluation | Compare mean per-model scores with uncertainty across starts and groups. | Ten starts on a fixed split do not create ten independent test sets. A timing repeat measures variability of a clock. It does not enlarge the validation set. |
| Engineering | CPU-only runs, stored traces, tests on two operating systems and reference tables. | Original checks could accept wrong optimizer metadata. The new checks improve consistency. They cannot prove that every logged operation actually ran. |

## P0 · Correctness before performance

All findings below were reproduced on isolated copies. Original predictions were retained.

| Fault injected or reproduced | Original result | Revised behavior |
| --- | --- | --- |
| Change the concrete hybrid configuration index from 0 to 5 while retaining the fitted weights | Verification passed | Compare the exact choice with the reference or re-audit the original development selection |
| Mark an Adam refit failed and leave its scores intact | Verification passed | Check status, phase sequence, budget and monotonic clocks on every refit |
| Remove a plant LM trial list | Verification passed | Check attempt ordering, damping transitions, gain ratios, retries and accepted step count |
| Compare a vector containing 0, 1, 2 with its column representation | MSE was 1.3333 due to a 3 × 3 broadcast | Align vector and column for metrics, reject incompatible training targets. Identical predictions give zero |
| Mutate the caller’s parameter array after loading it | Model weights changed silently | Copy the parameter vector when loading, and cap direct Hessian allocation before construction |

The real-data logs have no per-step saved loss or parameter vectors. Their trial checks establish arithmetic consistency and order. Synthetic checkpoint verification additionally recomputes losses. The reference check now gates all **54** printed summary metrics at the published precision, the ten handoff records and **32** diagnostic rows. A numerical library change can therefore require investigation even when scores are very close. Never regenerate reference values solely to pass a check.

## Mathematical audit

For a scalar network with residual vector r = f(X) − y, n rows and p parameters, use the loss L = rᵀr / (2n). The rows of J are output derivatives in the same parameter order as the model. The gradient is Jᵀr / n. The full Hessian additionally includes the residual-weighted second derivatives of the outputs, which Gauss–Newton omits. This is why the two curvature methods can disagree.

LM uses B = JᵀJ / n and solves (B + μI)s = −g by Cholesky. The predicted decrease is −gᵀs − sᵀBs/2, evaluated with the unshifted local model. Gain is the actual decrease divided by this prediction. A successful linear solve alone cannot ensure progress. Adaptive steps require a positive actual decrease and gain above 0.0001. Strict decrease follows from that acceptance rule. The interesting test is how often proposals fail, how much retries cost and whether validation error improves.

The tests compare Jacobian columns with finite differences and LM directions against an augmented least-squares problem with design [J stacked above √(nμ)I] and response [−r stacked above zeros]. Repeated features exercise near rank deficiency. An accurate linear residual alone does not certify the accuracy of a direction in a poorly conditioned system. The independent QR check matters.

## P1 · Does a warm-up earn its cost?

The previous fixed-budget hybrid spent ten extra Adam steps. Comparing only to LM 5 failed to separate initialization progress from additional work. We used the development rows only for a paired follow-up. [Per-fit data](benchmarks/ablation-pairs.csv) · [Aggregates](benchmarks/ablation.csv) · [Implementation](experiments/ablation.py)

- **120 fits** across two datasets, five grouped folds, three new matched starts per fold and four schedules. Each start uses seed 9200 + 3 × fold + start. The training order is shuffled after discarded warm-ups. One numerical thread on a Linux x86-64 CPU. No new tuning sweep.
- **Matched LM counts.** Compare plain LM and ten Adam updates followed by LM, at five and twenty LM updates. Read the fifth checkpoint from the same trajectory. Equal LM counts do not mean equal cost.
- **Matched time.** Use the last completed checkpoint at 50 ms on concrete and 500 ms on plant. Includes validation, initialization and retry time. Excludes preprocessing and disk writes. An early finisher retains its final point. All runs had at least one recorded update by their deadline. Fitting continued after the deadline, so this measures retrospective quality at a time limit. One timing per start is sensitive to machine load.
- Pool validation squared error by row count across folds within each start index. Take the root, then average the three results. All schedules completed. Each neural result is a mean over fits, never an ensemble of predictions.

| Development task | Schedule | RMSE at LM 5 | RMSE at deadline | RMSE at endpoint | Median full ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Concrete, MPa | LM 20 | 6.586 | 7.098 | 9.007 | 126.7 |
| | Adam 10 → LM 20 | 6.377 | 6.769 | 9.522 | 137.6 |
| | L-BFGS 35 | — | 6.570 | 6.585 | 22.1 |
| | Adam 100 | — | 7.383 | 6.365 | 55.6 |
| Plant, MW | LM 20 | 4.155 | 3.982 | 3.967 | 539.2 |
| | Adam 10 → LM 20 | 4.139 | 3.972 | 3.957 | 546.8 |
| | L-BFGS 35 | — | 4.192 | 4.192 | 102.3 |
| | Adam 100 | — | 4.369 | 4.274 | 269.1 |

**The stopping point changed the conclusion.** All 15 hybrid runs on concrete had worse validation error at LM 20 than at LM 5. All 15 plant runs improved. Plain LM showed the same directional pattern. Training loss fell on accepted LM steps, consistent with overfitting on concrete. This does not establish a unique cause. The hybrid beat plain LM at the deadline on 10/15 concrete and 8/15 plant pairs. At the full endpoint that fell to 6/15 on concrete and rose to 9/15 on plant.

The warm-up helped the mean plant endpoint by about 0.010 MW in this development comparison. The original held-out **adaptive** policy finished with just five LM steps. Do not attribute the effect of fifteen additional steps to a better trigger. The schedules differ and the new results have no fresh confirmatory holdout. The decision criterion in the roadmap was unmet.

## P1 · Reduce the memory cost of LM

The highest-cost temporary in the plant LM step was the per-example derivative matrix and associated layer products. [The solver](solvers/adaptive.py) now supports optional row blocks.

```python
from solvers.adaptive import AdaptiveStep
solver = AdaptiveStep("lm", mu=0.01, block_rows=512)
moved = solver.step(network, X_train, y_train)  # y_train has shape (n, 1)
```

Accumulate JᵢᵀJᵢ, Jᵢᵀrᵢ and rᵢᵀrᵢ at unchanged weights. Divide by the total row count once. Averaging per-block means would overweight a final partial block. The Jacobian workspace drops from O(np) to O(bp) with block size b. The p × p matrix, O(np²) accumulation, dense factorization and the full trial prediction still remain. This is full-batch training.

| One plant development step | Dense | 512-row blocks |
| --- | ---: | ---: |
| Median peak traced allocation | 25,135,708 bytes | 3,411,468 bytes |
| Median elapsed time in separate runs | 26.397 ms | 24.311 ms |

The **86.43% reduction** applies to incremental allocations tracked by Python’s tracemalloc in one LM step at 7,621 rows and 225 parameters. It excludes preloaded data and model setup. It is neither peak process RSS nor whole-training memory. Nine measurements per mode after warm-up, alternating order, and nine separate untraced timings. Maximum absolute change in a resulting parameter was 4.28 × 10⁻¹⁵ or less. Timings are local observations. Dense remains the default to preserve operation order. Re-test the block size for a new workload.

## P1 · Where predictions fail

[Error diagnostics](benchmarks/errors.csv) use frozen predictions. Positive bias means overprediction. The absolute-error 90th percentile is calculated per model, then averaged over starts. Groups were inspected after evaluation and have different input distributions. No model was selected from them.

| Slice | Rows | Neural RMSE | Tree RMSE | Unit |
| --- | ---: | ---: | ---: | --- |
| Concrete under 28 days | 57 | 4.92 | 5.07 | MPa |
| Concrete exactly 28 days | 89 | 7.66 | 6.72 | MPa |
| Concrete over 28 days | 50 | 7.14 | 5.22 | MPa |
| Plant below 15 °C | 590 | 4.52 | 3.55 | MW |
| Plant from 15 to under 25 °C | 730 | 3.79 | 3.25 | MW |
| Plant at least 25 °C | 586 | 4.16 | 3.30 | MW |

The table uses the original concrete hybrid and plant adaptive switch. The concrete hybrid had slightly lower RMSE under 28 days, but its MAE there was higher (3.81 versus 3.67 MPa). The largest concrete gap was above 28 days. The plant adaptive model’s overall signed bias of +0.01 MW hides opposite errors below 15 °C and at or above 25 °C. Its overall 90th percentile absolute error was 6.56 MW versus 5.22 MW for trees.

## What to do next

The bounded engineering study is complete. Keep the blocked path, fail-closed checks and reference tables. Defer further architecture changes. A new study would require a new decision and data. For a plant forecast, secure timestamps and independent sites, define when inputs become observable, test rolling-origin splits, choose co-equal tuning budgets and evaluate a frozen policy. A future early-stopping policy would need an inner training split and an untouched outer evaluation. Reusing the tested folds to confirm a policy suggested by these curves would bias the conclusion.

## Research behind the design

This targeted review connects primary sources and implementation references to decisions. It is not a systematic survey.

- [Hagan and Menhaj, 1994](https://doi.org/10.1109/72.329697) established LM training of feedforward networks. The contribution here is implementation and evaluation. The optimizer is established prior work.
- [Ceres Solver, nonlinear least squares](https://ceres-solver.readthedocs.io/latest/nnls_solving.html) explains the conditioning cost of the normal equations. Use an augmented QR reference on small tests.
- [Torch Levenberg–Marquardt](https://pypi.org/project/torch-levenberg-marquardt/) documents split Jacobian products. The NumPy implementation here measures the memory trade-off independently.
- [Sivaprasad et al., ICML 2020](https://proceedings.mlr.press/v119/sivaprasad20a.html) emphasize tuning cost. Six configurations per family balance search count only. Avoid a universal ranking.
- [AlgoPerf analysis, 2025](https://arxiv.org/abs/2502.15015) and [2026 update](https://arxiv.org/abs/2610.13036) motivate common clocks and separating tuning from transfer. These small CPU experiments do not implement the full AlgoPerf protocol.
- [TabArena, 2025](https://arxiv.org/abs/2506.16791) and [TabICLv2, 2026](https://proceedings.mlr.press/v306/qu26a.html) broaden the set of competitive tabular baselines. A foundation model would answer a model-selection question outside the scope of this fixed-network ablation.
- Source data, changes, checksums and limitations are recorded in [concrete](CONCRETE.md) and [plant](PLANT.md).
