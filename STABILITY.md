# Stability in small neural regressors

The question is whether rejecting bad steps improves training and whether Adam warm-up adds enough value to justify its cost.

## Run on Windows

After the [initial setup](README.md#quick-start), run the following commands from the project root.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m experiments.stability --seeds 2026
```

The runner creates a timestamped directory under runs and prints its location. Open summary.csv. Larger final_r2 is better. Check status, min_r2, increases, rejected and wall time as well as the final score. The hybrid can go uphill during Adam. post_warm_increases counts rises following the handoff. A blank first_hit_s means this run never reached 0.95. Trials log all attempted shifts on the new curvature paths, including failed factorizations. A rejection does not count as a new network checkpoint.

For the full study, use fresh directories. The last command is a follow-up timing experiment. Run it without competing CPU loads.

```powershell
.\.venv\Scripts\python.exe -m experiments.stability --seeds 2026 2027 2028 2029 2030 2031 2032 2033 2034 2035 2036 --out runs/paired
.\.venv\Scripts\python.exe -m experiments.check_stability runs/paired
.\.venv\Scripts\python.exe -m experiments.compare_cost --out runs/cost
```

On Linux use the same modules with your environment's python.

## Design and audit

* The original sine task has 500 rows, 300 for fitting, 100 for validation, 100 reserved. No test predictions are requested. The 1-16-8-1 tanh MLP has 177 parameters and the original He initialization. Within a seed every method gets identical rows and initial weights. Different seeds vary data, partition and initialization together. Seed 2026 is the known comparison case. Aggregate only 2027 through 2036 for the additional ten cases.
* solvers/adaptive.py builds either a finite-difference Hessian H or the analytic per-example output Jacobian J. For residual r = f(X) - y and half-MSE, the Gauss-Newton matrix B = J.T @ J / n, and g = J.T @ r / n. The full Newton path uses B = H and the backpropagation gradient. Only scalar half-MSE is supported. The dense path limits parameter count to 2,000 and Jacobian size to eight million entries.
* Try (B + mu I) s = -g with Cholesky. Require a positive-definite shifted matrix, finite values, relative residual at most 1e-6 and positive predicted drop p = -g.T @ s - s.T @ B @ s / 2. Use the unshifted quadratic to measure predicted progress. On a separate model compute rho = (old loss - trial loss) / p. The adaptive rule accepts a strict training decrease with rho above 1e-4. This says nothing about improving validation on every step.
* Multiply mu by four on a failed trial or a gain ratio below 0.25. Halve it after a ratio above 0.75. Bound mu to [1e-10, 1e8]. Reuse B and g on up to five retries. On exhaustion, mark failure. Stop for gradient infinity norm at most 1e-9. The original network stays untouched during rejected trials. No silent fallback.
* Momentum GD uses 500 updates. The original fixed Newton controls keep (rate, shift) = (1, 0.5) and (0.3, 0.1). Guarded Newton starts at 0.5 with unit step. All three get up to 50 updates. The comparison measures the entire guard and damping policy. The fixed GN control uses a constant 0.01 shift and accepts finite valid solves even when loss rises. Adaptive LM starts at 0.01. Both get 20 updates, charging retries to the clock.
* Adam uses 0.01, (0.9, 0.999), epsilon 1e-8 and 500 steps. The hybrids switch after 10 or 50 Adam steps, discard the moment history and run up to 20 accepted LM steps. L-BFGS uses SciPy L-BFGS-B without bounds, memory 10 and 100 iterations. These are different budgets.
* experiments/check_stability.py recomputes training loss and validation R2 from every stored vector and checks the shared start, splits, step counts, clocks, adaptive gains and damping transitions. It does not recompute every rejected direction. JSON logs and NPY weights support independent replay. A failed run is recorded and returns nonzero. Keep failed runs in denominators.

## Cost control and limits

The separate timing study compares LM (40 steps), Adam10/50 then LM (20 LM steps), and L-BFGS (200 iterations). It uses a separate warm-up, one BLAS thread and shuffled method order within each of three repeats on ten seeds. The 50 ms cutoff was selected after the main comparison. It is an exploratory check on shared hardware. The score uses the last observed checkpoint by 50 ms, retaining a finished method's last score. It is a retrospective cutoff, so work may continue beyond 50 ms. Time to 0.95 is capped at 50 ms for misses. Timing includes derivatives, trial bookkeeping, training and validation measurements, and parameter snapshots. File writes, replay, model cloning before the run and preprocessing are excluded.

Use each seed's median across repeats, then the median across seeds. The 30 repeated timings are not 30 independent datasets. cost.csv retains each observation and JSON holds the individual traces. This second study checks snapshots in memory and keeps no additional weights.

These synthetic results cannot establish real-world accuracy or general superiority. See the [concrete study](CONCRETE.md) for the grouped regression benchmark.
