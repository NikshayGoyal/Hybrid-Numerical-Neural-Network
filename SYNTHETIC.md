# Synthetic regression and historical replay

## Run locally

Use Python 3.12 and Git. From the project root on Windows PowerShell, run one line at a time.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m experiments.run_experiments --smoke
.\.venv\Scripts\python.exe -m experiments.run_experiments --out runs/development
.\.venv\Scripts\python.exe -m experiments.verify runs/development --plots
```

On Linux or macOS use `python3.12 -m venv .venv` and `.venv/bin/python`. The development requirements pin the versions of the main packages used in the reference run. The runtime requirements omit pytest.

The smoke test uses a tiny network and three steps per configuration. Full runs use a new timestamped directory unless an output path is specified. Existing run directories are never overwritten. Use `--no-plots` for data only. The verifier can recreate all six plots from a completed development run.

## Protocol

- The default generator uses seed 2026, 500 noisy sine samples, a 300/100/100 train/validation/test split, and standardization fit only on training inputs. The test set is excluded from development metrics. Use `--seed N` to run another paired experiment.
- A 1-16-8-1 tanh network with He initialization, linear output and 177 trainable parameters is copied once per method. All runs use full batches. The learning-rate study reuses the constant-rate momentum baseline and compares polynomial powers of 0.5, 1, 2 and 3 from the same initial weights.
- Stored step zero is the initial state. Every later point uses the current weights after a complete outer update. Training loss is half the mean squared residual. Validation R2 is one minus the residual sum of squares divided by the centered target sum of squares. Negative values are possible. Both elapsed and optimizer-only times use perf_counter with one BLAS thread. Elapsed time includes in-loop measurement and weight capture, excludes plotting and file writes.
- To evaluate a single locked choice at the last update, use `python -m experiments.evaluate_test runs/development METHOD`, where METHOD is a key in the manifest. This writes final_test.json once per folder. This is a guard against accidental reuse. Repeated experiments on a fixed seed share the same test split. Do not use this command for model selection.

## Solver behavior

| Configuration | Update | Default budget |
| --- | --- | --- |
| Momentum GD | Learning rate 0.01 and momentum 0.9 | 500 steps |
| Newton | Direct solve, shift 0.5, multiplier 1 | 50 steps |
| Damped Newton | Direct solve, shift 0.1, multiplier 0.3 | 50 steps |
| Jacobi and Gauss-Seidel | Shift 10, multiplier 0.001, up to 20 inner sweeps | 50 steps each |
| Block-wise | Update layers in sequence, one gradient per layer | 500 cycles |

The four curvature methods solve (H + shift I) d = g before subtracting a multiple of d. A centered finite-difference Hessian takes two backward passes per parameter. These dense methods refuse models above 2,000 parameters. No gradient-based substitute is selected silently. On a failed solve or a missed residual tolerance, the runner records the failed step, continues with other configurations and exits nonzero. A completed run indicates finite steps, not necessarily good convergence.

A small residual means the system was solved accurately. It does not guarantee improvement of the loss. Fixed Newton steps can increase loss, especially for indefinite systems. The logs retain the gradient-direction inner product and all spikes. The current methods still allow non-descent steps to keep the historical update rule visible. The costs and step counts differ. One seed cannot establish the best optimizer.

## Output and verification

| File | Content |
| --- | --- |
| manifest.json | Effective settings, split IDs, method definitions and numerical environment |
| metrics.csv | Per-step scores, learning rate actually used, cumulative seconds and inner-solve diagnostics where relevant |
| weights.npz | Ordered weight vectors keyed by method, including the initial state |
| summary.json | Completion status, last recorded values and any error per configuration |
| figures/ | Training loss, validation R2 over time, endpoint comparison, predictions, schedules and schedule loss |

Verification reconstructs the split, checks initial weights and step order, recomputes scores and applied rates, and checks summary endpoints. File sizes grow with the number of saved checkpoints times the number of parameters. Use this full trace only for small diagnostic models.

## Historical replay

```bash
python -m experiments.run_experiments --legacy --out runs/legacy
python -m experiments.verify runs/legacy
```

This replays the six solver settings from [42be6716](https://github.com/NikshayGoyal/Hybrid-Numerical-Neural-Network/tree/42be6716) with seed 42 and 400/100 training/test rows. It reports final test metrics only. The old polynomial schedule study used different initialization and is deliberately excluded. The original figures under results/ are historical. In particular, time_vs_accuracy.png used a proxy based on training loss and test variance. Do not cite it as a measured curve. The old published damped Newton R2 of 0.872 did not reproduce on the reference Linux CPU, where it was 0.6143. Floating-point sensitivity can affect the training path.

## Project layout

- core/ contains activations, losses, initializers and the NumPy network.
- solvers/ contains the update methods and shared linear-system diagnostics.
- schedulers/ implements polynomial decay. config.py holds the defaults.
- experiments/ handles the run, checkpoint verification and final evaluation.
- utils/ contains data preparation, metric functions and charts.
- tests/ covers calculus, state restoration, failure handling and split isolation.

[MIT License](LICENSE)
