# Hybrid Numerical Neural Network

**Does switching from Adam to Levenberg–Marquardt (LM) help a small neural network learn a regression task?** This project compares fixed and adaptive switch times with single optimizers, Ridge regression and gradient-boosted trees. It also tests how often Newton updates increase training loss.

The network, backpropagation, output Jacobian, Adam updates and damped step logic are implemented in NumPy. SciPy provides linear solves and L-BFGS. Scikit-learn provides the classical baselines, splitters, scalers and independent scoring checks.

## Findings

| Experiment | Comparison | Result |
| --- | --- | --- |
| Noisy sine, 10 additional seeds | Training loss increases in 500 Newton updates | 41 with a fixed shift, 0 with the acceptance and damping rule |
| Concrete strength, 196 rows from 63 unseen recipe groups | Mean test RMSE in MPa | LM 5 **7.1461** · Adam 10 → LM 5 **6.8422** · Momentum GD **6.7754** · Boosted trees **5.9110** |
| Plant output, 1,906 unseen rows | Mean test RMSE in MW | Adaptive switch → LM 5 **4.14099** · Adam 100 → LM 5 **4.14047** · LM 20 **3.98005** · Boosted trees **3.35868** |

Lower RMSE is better. Numbers after an optimizer indicate its update budget. Each neural score averages ten individually evaluated fits using paired initial weights on the same held-out rows. The tree baseline uses one deterministic fit. Compare scores within each dataset.

**The adaptive switch changed the final weights in only one of ten plant runs.** Nine runs used all 100 Adam steps. One switched at 80 and had slightly higher error. A longer warm-up helped relative to the short schedule, but the loss-based trigger added no measurable benefit over the fixed long schedule. The 20-step LM control obtained lower error with a longer median full fit on the development folds.

On concrete, adding ten Adam steps reduced RMSE by 0.304 MPa against the five-step LM baseline. The estimated difference ranged from −0.781 to +0.158 MPa when resampling both recipe groups and starts. The direction is uncertain. Boosted trees achieved the lowest test RMSE on both datasets. These results support keeping the stability checks and treating the switching rule as experimental.

[Benchmark tables, uncertainty and timings](benchmarks/README.md)

## Quick start

Use Python 3.12. The two datasets are included. Training runs on CPU and needs no API key or separate data download.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m experiments.run_experiments --smoke
.\.venv\Scripts\python.exe -m experiments.concrete_replay
.\.venv\Scripts\python.exe -m experiments.plant_replay
```

**Linux and macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m experiments.run_experiments --smoke
.venv/bin/python -m experiments.concrete_replay
.venv/bin/python -m experiments.plant_replay
```

Each experiment writes its outputs to a fresh folder under `runs/`. The smoke run checks 40 checkpoints. The full concrete and plant replays verify 53 and 82 fits respectively. Inspect `summary.csv` for concrete and `results.csv` for the plant. For a shorter plant check add `--quick` to use one start per method. Use the full run to reproduce the table.

## What the comparisons control

- **Initial conditions.** Neural methods within a task share starting weights, inputs and data splits. Record the last scheduled iterate. The plant switch observes training loss only.
- **Leakage.** Group similar concrete recipes before splitting. Keep different ages of the same recipe together. Use only one shuffle of the plant observations. Fit preprocessing on training rows in each fold.
- **Cost.** Count rejected curvature proposals and include retries in timed experiments. A full-batch Adam update and an LM solve cost different amounts. The schedules have different compute budgets.
- **Audit.** Save neural weights, test-row IDs, predictions and per-fit metrics. Rebuild the predictions and refit deterministic controls during replay. The continuous integration workflow runs tests and both replays on Windows and Linux.

## Reproduce a study

| Guide | What it covers |
| --- | --- |
| [Synthetic regression](SYNTHETIC.md) | Six original solver configurations, polynomial learning rates, checkpoint verification and historical replay |
| [Stability](STABILITY.md) | Damped Newton, Gauss–Newton, adaptive LM, Adam, L-BFGS and paired starts |
| [Concrete strength](CONCRETE.md) | Group construction, 215 validation fits, frozen refits, time to target and paired uncertainty |
| [Power plant output](PLANT.md) | Fixed controls, switch rule, timing repeats and ten paired starts |

The study uses dense curvature matrices and small fully connected networks. Forming a dense matrix takes quadratic storage in the number of parameters. The code limits the dense solvers to 2,000 parameters. Neither held-out split establishes performance on future plant data or arbitrary engineering problems. The historical [figures](results/README.md) predate the corrected measurement protocol.

## Data and license

The code uses the [MIT license](LICENSE). The two CSVs retain their [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licenses.

- I-Cheng Yeh (1998), [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67), UCI Machine Learning Repository.
- P. Tüfekci and H. Kaya (2014), [Combined Cycle Power Plant](https://doi.org/10.24432/C5002N), UCI Machine Learning Repository.

The CSVs contain the first worksheet of each source workbook. Concrete column names were shortened. The loaders check file hashes and remove exact repeated rows before splitting. Each study guide includes the original archive link, transformations and checksums.
