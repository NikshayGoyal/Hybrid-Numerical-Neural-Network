# Does the timing of an Adam to LM switch matter?

This extension compares a training-loss rule with fixed handoffs and single optimizers on a second real regression problem. The goal is to predict hourly electrical power in megawatts from contemporaneous conditions at one plant. The shuffled data cannot establish performance on future dates or other plants.

## Reproduce

After the [initial setup](README.md#quick-start), run the held-out replay from the project root in Windows PowerShell.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m experiments.plant_replay
```

The default output is a fresh time-stamped directory under runs. Use --quick to check one paired start without resampling. To repeat the development timings and full replay with explicit output names, choose unused directories. The verifier can also run independently on a saved replay.

```powershell
& $python -m experiments.plant --out runs/plant-development
& $python -m experiments.plant_replay --out runs/plant-replay
& $python -m experiments.plant_verify runs/plant-replay
```

On Linux use the project's Python for the same modules. The bundled CSV requires no network access. The reference run used CPython 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0 on Linux, with numerical thread pools limited to one.

## Data and credit

Tüfekci, P. & Kaya, H. (2014). [Combined Cycle Power Plant](https://doi.org/10.24432/C5002N). UCI Machine Learning Repository. The data retain their [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. [Original archive](https://archive.ics.uci.edu/static/public/294/combined+cycle+power+plant.zip) retrieved 27 December 2026. The code license is unchanged.

utils/plant_data.csv contains the first sheet of CCPP/Folds5x2_pp.xlsx in worksheet order, serialized as CSV with a header and LF line endings. The other worksheets reshuffle the observations. AT is temperature, V is exhaust vacuum, AP is ambient pressure, RH is relative humidity and PE is output in MW. No extra rounding or imputation. Worksheet row numbers include the header.

| Artifact | SHA-256 |
| --- | --- |
| Source ZIP | cc7b2a4977c0a44e8221c91d9a7e5746b3c68186cff7e5c61c70af6432b98c7a |
| Workbook | ccd490981db2a2f079963b3d9f0aea30d9d338900a0285428dfc6385396f4651 |
| CSV with normalized newlines | 3c1fc11025f8424f8d95802d8b7086dffd3f73a552c6dcab3d973620986194b2 |

The loader checks the file and keeps the first occurrence of each full row, removing 41 exact repetitions from 9,568 rows. All remaining 9,527 input tuples are distinct. GroupShuffleSplit groups by exact inputs with seed 2026, reserving 1,906 rows for scoring. This does not resolve correlations between nearby operating conditions. Fit separate feature and target scalers on each training subset. Score in original units.

## Comparison

All neural methods use the same 225-parameter 4–16–8–1 tanh network, Xavier initialization, full batches, half mean squared error and paired starting weights. The concrete study supplied the 10-step Adam plus 5-step LM setting. We fixed the additional controls for this dataset without a new tuning sweep. No holdout labels enter model training or the handoff decision.

- Pure Levenberg–Marquardt (LM) uses 5 or 20 updates, with initial damping 0.01 and the project's existing adaptive acceptance rule. The term adaptive in the results refers specifically to the timing of the switch.
- Fixed schedules use 10, 50 or 100 Adam updates at 0.01, then 5 LM updates. The comparison with fixed100 isolates the incremental value of the trigger.
- The adaptive schedule measures training loss every 10 Adam steps. From step 30, switch if both latest relative drops are strictly below 1%. Each drop divides the change by the larger of the preceding loss and 1e-15. Increases count as stalled progress. Switch by step 100, even without a trigger. A trigger at 100 gives the same handoff as the cap.
- Other controls are Adam for 100 updates, L-BFGS for up to 35 iterations with history 10, Ridge with alpha 1 and histogram gradient boosting with 250 iterations, 15 leaves and learning rate 0.08. See experiments/plant.py for all parameters. Budgets differ in work and training time. These results compare the specified schedules only.

## Evaluation and artifacts

On the 7,621 development rows use shuffled five-fold GroupKFold with seed 5601. Each fold uses one common initialization, 7200 plus fold index. Use three repeats for timing with shuffled method order after a discarded warm-up per neural method. For each neural method, pool final squared errors from the first repeat across validation rows before taking the root. Validation monitoring cannot select an iterate or switch point.

For time to target, the first recorded validation RMSE at most 95% of that fold's Ridge RMSE counts. Charge misses two seconds and use the median of within-fold median times. Full fitting continues to the scheduled endpoint. The separate median full time includes monitoring over the 15 runs, excludes scaling and disk I/O, and depends on the machine. The three timing repeats are the same fits. No independent-sample claims follow from them.

Refit on all development rows with ten shared starts 8300–8309 per neural method and one fit per classical baseline. Report means of separately scored models. The verifier checks row identities, switch records, model budgets, predictions reconstructed from saved weights and refitted classical baselines, per-start scores and aggregates. Predictions and parameters use NPZ with no pickle. The full replay also writes contrasts.csv. This exploratory sensitivity analysis uses 10,000 paired draws of held-out rows and starts with replacement, seed 62400. Each difference is first minus second in mean RMSE. Intervals are percentile ranges conditional on this split. They exclude training-set variation, temporal dependence and tuning uncertainty.

## Decision

On Linux the adaptive switch changed the path for just one of ten starts. Its mean test RMSE was 4.14099 MW versus 4.14047 MW at the fixed 100-step handoff. Pure LM at 20 steps reached 3.98005 MW with a longer median full fit than the adaptive rule. Boosted trees led at 3.35868 MW. The current evidence supports retaining the experiment as a documented comparison and retiring this trigger as a candidate default. Leave these holdout scores for reporting. A future proposal needs a fresh evaluation split or dataset.
