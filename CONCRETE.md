# Concrete strength for unfamiliar mixtures

Can a short Adam warm-up improve Levenberg–Marquardt (LM) when predicting strength in MPa on recipes absent from training? Keep the model comparison separate from the question of which optimizer wins. This is a research benchmark, unsuitable for structural design or certification.

## Data and credit

I-Cheng Yeh (1998), [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retrieved 27 December 2026 from the [official archive](https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip). The data retain their own CC BY license. The original project's code license is unchanged.

The bundled utils/concrete_data.csv contains the numeric cells of the first sheet of Concrete_Data.xls in original order. Changes are CSV serialization, short English headers and LF line endings. No rounding or imputation was applied. The loader checks the normalized file before use. Worksheet row numbers include the header.

| File | SHA-256 |
| --- | --- |
| UCI ZIP | dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7 |
| Concrete_Data.xls | 710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4 |
| CSV | c71a77e33d0c29497d5db0cdadc24203d22f2eb1ecdbf1e1e6ae670d5dc82efe |

All 1,030 observations are finite. Columns 1–7 are cement, slag, fly ash, water, superplasticizer, coarse aggregate and fine aggregate in kg/m³. Column 8 is age in days and the last column is strength in MPa. Keep the first row of each exact nine-field duplicate. This removes 25 redundant rows. The 1,005 retained rows have 996 different input tuples. Keep different measured strengths for identical inputs because their disagreement is real uncertainty in this benchmark.

## Reproduce

After the [initial setup](README.md#quick-start), run the following commands from the project root in Windows PowerShell. They replay the frozen settings and verify each model. The dataset is included.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pytest -q
& $python -m experiments.concrete_replay
```

To reconstruct the study from scratch, use an unused folder and run the following modules in order. Avoid other workloads during timing. A failed or timed-out fit disqualifies that candidate in tuning. On slower hardware this can change the selected settings. The reference replay always uses the saved choices.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m experiments.concrete runs/strength
& $python -m experiments.concrete_timing runs/strength
& $python -m experiments.concrete_final --study runs/strength
& $python -m experiments.concrete_check runs/strength/final
```

On Linux use the same modules with your environment's Python. The first module writes protocol.json, split.csv, per-fit logs, per-fold trial scores, pooled candidate metrics, out-of-fold predictions and locked.json. The second audits those predictions before timing. The third rechecks the lock and scores the held-out groups in one batch. The fourth reconstructs the neural predictions from saved parameters, refits deterministic baselines and checks the metrics with scikit-learn. Replays of this test set are reproducibility checks. Subsequent model development needs fresh outer data or nested evaluation.

## Design

1. Define exact recipes by the seven ingredient amounts, excluding age and strength. There are 428. Values in some rows resemble rounded versions of others. Exact grouping alone would leave 44 of 191 outer-test rows within one kg/m³ per ingredient of a training recipe under the same split seed.
2. Link two rows when each of their seven ingredient differences is at most 1 kg/m³ (plus numerical tolerance). Use connected components to prevent near matches crossing a partition. This is a conservative modeling choice, not a verified recipe identity. The group counts for tolerances 0, 0.5, 1 and 2 are 428, 329, 315 and 311. The one-unit threshold was chosen using features before fitting. The closest pair across the chosen split differs by 1.5 kg/m³ in its most different ingredient.
3. Hold back 20% of groups with GroupShuffleSplit seed 2026. Development contains 809 rows in 252 groups and test contains 196 in 63. GroupKFold with shuffle seed 5601 partitions development into five folds. No group is shared between training and validation or between development and test.
4. Use raw ingredients and log(1 + age in days) for all models to compress the long age range. Fit feature and response standardization on each training fold only. Invert the response transform for scoring. Use the same 8–16–8–1 tanh network with 289 parameters, full batches and Xavier initialization across neural runs. Each fold shares starting weights across methods.
5. Compare a constant, Ridge, histogram gradient boosting and five neural optimizers. See GRID in experiments/concrete_models.py for the six configurations per fitted family. The constant has one setting. Select each family's lowest pooled out-of-fold RMSE in MPa at the configured endpoint. Training never selects the best intermediate validation checkpoint. The grid uses one initialization per fold, which can make rankings unstable. All 215 fits completed in the reference run.
6. Freeze all settings, including the best validation single neural optimizer, before the test batch. Refit on development rows. Use seeds 7430–7439 for each neural method and a single deterministic fit for each baseline. The reported neural results average ten separately scored models. No prediction ensemble is used. Distinct seeds share the same test groups.

## Timing and uncertainty

The validation-only target is 0.95 times the chosen Ridge RMSE for each fold. Measure its first observed crossing with a two-second penalty for misses. The update budget can finish before the deadline. The cap is checked at step boundaries. Validation and retry costs count toward elapsed time. Fit time subtracts validation computation only. Scaling, data loading and writing results are excluded. One BLAS thread, one discarded warm-up per variant, paired starting weights, shuffled order and three timing repeats per fold. Also time 40 LM steps and Adam followed by L-BFGS as controls.

The original decision rule requires at least 20% median paired time reduction, no fewer target hits and an upper 95% relative RMSE difference below 1% versus the validation-selected single optimizer. Median paired gain uses the median of fold-wise relative reductions after taking the median over each fold's repeats. It can differ from the change between aggregate medians. A point estimate passing this rule does not resolve uncertainty. Five overlapping validation folds give only a descriptive time range.

Resample 63 test groups with replacement 10,000 times, recomputing row-weighted RMSE within each fixed start. A separate sensitivity check also resamples paired starts. Intervals use percentile endpoints and condition on the fixed development split and tuning process. They do not measure variability over new training datasets. Age breakdowns are descriptive and were not used for tuning.
