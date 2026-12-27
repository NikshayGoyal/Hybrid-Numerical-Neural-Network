# Reference results

These compact summaries come from one Linux CPU environment using Python 3.12.16 and the repository’s pinned packages. The full real-data replays reproduced the Windows console metrics at the reported precision (four decimals for concrete, five for plant). The Windows comparison used aggregate output only. Timings below are from Linux.

## Follow-up audit

[Study design and interpretation](../REVIEW.md) · [120 development fits](ablation-pairs.csv) · [Timing and endpoint summary](ablation.csv) · [Held-out error slices](errors.csv)

The follow-up uses development data for new comparisons. Its Adam 10 → LM 20 schedule has a different budget from the original test policies. Keep the two sets of scores separate.

## Synthetic stability

[Per-method results](stability.csv) cover 11 seeds and 10 methods. Seed 2026 was the development case. Across the ten additional seeds, the fixed-shift Newton method increased training loss on 41 of 500 updates. Guarded Newton increased it on zero of 500 accepted updates. The guard explicitly checks for a strict reduction and can reject proposed steps, so zero increases is a check on that implementation. It does not establish better generalization or lower computational cost. See the [stability protocol](../STABILITY.md).

## Concrete strength

[Development grid](concrete-development.csv) · [Held-out scores](concrete-summary.csv) · [Individual fits](concrete-starts.csv) · [Paired ranges](concrete-sensitivity.json) · [Timing](concrete-timing.json)

The [protocol](../CONCRETE.md) kept similar recipes together across ages. The validation-selected single neural optimizer was LM with five updates. The hybrid adds ten Adam updates first. Both ran on the same 196 held-out observations. Each neural row reports a mean over ten starts.

| Method | RMSE (MPa) | MAE (MPa) | R² |
| --- | ---: | ---: | ---: |
| Boosted trees | 5.9110 | 4.4225 | 0.8373 |
| Momentum GD | 6.7754 | 5.1579 | 0.7858 |
| Adam 10 → LM 5 | 6.8422 | 5.1060 | 0.7814 |
| Adam | 6.9447 | 5.2435 | 0.7750 |
| L-BFGS | 6.9497 | 5.2937 | 0.7743 |
| LM 5 | 7.1461 | 5.3933 | 0.7617 |
| Ridge | 7.7069 | 5.8035 | 0.7234 |
| Training mean | 14.6857 | 11.5044 | −0.0044 |

The hybrid reached the validation target in 12 of 15 timing runs, versus 9 for LM. The median paired reduction in time to target was 21.8%, with a descriptive fold-resampling range of −15.8% to +98.4%. Misses incur a two-second penalty. With just five overlapping folds and three timing repeats each, the spread makes a speedup claim unreliable.

Resampling 63 test groups while fixing the starts gave a 95% range of −0.590 to −0.021 MPa for hybrid minus LM. Resampling the starts as well widened it to −0.781 to +0.158 MPa. The second calculation explains why the project stops short of declaring a winner between these two neural methods.

## Power plant output

[Development timings](plant-development.csv) · [Held-out scores](plant-summary.csv) · [Individual fits](plant-starts.csv) · [Switch decisions](plant-switches.csv) · [Paired differences](plant-contrasts.csv)

The [transfer experiment](../PLANT.md) tests the switch policy on a different regression problem. It uses fixed settings and one shuffled data split. The methods below were evaluated on the same 1,906 rows.

| Method | Test RMSE (MW) | Median development time to target (ms) | Median development full fit (ms) |
| --- | ---: | ---: | ---: |
| Boosted trees | 3.35868 | — | — |
| LM 20 | 3.98005 | 71.7 | 501.8 |
| Adam 100 → LM 5 | 4.14047 | 322.2 | 436.6 |
| Adaptive switch → LM 5 | 4.14099 | 342.7 | 433.0 |
| Adam 50 → LM 5 | 4.15797 | 236.9 | 306.5 |
| Adam 10 → LM 5 | 4.17777 | 117.9 | 154.1 |
| LM 5 | 4.19196 | 86.0 | 128.8 |
| L-BFGS 35 | 4.21761 | 53.4 | 109.9 |
| Adam 100 | 4.32421 | 2000.0 | 328.8 |
| Ridge | 4.55735 | — | — |

The time target is 95% of each fold’s Ridge RMSE. Adam 100 missed it in 9 of 15 measurements, so the median includes the two-second penalty. Time to target can exceed actual fit time. The two LM variants begin with the same updates, illustrating why small timing differences need caution.

The trigger first fired at step 80 for seed 8305, at step 100 for seed 8304 and never for the other eight starts. Switching at the 100-step cap is identical to the fixed control. The sole earlier handoff increased RMSE by 0.00523 MW for that start. Averaged over all ten starts, adaptive minus fixed was +0.00052 MW. This offers little reason to add the trigger.

A test row can be shared across many fitted models. Prediction counts describe the verification work, while the holdout sizes describe the amount of evaluation data. Re-run the [two benchmark modules](../README.md#quick-start) to reconstruct predictions and scores from the saved weights in each run.
