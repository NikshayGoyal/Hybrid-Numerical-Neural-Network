"""Regression checks for proof of configuration, logs and benchmark claims."""
from copy import deepcopy
import json

import pytest

from experiments.ablation import observe, summarize
from experiments.check_stability import check_fit_trace
from experiments.concrete_check import verify
from experiments.concrete_final import REFERENCE
from experiments.plant_verify import check_trace
from experiments.reference import check_table


def test_concrete_valid_but_unselected_configuration(tmp_path):
    bad = deepcopy(REFERENCE)
    bad["selected"]["hybrid"] = 5
    (tmp_path/"lock.json").write_text(json.dumps(bad))
    (tmp_path/"predictions.csv").write_text("sheet_row\n")
    with pytest.raises(ValueError, match="selected configuration"):
        verify(tmp_path)


def test_failed_and_inconsistent_refits_rejected():
    row = dict(phase="adam", seconds=1., rmse=None)
    data = dict(trace=[row], seconds=2., fit_s=1., status="complete", trials=[])
    cfg = dict(warm=0, steps=1, kind="adam")
    check_fit_trace(data, **cfg)
    for patch in (dict(status="failed"), dict(fit_s=-1.), dict(trace=[row,row]),
                  dict(trace=[dict(row, seconds=3.)])):
        with pytest.raises(ValueError):
            check_fit_trace(dict(data,**patch), **cfg)


def test_missing_and_modified_lm_trials():
    trial = dict(mu=.01, outcome="accepted", residual=0., predicted=1., actual=1., rho=1.)
    log = dict(trace=[dict(phase="lm", seconds=i, rmse=None) for i in range(1,6)],
               status="complete", total_s=6., train_s=5., stop="budget", adam_steps=0, lm_steps=5,
               trials=[dict(trial,lm_step=i+1,mu=.01/(2**i)) for i in range(5)])
    check_trace(log,"lm5")
    for patch in ([], log["trials"][:-1], [dict(t,rho=0) for t in log["trials"]]):
        with pytest.raises(ValueError):
            check_trace(dict(log, trials=patch), "lm5")


def test_equal_time_uses_latest_before_deadline_even_if_error_rises():
    log = dict(seconds=.3, trials=[], trace=[
        dict(phase="adam", seconds=t, rmse=v) for t,v in ((.1,1.),(.2,2.),(.3,.1))])
    assert observe(log, 5., .05, 0)["budget_rmse"] == 5.
    assert observe(log, 5., .2, 0)["budget_rmse"] == 2.
    assert observe(log, 5., .5, 0)["budget_rmse"] == .1
    with pytest.raises(ValueError):
        summarize([])


def test_reference_rejects_drift_even_when_metrics_are_internally_consistent():
    ref = dict(method="baseline", fits="10", rmse="1.01", mae=".4", r2=".9")
    assert check_table([dict(ref, rmse="1.010001")], [ref], 4) == 3
    for rows in ([ref,ref], [dict(ref,r2=.89)], [dict(ref,method="x")], [dict(ref,fits="1")]):
        with pytest.raises(ValueError):
            check_table(rows, [ref], 4)


def test_published_development_table_recomputed_from_individual_fits():
    import numpy as np
    from experiments.concrete_timing import read_csv
    from experiments.reference import TABLES
    rows = read_csv(TABLES/"ablation-pairs.csv")
    for r in rows:
        for key in ("fold", "start", "n", "at_budget"):
            r[key] = int(r[key])
        for key in ("time_ms", "lm5_rmse", "end_rmse", "budget_rmse"):
            r[key] = float(r[key]) if r[key] else None
    for summary, expected in zip(summarize(rows), read_csv(TABLES/"ablation.csv"), strict=True):
        for k, value in summary.items():
            if isinstance(value, str):
                assert value == expected[k]
            else:
                np.testing.assert_allclose(value, float(expected[k]), rtol=1e-10)
    assert len({(r["task"],r["fold"],r["start"],r["seed"],r["start_rmse"],r["n"])
                for r in rows}) == 30


def test_error_diagnostics_use_individual_models():
    import numpy as np
    from experiments.errors import breakdown
    y = np.zeros(2)
    p = np.array([[1.,2.],[-1.,-2.]])
    groups = {"a": np.array([True, False]), "b": np.array([False, True])}
    overall, a, b = list(breakdown("example","pair",p,y,groups))
    assert overall["bias"] == 0 and overall["mae"] == 1.5
    assert overall["p90_abs"] == pytest.approx(1.9)
    assert a["rmse"] == 1 and b["rmse"] == 2
    with pytest.raises(ValueError):
        list(breakdown("example", "pair", p, y, {"a": groups["a"]}))
