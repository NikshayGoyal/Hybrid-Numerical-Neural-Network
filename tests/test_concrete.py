"""Leakage, optimizer, metric, and failure-path checks. No benchmark test scoring."""

import numpy as np
import pytest
from scipy.spatial import cKDTree
from sklearn.metrics import root_mean_squared_error

from experiments.concrete import choose, fold_data
from experiments.concrete_check import paired_sensitivity
from experiments.concrete_final import REFERENCE, rmse_interval
from experiments.concrete_models import GRID, NN, fit, initialize, scores
from experiments.concrete_timing import observe
from utils.concrete import CSV, Preprocess, groups_for, load_data, partition, transformed


def test_source_and_duplicate_policy():
    X, y, groups, ids = load_data()
    assert X.shape == (1005, 8) and len(y) == 1005 and len(set(groups)) == 315
    assert len(np.unique(X[:, :7], axis=0)) == 428
    assert len(np.unique(X, axis=0)) == 996
    assert len(np.unique(np.column_stack((X, y)), axis=0)) == 1005
    assert np.all(np.diff(ids) > 0)


def test_tampered_input_refused(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_bytes(CSV.read_bytes()+b"0")
    with pytest.raises(ValueError, match="change"):
        load_data(p)


def test_groups_ignore_age_and_use_transitive_closure():
    X = np.zeros((5, 8))
    X[:, 0] = [0., 0., .9, 1.8, 3.1]
    X[:, 7] = [3, 28, 30, 90, 365]
    np.testing.assert_array_equal(groups_for(X), [0, 0, 0, 0, 1])


def test_strict_holdout_and_inner_fold_separation():
    X, _, g, _ = load_data()
    d, h, folds = partition(g)
    assert (len(d), len(h), len(set(g[h]))) == (809, 196, 63)
    for a, b in [(d,h)] + [(d[t],d[v]) for t,v in folds]:
        assert not (set(g[a]) & set(g[b]))
        distance, _ = cKDTree(X[a, :7]).query(X[b, :7], p=np.inf)
        assert distance.min() > 1
    assert sorted(np.concatenate([v for _,v in folds])) == list(range(len(d)))


def test_target_and_feature_scaling_never_fit_on_validation():
    X, y, g, _ = load_data()
    d, _, folds = partition(g)
    X, y = X[d], y[d]
    t, v = folds[0]
    s, a, b = fold_data(X, y, t, v)
    np.testing.assert_allclose(s.inverse(b[1]), y[v])
    X[v] += 1e6
    y[v] -= 1e6
    q, aa, _ = fold_data(X, y, t, v)
    for lhs, rhs in zip(a, aa):
        np.testing.assert_array_equal(lhs, rhs)
    np.testing.assert_array_equal(s.features.mean_, q.features.mean_)
    np.testing.assert_array_equal(s.targets.mean_, q.targets.mean_)


def test_xavier_seed_and_log_age():
    X = np.ones((5,8))
    X[:,7] = np.arange(1,6)
    out = transformed(X)
    np.testing.assert_allclose(out[:,7], np.log1p(X[:,7]))
    np.testing.assert_array_equal(out[:,:7], X[:,:7])
    net = initialize(432)
    assert net.num_params() == 289
    np.testing.assert_array_equal(net.get_flat_params(), initialize(432).get_flat_params())


@pytest.mark.parametrize("name", list(NN) + ["adam_lbfgs"])
def test_shared_start_and_validation_is_observational(name):
    rng = np.random.default_rng(215)
    X = rng.normal(size=(32,8))
    y = rng.normal(size=(32,1))
    cfg = dict(GRID[name][0], steps=3) if name in NN else dict(steps=3, warm=3)
    a, _ = fit(name, cfg, 88, (X,y), cap=np.inf)
    b, log = fit(name, cfg, 88, (X,y), (X, y+100), cap=np.inf)
    assert log["status"] == "complete"
    np.testing.assert_array_equal(a.get_flat_params(), b.get_flat_params())


def test_selection_uses_only_completed_candidates_and_pooled_rmse():
    rows = [dict(method=m, candidate=i, status="complete" if i else "failed",
                 rmse=float(i)) for m in GRID for i in range(2)]
    assert set(choose(rows)["selected"].values()) == {1}
    with pytest.raises(ValueError):
        choose([r for r in rows if r["method"] != "lm"])


def test_timeouts_are_penalized_and_misses_charged():
    X = np.ones((4, 8))
    _, failed = fit("adam", GRID["adam"][0], 989, (X, X[:, :1]), cap=0)
    assert failed["status"] == "timeout"
    for status, rmse in (("complete", 12), ("failed", 1), ("timeout", 1)):
        result = observe(dict(trace=[dict(rmse=rmse,seconds=.02)], status=status), 5)
        assert result == dict(hit=0, capped_s=2.0)


def test_cluster_intervals_preserve_equal_pairs():
    y = np.arange(6.)
    g = np.array([0, 0, 1, 2, 2, 2])
    p = np.array([y+1, y-2])
    assert rmse_interval(y, g, p, p, 80)["delta_ci"] == [0., 0.]
    assert paired_sensitivity(p, p, y, g, 80) == [0., 0.]
    np.testing.assert_allclose(scores(y,p[0])["rmse"], root_mean_squared_error(y,p[0]))


def test_changing_heldout_features_does_not_change_preprocess():
    X,y,g,_ = load_data()
    d,h,_ = partition(g)
    sc = Preprocess(X[d],y[d])
    initial = sc.x(X[d])
    X[h] = 100.
    np.testing.assert_array_equal(initial, sc.x(X[d]))
    assert REFERENCE["single"] == "lm" and len(REFERENCE["refit_seeds"]) == 10


def test_validate_concrete_lock():
    from experiments.concrete_check import check_lock
    check_lock(REFERENCE)
    for change in (dict(refit_seeds=[7430]*10), dict(single="trees"),
                   dict(selected=dict(REFERENCE["selected"], hybrid=-1))):
        with pytest.raises(ValueError, match="Invalid concrete selection"):
            check_lock(dict(REFERENCE, **change))
