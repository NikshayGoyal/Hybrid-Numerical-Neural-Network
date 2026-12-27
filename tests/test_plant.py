"""Checks for the power plant transfer experiment."""
import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from experiments import plant
from experiments.plant_replay import check_switch
from experiments.plant_verify import check_trace


def test_data_integrity(tmp_path):
    X, y, ids, groups, dev, test = plant.load()
    assert (len(X), len(dev), len(test)) == (9527, 7621, 1906)
    assert np.unique(np.column_stack([X,y]), axis=0).shape == (9527,5)
    assert np.all(np.diff(ids) > 0)
    assert set(groups[dev]).isdisjoint(groups[test])
    assert set(dev) | set(test) == set(range(len(X)))
    path = tmp_path / "edited.csv"
    path.write_bytes(plant.DATA.read_bytes()+b"\n")
    with pytest.raises(ValueError, match="Unexpected plant CSV"):
        plant.load(path)


def test_training_only_scaling():
    (x,y), z, sy = plant.prepare(np.array([[2.,1.],[4.,5.]]),
                                  np.array([3.,7.]), np.array([[8.,13.]]))
    np.testing.assert_allclose(x.mean(0), 0.)
    np.testing.assert_allclose(z, [[5.,5.]])
    np.testing.assert_allclose(sy.inverse_transform(y), [[3.],[7.]])


@pytest.mark.parametrize("losses,expected", [
    ([2,2],False), ([100.,99.,99.],False), ([100.,99.5,90.],False),
    ([100.,99.5,99.],True), ([0.,0.,0.],True), ([1.,2.,3.],True)])
def test_switch_windows(losses, expected):
    assert plant.plateau(losses) == expected


def test_invalid_window():
    with pytest.raises(FloatingPointError):
        plant.plateau([2.,1.,np.nan])


def test_switch_audit():
    log = dict(windows=[1.,1.,1.], adam_steps=30, switch="plateau")
    check_switch(log)
    with pytest.raises(ValueError):
        check_switch(dict(log, windows=[1.]*4, adam_steps=40))
    with pytest.raises(ValueError):
        check_switch(dict(log, switch="cap"))


@pytest.fixture
def small():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(52,4))
    with threadpool_limits(limits=1):
        yield plant.prepare(x[:40], x[:40,0]**2+x[:40,1], x[40:])


@pytest.mark.parametrize("trigger,step", [(True,30), (False,100)])
def test_handoff_matches_identical_fixed_budget(small, monkeypatch, trigger, step):
    data, _, _ = small
    monkeypatch.setattr(plant, "plateau", lambda a: trigger and len(a)>=3)
    monkeypatch.setitem(plant.POLICIES, "matched", (step,5))
    adaptive, log = plant.train("adaptive", 17, data)
    fixed, _ = plant.train("matched", 17, data)
    assert log["adam_steps"] == step and log["lm_steps"] == 5
    assert log["switch"] == ("plateau" if trigger else "cap")
    np.testing.assert_array_equal(adaptive.get_flat_params(), fixed.get_flat_params())


def test_no_monitor_leakage(small):
    data, U, sy = small
    a, log = plant.train("adaptive", 51, data, (U, np.zeros(len(U)), sy))
    b, ctrl = plant.train("adaptive", 51, data, (U, np.ones(len(U))*99, sy))
    assert log["trace"][-1]["rmse"] != ctrl["trace"][-1]["rmse"]
    assert log["windows"] == ctrl["windows"]
    np.testing.assert_array_equal(a.get_flat_params(), b.get_flat_params())
    with pytest.raises(ValueError, match="monitoring"):
        check_trace(log, "adaptive")


def test_deadline_and_failure():
    log = dict(status="complete", adam_steps=1, lm_steps=0, total_s=3., train_s=2.8,
               trace=[dict(rmse=2., seconds=.5), dict(rmse=1., seconds=3.)])
    assert plant.summarize(log,2.)["capped_s"] == .5
    assert plant.summarize(log,1.)["capped_s"] == plant.CAP
    assert plant.summarize(log,1.)["hit"] == 0
    assert plant.summarize(dict(log,status="failed"),2.)["hit"] == 0


def test_paired_resampling():
    from experiments.plant_replay import contrasts
    a = np.array([[0.,2.,1.],[3.,4.,-1.]])
    p = {m:a for m in ["adaptive","fixed100","fixed10","lm5","lm20"]}
    p["lm20"] = a*0
    rows = contrasts(p,np.zeros(3),draws=143)
    assert rows[0]["difference_mw"] == rows[0]["low_mw"] == rows[0]["high_mw"] == 0.
    assert rows[2]["difference_mw"] > 0.
    assert rows == contrasts(p,np.zeros(3),draws=143)


def test_corrupted_comparison_rejected():
    from experiments.plant_replay import contrasts
    from experiments.plant_verify import check_contrasts
    a = np.array([[0.,1.], [2.,3.]])
    y = np.ones(2)
    predictions = {m:a for m in ["adaptive","fixed100","fixed10","lm5","lm20"]}
    rows = contrasts(predictions, y)
    check_contrasts(rows, predictions, y)
    rows[0]["low_mw"] -= 1
    with pytest.raises(AssertionError):
        check_contrasts(rows, predictions, y)
    with pytest.raises(ValueError, match="Missing paired comparisons"):
        check_contrasts(rows[:-1], predictions, y)
