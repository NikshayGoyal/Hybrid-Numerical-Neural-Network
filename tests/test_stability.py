"""Independent calculus, rollback, solver and protocol checks."""
import copy
from unittest.mock import patch

import numpy as np
import pytest
from scipy.linalg import lstsq

from core import NeuralNetwork
from experiments import stability as study
from experiments.check_stability import check_method
from solvers.adam import Adam
from solvers import adaptive


@pytest.fixture
def fixture():
    state = np.random.get_state()
    try:
        np.random.seed(7)
        model = NeuralNetwork([2, 4, 3, 1], activation="tanh")
    finally:
        np.random.set_state(state)
    X = np.random.default_rng(54).normal(size=(18, 2))
    return model, X, np.sin(X[:, :1])


def test_jacobian_matches_all_columns_and_gradient(fixture):
    model, X, y = fixture
    theta = model.get_flat_params()
    pred, J = adaptive.output_jacobian(model, X)
    model.backward(X, y)
    np.testing.assert_allclose(J.T @ (pred-y).ravel() / len(X),
                               model.get_flat_grads(), atol=1e-12, rtol=0)
    for i, e in enumerate(np.eye(len(theta))):
        model.set_flat_params(theta + 1e-5*e)
        plus = model.predict(X)
        model.set_flat_params(theta - 1e-5*e)
        minus = model.predict(X)
        np.testing.assert_allclose((plus-minus).ravel()/2e-5, J[:, i], atol=1e-7, rtol=0)


def test_lm_matches_augmented_qr_with_duplicate_features(fixture):
    net, X, y = fixture
    X[:, 1] = X[:, 0]
    pred, J = adaptive.output_jacobian(net, X)
    mu = 1e-5
    _, g, B = adaptive.quadratic(net, X, y, "lm")
    step, res = adaptive.direction(B, g, mu)
    M = np.vstack((J, np.sqrt(mu*len(X))*np.eye(len(g))))
    rhs = np.r_[(y-pred).ravel(), np.zeros_like(g)]
    ref = lstsq(M, rhs, lapack_driver="gelsy")[0]
    assert res < 1e-9
    np.testing.assert_allclose(step, ref, atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize("kind", ["lm", "newton"])
def test_accepted_step_decreases_loss(fixture, kind):
    model, X, y = fixture
    solver = adaptive.AdaptiveStep(kind, .1)
    for _ in range(5):
        before = model.loss_fn.forward(model.predict(X), y)
        assert solver.step(model, X, y)
        after = model.loss_fn.forward(model.predict(X), y)
        assert after < before
        assert solver.trials[-1].rho > 1e-4
        assert solver.trials[-1].actual == pytest.approx(before-after)


def test_retry_reuses_quadratic_and_changes_damping(fixture):
    model, X, y = fixture
    original = adaptive.direction
    calls = []

    def fail_first(B, g, mu):
        calls.append(mu)
        if len(calls) == 1:
            raise np.linalg.LinAlgError("singular")
        return original(B, g, mu)

    solver = adaptive.AdaptiveStep("lm", .01)
    with patch.object(adaptive, "direction", side_effect=fail_first), \
            patch.object(adaptive, "quadratic", wraps=adaptive.quadratic) as builder:
        assert solver.step(model, X, y)
        assert builder.call_count == 1
    assert calls[:2] == [.01, .04]
    assert solver.trials[0].outcome == "factorization"


@pytest.mark.parametrize("force,reason", [(1e10, "poor_gain"), (np.inf, "nonfinite")])
def test_rollback_on_repeated_bad_trial(fixture, force, reason):
    model, X, y = fixture
    model.backward(X, y)
    cache, grads, theta = model.cache, model.grads, model.get_flat_params()
    solver = adaptive.AdaptiveStep("lm", .01)
    with patch.object(NeuralNetwork, "predict", return_value=np.full_like(y, force)):
        with pytest.raises(ArithmeticError, match="6 attempts"):
            solver.step(model, X, y)
    assert [t.outcome for t in solver.trials] == [reason] * 6
    assert model.cache is cache and model.grads is grads
    np.testing.assert_array_equal(model.get_flat_params(), theta)


def test_exception_cannot_leak_trial_state(fixture):
    model, X, y = fixture
    theta = model.get_flat_params()
    with patch.object(NeuralNetwork, "predict", side_effect=RuntimeError("probe")):
        with pytest.raises(RuntimeError, match="probe"):
            adaptive.AdaptiveStep("lm", .01).step(model, X, y)
    np.testing.assert_array_equal(model.get_flat_params(), theta)


def test_residual_blocks_invalid_direction(fixture):
    model, X, y = fixture
    solver = adaptive.AdaptiveStep("lm", .01, retries=0)
    with patch.object(adaptive, "direction", return_value=(np.zeros(model.num_params()), .9)):
        with pytest.raises(ArithmeticError):
            solver.step(model, X, y)
    assert solver.trials[0].outcome == "residual"


def test_zero_gradient_and_shape_checks(fixture):
    model, X, y = fixture
    solver = adaptive.AdaptiveStep("lm", .01)
    assert not solver.step(model, X, model.predict(X))
    assert not solver.trials
    with pytest.raises(ValueError):
        solver.step(model, X, y.ravel())
    with pytest.raises(FloatingPointError):
        solver.step(model, X, y * np.nan)
    with pytest.raises(ValueError):
        adaptive.AdaptiveStep("lm", -1)


def test_adam_first_step_and_fresh_state(fixture):
    model, X, y = fixture
    twin = model.copy()
    model.backward(X, y)
    g = model.get_flat_grads()
    expected = model.get_flat_params() - .01*g / (np.abs(g)+1e-8)
    for net in (model, twin):
        Adam().step(net, X, y)
        np.testing.assert_allclose(net.get_flat_params(), expected, atol=1e-14, rtol=0)


def test_hybrid_switch_and_tamper_detection(fixture):
    model, X, y = fixture
    train, val = (X[:12], y[:12]), (X[12:], y[12:])
    spec = dict(study.protocol()["adam10_lm"], epochs=4)
    result, weights = study.run_method("adam10_lm", spec, model.copy(), train, val)
    assert result["status"] == "complete"
    assert [r["phase"] for r in result["rows"]] == ["initial"] + ["adam"]*10 + ["lm"]*4

    def verify(r):
        return check_method(model, train, val, spec, r, weights, "adam10_lm", 7, .95)

    assert verify(result)["post_warm_increases"] == 0
    for field in ("r2", "loss", "seconds"):
        bad = copy.deepcopy(result)
        bad["rows"][1][field] += 125
        with pytest.raises(ValueError):
            verify(bad)
    bad = copy.deepcopy(result)
    bad["trials"][-1]["rho"] += 10
    with pytest.raises(ValueError):
        verify(bad)
    weights[-1, -1] += 10
    with pytest.raises(ValueError):
        verify(result)


def test_logged_failure_is_excluded_from_endpoint(fixture):
    model, X, y = fixture
    spec = study.protocol()["lm"]
    with patch.object(adaptive, "direction", side_effect=np.linalg.LinAlgError()):
        result, w = study.run_method("lm", spec, model.copy(), (X, y), (X, y))
    row = check_method(model, (X, y), (X, y), spec, result, w, "lm", 3, .95)
    assert row["status"] == "failed" and row["rejected"] == 6
    assert row["updates"] == 0 and row["final_r2"] == ""


def test_no_scoring_data_in_input_for_fit():
    from utils.data_loader import regression_splits
    parts, ids = regression_splits(seed=2026, **study.DATA_CONFIG)
    parts["test"] = object()  # The fitter must never unpack this item.
    with patch.object(study, "regression_splits", return_value=(parts, ids)):
        base, train, val, got = study.problem(2026)
    assert got == ids and train is parts["train"] and val is parts["validation"]
    assert base.num_params() == 177


def test_lbfgs_checkpoint_count_and_objective_calls(fixture):
    net, X, y = fixture
    result, states = study.run_method("lbfgs", dict(epochs=6, maxcor=10),
                                      net, (X, y), (X, y))
    assert result["status"] == "complete"
    assert 2 <= len(states) <= 7 and result["evaluations"] >= len(states)
    np.testing.assert_array_equal(states[-1], net.get_flat_params())


def test_clock_cutoff_uses_last_observation_and_penalizes_misses():
    from experiments.compare_cost import observe
    rows = [dict(seconds=.001, r2=.1), dict(seconds=.01, r2=.96),
            dict(seconds=.02, r2=.94), dict(seconds=.03, r2=.99)]
    log = dict(rows=rows, status="complete")
    observed = observe(log, .02)
    assert observed == dict(steps_at_cap=2, r2_at_cap=.94, hit_by_cap=1, capped_seconds=.01)
    assert observe(log, .005)["capped_seconds"] == .005
    assert observe(log, .0001)["r2_at_cap"] == ""
    assert observe(dict(log, status="failed"), .02)["hit_by_cap"] == 0


def test_hybrid_first_ten_adam_updates_are_identical(fixture):
    net, X, y = fixture
    _, warm = study.run_method("adam10_lm", study.protocol()["adam10_lm"],
                                net.copy(), (X, y), (X, y))
    _, baseline = study.run_method("adam", dict(epochs=10, lr=.01),
                                    net.copy(), (X, y), (X, y))
    np.testing.assert_array_equal(warm[:11], baseline)


@pytest.mark.parametrize("rows", [1, 5, 18, 30])
def test_blocked_lm_matches_dense_and_augmented_lstsq(fixture, rows):
    net, X, y = fixture
    X[:, 1] = X[:, 0]
    pred, J = adaptive.output_jacobian(net, X)
    dense = adaptive.quadratic(net, X, y, "lm")
    blocked = adaptive.quadratic(net, X, y, "lm", block_rows=rows)
    for actual, ref in zip(blocked, dense):
        np.testing.assert_allclose(actual, ref, rtol=1e-12, atol=1e-12)
    mu = .01
    rhs = np.r_[(y-pred).ravel(), np.zeros(J.shape[1])]
    design = np.vstack((J, np.sqrt(mu*len(X))*np.eye(J.shape[1])))
    ref = lstsq(design, rhs, lapack_driver="gelsy")[0]
    step, _ = adaptive.direction(blocked[2], blocked[1], mu)
    np.testing.assert_allclose(step, ref, rtol=1e-9, atol=1e-10)
    other = net.copy()
    assert adaptive.AdaptiveStep("lm", mu).step(net, X, y)
    assert adaptive.AdaptiveStep("lm", mu, block_rows=rows).step(other, X, y)
    np.testing.assert_allclose(net.get_flat_params(), other.get_flat_params(), atol=1e-10)


@pytest.mark.parametrize("kind,rows", [("newton", 1), ("lm", 0), ("lm", 2.5), ("lm", True)])
def test_invalid_lm_block_size(kind, rows):
    with pytest.raises(ValueError, match="block_rows"):
        adaptive.AdaptiveStep(kind, .01, block_rows=rows)
