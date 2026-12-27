"""Independent numerical references and explicit failure cases."""
from unittest.mock import patch

import numpy as np
import pytest

from core import NeuralNetwork
from solvers import get_solver
from solvers.linear import solve_system


def fixture():
    np.random.seed(379)
    net = NeuralNetwork([2, 3, 1], activation="tanh", initializer="xavier")
    rng = np.random.default_rng(410)
    return net, rng.normal(size=(11, 2)), rng.normal(size=(11, 1))


@pytest.mark.parametrize("loss,outputs", [("mse", 1), ("cross_entropy", 3)])
def test_all_gradient_coordinates(loss, outputs):
    _, X, y = fixture()
    net = NeuralNetwork([2, 3, outputs], activation="tanh", loss=loss)
    if outputs == 3:
        y = np.eye(3)[np.arange(len(X)) % 3]
    theta = net.get_flat_params()
    net.backward(X, y)
    grad = net.get_flat_grads()

    def objective(point):
        net.set_flat_params(point)
        return net.loss_fn.forward(net.predict(X), y)

    h = 1e-6
    numerical = [(objective(theta + h*u) - objective(theta - h*u)) / (2*h)
                 for u in np.eye(len(theta))]
    np.testing.assert_allclose(numerical, grad, atol=2e-8, rtol=1e-6)


def test_hessian_of_linear_regression_including_bias():
    _, X, y = fixture()
    net = NeuralNetwork([2, 1])
    design = np.column_stack([X, np.ones(len(X))])
    np.testing.assert_allclose(net.compute_hessian(X, y), design.T @ design / len(X),
                               rtol=1e-8, atol=1e-9)
    assert net.cache is None and net.grads is None


def test_hessian_quadratic_form_from_scalar_losses():
    net, X, y = fixture()
    theta = net.get_flat_params()
    H = net.compute_hessian(X, y)
    np.testing.assert_allclose(H, H.T)
    def value(point):
        net.set_flat_params(point)
        return .5 * np.mean((net.predict(X) - y)**2)
    for u in np.random.default_rng(6).normal(size=(6, len(theta))):
        u /= np.linalg.norm(u)
        h = 2e-4
        numeric = (value(theta+h*u) - 2*value(theta) + value(theta-h*u)) / h**2
        np.testing.assert_allclose(u @ H @ u, numeric, rtol=1e-5, atol=1e-7)


def test_hessian_uses_only_two_forward_calls_per_column_and_restores_state():
    net, X, y = fixture()
    net.backward(X, y)
    cache, grads, theta = net.cache, net.grads, net.get_flat_params()
    with patch.object(net, "forward", wraps=net.forward) as spy:
        net.compute_hessian(X, y)
        assert spy.call_count == 2*len(theta)
    assert net.grads is grads and net.cache is cache
    np.testing.assert_array_equal(net.get_flat_params(), theta)


def test_hessian_state_after_exception():
    net, X, y = fixture()
    net.backward(X, y)
    cache, grads, theta = net.cache, net.grads, net.get_flat_params()
    with patch.object(net, "get_flat_grads", side_effect=RuntimeError("probe failed")):
        with pytest.raises(RuntimeError, match="probe failed"):
            net.compute_hessian(X, y)
    assert net.cache is cache and net.grads is grads
    np.testing.assert_array_equal(net.get_flat_params(), theta)


@pytest.mark.parametrize("method", ["direct", "jacobi", "gauss_seidel"])
def test_linear_equation(method):
    A = np.array([[5., -1.], [-1., 3.]])
    b = np.array([3., 5.])
    d, report = solve_system(A, b, method, max_inner_iters=50, tolerance=1e-8)
    np.testing.assert_allclose(d, [1., 2.], atol=1e-7)
    assert report["residual_ok"]
    assert report["residual"] == pytest.approx(np.linalg.norm(A@d-b)/np.linalg.norm(b))


@pytest.mark.parametrize("method", ["jacobi", "gauss_seidel"])
def test_zero_diagonal_is_explicit(method):
    with pytest.raises(np.linalg.LinAlgError):
        solve_system([[0., 1.], [1., 3.]], [1., 2.], method)


def test_singular_and_nonfinite_are_explicit():
    with pytest.raises(np.linalg.LinAlgError):
        solve_system([[1., 1.], [1., 1.]], [1., 2.], "direct")
    with pytest.raises(FloatingPointError):
        solve_system([[np.nan]], [1.], "direct")


def test_positive_definiteness_does_not_ensure_jacobi_convergence():
    A = .2*np.eye(3) + .8*np.ones((3, 3))
    assert np.min(np.linalg.eigvalsh(A)) > 0
    _, log = solve_system(A, np.ones(3), "jacobi", max_inner_iters=10)
    assert log["inner_stop"] == "limit" and not log["residual_ok"]
    assert log["residual"] > 1


def test_negative_curvature_diagnostic():
    _, log = solve_system([[-1.]], [1.], "direct")
    assert log["residual_ok"] and log["grad_dot_direction"] < 0


@pytest.mark.parametrize("method", ["newton", "damped_newton", "jacobi", "gauss_seidel"])
def test_shifted_solvers_match_closed_form(method):
    net = NeuralNetwork([1, 1])
    net.set_flat_params(np.array([.5, 1.]))
    X = np.array([[-1.], [1.]])
    y = 2 * X
    opt = get_solver(method, regularization=1., lr=.5)
    # The design matrix has orthogonal columns, each with mean square 1.
    before = opt.step(net, X, y)
    assert before == pytest.approx(1.625)
    np.testing.assert_allclose(net.get_flat_params(), [.875, .75])
    assert opt.diagnostics["residual_ok"] and net.grads is None


@pytest.mark.parametrize("method", ["jacobi", "gauss_seidel"])
def test_large_model_does_not_change_solver_silently(method):
    net = NeuralNetwork([2000, 1])
    with pytest.raises(ValueError, match="Dense Hessian"):
        get_solver(method).step(net, np.zeros((1, 2000)), np.zeros((1, 1)))


def test_block_step_returns_preupdate_loss():
    net, X, y = fixture()
    before = .5 * np.mean((net.predict(X) - y)**2)
    reported = get_solver("block").step(net, X, y)
    assert reported == pytest.approx(before)
    assert net.cache is None and net.grads is None


def test_bad_residual_is_never_applied():
    net, X, y = fixture()
    theta = net.get_flat_params()
    solver = get_solver("jacobi", max_inner_iters=1, tolerance=1e-10)
    with pytest.raises(np.linalg.LinAlgError, match="residual tolerance"):
        solver.step(net, X, y)
    assert not solver.diagnostics["residual_ok"]
    np.testing.assert_array_equal(theta, net.get_flat_params())


def test_loading_weights_does_not_alias_callers_memory():
    net = NeuralNetwork([1, 1])
    external = np.array([1., 0.])
    net.set_flat_params(external)
    external[0] = 99.
    np.testing.assert_array_equal(net.get_flat_params(), [1., 0.])


def test_vector_column_metrics_and_mismatched_targets():
    from utils.metrics import compute_mse, compute_r2
    from core.losses import MSELoss
    column = np.arange(3.)[:, None]
    assert compute_mse(column, column.ravel()) == 0
    assert compute_r2(column.ravel(), column) == 1
    with pytest.raises(ValueError):
        compute_mse(column, column[:1])
    with pytest.raises(ValueError):
        compute_r2(column, np.full(3, np.inf))
    for f in (MSELoss().forward, MSELoss().backward, NeuralNetwork([1, 1]).backward):
        with pytest.raises(ValueError):
            f(column, column.ravel())
