"""Small dense solvers for scalar half-MSE regression.

The direction is an increment (theta + step). We evaluate a trial on a
separate network, so no rejected weights reach the caller, even on exceptions.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from core.losses import MSELoss


def _validate(net, X, y):
    if (not isinstance(net.loss_fn, MSELoss) or net.layer_sizes[-1] != 1
            or X.ndim != 2 or len(X) == 0 or X.shape[1] != net.layer_sizes[0]
            or y.shape != (len(X), 1)):
        raise ValueError("Expected nonempty scalar regression with column targets")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise FloatingPointError("Nonfinite training data")


def output_jacobian(net, X):
    """One row per scalar prediction. Match get_flat_params in row-major order."""
    n, p = len(X), net.num_params()
    if not n or net.layer_sizes[-1] != 1:
        raise ValueError("Jacobian requires nonempty input and one output")
    if p > 2000 or n * p > 8_000_000:
        raise ValueError("Dense Jacobian exceeds the experiment's size limit")
    pred = net.forward(X)
    adjoint = np.ones_like(pred)
    J = np.empty((n, p))
    end = p
    for i in reversed(range(len(net.layers))):
        W = net.layers[i]["W"]
        mid = end - W.shape[1]
        start = mid - W.size
        J[:, mid:end] = adjoint
        prev = net.cache["A"][i]
        J[:, start:mid] = (prev[:, :, None] * adjoint[:, None, :]).reshape(n, -1)
        if i:
            adjoint = (adjoint @ W.T) * net.activation.backward(net.cache["Z"][i-1])
        end = start
    return pred, J


def _blocked_lm(net, X, y, block_rows):
    """Accumulate full-batch normal equations without storing every Jacobian row."""
    n, p = len(X), net.num_params()
    g = np.zeros(p)
    B = np.zeros((p, p))
    sse = 0.
    for start in range(0, n, block_rows):
        sl = slice(start, start+block_rows)
        pred, J = output_jacobian(net, X[sl])
        r = (pred - y[sl]).ravel()
        sse += r @ r
        g += J.T @ r
        B += J.T @ J
        del J
    # Normalize once. Averaging per-block means would overweight the last short block.
    g /= n
    B /= n
    return .5*sse/n, g, B


def _check_block_rows(kind, block_rows):
    if block_rows is not None and (
            kind != "lm" or type(block_rows) is not int or block_rows < 1):
        raise ValueError("block_rows must be a positive integer for LM only")


def quadratic(net, X, y, kind, *, block_rows=None):
    """Return loss, gradient and unshifted Hessian or Gauss-Newton matrix."""
    _validate(net, X, y)
    _check_block_rows(kind, block_rows)
    if net.num_params() > 2000:
        raise ValueError("Dense curvature limited to 2000 parameters")
    if kind == "newton":
        loss = net.backward(X, y)
        g = net.get_flat_grads()
        B = net.compute_hessian(X, y)
    elif kind == "lm" and block_rows is not None:
        loss, g, B = _blocked_lm(net, X, y, block_rows)
    elif kind == "lm":
        pred, J = output_jacobian(net, X)
        r = (pred - y).ravel()
        loss = net.loss_fn.forward(pred, y)
        g = J.T @ r / len(X)
        B = J.T @ J / len(X)
    else:
        raise ValueError("Unknown curvature")
    if not (np.isfinite(loss) and np.isfinite(g).all() and np.isfinite(B).all()):
        raise FloatingPointError("Nonfinite quadratic model")
    return float(loss), g, B


def direction(B, g, mu):
    """A positive-definite factorization is required before making a proposal."""
    A = B.copy()
    A.flat[::len(g)+1] += mu
    step = cho_solve(cho_factor(A, check_finite=True), -g)
    residual = np.linalg.norm(A @ step + g) / max(np.linalg.norm(g), 1e-300)
    return step, float(residual)


@dataclass(frozen=True)
class Trial:
    mu: float
    outcome: str
    residual: float | None = None
    predicted: float | None = None
    actual: float | None = None
    rho: float | None = None


def propose(probe, X, y, theta, loss, g, B, mu, adaptive):
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            step, residual = direction(B, g, mu)
            if not (np.isfinite(step).all() and np.isfinite(residual)):
                raise FloatingPointError
            if residual > 1e-6:
                return Trial(mu, "residual", residual)
            slope = float(g @ step)
            predicted = -slope - 0.5 * float(step @ (B @ step))
            if not np.isfinite([slope, predicted]).all():
                raise FloatingPointError
            if slope >= 0 or predicted <= 0:
                return Trial(mu, "invalid_model", residual, predicted)
            candidate = theta + step
            if not np.isfinite(candidate).all():
                raise FloatingPointError
            probe.set_flat_params(candidate)
            actual = float(loss - probe.loss_fn.forward(probe.predict(X), y))
            rho = actual / predicted
            if not np.isfinite([actual, rho]).all():
                raise FloatingPointError
    except np.linalg.LinAlgError:
        return Trial(mu, "factorization")
    except (FloatingPointError, OverflowError):
        return Trial(mu, "nonfinite")
    # Fixed-shift control intentionally allows finite uphill proposals.
    outcome = "accepted" if not adaptive or (actual > 0 and rho > 1e-4) else "poor_gain"
    return Trial(mu, outcome, residual, predicted, actual, rho)


class AdaptiveStep:
    """One curvature build, at most five retries. Reuse the model on rejection."""

    def __init__(self, kind, mu, *, adaptive=True, retries=5, block_rows=None):
        _check_block_rows(kind, block_rows)
        self.block_rows = block_rows
        if (kind not in ("lm", "newton") or not 1e-10 <= mu <= 1e8
                or not isinstance(retries, int) or not 0 <= retries <= 5):
            raise ValueError("Invalid curvature, damping or retry limit")
        self.kind, self.mu, self.adaptive = kind, float(mu), adaptive
        self.retries = retries if adaptive else 0
        self.trials = []

    def step(self, net, X, y):
        self.trials = []
        theta = net.get_flat_params()
        # The probe owns all forward/backward caches and trial arrays.
        probe = net.copy()
        loss, g, B = quadratic(probe, X, y, self.kind, block_rows=self.block_rows)
        if np.linalg.norm(g, np.inf) <= 1e-9:
            return False
        for _ in range(1 + self.retries):
            trial = propose(probe, X, y, theta, loss, g, B, self.mu, self.adaptive)
            self.trials.append(trial)
            if trial.outcome == "accepted":
                net.set_flat_params(probe.get_flat_params())
                if self.adaptive:
                    if trial.rho > .75:
                        self.mu = max(1e-10, self.mu / 2)
                    elif trial.rho < .25:
                        self.mu = min(1e8, self.mu * 4)
                return True
            if self.mu >= 1e8 or not self.adaptive:
                break
            self.mu = min(1e8, self.mu * 4)
        raise ArithmeticError(f"No acceptable step after {len(self.trials)} attempts")
