"""Frozen candidate grids and training procedures for the concrete experiment."""
from dataclasses import asdict
from time import perf_counter

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from core import NeuralNetwork
from experiments.stability import lbfgs
from solvers import get_solver
from solvers.adam import Adam
from solvers.adaptive import AdaptiveStep

# Six candidate configurations per fitted family, selected at final iterates.
GRID = {
    "mean": [{}],
    "ridge": [dict(alpha=a) for a in (.01, .1, 1, 10, 100, 1000)],
    "trees": [dict(max_leaf_nodes=k, max_iter=n) for k in (7, 15, 31) for n in (100, 250)],
    "gd": [dict(lr=a, steps=n) for a in (.003, .01, .03) for n in (150, 500)],
    "adam": [dict(lr=a, steps=n) for a in (.003, .01, .03) for n in (100, 300)],
    "lbfgs": [dict(steps=n) for n in (10, 20, 35, 60, 100, 200)],
    "lm": [dict(mu=a, steps=n) for a in (.01, .1) for n in (5, 10, 20)],
    "hybrid": [dict(warm=w, mu=.01, steps=n) for w in (10, 50) for n in (5, 10, 20)],
}
SINGLES = ("gd", "adam", "lbfgs", "lm")
NN = SINGLES + ("hybrid",)
LIMIT = 2.0


def initialize(seed):
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        return NeuralNetwork([8, 16, 8, 1], activation="tanh", initializer="xavier", loss="mse")
    finally:
        np.random.set_state(state)


def scores(y, pred):
    if pred.shape != y.shape or y.ndim != 1 or not np.isfinite(pred).all():
        raise ValueError("Expected finite predictions aligned with labels")
    delta = pred - y
    return dict(rmse=float(np.sqrt(np.mean(delta**2))), mae=float(np.mean(np.abs(delta))),
                r2=float(1 - delta @ delta / np.sum((y - y.mean())**2)))


def fit(method, cfg, seed, train, valid=None, scale=1., cap=LIMIT, *, factory=initialize):
    """The validation callback only observes the fit. It cannot choose a step."""
    X, y = train
    trace, trials = [], []
    overhead = 0.
    start = perf_counter()

    def record(phase):
        nonlocal overhead
        t = perf_counter()
        error = None
        if valid is not None:
            V, v = valid
            delta = model.predict(V).reshape(-1) - v.ravel()
            error = float(np.sqrt(np.mean(delta**2)) * scale)
            if not np.isfinite(error):
                raise FloatingPointError("Invalid validation prediction")
        now = perf_counter()
        overhead += now - t
        if now - start > cap:
            raise TimeoutError("Wall-clock cap")
        trace.append(dict(phase=phase, rmse=error, seconds=now-start))

    log = dict(trace=trace, trials=trials, status="complete")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            if method in ("ridge", "trees", "mean"):
                if method == "trees":
                    model = HistGradientBoostingRegressor(**cfg, learning_rate=.08,
                        min_samples_leaf=10, l2_regularization=1., early_stopping=False, random_state=77)
                elif method == "ridge":
                    model = Ridge(**cfg)
                else:
                    model = DummyRegressor()
                model.fit(X, y.ravel())
                record(method)
            else:
                model = factory(seed)
                if method in ("hybrid", "adam_lbfgs"):
                    adam = Adam(.01)
                    for _ in range(cfg["warm"]):
                        adam.step(model, X, y)
                        record("adam")
                if method in ("lbfgs", "adam_lbfgs"):
                    log.update(lbfgs(model, train, record, cfg["steps"], 10))
                elif method in ("lm", "hybrid"):
                    solver = AdaptiveStep("lm", cfg["mu"])
                    for _ in range(cfg["steps"]):
                        try:
                            moved = solver.step(model, X, y)
                        finally:
                            trials.extend(dict(step=len(trace)+1, **asdict(t)) for t in solver.trials)
                        if not moved:
                            log["stop"] = "gradient"
                            break
                        record("lm")
                elif method in ("adam", "gd"):
                    opt = Adam(cfg["lr"]) if method == "adam" else get_solver(
                        "gd", lr=cfg["lr"], momentum=.9)
                    for _ in range(cfg["steps"]):
                        opt.step(model, X, y)
                        record(method)
                else:
                    raise ValueError("Unknown method")
        if not trace:
            raise ArithmeticError("No updates")
    except (ArithmeticError, TimeoutError, np.linalg.LinAlgError) as exc:
        log.update(status="timeout" if isinstance(exc, TimeoutError) else "failed", error=str(exc))
        model = None
    elapsed = perf_counter() - start
    log.update(seconds=elapsed, fit_s=elapsed-overhead)
    return model, log
