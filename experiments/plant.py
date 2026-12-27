"""Fixed transfer study. Run with python -m experiments.plant --out runs/plant."""
import argparse
import hashlib
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from core import NeuralNetwork
from experiments.concrete import write_rows
from experiments.concrete_models import scores
from experiments.run_experiments import write_json
from experiments.stability import lbfgs
from solvers.adam import Adam
from solvers.adaptive import AdaptiveStep

DATA = Path(__file__).resolve().parents[1] / "utils" / "plant_data.csv"
DIGEST = "3c1fc11025f8424f8d95802d8b7086dffd3f73a552c6dcab3d973620986194b2"
POLICIES = {"lm5": (0, 5), "lm20": (0, 20), "fixed10": (10, 5),
            "fixed50": (50, 5), "fixed100": (100, 5), "adaptive": (100, 5),
            "adam100": (100, 0)}
NEURAL = [*POLICIES, "lbfgs35"]
CLASSICAL = ["ridge", "trees"]
CAP = 2.0  # Common time-to-target horizon, not a training timeout.
SEEDS = list(range(8300, 8310))


def load(path=DATA):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected plant CSV")
    a = np.loadtxt(raw.splitlines(), delimiter=",", skiprows=1)
    if a.shape != (9568, 5) or not np.isfinite(a).all():
        raise ValueError("Unexpected plant data")
    keep = np.sort(np.unique(a, axis=0, return_index=True)[1])
    X, y = a[keep, :4], a[keep, 4]
    groups = np.unique(X, axis=0, return_inverse=True)[1]
    d, t = next(GroupShuffleSplit(n_splits=1, random_state=2026,
                                   test_size=.2).split(X, groups=groups))
    if np.intersect1d(groups[d], groups[t]).size:
        raise ValueError("Overlapping feature tuples")
    return X, y, keep+2, groups, d, t


def prepare(X, y, other):
    sx = StandardScaler().fit(X)
    sy = StandardScaler().fit(y[:, None])
    return (sx.transform(X), sy.transform(y[:, None])), sx.transform(other), sy


def initialize(seed):
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        return NeuralNetwork([4, 16, 8, 1], activation="tanh", initializer="xavier")
    finally:
        np.random.set_state(state)


def plateau(losses):
    """At 30,40,... updates, check the last two 10-step training windows."""
    if len(losses) < 3:
        return False
    a, b, c = losses[-3:]
    if not np.isfinite([a, b, c]).all() or min(a, b, c) < 0:
        raise FloatingPointError("Invalid training window")
    return (a-b)/max(a, 1e-15) < .01 and (b-c)/max(b, 1e-15) < .01


def train(name, seed, data, monitor=None):
    """Only the train tuple can influence the optimizer. The monitor only records."""
    X, y = data
    checkpoints, windows, trials = [], [], []
    log = dict(status="complete", trace=checkpoints, windows=windows, trials=trials,
               adam_steps=0, lm_steps=0, stop="budget")
    overhead = 0.
    start = perf_counter()

    def record(phase):
        nonlocal overhead
        t0 = perf_counter()
        err = None
        if monitor is not None:
            U, truth, sy = monitor
            pred = sy.inverse_transform(net.predict(U)).ravel()
            err = float(np.sqrt(np.mean((pred-truth)**2)))
            if not np.isfinite(err):
                raise FloatingPointError("Nonfinite RMSE")
        now = perf_counter()
        overhead += now-t0
        checkpoints.append(dict(phase=phase, seconds=now-start, rmse=err))

    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            net = initialize(seed)
            if name == "lbfgs35":
                log.update(lbfgs(net, data, record, 35, 10))
            else:
                warm, steps = POLICIES[name]
                adam = Adam(.01)
                for step in range(1, warm+1):
                    adam.step(net, X, y)
                    log["adam_steps"] = step
                    triggered = False
                    if name == "adaptive" and step % 10 == 0:
                        windows.append(float(net.loss_fn.forward(net.predict(X), y)))
                        triggered = plateau(windows)
                    record("adam")
                    if triggered:
                        break
                if name == "adaptive":
                    log["switch"] = "plateau" if triggered else "cap"
                lm = AdaptiveStep("lm", .01)
                for k in range(steps):
                    try:
                        moved = lm.step(net, X, y)
                    finally:
                        trials.extend(dict(lm_step=k+1, **asdict(t)) for t in lm.trials)
                    if not moved:
                        log["stop"] = "gradient"
                        break
                    log["lm_steps"] += 1
                    record("lm")
            if not checkpoints or not np.isfinite(net.get_flat_params()).all():
                raise FloatingPointError("Invalid model")
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        log.update(status="failed", error=str(exc))
        net = None
    log["total_s"] = perf_counter()-start
    log["train_s"] = log["total_s"]-overhead
    return net, log


def predict_classical(name, data, U, sy):
    X, y = data
    if name == "trees":
        model = HistGradientBoostingRegressor(max_leaf_nodes=15, max_iter=250,
            learning_rate=.08, min_samples_leaf=10, l2_regularization=1.,
            early_stopping=False, random_state=77)
    elif name == "ridge":
        model = Ridge(alpha=1.)
    else:
        raise KeyError(name)
    out = model.fit(X, y.ravel()).predict(U)
    return sy.inverse_transform(out[:, None]).ravel()


def summarize(log, goal):
    ok = log["status"] == "complete"
    hit = next((r["seconds"] for r in log["trace"] if r["rmse"] <= goal), None)
    success = ok and hit is not None and hit <= CAP
    return dict(status=log["status"], adam_steps=log["adam_steps"], lm_steps=log["lm_steps"],
                switch=log.get("switch",""), total_s=log["total_s"], train_s=log["train_s"],
                goal=goal, hit=int(success), capped_s=hit if success else CAP,
                final_rmse=log["trace"][-1]["rmse"] if ok else "")


def development(out, X, y, ids, groups):
    """Five folds, three timing repeats per paired start, fixed settings."""
    logs = out / "logs"
    logs.mkdir()
    rng = np.random.default_rng(501)
    stats, folds = [], np.full(len(X), -1)
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=5601)
    for f, (a,b) in enumerate(splitter.split(X, groups=groups)):
        if np.intersect1d(groups[a], groups[b]).size:
            raise ValueError("Fold leakage")
        folds[b] = f
        data, U, sy = prepare(X[a], y[a], X[b])
        target = .95*scores(y[b], predict_classical("ridge", data, U, sy))["rmse"]
        monitor = U, y[b], sy
        if f == 0:
            for m in NEURAL:
                if train(m, 701, data, monitor)[0] is None:
                    raise ArithmeticError("Warm-up failed")
        for r in range(3):
            for m in rng.permutation(NEURAL).tolist():
                _, log = train(m, 7200+f, data, monitor)
                write_json(logs / f"{f}-{r}-{m}.json", log)
                stats.append(dict(fold=f, repeat=r, seed=7200+f, method=m, n=len(b),
                                  **summarize(log, target)))
            print("Fold", f+1, "repeat", r+1, "done", flush=True)
    write_rows(out / "folds.csv", [dict(sheet_row=int(i), fold=int(f)) for i,f in zip(ids,folds)])
    write_rows(out / "development.csv", stats)
    if any(r["status"] != "complete" for r in stats):
        raise ArithmeticError("Incomplete study. See logs.")
    # Repeats are timing observations, not additional validation examples.
    summaries = []
    for m in NEURAL:
        items = [r for r in stats if r["method"] == m]
        subset = [r for r in items if r["repeat"] == 0]
        pooled = np.sqrt(sum(r["n"]*r["final_rmse"]**2 for r in subset)/len(X))
        by_fold = [float(np.median([r["capped_s"] for r in items if r["fold"]==k])) for k in range(5)]
        summaries.append(dict(method=m, oof_rmse=float(pooled), hits=sum(r["hit"] for r in items),
                              median_capped_ms=float(np.median(by_fold)*1000),
                              median_fit_ms=float(np.median([r["total_s"] for r in items])*1000)))
    write_rows(out / "methods.csv", summaries)


def start(out):
    out.mkdir(parents=True, exist_ok=False)
    X,y,ids,g,d,t = load()
    write_json(out / "protocol.json", dict(sha256=DIGEST, policies=POLICIES, seeds=SEEDS,
        neural=NEURAL, system=platform.system(), numpy=np.__version__, scipy=scipy.__version__,
        sklearn=sklearn.__version__, python=platform.python_version(), split_seed=2026,
        dev=ids[d].tolist(), heldout=ids[t].tolist(), deadline_s=CAP, threads=1))
    with threadpool_limits(limits=1):
        development(out, X[d], y[d], ids[d], g[d])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    start(parser.parse_args().out)
