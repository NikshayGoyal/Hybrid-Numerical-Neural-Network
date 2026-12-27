"""Recompute the scores for every stored checkpoint and check adaptive trial logs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from config import NETWORK_CONFIG, DATA_CONFIG
from experiments.stability import problem, protocol


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    require(np.isfinite([a, b]).all() and np.isclose(a, b, rtol=1e-9, atol=1e-12),
            f"Inconsistent values {a} and {b}")


def check_trials(spec, rows, trials, completed, *, trace_only=False):
    """Real-data traces omit loss snapshots. Still audit every gain and damping change."""
    size = len(rows) + int(trace_only)
    if "kind" not in spec:
        require(not trials, "Unexpected curvature log")
        return
    mu = spec["mu"]
    adaptive = spec["adaptive"]
    expected, attempts = spec.get("warm", 0) + 1, 0
    for trial in trials:
        attempts += 1
        require(attempts <= (6 if adaptive else 1) and trial["step"] == expected,
                "Out of order or excess attempts")
        close(trial["mu"], mu)
        reason, rho = trial["outcome"], trial["rho"]
        require(reason in ("accepted", "poor_gain", "nonfinite", "factorization",
                           "invalid_model", "residual"), "Unknown trial outcome")
        if reason in ("accepted", "poor_gain"):
            require(0 <= trial["residual"] <= 1e-6 and trial["predicted"] > 0,
                    "Invalid solve or predicted gain")
            close(rho, trial["actual"] / trial["predicted"])
            require((reason == "accepted") == (not adaptive or rho > 1e-4),
                    "Incorrect gain decision")
        if reason == "accepted":
            require(expected < size, "Missing accepted iterate")
            if not trace_only:
                delta = rows[expected-1]["loss"] - rows[expected]["loss"]
                close(trial["actual"], delta)
                require(not adaptive or delta > 0, "Nondecreasing adaptive update")
            expected += 1
            attempts = 0
        if adaptive:
            if reason != "accepted" or rho < .25:
                mu = min(1e8, mu * 4)
            elif rho > .75:
                mu = max(1e-10, mu / 2)
    if completed:
        require(expected == size and attempts == 0, "Missing or dangling attempts")


def check_fit_trace(log, *, warm, steps, kind, mu=.01):
    """Audit a completed real-data refit. The clock includes initialization and checks."""
    rows = log["trace"]
    require(log["status"] == "complete" and rows, "Incomplete optimizer log")
    total = log.get("total_s", log.get("seconds"))
    fit = log.get("train_s", log.get("fit_s"))
    require(0 <= fit <= total < np.inf, "Invalid duration")
    previous = 0.
    for r in rows:
        require(r["rmse"] is None and previous <= r["seconds"] <= total,
                "Unexpected monitoring or invalid time")
        previous = r["seconds"]
    n = len(rows) - warm
    require([r["phase"] for r in rows] == ["adam"]*warm + [kind]*n, "Wrong optimizer path")
    if kind == "lbfgs":
        require(0 < n <= steps and log["evaluations"] >= n and
                (log["stop"] == "converged" or (n == steps and log["stop"] == "cap")),
                "Wrong L-BFGS budget")
    else:
        require(n == steps or (kind == "lm" and 0 <= n < steps and log.get("stop") == "gradient"),
                "Wrong optimizer budget")
    spec = dict(kind=kind, mu=mu, adaptive=True, warm=warm) if kind == "lm" else {}
    trials = [dict(t, step=t["lm_step"]+warm) if "lm_step" in t else t for t in log["trials"]]
    check_trials(spec, rows, trials, True, trace_only=True)


def check_method(base, train, val, spec, result, weights, name, seed, target):
    rows = result["rows"]
    trials = result["trials"]
    completed = result["status"] == "complete"
    require(completed or result["status"] == "failed", "Invalid run status")
    require(weights.shape == (len(rows), base.num_params()) and len(rows) > 0,
            "Wrong checkpoint dimensions")
    require(np.isfinite(weights).all(), "Nonfinite parameters")
    np.testing.assert_allclose(weights[0], base.get_flat_params(), rtol=0, atol=1e-14)
    warm = spec.get("warm", 0)
    budget = warm + spec["epochs"]
    count = len(rows) - 1
    require(count <= budget, "Budget exceeded")
    if completed:
        stop = result["stop"]
        require((stop == "cap" and count == budget)
                or (stop == "converged" and name == "lbfgs")
                or (stop == "gradient" and "kind" in spec and count >= warm),
                "Incomplete trace")
    model = base.copy()
    X, y = train
    U, v = val
    variance = np.var(v)
    require(variance > 0, "Validation targets must vary")
    prev_time = 0
    for i, (theta, row) in enumerate(zip(weights, rows)):
        phase = "initial" if i == 0 else "adam" if i <= warm else (
            "lm" if spec.get("kind") == "lm" else name)
        require(row["phase"] == phase, "Phase mismatch")
        require(prev_time <= row["seconds"] <= result["total_s"] < np.inf,
                "Invalid clock")
        prev_time = row["seconds"]
        model.set_flat_params(theta)
        close(row["loss"], .5 * np.mean((model.predict(X) - y)**2))
        close(row["r2"], 1 - np.mean((model.predict(U) - v)**2) / variance)
    check_trials(spec, rows, trials, completed)
    hit = next((row["seconds"] for row in rows if row["r2"] >= target), None)
    increases = np.diff([r["loss"] for r in rows]) > 0
    return dict(seed=seed, method=name, status=result["status"], stop=result["stop"],
                updates=count, final_r2=rows[-1]["r2"] if completed else "",
                min_r2=min(r["r2"] for r in rows), loss=rows[-1]["loss"],
                increases=int(sum(increases)), post_warm_increases=int(sum(increases[warm:])),
                rejected=sum(t["outcome"] != "accepted" for t in trials),
                first_hit_s=hit if hit is not None else "", total_s=result["total_s"])


def verify_study(folder):
    study = read(folder / "study.json")
    require(study["target"] == .95 and study["seeds"]
            and len(set(study["seeds"])) == len(study["seeds"]), "Invalid study")
    summary = []
    total = 0
    with threadpool_limits(limits=1):
        for seed in study["seeds"]:
            directory = folder / str(seed)
            meta = read(directory / "manifest.json")
            base, train, val, indices = problem(seed)
            expected = protocol()
            require(meta["seed"] == seed and meta["indices"] == indices
                    and meta["network"] == NETWORK_CONFIG and meta["data"] == DATA_CONFIG
                    and meta["methods"] == expected
                    and sorted(meta["order"]) == sorted(expected), "Protocol mismatch")
            for name, spec in expected.items():
                result = read(directory / f"{name}.json")
                weights = np.load(directory / f"{name}.npy", allow_pickle=False)
                summary.append(check_method(base, train, val, spec, result, weights,
                                            name, seed, study["target"]))
                total += len(weights)
    failures = sum(row["status"] != "complete" for row in summary)
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Verified {total} checkpoints across {len(summary)} runs. Failures {failures}.")
    print("Summary", folder / "summary.csv")
    return int(failures > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    raise SystemExit(verify_study(parser.parse_args().folder))
