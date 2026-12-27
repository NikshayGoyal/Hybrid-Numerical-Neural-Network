"""Reconstruct held-out predictions and audit the plant replay."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from threadpoolctl import threadpool_limits

from experiments.concrete_timing import read_csv, read_json
from experiments.plant import (CLASSICAL, DIGEST, NEURAL, POLICIES, SEEDS,
                               initialize, load, predict_classical, prepare)
from experiments.plant_replay import check_switch, contrasts


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=False)


def check_trace(log, method):
    trace = log["trace"]
    require(log["status"] == "complete" and trace and
            all(t["rmse"] is None for t in trace), "Unexpected trace or monitoring")
    if method == "lbfgs35":
        require(len(trace) <= 35 and all(t["phase"] == "lbfgs" for t in trace),
                "Invalid L-BFGS trace")
        return
    warm, steps = POLICIES[method]
    if method == "adaptive":
        check_switch(log)
        warm = log["adam_steps"]
    lm = log["lm_steps"]
    require(log["adam_steps"] == warm and
            (lm == steps or (0 <= lm < steps and log["stop"] == "gradient")) and
            [r["phase"] for r in trace] == ["adam"]*warm + ["lm"]*lm, "Wrong budget")


def check_contrasts(rows, predictions, target):
    """Check the direction, magnitude and paired resampling ranges of each comparison."""
    expected = contrasts(predictions, target)
    require(len(rows) == len(expected), "Missing paired comparisons")
    for row, ref in zip(rows, expected):
        require((row["first"], row["second"], int(row["draws"])) ==
                (ref["first"], ref["second"], ref["draws"]), "Incorrect comparison labels")
        for k in ("difference_mw", "low_mw", "high_mw"):
            compare(float(row[k]), ref[k])


def verify(out):
    X, y, ids, groups, dev, test = load()
    meta = read_json(out / "run.json")
    seeds = meta["seeds"]
    require(seeds in (SEEDS, SEEDS[:1]) and meta["sha256"] == DIGEST and
            meta["policies"] == {m:list(p) for m,p in POLICIES.items()} and
            meta["dev_rows"] == ids[dev].tolist() and meta["test_rows"] == ids[test].tolist()
            and not np.intersect1d(groups[dev], groups[test]).size, "Split or settings changed")
    data, U, sy = prepare(X[dev], y[dev], X[test])
    methods = CLASSICAL + NEURAL
    keys = {f"{m}-{s}" for m in NEURAL for s in seeds}
    total = len(keys) + len(CLASSICAL)
    results, fits = read_csv(out/"results.csv"), read_csv(out/"fits.csv")
    require(len(results) == len(methods) and len(fits) == total, "Wrong row counts")
    switches = []
    with threadpool_limits(limits=1), np.load(out/"weights.npz", allow_pickle=False) as w, \
            np.load(out/"predictions.npz", allow_pickle=False) as p:
        require(set(p.files) == set(methods+["target","sheet_row"]) and set(w.files) == keys,
                "Wrong artifact keys")
        np.testing.assert_array_equal(p["sheet_row"], ids[test])
        np.testing.assert_array_equal(p["target"], y[test])
        i = 0
        for m, row in zip(methods, results):
            starts = seeds if m in NEURAL else [None]
            require(row["method"] == m and int(row["fits"]) == len(starts) and
                    p[m].shape == (len(starts), len(test)), "Wrong model or shape")
            errors = []
            for s, saved in zip(starts, p[m]):
                if s is None:
                    pred = predict_classical(m, data, U, sy)
                else:
                    key = f"{m}-{s}"
                    log = read_json(out/f"{key}.json")
                    check_trace(log, m)
                    if m == "adaptive":
                        step = log["adam_steps"]
                        switches.append(dict(seed=str(s), step=str(step), cause=log["switch"]))
                        if step in (50, 100):
                            np.testing.assert_array_equal(w[key], w[f"fixed{step}-{s}"])
                    net = initialize(s)
                    require(w[key].shape == net.get_flat_params().shape and
                            np.isfinite(w[key]).all(), "Invalid weights")
                    net.set_flat_params(w[key].copy())
                    pred = sy.inverse_transform(net.predict(U)).ravel()
                compare(pred, saved)
                r = fits[i]
                i += 1
                require(r["method"] == m and r["seed"] == ("" if s is None else str(s)),
                        "Unexpected fit")
                values = [root_mean_squared_error(y[test],pred), mean_absolute_error(y[test],pred),
                          r2_score(y[test],pred)]
                compare([float(r[k]) for k in ("rmse","mae","r2")], values)
                errors.append(values)
            compare([float(row[k]) for k in ("rmse","mae","r2")], np.mean(errors,axis=0))
            compare(float(row["worst_rmse"]), max(e[0] for e in errors))
        if len(seeds) > 1:
            check_contrasts(read_csv(out/"contrasts.csv"), p, y[test])
    require(switches == read_csv(out/"switches.csv"), "Wrong switch records")
    print(f"Verified {total} fits, {len(test)} held-out rows and {total*len(test)} predictions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    verify(parser.parse_args().out)
