"""Development stage of the grouped strength benchmark. No outer-test scoring."""
import argparse
import csv
import platform
from pathlib import Path

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from experiments.concrete_models import fit, scores, GRID, SINGLES, LIMIT
from experiments.run_experiments import write_json
from utils.concrete import load_data, partition, Preprocess, DIGEST


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save_rows(folder, ids, groups, dev, test, folds):
    assignment = np.full(len(ids), -1)
    for k, (_, val) in enumerate(folds):
        assignment[dev[val]] = k
    if not np.array_equal(np.flatnonzero(assignment == -1), test):
        raise ValueError("Incorrect test mask")
    write_rows(folder / "split.csv", [dict(sheet_row=n, group=g, fold=f if f >= 0 else "test")
        for n, g, f in zip(ids, groups, assignment)])


def fold_data(X, y, train, val):
    sc = Preprocess(X[train], y[train])
    a = (sc.x(X[train]), sc.y(y[train]))
    b = (sc.x(X[val]), sc.y(y[val]))
    return sc, a, b


def choose(rows):
    winners = {}
    for name in GRID:
        valid = [r for r in rows if r["method"] == name and r["status"] == "complete"]
        if not valid:
            raise ValueError(f"No complete cross-validation configuration for {name}")
        winners[name] = min(valid, key=lambda r: (r["rmse"], r["candidate"]))
    return dict(selected={m: r["candidate"] for m, r in winners.items()},
                single=min(SINGLES, key=lambda m: winners[m]["rmse"]),
                refit_seeds=list(range(7430, 7440)), csv_sha256=DIGEST)


def tune(X, y, ids, folds, out):
    candidates = [(m, j) for m, configs in GRID.items() for j in range(len(configs))]
    predictions = {key: np.full_like(y, np.nan) for key in candidates}
    rng = np.random.default_rng(923)
    trials, configs, oof = [], [], []
    for f, (train, val) in enumerate(folds):
        sc, a, b = fold_data(X, y, train, val)
        for k in rng.permutation(len(candidates)):
            m, j = candidates[k]
            model, log = fit(m, GRID[m][j], 3140 + f, a, b, sc.targets.scale_[0])
            write_json(out / "logs" / f"cv-{f}-{m}-{j}.json", log)
            rmse = ""
            if model is not None:
                pred = sc.inverse(model.predict(b[0]))
                rmse = scores(y[val], pred)["rmse"]
                if not np.isclose(rmse, log["trace"][-1]["rmse"], atol=1e-9, rtol=0):
                    raise ArithmeticError("Validation scale mismatch")
                predictions[m, j][val] = pred
            trials.append(dict(method=m, candidate=j, fold=f, status=log["status"],
                seconds=log["seconds"], fit_s=log["fit_s"], rmse=rmse))
        print(f"Fold {f+1}/5 complete, validation rows {len(val)}", flush=True)
    for (m, j), pred in predictions.items():
        ok = np.isfinite(pred).all()
        metric = scores(y, pred) if ok else dict(rmse="", mae="", r2="")
        configs.append(dict(method=m, candidate=j, status="complete" if ok else "failed", **metric))
        if ok:
            oof.extend(dict(method=m, candidate=j, sheet_row=i, measured=v, predicted=p)
                       for i, v, p in zip(ids, y, pred))
    write_rows(out / "trials.csv", trials)
    write_rows(out / "candidates.csv", configs)
    write_rows(out / "oof.csv", oof)
    lock = choose(configs)
    write_json(out / "locked.json", lock)
    for m, j in lock["selected"].items():
        err = scores(y, predictions[m, j])["rmse"]
        print(f"{m:10} CV RMSE {err:7.4f} MPa, option {j}", flush=True)
    return lock


def develop(out):
    out.mkdir(parents=True, exist_ok=False)
    (out / "logs").mkdir()
    X, y, g, ids = load_data()
    dev, test, folds = partition(g)
    save_rows(out, ids, g, dev, test, folds)
    write_json(out / "protocol.json", dict(grid=GRID, cap_s=LIMIT, tolerance=1.0,
        split_seed=2026, fold_seed=5601, cv_seed_base=3140, target_fraction=.95,
        recipe_bootstrap=10000, bootstrap_seed=504, repeats=3, min_time_gain=.2,
        max_relative_rmse_upper=.01, grid_order_seed=923, data=DIGEST,
        python=platform.python_version(), platform=platform.system(), numpy=np.__version__,
        scipy=scipy.__version__, sklearn=sklearn.__version__, threads=1))
    print(f"Dev {len(dev)} rows, reserved {len(test)}. Starting {len(folds)*sum(map(len, GRID.values()))} fits.", flush=True)
    with threadpool_limits(limits=1):
        return tune(X[dev], y[dev], ids[dev], folds, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(develop(args.out))
