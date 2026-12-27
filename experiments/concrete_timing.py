"""Check the frozen development result, then time only on development folds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.concrete import choose, fold_data, write_rows
from experiments.concrete_models import GRID, LIMIT, NN, scores, fit
from experiments.run_experiments import write_json
from utils.concrete import load_data, partition, DIGEST


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(folder, ids, y, folds):
    """Independently rebuild candidate scores from saved out-of-fold predictions."""
    meta = read_json(folder / "protocol.json")
    if meta["grid"] != GRID or meta["data"] != DIGEST or meta["cap_s"] != LIMIT:
        raise ValueError("Protocol drift")
    candidates = read_csv(folder / "candidates.csv")
    trials = read_csv(folder / "trials.csv")
    pool = {}
    for r in read_csv(folder / "oof.csv"):
        pool.setdefault((r["method"], int(r["candidate"])), []).append(r)
    keys = {(m, i) for m, cfg in GRID.items() for i in range(len(cfg))}
    if len(keys) != len(candidates) or len(trials) != len(keys)*len(folds):
        raise ValueError("Incomplete search")
    for c in candidates:
        c["candidate"] = int(c["candidate"])
        k = c["method"], c["candidate"]
        keys.remove(k)
        checks = [t for t in trials if (t["method"], int(t["candidate"])) == k]
        if sorted(int(t["fold"]) for t in checks) != list(range(len(folds))):
            raise ValueError("Missing or duplicated trial")
        ok = all(t["status"] == "complete" for t in checks)
        if ok != (c["status"] == "complete"):
            raise ValueError("Trial status mismatch")
        if not ok:
            continue
        p = pool.pop(k)
        np.testing.assert_array_equal([int(r["sheet_row"]) for r in p], ids)
        np.testing.assert_array_equal([float(r["measured"]) for r in p], y)
        pred = np.array([float(r["predicted"]) for r in p])
        for t in checks:
            v = folds[int(t["fold"])][1]
            np.testing.assert_allclose(float(t["rmse"]), scores(y[v], pred[v])["rmse"],
                                       rtol=0, atol=1e-10)
        for metric, value in scores(y, pred).items():
            c[metric] = float(c[metric])
            np.testing.assert_allclose(c[metric], value, rtol=0, atol=1e-10)
    lock = choose(candidates)
    if keys or pool or lock != read_json(folder / "locked.json"):
        raise ValueError("Reconstructed selection differs")
    return lock


def observe(log, threshold):
    hit = next((t["seconds"] for t in log["trace"] if t["rmse"] <= threshold), None)
    ok = log["status"] == "complete" and hit is not None and hit <= LIMIT
    return dict(hit=int(ok), capped_s=hit if ok else LIMIT)


def timed(folder, lock, X, y, folds):
    out = folder / "timing"
    out.mkdir()
    rng = np.random.default_rng(811)
    selected = {m: GRID[m][i] for m, i in lock["selected"].items()}
    variants = {m: (m, selected[m]) for m in NN}
    variants["lm40"] = ("lm", dict(selected["lm"], steps=40))
    variants["adam_lbfgs"] = ("adam_lbfgs", dict(selected["lbfgs"], warm=selected["hybrid"]["warm"]))
    write_json(out / "settings.json", variants)
    records = []
    for f, (t, v) in enumerate(folds):
        sc, a, b = fold_data(X, y, t, v)
        scale = sc.targets.scale_[0]
        ridge, info = fit("ridge", selected["ridge"], 0, a, b, scale)
        if ridge is None:
            raise ArithmeticError("Ridge target unavailable")
        threshold = .95 * info["trace"][-1]["rmse"]
        if f == 0:
            for name, config in variants.values():
                _, warm = fit(name, config, 6390, a, b, scale)
                if warm["status"] != "complete":
                    raise ArithmeticError("Warm-up failed")
        for repeat in range(3):
            for tag in rng.permutation(list(variants)).tolist():
                method, cfg = variants[tag]
                _, log = fit(method, cfg, 6391+f, a, b, scale)
                write_json(out / f"{f}-{tag}-{repeat}.json", log)
                records.append(dict(method=tag, fold=f, repeat=repeat, seed=6391+f,
                    threshold=threshold, status=log["status"], total_s=log["seconds"],
                    fit_s=log["fit_s"], **observe(log, threshold)))
        print("Timed fold", f+1, "target MPa", round(threshold, 4), flush=True)
    write_rows(out / "cost.csv", records)


def main(folder):
    X, y, g, ids = load_data()
    dev, _, folds = partition(g)
    lock = audit(folder, ids[dev], y[dev], folds)
    with threadpool_limits(limits=1):
        timed(folder, lock, X[dev], y[dev], folds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
