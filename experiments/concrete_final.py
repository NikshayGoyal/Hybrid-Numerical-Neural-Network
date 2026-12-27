"""Refit frozen configurations and score held-out concrete groups in one batch."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from config import RESULTS_DIR
from experiments.concrete import write_rows
from experiments.concrete_models import GRID, NN, fit, scores
from experiments.concrete_timing import audit, read_csv
from experiments.run_experiments import write_json
from utils.concrete import load_data, partition, DIGEST, Preprocess

# Chosen from five development folds before the reference holdout run.
REFERENCE = dict(selected=dict(mean=0, ridge=2, trees=3, gd=5, adam=1, lbfgs=2, lm=0, hybrid=0),
                 single="lm", refit_seeds=list(range(7430, 7440)), csv_sha256=DIGEST)


def refit(lock, train, evaluation_X, out):
    """All fits and predictions happen without access to evaluation labels."""
    sc = Preprocess(*train)
    a = sc.x(train[0]), sc.y(train[1])
    b = sc.x(evaluation_X)
    preds, states = {}, {}
    for m, j in lock["selected"].items():
        seeds = lock["refit_seeds"] if m in NN else [0]
        for seed in seeds:
            # The update budget is frozen. No validation-based early stopping here.
            model, log = fit(m, GRID[m][j], seed, a, cap=np.inf)
            key = f"{m}-{seed}"
            write_json(out / f"{key}.json", log)
            if model is None:
                raise ArithmeticError(f"Failed refit {key}. No incomplete score issued.")
            if m in NN:
                states[key] = model.get_flat_params()
            preds[key] = sc.inverse(model.predict(b))
        print(f"Refit {m}, models {len(seeds)}", flush=True)
    np.savez_compressed(out / "parameters.npz", **states)
    return preds


def rmse_interval(y, groups, first, second, draws=10000):
    """Paired cluster bootstrap. Average seed-specific RMSE, not predictions."""
    _, idx = np.unique(groups, return_inverse=True)
    counts = np.bincount(idx)
    rng = np.random.default_rng(504)
    boot = rng.multinomial(len(counts), np.ones(len(counts))/len(counts), size=draws)
    n = boot @ counts

    def means(pred):
        errors = np.array([np.bincount(idx, weights=(p-y)**2) for p in pred]).T
        unscaled = np.sqrt(errors.sum(axis=0) / len(y)).mean()
        sampled = np.sqrt((boot @ errors)/n[:, None]).mean(axis=1)
        return unscaled, sampled

    x, xb = means(first)
    y0, yb = means(second)
    return dict(delta_mpa=float(x-y0), relative=float(x/y0-1),
                delta_ci=np.quantile(xb-yb, [.025, .975]).tolist(),
                relative_ci=np.quantile(xb/yb-1, [.025, .975]).tolist())


def summarize(lock, y, groups, preds):
    records, summary, by_method = [], [], {}
    for m in lock["selected"]:
        seeds = lock["refit_seeds"] if m in NN else [0]
        matrix = np.array([preds[f"{m}-{s}"] for s in seeds])
        by_method[m] = matrix
        measurements = []
        for seed, pred in zip(seeds, matrix):
            result = scores(y, pred)
            measurements.append(result)
            records.append(dict(method=m, seed=seed, **result))
        typical = {k: float(np.mean([r[k] for r in measurements])) for k in ("rmse","mae","r2")}
        rmses = [r["rmse"] for r in measurements]
        summary.append(dict(method=m, fits=len(seeds), **typical,
                            min_rmse=min(rmses), max_rmse=max(rmses)))
    baseline = lock["single"]
    intervals = {f"{m}_vs_{baseline}": rmse_interval(y, groups, by_method[m], by_method[baseline])
                 for m in ("hybrid", "trees")}
    return records, summary, intervals


def timing_result(rows, baseline):
    times, table = {}, {}
    for m in sorted({r["method"] for r in rows}):
        selected = [r for r in rows if r["method"] == m]
        t = []
        for k in range(5):
            vals = [r for r in selected if int(r["fold"]) == k]
            if sorted(int(v["repeat"]) for v in vals) != [0, 1, 2]:
                raise ValueError("Expected three paired repeat times")
            t.append(np.median([float(v["capped_s"]) for v in vals]))
        times[m] = np.array(t)
        table[m] = dict(hits=sum(int(v["hit"]) for v in selected),
                        failures=sum(v["status"] != "complete" for v in selected),
                        capped_ms=float(np.median(t)*1e3))
    gain = 1 - times["hybrid"]/times[baseline]
    boot = np.random.default_rng(504).choice(gain, (10000, len(gain)))
    return dict(methods=table, median_gain=float(np.median(gain)),
                gain_ci=np.quantile(np.median(boot, axis=1), [.025, .975]).tolist())


def final(folder=None, out=None):
    X, y, groups, ids = load_data()
    dev, test, folds = partition(groups)
    if folder is None:
        lock = REFERENCE
    else:
        lock = audit(folder, ids[dev], y[dev], folds)
        out = folder / "final"
    if out is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        out = Path(RESULTS_DIR) / f"concrete-replay-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "lock.json", lock)
    print("Output", out, flush=True)
    print(f"Development rows {len(dev)}, held-out rows {len(test)}, held-out groups {len(set(groups[test]))}")
    with threadpool_limits(limits=1):
        preds = refit(lock, (X[dev], y[dev]), X[test], out)
        records, summary, intervals = summarize(lock, y[test], groups[test], preds)
    write_rows(out / "predictions.csv", [
        dict(sheet_row=int(ids[i]), group=int(groups[i]), age_days=int(X[i, 7]),
             strength_mpa=y[i], **{m: p[j] for m, p in preds.items()}) for j, i in enumerate(test)])
    write_rows(out / "seeds.csv", records)
    write_rows(out / "summary.csv", summary)
    write_json(out / "intervals.json", intervals)
    for row in summary:
        print("{method:10} RMSE {rmse:.4f} MPa   MAE {mae:.4f} MPa   R2 {r2:.4f}".format(**row))
    if folder is not None and (folder / "timing" / "cost.csv").exists():
        single = lock["single"]
        timing = timing_result(read_csv(folder / "timing" / "cost.csv"), single)
        timing["gate_passed"] = bool(timing["median_gain"] >= .2
            and timing["methods"]["hybrid"]["hits"] >= timing["methods"][single]["hits"]
            and intervals[f"hybrid_vs_{single}"]["relative_ci"][1] < .01)
        write_json(out / "comparison.json", timing)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, help="Use this audited study instead of the frozen reference")
    final(p.parse_args().study)
