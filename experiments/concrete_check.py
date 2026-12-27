"""Check frozen predictions, recompute scores and measure sensitivity to starts."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from threadpoolctl import threadpool_limits

from experiments.check_stability import check_fit_trace
from experiments.concrete import write_rows
from experiments.concrete_models import initialize, NN, GRID, SINGLES, fit
from experiments.concrete_final import REFERENCE, rmse_interval
from experiments.concrete_timing import audit, read_csv, read_json
from experiments.run_experiments import write_json
from utils.concrete import load_data, partition, Preprocess, DIGEST


def paired_sensitivity(A, B, y, g, draws=10000):
    """Secondary uncertainty check. Resample groups and paired starts independently."""
    _, idx = np.unique(g, return_inverse=True)
    counts = np.bincount(idx)
    starts = len(A)
    if len(B) not in (1, starts) or A.shape[1] != len(y) or B.shape[1] != len(y):
        raise ValueError("Incompatible prediction matrices")
    rng = np.random.default_rng(731)
    weights = rng.multinomial(len(counts), np.full(len(counts), 1/len(counts)), size=draws)
    pairs = rng.multinomial(starts, np.full(starts, 1/starts), size=draws)
    denom = (weights @ counts)[:, None]

    def sampled(matrix):
        sse = np.array([np.bincount(idx, weights=(pred-y)**2) for pred in matrix]).T
        rms = np.sqrt((weights @ sse)/denom)
        return (rms*pairs).sum(axis=1)/starts

    a, b = sampled(A), sampled(B)
    return np.quantile(a-b, [.025, .975]).tolist()


def check_lock(lock):
    chosen = lock["selected"]
    if (lock["csv_sha256"] != DIGEST or set(chosen) != set(GRID)
            or lock["single"] not in SINGLES
            or lock["refit_seeds"] != REFERENCE["refit_seeds"]
            or any(type(i) is not int or not 0 <= i < len(GRID[m]) for m, i in chosen.items())):
        raise ValueError("Invalid concrete selection or paired seeds")


def verify(folder, *, study=None):
    data, target, groups, ids = load_data()
    dev, test, folds = partition(groups)
    rows = read_csv(folder / "predictions.csv")
    lock = read_json(folder / "lock.json")
    check_lock(lock)
    if study is None and folder.name == "final" and (folder.parent / "protocol.json").is_file():
        study = folder.parent
    expected_lock = REFERENCE if study is None else audit(study, ids[dev], target[dev], folds)
    if lock != expected_lock:
        raise ValueError("Refit settings differ from the selected configuration")
    for k, values in (("sheet_row", ids[test]), ("strength_mpa", target[test]),
                      ("group", groups[test]), ("age_days", data[test, 7])):
        np.testing.assert_array_equal([float(r[k]) for r in rows], values)
    sc = Preprocess(data[dev], target[dev])
    U, y = sc.x(data[test]), target[test]
    matrices = {}
    scores = read_csv(folder / "seeds.csv")
    summaries = read_csv(folder / "summary.csv")
    expected = set()
    with threadpool_limits(limits=1), np.load(folder / "parameters.npz", allow_pickle=False) as saved:
        for method, index in lock["selected"].items():
            seeds = lock["refit_seeds"] if method in NN else [0]
            predicted, stats = [], []
            for seed in seeds:
                key = f"{method}-{seed}"
                cfg = GRID[method][index]
                check_fit_trace(read_json(folder / f"{key}.json"), warm=cfg.get("warm", 0),
                                steps=cfg.get("steps", 1), mu=cfg.get("mu", .01),
                                kind="lm" if method == "hybrid" else method)
                if method in NN:
                    expected.add(key)
                    net = initialize(seed)
                    net.set_flat_params(saved[key])
                else:
                    net, _ = fit(method, GRID[method][index], 0,
                                 (sc.x(data[dev]), sc.y(target[dev])), cap=np.inf)
                p = sc.inverse(net.predict(U))
                np.testing.assert_allclose(p, [float(r[key]) for r in rows], rtol=1e-10, atol=1e-9)
                pred_scores = [root_mean_squared_error(y, p), mean_absolute_error(y, p), r2_score(y, p)]
                result, = [r for r in scores if r["method"] == method and int(r["seed"]) == seed]
                np.testing.assert_allclose(pred_scores, [float(result[k]) for k in ("rmse", "mae", "r2")],
                                           rtol=0, atol=1e-9)
                stats.append(pred_scores)
                predicted.append(p)
            row, = [r for r in summaries if r["method"] == method]
            np.testing.assert_allclose(np.mean(stats, axis=0),
                [float(row[k]) for k in ("rmse", "mae", "r2")], rtol=0, atol=1e-9)
            rmse = np.array(stats)[:, 0]
            np.testing.assert_allclose([float(row["min_rmse"]), float(row["max_rmse"])],
                                       [rmse.min(), rmse.max()], rtol=0, atol=1e-9)
            if int(row["fits"]) != len(seeds):
                raise ValueError("Incorrect fit count")
            matrices[method] = np.array(predicted)
        if (set(saved.files) != expected or len(summaries) != len(GRID) or
                len(scores) != sum(map(len, matrices.values()))):
            raise ValueError("Incomplete or unexpected models")
        intervals = read_json(folder / "intervals.json")
        baseline = lock["single"]
        for m in ("hybrid", "trees"):
            ref = rmse_interval(y, groups[test], matrices[m], matrices[baseline])
            saved_interval = intervals[f"{m}_vs_{baseline}"]
            for metric, value in ref.items():
                np.testing.assert_allclose(saved_interval[metric], value, rtol=0, atol=1e-9)
        sensitivity = {k: paired_sensitivity(matrices["hybrid"], matrices[k], y, groups[test])
                       for k in (lock["single"], "gd", "trees")}
    write_json(folder / "sensitivity.json", sensitivity)
    age = data[test, 7]
    strata = []
    for name, mask in (("below_28", age < 28), ("at_28", age == 28), ("above_28", age > 28)):
        for method, matrix in matrices.items():
            errors = (matrix[:, mask] - y[mask])**2
            strata.append(dict(age=name, rows=int(mask.sum()), method=method,
                               mean_rmse=float(np.mean(np.sqrt(errors.mean(axis=1))))))
    write_rows(folder / "age.csv", strata)
    print(f"Verified {len(scores)} fits, {len(rows)} held-out rows and {len(scores)*len(rows)} predictions.")
    return sensitivity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--study", type=Path, help="Recheck a custom development selection")
    args = parser.parse_args()
    verify(args.folder, study=args.study)
