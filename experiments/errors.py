"""Descriptive diagnostics on existing held-out predictions. No model selection."""
import argparse
from pathlib import Path

import numpy as np

from experiments.concrete import write_rows
from experiments.concrete_timing import read_csv
from experiments.plant import load


def breakdown(task, key, matrix, y, slices):
    if matrix.ndim != 2 or matrix.shape[1:] != y.shape or not np.isfinite(matrix).all():
        raise ValueError("Expected finite per-fit predictions aligned with test rows")
    if not np.all(np.sum(list(slices.values()), axis=0) == 1):
        raise ValueError("Groups must partition the test rows")
    for group, mask in {"all": np.ones(len(y), bool), **slices}.items():
        errors = matrix[:,mask] - y[mask]
        if not errors.size:
            raise ValueError("Empty subgroup")
        yield dict(task=task, method=key, group=group, rows=int(mask.sum()), fits=len(matrix),
                   rmse=float(np.mean(np.sqrt(np.mean(errors**2, axis=1)))),
                   mae=float(np.mean(np.abs(errors))), bias=float(np.mean(errors)),
                   p90_abs=float(np.mean(np.quantile(np.abs(errors), .9, axis=1))))


def analyze(concrete, plant):
    rows = read_csv(concrete/"predictions.csv")
    age = np.array([float(r["age_days"]) for r in rows])
    y = np.array([float(r["strength_mpa"]) for r in rows])
    for m in ("trees", "gd", "lm", "hybrid"):
        keys = [k for k in rows[0] if k.startswith(m+"-")]
        matrix = np.array([[float(r[k]) for r in rows] for k in keys])
        yield from breakdown("concrete", m, matrix, y, {
            "days_lt28": age < 28, "days_28": age == 28, "days_gt28": age > 28})
    X, y, ids, _, _, t = load()
    temp = X[t,0]
    with np.load(plant/"predictions.npz", allow_pickle=False) as preds:
        np.testing.assert_array_equal(preds["sheet_row"], ids[t])
        np.testing.assert_array_equal(preds["target"], y[t])
        for m in ("trees", "lm20", "fixed100", "adaptive"):
            yield from breakdown("plant", m, preds[m], y[t], {
                "temp_lt15": temp < 15, "temp_15_to_lt25": (temp >= 15) & (temp < 25),
                "temp_ge25": temp >= 25})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("concrete", type=Path)
    p.add_argument("plant", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    write_rows(args.out, list(analyze(args.concrete, args.plant)))
