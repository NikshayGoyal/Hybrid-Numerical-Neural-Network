"""Compare complete replays with the public benchmark tables, including method IDs."""
import argparse
from pathlib import Path

import numpy as np

from experiments.concrete_timing import read_csv
from experiments.errors import analyze

TABLES = Path(__file__).resolve().parents[1] / "benchmarks"


def check_table(actual, expected, places):
    def keyed(rows):
        index = {r["method"]: r for r in rows}
        if not index or len(rows) != len(index):
            raise ValueError("Empty table or duplicate method")
        return index

    a, b = keyed(actual), keyed(expected)
    if a.keys() != b.keys():
        raise ValueError("Unexpected method set")
    for name in b:
        if a[name]["fits"] != b[name]["fits"]:
            raise ValueError(f"{name} changed fit count")
        for metric in ("rmse", "mae", "r2"):
            left, right = (float(t[name][metric]) for t in (a, b))
            if f"{left:.{places}f}" != f"{right:.{places}f}":
                raise ValueError(f"{name} {metric} changed from {right} to {left}")
    return len(b)*3


def compare(concrete, plant):
    count = check_table(read_csv(concrete/"summary.csv"), read_csv(TABLES/"concrete-summary.csv"), 4)
    count += check_table(read_csv(plant/"results.csv"), read_csv(TABLES/"plant-summary.csv"), 5)
    if read_csv(plant/"switches.csv") != read_csv(TABLES/"plant-switches.csv"):
        raise ValueError("Different switch decisions")
    stored = read_csv(TABLES/"errors.csv")
    for row, ref in zip(analyze(concrete, plant), stored, strict=True):
        for key in ("task", "method", "group", "rows", "fits"):
            if str(row[key]) != ref[key]:
                raise ValueError("Different diagnostic grouping")
        for key in ("mae", "rmse", "bias", "p90_abs"):
            np.testing.assert_allclose(row[key], float(ref[key]), atol=1e-5, rtol=1e-5)
    print(f"Matched {count} published metrics, all plant switch decisions and {len(stored)} error rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("concrete", type=Path)
    parser.add_argument("plant", type=Path)
    args = parser.parse_args()
    compare(args.concrete, args.plant)
