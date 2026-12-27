"""Recompute every recorded score directly from the saved weights and recreate plots."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from core import NeuralNetwork
from utils.data_loader import regression_splits
from utils import visualization as charts


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(actual, expected):
    np.testing.assert_allclose(float(actual), expected, rtol=1e-10, atol=1e-12, equal_nan=False)


def verify(folder, plots=False):
    config = load(folder / "manifest.json")
    summary = load(folder / "summary.json")
    legacy = config["mode"] == "legacy"
    splits, indices = regression_splits(**config["data"])
    if config["indices"] != indices or ("validation" in splits) == legacy:
        raise ValueError("Split mismatch")
    groups = {key: [] for key in config["methods"]}
    with (folder / "metrics.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[row.pop("method")].append(row)
    np.random.seed(config["seed"])
    model = NeuralNetwork(**config["network"])
    initial = model.get_flat_params()
    X, y = splits["train"]
    predictions = {}
    with np.load(folder / "weights.npz", allow_pickle=False) as stored:
        if set(stored.files) != set(groups) or set(summary) != set(groups):
            raise ValueError("Missing or unexpected method")
        for key, rows in groups.items():
            weights = stored[key]
            result = summary[key]
            spec = config["methods"][key]
            expected = spec["epochs"] + 1
            if result["status"] != "complete" or len(rows) != expected or len(weights) != expected:
                raise ValueError(f"Incomplete run for {key}")
            np.testing.assert_allclose(weights[0], initial, rtol=0, atol=1e-14)
            prev_step = prev_clock = 0.0
            for i, (row, theta) in enumerate(zip(rows, weights)):
                update, elapsed = float(row["update_s"]), float(row["elapsed_s"])
                if not (int(row["step"]) == i and prev_step <= update <= elapsed
                        and prev_clock <= elapsed and np.isfinite(elapsed)):
                    raise ValueError(f"Invalid sequence for {key} at {i}")
                prev_step, prev_clock = update, elapsed
                if i:
                    lr = spec["lr"]
                    if "power" in spec:
                        lr = max(spec["min_lr"], lr * (1 - (i-1)/spec["epochs"])**spec["power"])
                    check(row["lr"], lr)
                elif row["lr"]:
                    raise ValueError("Initial checkpoint has no applied rate")
                model.set_flat_params(theta)
                check(row["train_half_mse"], np.mean((y - model.predict(X)) ** 2) / 2)
                if legacy:
                    if row["val_mse"] or row["val_r2"]:
                        raise ValueError("Legacy metrics should have no validation curve")
                    if i != expected - 1:
                        continue
                    U, v = splits["test"]
                    metrics = result["legacy_test"]
                else:
                    U, v = splits["validation"]
                    metrics = {"mse": row["val_mse"], "r2": row["val_r2"]}
                pred = model.predict(U)
                mse = np.mean((v - pred) ** 2)
                var = np.var(v)
                check(metrics["mse"], mse)
                check(metrics["r2"], 1.0 - mse / var if var else float(mse == 0))
            for field, value in result["last"].items():
                if rows[-1][field] != ("" if value is None else str(value)):
                    raise ValueError(f"Summary mismatch for {key}/{field}")
            predictions[key] = pred
    count = sum(len(rows) for rows in groups.values())
    print(f"Verified {count} checkpoints across {len(groups)} methods")
    if plots and not legacy:
        render(folder, config["methods"], groups, predictions, splits["validation"])
    return count


def render(folder, specs, groups, predictions, validation):
    """Plot only measured quantities from verified checkpoints."""
    dest = folder / "figures"
    dest.mkdir(exist_ok=True)
    base = [key for key in specs if "power" not in specs[key]]
    rates = ["gd"] + [key for key in specs if "power" in specs[key]]

    def name(key):
        return specs[key]["display"]

    def values(key, field, start=0):
        return [float(r[field]) for r in groups[key][start:]]

    charts.plot_convergence({name(k): values(k, "train_half_mse") for k in base},
                            dest / "convergence_curves.png")
    charts.plot_time_vs_accuracy({name(k): dict(times=values(k, "elapsed_s"),
                                                 accuracies=values(k, "val_r2")) for k in base},
                                 dest / "time_vs_accuracy.png")
    charts.plot_solver_comparison({
        name(k): dict(final_loss=values(k, "train_half_mse")[-1],
                      final_accuracy=values(k, "val_r2")[-1],
                      total_time=values(k, "elapsed_s")[-1], epochs=len(groups[k]) - 1)
        for k in base}, dest / "solver_comparison.png")
    charts.plot_predictions(*validation, {name(k): predictions[k] for k in base},
                            dest / "predictions.png")
    charts.plot_lr_schedules({("constant" if k == "gd" else name(k)): values(k, "lr", 1)
                              for k in rates}, dest / "lr_schedules.png")
    charts.plot_convergence({("constant" if k == "gd" else name(k)): values(k, "train_half_mse")
                             for k in rates}, dest / "lr_convergence_comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        verify(args.folder, args.plots)
