"""Full-batch scalar sine regression. Each invocation writes a fresh directory."""
import argparse
import csv
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from threadpoolctl import threadpool_info, threadpool_limits

from config import (DATA_CONFIG, LR_SCHEDULE_CONFIG, NETWORK_CONFIG, RESULTS_DIR,
                    SOLVER_CONFIGS, TRAINING_CONFIG)
from core import NeuralNetwork
from core.losses import MSELoss
from schedulers import PolynomialLR
from solvers import get_solver
from utils.data_loader import regression_splits
from utils.metrics import compute_mse, compute_r2


def write_json(file, data):
    file.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def settings(mode, seed):
    data = dict(DATA_CONFIG, seed=seed)
    network = dict(NETWORK_CONFIG)
    specs = {c["name"]: c.copy() for c in SOLVER_CONFIGS}
    if mode != "legacy" and data["validation_split"] <= 0:
        raise ValueError("Development requires a nonempty validation partition")
    if mode == "legacy":
        data["validation_split"] = 0.0
    else:
        for power in LR_SCHEDULE_CONFIG["polynomial_powers"]:
            specs[f"power_{power:g}"] = dict(specs["gd"], display=f"power={power:g}",
                                             power=power, min_lr=LR_SCHEDULE_CONFIG["min_lr"])
    if mode == "smoke":
        network["layer_sizes"] = [1, 4, 1]
        data["n_samples"] = 60
        for spec in specs.values():
            spec["epochs"] = 3
    return dict(mode=mode, seed=seed, network=network, data=data, methods=specs)


def evaluate(net, pair):
    X, y = pair
    pred = net.predict(X)
    if pred.shape != y.shape or y.shape[1:] != (1,):
        raise ValueError("Expected one scalar target per row")
    return dict(mse=compute_mse(pred, y), r2=compute_r2(pred, y))


def train(net, spec, training, validation, rows, weights):
    """Measure the initial model and every completed outer step from predictions."""
    if not isinstance(net.loss_fn, MSELoss) or net.layer_sizes[-1] != 1:
        raise ValueError("This experiment measures scalar MSE regression only")
    params = spec.copy()
    name, steps = params.pop("name"), params.pop("epochs")
    params.pop("display")
    scheduler = None
    if "power" in params:
        scheduler = PolynomialLR(params["lr"], steps, params.pop("power"), params.pop("min_lr"))
    solver = get_solver(name, **params)
    X, y = training
    step_seconds = 0.0
    start = perf_counter()
    for k in range(steps + 1):
        rate = None
        if k:
            rate = solver.lr
            t0 = perf_counter()
            solver.step(net, X, y)
            step_seconds += perf_counter() - t0
            if scheduler is not None:
                solver.lr = scheduler.step()

        theta = net.get_flat_params()
        loss = float(net.loss_fn.forward(net.predict(X), y))
        scores = evaluate(net, validation) if validation is not None else {}
        if not np.isfinite(theta).all() or not np.isfinite([loss, *scores.values()]).all():
            raise FloatingPointError(f"Invalid state at step {k}")
        row = dict(step=k, lr=rate, train_half_mse=loss, val_mse=scores.get("mse"),
                   val_r2=scores.get("r2"), update_s=step_seconds,
                   elapsed_s=perf_counter() - start)
        if k:
            row.update(getattr(solver, "diagnostics", {}))
        rows.append(row)
        weights.append(theta)


def compare(out, config):
    """Run all configurations, preserving partial traces and failing explicitly."""
    splits, config["indices"] = regression_splits(**config["data"])
    np.random.seed(config["seed"])
    base = NeuralNetwork(**config["network"])
    config["environment"] = dict(python=platform.python_version(), numpy=np.__version__,
                                 sklearn=sklearn.__version__, os=platform.system(),
                                 pools=[{k: p.get(k) for k in ("internal_api", "version", "num_threads")}
                                        for p in threadpool_info()])
    write_json(out / "manifest.json", config)
    states, summaries = {}, {}
    columns = ["method", "step", "lr", "train_half_mse", "val_mse", "val_r2",
               "update_s", "elapsed_s", "inner_iters", "inner_stop", "residual",
               "residual_ok", "grad_dot_direction"]
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for key, spec in config["methods"].items():
            model, rows, vectors = base.copy(), [], []
            result = {}
            try:
                with np.errstate(invalid="raise", divide="raise", over="raise"):
                    train(model, spec, splits["train"], splits.get("validation"), rows, vectors)
                    if config["mode"] == "legacy":
                        result["legacy_test"] = evaluate(model, splits["test"])
                result["status"] = "complete"
            except Exception as exc:
                result.update(status="failed", failed_step=len(rows), error=f"{type(exc).__name__}: {exc}")
            if rows:
                states[key] = np.stack(vectors)
                writer.writerows(dict(method=key, **r) for r in rows)
                result.update(last=rows[-1], residual_misses=sum(
                    r.get("residual_ok") is False for r in rows))
            summaries[key] = result
            print(key, result["status"], result.get("error", result.get("legacy_test",
                  result.get("last", {}).get("val_r2"))), flush=True)
    np.savez_compressed(out / "weights.npz", **states)
    write_json(out / "summary.json", summaries)
    return all(s["status"] == "complete" for s in summaries.values())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--legacy", action="store_true", help="Replay the historical two-way split")
    mode.add_argument("--smoke", action="store_true", help="Small network and three steps per method")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", type=Path, help="A new directory, never an existing one")
    p.add_argument("--no-plots", action="store_true")
    args = p.parse_args(argv)
    if args.legacy and args.seed is not None:
        p.error("Historical replay requires fixed seed 42")
    mode = "legacy" if args.legacy else "smoke" if args.smoke else "validation"
    seed = TRAINING_CONFIG["seed"] if args.seed is None else args.seed
    config = settings(mode, 42 if args.legacy else seed)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = args.out or Path(RESULTS_DIR) / f"{mode}-{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    print("Output folder", out)
    with threadpool_limits(limits=1):
        if not compare(out, config):
            return 1
        if not args.legacy and not args.no_plots:
            from experiments.verify import verify
            verify(out, plots=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
