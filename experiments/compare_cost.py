"""Exploratory cost control. Compare monitored checkpoints under a common clock."""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import platform

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from config import RESULTS_DIR
from experiments.check_stability import check_method
from experiments.run_experiments import write_json
from experiments.stability import problem, protocol, run_method

# Fixed after looking at the first ten configurations. Separate follow-up only.
BUDGET = .050
TARGET = .95


def candidates():
    specs = protocol()
    return {"lm40": ("lm", dict(specs["lm"], epochs=40)),
            "adam10_lm": ("adam10_lm", specs["adam10_lm"]),
            "adam50_lm": ("adam50_lm", specs["adam50_lm"]),
            "lbfgs200": ("lbfgs", dict(specs["lbfgs"], epochs=200))}


def observe(result, budget=BUDGET):
    """Return the LAST observed score by the deadline, never the best."""
    rows = result["rows"]
    eligible = [r for r in rows if r["seconds"] <= budget]
    success = result["status"] == "complete"
    late = not eligible or not success
    hit = next((r["seconds"] for r in eligible if r["r2"] >= TARGET), None)
    return dict(steps_at_cap=len(eligible)-1 if not late else "",
                r2_at_cap=eligible[-1]["r2"] if not late else "",
                hit_by_cap=int(success and hit is not None),
                capped_seconds=hit if success and hit is not None else budget)


def compare(out, seeds, repeats=3):
    out.mkdir(exist_ok=False, parents=True)
    specs = candidates()
    rng = np.random.default_rng(91)
    write_json(out / "config.json", dict(seeds=seeds, repeats=repeats,
        cap_s=BUDGET, target=TARGET, candidates=specs, order_seed=91, warmup=171,
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        os=platform.system(), blas_threads=1))
    with threadpool_limits(limits=1), (out / "cost.csv").open("w", newline="", encoding="utf-8") as f:
        base, tr, val, _ = problem(171)
        for method, spec in specs.values():
            if run_method(method, spec, base.copy(), tr, val)[0]["status"] != "complete":
                raise ArithmeticError("Warm-up failed")
        failures = 0
        writer = None
        for seed in seeds:
            base, tr, val, _ = problem(seed)
            for repeat in range(repeats):
                for key in rng.permutation(list(specs)).tolist():
                    method, spec = specs[key]
                    result, weights = run_method(method, spec, base.copy(), tr, val)
                    row = check_method(base, tr, val, spec, result, weights, method, seed, TARGET)
                    row.update(variant=key, repeat=repeat, **observe(result))
                    write_json(out / f"{seed}-{key}-{repeat}.json", result)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    failures += int(row["status"] != "complete")
            print("Checked", seed, flush=True)
    print("Cost data", out / "cost.csv", "Failures", failures)
    return int(failures > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    raise SystemExit(compare(args.out or Path(RESULTS_DIR) / f"cost-{stamp}",
                             list(range(2027, 2037))))
