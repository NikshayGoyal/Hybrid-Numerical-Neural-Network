"""Development-only paired comparisons at equal LM updates and common elapsed time."""
import argparse
from pathlib import Path
import platform

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from experiments import concrete_models, plant
from experiments.concrete import fold_data, write_rows
from experiments.run_experiments import write_json
from utils.concrete import load_data, partition

BUDGETS = {"concrete": .050, "plant": .500}
METHODS = {"lm": dict(mu=.01, steps=20), "hybrid": dict(warm=10, mu=.01, steps=20),
           "lbfgs": dict(steps=35), "adam": dict(lr=.01, steps=100)}
STARTS = 3


def folds(task):
    if task == "concrete":
        X, y, groups, _ = load_data()
        d, _, splits = partition(groups)
        for a, b in splits:
            sc, train, valid = fold_data(X[d], y[d], a, b)
            yield train, valid, sc.targets.scale_[0], concrete_models.initialize
    elif task == "plant":
        X, y, _, groups, d, _ = plant.load()
        for a, b in GroupKFold(n_splits=5, shuffle=True, random_state=5601).split(
                X[d], groups=groups[d]):
            t, v = d[a], d[b]
            if np.intersect1d(groups[t], groups[v]).size:
                raise ValueError("Overlapping plant groups")
            train, U, sy = plant.prepare(X[t], y[t], X[v])
            yield train, (U, sy.transform(y[v, None])), sy.scale_[0], plant.initialize
    else:
        raise ValueError(task)


def observe(log, initial, budget, warm):
    rows = log["trace"]
    last = [r for r in rows if r["seconds"] <= budget]
    fifth = rows[warm+4] if len(rows) >= warm+5 and rows[warm+4]["phase"] == "lm" else None
    return dict(steps=len(rows), at_budget=len(last), time_ms=1000*log["seconds"],
                start_rmse=initial, budget_rmse=last[-1]["rmse"] if last else initial,
                lm5_rmse=fifth["rmse"] if fifth else "", end_rmse=rows[-1]["rmse"] if rows else "",
                retries=sum(t["outcome"] != "accepted" for t in log["trials"]))


def summarize(rows):
    planned = {(t, f, i, m) for t in BUDGETS for f in range(5)
               for i in range(STARTS) for m in METHODS}
    if (len(rows) != len(planned) or
            {(r["task"], r["fold"], r["start"], r["method"]) for r in rows} != planned
            or any(r["status"] != "complete" for r in rows)):
        raise ValueError("Incomplete or failed study. Inspect individual results.")
    result = []
    for task, deadline in BUDGETS.items():
        for m in METHODS:
            block = [r for r in rows if r["task"] == task and r["method"] == m]

            def pooled(metric):
                scores = []
                for start in range(STARTS):
                    items = [r for r in block if r["start"] == start]
                    scores.append(np.sqrt(np.average([r[metric]**2 for r in items],
                                                     weights=[r["n"] for r in items])))
                return float(np.mean(scores))

            result.append(dict(task=task, method=m, runs=len(block), budget_ms=deadline*1000,
                               budget_rmse=pooled("budget_rmse"), end_rmse=pooled("end_rmse"),
                               lm5_rmse=pooled("lm5_rmse") if m in ("hybrid", "lm") else "",
                               median_ms=float(np.median([r["time_ms"] for r in block])),
                               zero_updates=sum(r["at_budget"] == 0 for r in block)))
    return result


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(1904)
    write_json(out/"protocol.json", dict(time_s=BUDGETS, settings=METHODS,
               platform=platform.system(), cpu=platform.machine(), threads=1))
    rows = []
    with threadpool_limits(limits=1):
        for task, budget in BUDGETS.items():
            for f, (a, b, scale, init) in enumerate(folds(task)):
                if f == 0:
                    for method, cfg in METHODS.items():
                        net, _ = concrete_models.fit(method, cfg, 9199, a, b, scale,
                                                     cap=np.inf, factory=init)
                        if net is None:
                            raise ArithmeticError("Warm-up failed")
                for i in range(STARTS):
                    seed = 9200 + f*STARTS + i
                    initial = float(np.sqrt(np.mean((init(seed).predict(b[0])-b[1])**2))*scale)
                    for m in rng.permutation(list(METHODS)).tolist():
                        cfg = METHODS[m]
                        _, log = concrete_models.fit(m, cfg, seed, a, b, scale,
                                                     cap=np.inf, factory=init)
                        write_json(out/f"{task}-{f}-{i}-{m}.json", log)
                        rows.append(dict(task=task, fold=f, start=i, seed=seed, n=len(b[0]),
                                         method=m, status=log["status"],
                                         **observe(log, initial, budget, cfg.get("warm", 0))))
                print(task, f+1, "of 5", flush=True)
    write_rows(out/"paired.csv", rows)
    write_rows(out/"summary.csv", summarize(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out)
