"""Replay the fixed plant policies without any test-driven selection."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from config import RESULTS_DIR
from experiments.concrete import write_rows
from experiments.concrete_models import scores
from experiments.plant import (CLASSICAL, DIGEST, NEURAL, POLICIES, SEEDS,
                               load, plateau, predict_classical, prepare, train)
from experiments.run_experiments import write_json


def check_switch(log):
    losses = log["windows"]
    expected = next((n for n in range(3, len(losses)+1) if plateau(losses[:n])), None)
    if (len(losses)*10 != log["adam_steps"] or len(losses) > 10 or
            (expected is None and (len(losses) != 10 or log["switch"] != "cap")) or
            (expected is not None and (expected != len(losses) or log["switch"] != "plateau"))):
        raise ValueError("Inconsistent adaptive handoff")


def predict(out, data, U, sy, seeds):
    """Evaluation inputs are used only for prediction. No evaluation labels here."""
    pred, states, switches = {}, {}, []
    for m in CLASSICAL:
        pred[m] = predict_classical(m, data, U, sy)[None, :]
    for m in NEURAL:
        models = []
        for seed in seeds:
            model, log = train(m, seed, data)
            write_json(out / f"{m}-{seed}.json", log)
            if model is None:
                raise ArithmeticError(f"Failed fit {m} seed {seed}")
            if m == "adaptive":
                check_switch(log)
                switches.append(dict(seed=seed, step=log["adam_steps"], cause=log["switch"]))
            states[f"{m}-{seed}"] = model.get_flat_params()
            models.append(sy.inverse_transform(model.predict(U)).ravel())
        pred[m] = np.array(models)
        print(m, "finished", len(seeds), "fits", flush=True)
    for r in switches:
        if r["step"] in (50, 100):
            # A handoff at a fixed control's step should be exactly the same update.
            np.testing.assert_array_equal(states[f"adaptive-{r['seed']}"],
                                          states[f"fixed{r['step']}-{r['seed']}"])
    write_rows(out / "switches.csv", switches)
    np.savez_compressed(out / "weights.npz", **states)
    return pred


def contrasts(predictions, target, draws=10000):
    """Descriptive paired resampling conditional on this split and model settings."""
    rng = np.random.default_rng(62400)
    methods = ["adaptive", "fixed100", "fixed10", "lm5", "lm20"]
    sq = np.stack([(predictions[m]-target)**2 for m in methods])
    if sq.ndim != 3 or not np.isfinite(sq).all():
        raise ValueError("Bad paired prediction matrices")
    k, starts, n = sq.shape
    point = np.sqrt(sq.mean(axis=2)).mean(axis=1)
    rows_and_seeds = []
    # Reuse each draw of test rows and initializations for every method.
    for offset in range(0, draws, 100):
        count = min(draws-offset, 100)
        rows = rng.integers(0,n,size=(count,n))
        weights = np.array([np.bincount(row,minlength=n) for row in rows])/n
        per_fit = np.sqrt(weights @ sq.reshape(k*starts,n).T).reshape(count,k,starts)
        indices = rng.integers(0,starts,size=(count,1,starts))
        rows_and_seeds.append(np.take_along_axis(per_fit,indices,axis=2).mean(axis=2))
    samples = np.concatenate(rows_and_seeds)
    result = []
    for a,b in [(0,1),(0,2),(0,4),(2,3)]:
        low, high = np.percentile(samples[:,a]-samples[:,b],[2.5,97.5])
        result.append(dict(first=methods[a], second=methods[b], difference_mw=point[a]-point[b],
                           low_mw=low, high_mw=high, draws=draws))
    return result


def evaluate(out, predictions, target, ids, seeds):
    detail, summary = [], []
    for name, matrix in predictions.items():
        metrics = []
        for i,p in enumerate(matrix):
            s = scores(target,p)
            detail.append(dict(method=name, seed=seeds[i] if name in NEURAL else "", **s))
            metrics.append(s)
        summary.append(dict(method=name, fits=len(matrix),
                            **{k: float(np.mean([v[k] for v in metrics])) for k in metrics[0]},
                            worst_rmse=max(v["rmse"] for v in metrics)))
    write_rows(out / "results.csv", summary)
    write_rows(out / "fits.csv", detail)
    np.savez_compressed(out / "predictions.npz", sheet_row=ids, target=target, **predictions)
    if len(seeds) > 1:
        write_rows(out / "contrasts.csv", contrasts(predictions, target))
    for row in summary:
        print("{method:10s} RMSE {rmse:.5f} MW   MAE {mae:.5f} MW   R2 {r2:.5f}".format(**row))


def replay(out, seeds=SEEDS):
    from experiments.plant_verify import verify
    out.mkdir(parents=True, exist_ok=False)
    X, y, ids, groups, dev, test = load()
    write_json(out / "run.json", dict(sha256=DIGEST, seeds=seeds, policies=POLICIES,
               dev_rows=ids[dev].tolist(), test_rows=ids[test].tolist()))
    print("Output", out, flush=True)
    with threadpool_limits(limits=1):
        data, U, sy = prepare(X[dev], y[dev], X[test])
        predictions = predict(out, data, U, sy, seeds)
        evaluate(out, predictions, y[test], ids[test], seeds)
        verify(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--quick", action="store_true", help="Only the first paired start")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    replay(args.out or Path(RESULTS_DIR)/f"plant-{stamp}", SEEDS[:1] if args.quick else SEEDS)
