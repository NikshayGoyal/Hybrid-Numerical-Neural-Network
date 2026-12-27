"""Paired synthetic development study. See STABILITY.md for budgets and interpretation."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import minimize
from threadpoolctl import threadpool_info, threadpool_limits

from config import DATA_CONFIG, NETWORK_CONFIG, RESULTS_DIR, SOLVER_CONFIGS
from core import NeuralNetwork
from experiments.run_experiments import evaluate, write_json
from solvers import get_solver
from solvers.adam import Adam
from solvers.adaptive import AdaptiveStep
from utils.data_loader import regression_splits


def protocol():
    specs = {c["name"]: {k: v for k, v in c.items() if k not in ("name", "display")}
             for c in SOLVER_CONFIGS if c["name"] in ("gd", "newton", "damped_newton")}
    specs["guarded_newton"] = dict(epochs=50, kind="newton", mu=0.5, adaptive=True)
    specs["fixed_gn"] = dict(epochs=20, kind="lm", mu=0.01, adaptive=False)
    for warm in (0, 10, 50):
        key = f"adam{warm}_lm" if warm else "lm"
        specs[key] = dict(epochs=20, kind="lm", mu=0.01, adaptive=True, warm=warm)
    specs["adam"] = dict(epochs=500, lr=0.01)
    specs["lbfgs"] = dict(epochs=100, maxcor=10)
    return specs


def problem(seed):
    parts, indices = regression_splits(seed=seed, **DATA_CONFIG)
    # Match the earlier initialization without changing the caller's RNG state.
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        model = NeuralNetwork(**NETWORK_CONFIG)
    finally:
        np.random.set_state(state)
    return model, parts["train"], parts["validation"], indices


def lbfgs(model, train, record, epochs, maxcor):
    def fg(theta):
        model.set_flat_params(theta.copy())
        loss = model.backward(*train)
        return loss, model.get_flat_grads()

    def callback(theta):
        model.set_flat_params(theta.copy())
        record("lbfgs")

    opt = minimize(fg, model.get_flat_params(), jac=True, method="L-BFGS-B",
                   callback=callback, options={"maxiter": epochs, "maxcor": maxcor})
    if not opt.success and not (opt.status == 1 and opt.nit == epochs):
        raise ArithmeticError(str(opt.message))
    if not np.array_equal(model.get_flat_params(), opt.x):
        raise ArithmeticError("Final L-BFGS iterate does not match the trace")
    return dict(stop="converged" if opt.success else "cap", evaluations=int(opt.nfev))


def run_method(name, spec, model, train, validation):
    params = spec.copy()
    epochs = params.pop("epochs")
    warm = params.pop("warm", 0)
    rows, weights, trials = [], [], []
    result = dict(status="complete", stop="cap", rows=rows, trials=trials)
    start = perf_counter()

    def record(phase):
        loss = evaluate(model, train)["mse"] / 2
        r2 = evaluate(model, validation)["r2"]
        theta = model.get_flat_params()
        if not (np.isfinite(theta).all() and np.isfinite([loss, r2]).all()):
            raise FloatingPointError("Nonfinite checkpoint")
        weights.append(theta)
        rows.append(dict(phase=phase, loss=loss, r2=r2, seconds=perf_counter()-start))

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            record("initial")
            if warm:
                adam = Adam()
                for _ in range(warm):
                    adam.step(model, *train)
                    record("adam")
            if name == "lbfgs":
                result.update(lbfgs(model, train, record, epochs, **params))
            elif "kind" in params:
                solver = AdaptiveStep(**params)
                for _ in range(epochs):
                    try:
                        moved = solver.step(model, *train)
                    finally:
                        trials.extend(dict(step=len(rows), **asdict(t)) for t in solver.trials)
                    if not moved:
                        result["stop"] = "gradient"
                        break
                    record(name if solver.kind == "newton" else "lm")
            else:
                solver = Adam(**params) if name == "adam" else get_solver(name, **params)
                for _ in range(epochs):
                    solver.step(model, *train)
                    record(name)
                    if hasattr(solver, "diagnostics"):
                        rows[-1]["solve"] = solver.diagnostics.copy()
    except (ArithmeticError, np.linalg.LinAlgError) as ex:
        result.update(status="failed", stop=type(ex).__name__, error=str(ex))
    result["total_s"] = perf_counter() - start
    return result, np.asarray(weights)


def run_seed(folder, seed):
    base, train, val, indices = problem(seed)
    methods = protocol()
    order = np.random.default_rng(seed).permutation(list(methods)).tolist()
    folder.mkdir()
    write_json(folder / "manifest.json", dict(seed=seed, methods=methods, order=order,
               indices=indices, data=DATA_CONFIG, network=NETWORK_CONFIG))
    for name in order:
        result, states = run_method(name, methods[name], base.copy(), train, val)
        write_json(folder / f"{name}.json", result)
        np.save(folder / f"{name}.npy", states, allow_pickle=False)
        print(seed, name, result["status"], result["rows"][-1]["r2"],
              result.get("error", ""), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error("Use distinct nonnegative 32-bit seeds")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = args.out or Path(RESULTS_DIR) / f"stability-{stamp}"
    out.mkdir(exist_ok=False, parents=True)
    print("Results", out, flush=True)
    with threadpool_limits(limits=1):
        pools = [{k: p.get(k) for k in ("version", "internal_api", "num_threads")}
                 for p in threadpool_info()]
        write_json(out / "study.json", dict(seeds=args.seeds, python=platform.python_version(),
                   system=platform.system(), numpy=np.__version__, scipy=scipy.__version__,
                   pools=pools, target=0.95))
        for seed in args.seeds:
            run_seed(out / str(seed), seed)
    # Use the same verifier for a new study and for later replay.
    from experiments.check_stability import verify_study
    return verify_study(out)


if __name__ == "__main__":
    raise SystemExit(main())
