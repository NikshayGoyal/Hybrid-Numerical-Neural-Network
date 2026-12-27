"""Isolate peak traced allocation of one LM step on 7,621 plant development rows."""
import argparse
import platform
from time import perf_counter
import tracemalloc

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.plant import initialize, load, prepare
from solvers.adaptive import AdaptiveStep


def measure(block=512, repeats=9):
    X, y, _, _, d, _ = load()
    data, _, _ = prepare(X[d], y[d], X[d[:1]])
    initial = initialize(9390)

    def step(size, trace=False):
        model = initial.copy()
        method = AdaptiveStep("lm", .01, block_rows=size)
        if trace:
            tracemalloc.start()
        try:
            start = perf_counter()
            moved = method.step(model, *data)
            elapsed = (perf_counter()-start)*1000
            peak = tracemalloc.get_traced_memory()[1] if trace else None
        finally:
            if trace:
                tracemalloc.stop()
        if not moved:
            raise ArithmeticError("Expected a completed step")
        return model.get_flat_params(), elapsed, peak

    sizes = (None, block)
    times = {size: [] for size in sizes}
    peaks = {size: [] for size in sizes}
    with threadpool_limits(limits=1):
        reference = step(None)[0]
        candidate = step(block)[0]
        delta = np.max(np.abs(candidate-reference))
        for trace, values, position in [(False,times,1), (True,peaks,2)]:
            for i in range(repeats):
                for size in sizes[::(-1 if i%2 else 1)]:
                    result = step(size, trace)
                    np.testing.assert_allclose(result[0], reference, rtol=1e-9, atol=1e-10)
                    values[size].append(result[position])
    print(platform.system(), platform.machine(), f"n={len(d)} p={len(reference)} repeats={repeats}")
    for size in sizes:
        print(size or "dense", "median peak bytes", int(np.median(peaks[size])),
              "median ms", round(float(np.median(times[size])),3))
    print("Peak reduction (%)", round(100*(1-np.median(peaks[block])/np.median(peaks[None])),2))
    print("Max absolute parameter difference", delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, default=512)
    measure(parser.parse_args().block)
