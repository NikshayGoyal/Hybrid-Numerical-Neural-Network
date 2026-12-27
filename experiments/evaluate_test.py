"""Score one preselected final model after development has finished."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from core import NeuralNetwork
from experiments.run_experiments import evaluate
from experiments.verify import load, verify
from utils.data_loader import regression_splits


def score(folder, key):
    folder = Path(folder)
    config = load(folder / "manifest.json")
    if config["mode"] != "validation" or key not in config["methods"]:
        raise ValueError("Select a method from a full validation run")
    dest = folder / "final_test.json"
    if dest.exists():
        raise FileExistsError("Already evaluated. Do not tune on these results.")
    verify(folder)
    splits, _ = regression_splits(**config["data"])
    model = NeuralNetwork(**config["network"])
    with np.load(folder / "weights.npz", allow_pickle=False) as stored:
        model.set_flat_params(stored[key][-1])
    result = dict(method=key, step=config["methods"][key]["epochs"],
                  count=len(splits["test"][0]), **evaluate(model, splits["test"]))
    encoded = json.dumps(result, allow_nan=False, indent=2)
    with dest.open("x", encoding="utf-8") as f:
        f.write(encoded + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("method")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        print(score(args.folder, args.method))
