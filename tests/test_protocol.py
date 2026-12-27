"""Protocol-level tests. Test scores are used only for disposable small fixtures."""
import csv
import json
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from core import NeuralNetwork
from experiments import run_experiments as runner
from experiments.evaluate_test import score
from experiments.verify import verify
from utils.data_loader import _sine, load_synthetic_regression, regression_splits


def read_csv(folder):
    with (folder / "metrics.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def test_three_sets_disjoint_and_scaled_on_train_only():
    data = runner.settings("validation", 2026)["data"]
    parts, ids = regression_splits(**data)
    assert [len(ids[s]) for s in ("train", "validation", "test")] == [300, 100, 100]
    assert sorted(sum(ids.values(), [])) == list(range(500))
    X, y = _sine(500, .1, 2026)
    scaler = StandardScaler().fit(X[ids["train"]])
    for name, (U, v) in parts.items():
        np.testing.assert_allclose(U, scaler.transform(X[ids[name]]))
        np.testing.assert_array_equal(v, y[ids[name]])


def test_legacy_partition_exactly_matches_original_loader():
    parts, _ = regression_splits(**runner.settings("legacy", 42)["data"])
    X, U, y, v = load_synthetic_regression()
    assert set(parts) == {"train", "test"}
    for a, b in zip((*parts["train"], *parts["test"]), (X, y, U, v)):
        np.testing.assert_array_equal(a, b)


def test_recorded_steps_replay_against_external_metric(tmp_path):
    out = tmp_path / "demo"
    assert runner.main(["--smoke", "--no-plots", "--out", str(out)]) == 0
    config = json.loads((out / "manifest.json").read_text())
    parts, _ = regression_splits(**config["data"])
    U, v = parts["validation"]
    net = NeuralNetwork(**config["network"])
    rows = read_csv(out)
    assert len(rows) == verify(out) == 40
    with np.load(out / "weights.npz", allow_pickle=False) as states:
        for row in rows:
            net.set_flat_params(states[row["method"]][int(row["step"])])
            assert float(row["val_r2"]) == pytest.approx(r2_score(v, net.predict(U)))
            if row["method"] == "gd" and row["step"] != "0":
                assert float(row["lr"]) == .01
            if row["method"] == "power_2" and row["step"] != "0":
                assert float(row["lr"]) == pytest.approx(.01*(1-(int(row["step"])-1)/3)**2)
    assert not (out / "final_test.json").exists()
    with pytest.raises(FileExistsError):
        runner.main(["--smoke", "--out", str(out)])
    with pytest.raises(ValueError):
        score(out, "gd")


def test_holdout_labels_cannot_change_development(tmp_path):
    cfg = runner.settings("smoke", 318)
    for name, perturb in [("one", 0), ("two", 1e6)]:
        out = tmp_path / name
        out.mkdir()
        parts, ids = regression_splits(**cfg["data"])
        parts["test"][1][:] += perturb
        with patch.object(runner, "regression_splits", return_value=(parts, ids)):
            assert runner.compare(out, cfg)
        assert all("legacy_test" not in entry for entry in
                   json.loads((out / "summary.json").read_text()).values())
    first, second = (read_csv(tmp_path / name) for name in ("one", "two"))
    for a, b in zip(first, second, strict=True):
        for key in a.keys() - {"elapsed_s", "update_s"}:
            assert a[key] == b[key]


def test_one_final_evaluation_on_a_tiny_disposable_split(tmp_path):
    config = runner.settings("smoke", 853)
    config["mode"] = "validation"
    assert runner.compare(tmp_path, config)
    result = score(tmp_path, "gd")
    assert result["count"] == 12 and result["step"] == 3
    assert json.loads((tmp_path / "final_test.json").read_text()) == result
    with pytest.raises(FileExistsError):
        score(tmp_path, "newton")


def test_failed_solver_is_counted_and_returns_error(tmp_path):
    out = tmp_path / "broken"
    factory = runner.get_solver
    def injected_failure(name, **kwargs):
        if name == "newton":
            raise np.linalg.LinAlgError("deliberate failure")
        return factory(name, **kwargs)
    with patch.object(runner, "get_solver", side_effect=injected_failure):
        assert runner.main(["--smoke", "--out", str(out)]) == 1
    results = json.loads((out / "summary.json").read_text())
    assert len(results) == 10
    assert results["newton"]["status"] == "failed"
    assert "deliberate failure" in results["newton"]["error"]
    assert results["block"]["status"] == "complete"
    assert not (out / "figures").exists()
    with pytest.raises(ValueError):
        verify(out)


def test_verified_curves_reject_incorrect_scores(tmp_path):
    assert runner.compare(tmp_path, runner.settings("smoke", 127))
    rows = read_csv(tmp_path)
    rows[1]["val_r2"] = "0.123456"
    with (tmp_path / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(AssertionError):
        verify(tmp_path)


def test_nonfinite_update_is_rejected(tmp_path):
    cfg = runner.settings("smoke", 450)
    cfg["methods"]["gd"]["lr"] = 1e308
    assert not runner.compare(tmp_path, cfg)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["gd"]["status"] == "failed"
    assert report["gd"]["last"]["step"] == 0
