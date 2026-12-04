from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import retune
from src.models import WeightedDecision

PARAMS = {"model": "decision_forest", "imbalance": "decision_weights", "gate_min_rows": 100,
          "gate_min_days": 7, "gate_margin": 0.005, "retune_confidence": 0.95,
          "tune_min_rows": 100, "tune_max_days": 60}
PROBABILITIES = ["p_moderate", "p_on_time", "p_severe"]


class FixedProbabilities:
    # A classifier that answers the probabilities it is given
    classes_ = np.array(["moderate_delay", "on_time", "severe_delay"])

    def predict_proba(self, X):
        return np.asarray(X, dtype=float)


def live_flights(days):
    # 20 flights a day, mostly on time, whose delays are never the most likely class: only
    # weights above 1 find them
    rows = ([[0.15, 0.80, 0.05, "on_time"]] * 16 + [[0.30, 0.60, 0.10, "moderate_delay"]] * 3
            + [[0.15, 0.60, 0.25, "severe_delay"]])
    day = pd.DataFrame(rows, columns=PROBABILITIES + ["label"])
    dates = pd.date_range("2024-01-01", periods=days)
    return pd.concat([day.assign(FL_DATE=date) for date in dates], ignore_index=True)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Runs retune.main against a fake live export and a fake MLflow; returns what it did."""
    done = SimpleNamespace(registered=None, reports=[], params={})

    def run(live, production, runs=None):
        # MLflow runs by id; @production's is r3
        runs = runs or {"r3": {"historical": "train+val"}}
        path = tmp_path / "live.parquet"
        live.to_parquet(path)
        params = tmp_path / "params.yaml"
        params.write_text(f"train: {PARAMS}")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(retune, "LIVE_PATH", str(path))
        monkeypatch.setattr(retune, "COLUMNS", PROBABILITIES)
        monkeypatch.setattr(retune, "add_offline_features", lambda flights: flights)
        monkeypatch.setattr(retune, "report_to_github", lambda k, v: done.reports.append(v))
        monkeypatch.setattr(retune, "MlflowClient", lambda: SimpleNamespace(
            get_model_version_by_alias=lambda *a: SimpleNamespace(version="3", run_id="r3")))
        monkeypatch.setattr(retune, "load_model", lambda uri: production)
        monkeypatch.setattr(retune.mlflow, "get_run", lambda run_id: SimpleNamespace(
            data=SimpleNamespace(params=runs[run_id])))
        monkeypatch.setattr(retune.mlflow, "set_experiment", lambda name: None)
        monkeypatch.setattr(retune.mlflow, "start_run", lambda **kw: nullcontext())
        monkeypatch.setattr(retune.mlflow, "log_params", done.params.update)
        for name in ("set_tag", "log_metrics"):
            monkeypatch.setattr(retune.mlflow, name, lambda *a, **kw: None)
        monkeypatch.setattr(retune, "copy_artifacts", lambda run_id: None)

        def register(model, example, passed):
            done.registered = (model, passed)
            return "4"

        monkeypatch.setattr(retune, "register", register)
        retune.main()
        return done

    return run


def untuned():
    model = WeightedDecision(FixedProbabilities())
    model.classes_, model.weights_ = FixedProbabilities.classes_, np.ones(3)
    return model


def test_the_newest_flights_retune_the_weights_and_a_better_model_goes_to_staging(setup):
    done = setup(live_flights(days=20), untuned())  # 400 flights: gate 140 (7 days), tune 100

    model, passed = done.registered
    assert passed
    assert model.classifier is not None and (model.weights_[[0, 2]] > 1).all()
    assert model.weights_[1] == 1
    assert done.reports == []  # register() reports "passed" itself (replaced here)


def test_new_weights_that_label_the_same_flights_register_nothing(setup):
    # Different weights, same labels: not better, so logged but not registered
    tuned = WeightedDecision(FixedProbabilities()).fit(
        live_flights(days=5)[PROBABILITIES], live_flights(days=5).label)
    production = untuned()
    production.weights_ = tuned.weights_ * 1.01

    done = setup(live_flights(days=20), production)

    assert done.registered is None and done.reports == ["failed"]


def test_too_few_live_flights_skip_the_retune(setup):
    done = setup(live_flights(days=9), untuned())  # 180 flights: gate 140, 40 left to tune on

    assert done.registered is None and done.reports == ["skipped"]


def test_unchanged_weights_register_nothing(setup):
    production = WeightedDecision(FixedProbabilities()).fit(
        live_flights(days=5)[PROBABILITIES], live_flights(days=5).label)

    done = setup(live_flights(days=20), production)

    assert done.registered is None and done.reports == ["skipped"]


def test_a_model_without_decision_weights_is_left_alone(setup):
    done = setup(live_flights(days=20), FixedProbabilities())

    assert done.registered is None and done.reports == ["skipped"]


def test_a_retune_records_the_training_run_its_trees_come_from(setup):
    # @production (r3) is itself a retune of the training run r0
    runs = {"r3": {"base_run": "r0", "historical": "train+val"}, "r0": {"historical": "train+val"}}

    done = setup(live_flights(days=20), untuned(), runs)

    assert done.params["base_run"] == "r0"
    assert done.params["historical"] == "train+val"


def test_a_retune_of_a_training_run_records_that_run(setup):
    done = setup(live_flights(days=20), untuned(), {"r3": {"historical": "train"}})

    assert done.params["base_run"] == "r3" and done.params["historical"] == "train"
