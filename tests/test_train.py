from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

import src.train as train
from src.train import (
    MODEL_NAME,
    choose_flights,
    evaluate,
    historical_splits,
    paired_wins,
    passes_gate,
    production_macro_f1,
    production_trained_on_holdout,
    report_to_github,
    split_for_tuning,
    split_live,
    split_newest,
)


def test_evaluate_perfect_predictions():
    y = pd.Series(["on_time", "moderate_delay", "severe_delay"])

    metrics = evaluate(y, y)

    assert metrics["accuracy"] == 1
    assert metrics["macro_f1"] == 1


def test_evaluate_always_on_time():
    # 8 of 10 flights on time: accuracy looks good, macro-F1 shows the delays are missed
    y_true = pd.Series(["on_time"] * 8 + ["moderate_delay", "severe_delay"])
    y_pred = pd.Series(["on_time"] * 10)

    metrics = evaluate(y_true, y_pred)

    assert metrics["accuracy"] == pytest.approx(0.8)
    assert metrics["f1_moderate_delay"] == 0
    assert metrics["f1_severe_delay"] == 0
    assert metrics["macro_f1"] == pytest.approx(metrics["f1_on_time"] / 3)


def test_tuning_flights_are_the_last_days_of_the_historical_ones():
    flights = pd.DataFrame({"FL_DATE": pd.date_range("2023-01-01", "2023-06-30")})
    params = {"tune_fallback_days": 91, "sample_rows": 20, "tune_rows": 10, "seed": 42}

    fit, tune = split_for_tuning(flights, params)

    assert (len(fit), len(tune)) == (20, 10)
    assert fit.FL_DATE.max() < pd.Timestamp("2023-04-01") <= tune.FL_DATE.min()


@pytest.mark.parametrize("imbalance, model, has_tune", [
    ("gradient_weights", "decision_forest", False),
    ("decision_weights", "decision_forest", True),
    ("decision_weights", "most_frequent", False),
])
def test_only_decision_weights_keep_flights_for_tuning(imbalance, model, has_tune):
    flights = pd.DataFrame({"FL_DATE": pd.date_range("2023-01-01", "2023-06-30")})
    params = {"imbalance": imbalance, "model": model, "tune_fallback_days": 91,
              "sample_rows": 80, "tune_rows": 10, "seed": 42}

    fit, tune = choose_flights(flights, params)

    assert len(fit) == 80
    assert (tune is not None) == has_tune
    # Without tuning, the last months also train the model
    assert (fit.FL_DATE.max() >= pd.Timestamp("2023-04-01")) != has_tune


LIVE_PARAMS = {"imbalance": "decision_weights", "model": "decision_forest",
               "gate_min_rows": 20, "gate_min_days": 7, "tune_min_rows": 30,
               "tune_max_days": 60, "tune_fallback_days": 91, "sample_rows": 80,
               "tune_rows": 10, "seed": 42}


def daily(start, end, per_day):
    return pd.DataFrame({"FL_DATE": pd.date_range(start, end).repeat(per_day)})


def test_newest_days_go_back_until_they_hold_enough_flights():
    flights = daily("2024-01-01", "2024-01-31", 2)

    older, newest = split_newest(flights, min_rows=9)  # 5 days hold 10 flights

    assert newest.FL_DATE.min() == pd.Timestamp("2024-01-27")
    assert older.FL_DATE.max() == pd.Timestamp("2024-01-26")
    assert len(older) + len(newest) == len(flights)


def test_newest_days_span_at_least_min_days_even_when_busy():
    older, newest = split_newest(daily("2024-01-01", "2024-01-31", 1000), min_rows=10, min_days=7)

    assert newest.FL_DATE.min() == pd.Timestamp("2024-01-25")  # 7 days, though 1 had enough


def test_newest_days_give_up_past_max_days():
    flights = daily("2024-01-01", "2024-03-31", 1)

    older, newest = split_newest(flights, min_rows=70, max_days=60)

    assert newest is None and older is flights


def test_live_flights_newest_first_gate_then_tuning_then_training():
    # 5 flights a day: the gate needs 20 flights and 7 days (Feb 23-29), the tuning 30 flights
    # (the 6 days before), the rest train the model
    older, tune, gate = split_live(daily("2024-01-01", "2024-02-29", 5), LIVE_PARAMS)

    assert gate.FL_DATE.min() == pd.Timestamp("2024-02-23")
    assert tune.FL_DATE.min() == pd.Timestamp("2024-02-17")
    assert tune.FL_DATE.max() == pd.Timestamp("2024-02-22")
    assert older.FL_DATE.max() == pd.Timestamp("2024-02-16")
    assert len(older) + len(tune) + len(gate) == 60 * 5


def test_too_few_live_flights_for_the_gate_leave_it_to_the_holdout():
    live = daily("2024-01-01", "2024-01-03", 5)  # 15 flights, 20 needed

    older, tune, gate = split_live(live, LIVE_PARAMS)

    assert gate is None and tune is None and len(older) == 15
    assert historical_splits({"fit_on_holdout": True}, live_gate=False) == ["train"]


def test_with_a_live_gate_the_holdout_trains_the_model_unless_kept_out():
    assert historical_splits({"fit_on_holdout": True}, live_gate=True) == ["train", "val"]
    assert historical_splits({"fit_on_holdout": False}, live_gate=True) == ["train"]


def test_enough_for_the_gate_but_not_the_tuning_leaves_the_tuning_to_history():
    older, tune, gate = split_live(daily("2024-01-01", "2024-01-10", 3), LIVE_PARAMS)

    assert gate is not None and tune is None
    fit, tune = choose_flights(daily("2023-01-01", "2023-06-30", 1), LIVE_PARAMS, None)
    assert fit.FL_DATE.max() < pd.Timestamp("2023-04-01") <= tune.FL_DATE.min()


def test_with_live_tuning_flights_the_model_learns_from_every_historical_month():
    flights = daily("2023-01-01", "2023-06-30", 1)
    live_tune = daily("2024-01-01", "2024-01-30", 1)

    fit, tune = choose_flights(flights, LIVE_PARAMS, live_tune)

    assert len(fit) == 80
    assert fit.FL_DATE.max() >= pd.Timestamp("2023-04-01")
    assert tune is live_tune


@pytest.mark.parametrize("imbalance, model", [("gradient_weights", "decision_forest"),
                                              ("decision_weights", "most_frequent")])
def test_without_decision_weights_no_live_flights_are_kept_for_tuning(imbalance, model):
    live = daily("2024-01-01", "2024-02-29", 5)

    older, tune, gate = split_live(live, {**LIVE_PARAMS, "imbalance": imbalance, "model": model})

    assert tune is None and len(older) + len(gate) == len(live)


@pytest.mark.parametrize("score, production, passed", [
    (0.43, None, True),     # nothing in production yet
    (0.43, 0.42, True),
    (0.424, 0.42, False),   # within the margin: could be noise
])
def test_a_new_model_must_beat_production_by_the_margin(score, production, passed):
    assert passes_gate(score, production, {"gate_margin": 0.005}) == passed


def test_paired_bootstrap_sees_a_small_consistent_gain():
    # 2,000 flights; the new model gets 30 more severe delays right and changes nothing else
    labels = np.array(["on_time"] * 1700 + ["moderate_delay"] * 200 + ["severe_delay"] * 100)
    old = labels.copy()
    old[1700:1950] = "on_time"  # misses every moderate delay and half the severe ones
    new = old.copy()
    new[1900:1930] = "severe_delay"

    assert paired_wins(labels, new, old) > 0.95
    assert paired_wins(labels, old, new) < 0.05
    assert paired_wins(labels, old, old) == 0  # a tie is not a win


def fake_mlflow(monkeypatch, runs, production_run="r1"):
    monkeypatch.setattr(train, "MlflowClient", lambda: SimpleNamespace(
        get_model_version_by_alias=lambda *a: SimpleNamespace(run_id=production_run)))
    monkeypatch.setattr(train.mlflow, "get_run", lambda run_id: SimpleNamespace(
        data=SimpleNamespace(params=runs[run_id])))


@pytest.mark.parametrize("runs, trained_on_it", [
    ({"r1": {"historical": "train+val"}}, True),
    ({"r1": {"historical": "train"}}, False),
    ({"r1": {}}, False),  # trained before the holdout could train
    # a retune: its trees come from the run it re-tuned
    ({"r1": {"base_run": "r0"}, "r0": {"historical": "train+val"}}, True),
    # a retune of a retune (from before retunes recorded the root run)
    ({"r1": {"base_run": "r2"}, "r2": {"base_run": "r0"}, "r0": {"historical": "train+val"}},
     True),
    ({"r1": {"base_run": "r2"}, "r2": {"base_run": "r0"}, "r0": {"historical": "train"}}, False),
])
def test_a_production_model_that_trained_on_the_holdout_is_not_gated_on_it(
        monkeypatch, runs, trained_on_it):
    fake_mlflow(monkeypatch, runs)

    assert production_trained_on_holdout() == trained_on_it


def test_the_gate_result_reaches_the_workflow_only_in_github_actions(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    report_to_github("quality_gate", "passed")  # locally: nothing to write to, no error

    outputs = tmp_path / "github_output"
    outputs.write_text("earlier=1\n")
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    report_to_github("quality_gate", "passed")

    assert outputs.read_text() == "earlier=1\nquality_gate=passed\n"


def test_the_gate_scores_production_on_live_flights_with_integer_distances(tmp_path, monkeypatch):
    # @production was saved with float distances; live flights arrive with integer ones
    # (as read from data/live.parquet), which MLflow refused before the gate cast them
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.chdir(tmp_path)  # artifacts go to ./mlruns
    X = pd.DataFrame({"DISTANCE": [100.0, 2000.0]})
    model = DummyClassifier(strategy="constant", constant="on_time").fit(X, ["on_time"] * 2)
    with mlflow.start_run():
        mlflow.sklearn.log_model(model, name="model", registered_model_name=MODEL_NAME,
                                 input_example=X)
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "production", 1)

    live = pd.DataFrame({"DISTANCE": [300, 900]}).convert_dtypes(dtype_backend="pyarrow")
    y = pd.Series(["on_time"] * 2)

    # Every flight right, so the same score as perfect predictions
    assert production_macro_f1(live, y) == evaluate(y, y)["macro_f1"]
