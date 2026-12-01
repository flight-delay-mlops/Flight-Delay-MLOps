import mlflow
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from src.train import (
    MODEL_NAME,
    choose_flights,
    evaluate,
    production_macro_f1,
    report_to_github,
    split_for_tuning,
    split_live_tuning,
    split_recent,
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


def test_tuning_flights_come_after_the_ones_the_model_is_fitted_on():
    flights = pd.DataFrame({"FL_DATE": pd.date_range("2023-01-01", "2023-06-30")})
    params = {"tune_start": "2023-04-01", "sample_rows": 20, "tune_rows": 10, "seed": 42}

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
    params = {"imbalance": imbalance, "model": model, "tune_start": "2023-04-01",
              "sample_rows": 80, "tune_rows": 10, "seed": 42}

    fit, tune = choose_flights(flights, params)

    assert len(fit) == 80
    assert (tune is not None) == has_tune
    # Without tuning, the last months also train the model
    assert (fit.FL_DATE.max() >= pd.Timestamp("2023-04-01")) != has_tune


LIVE_PARAMS = {"imbalance": "decision_weights", "model": "decision_forest", "tune_days": 30,
               "tune_min_rows": 20, "tune_start": "2023-04-01", "sample_rows": 80,
               "tune_rows": 10, "seed": 42}


def test_the_live_flights_before_the_gate_days_tune_the_decision_weights():
    # Two flights a day from January 1 to February 29: February 23-29 are the quality gate's,
    # the 30 days before them tune the weights, and the rest join the training flights
    live = pd.DataFrame({"FL_DATE": pd.date_range("2024-01-01", "2024-02-29").repeat(2)})
    live, recent = split_recent(live, days=7)

    older, tune = split_live_tuning(live, LIVE_PARAMS)

    assert tune.FL_DATE.min() == pd.Timestamp("2024-01-24")
    assert tune.FL_DATE.max() == pd.Timestamp("2024-02-22") < recent.FL_DATE.min()
    assert older.FL_DATE.max() == pd.Timestamp("2024-01-23")
    assert len(older) + len(tune) == len(live)


def test_with_live_tuning_flights_the_model_learns_from_every_training_month():
    flights = pd.DataFrame({"FL_DATE": pd.date_range("2023-01-01", "2023-06-30")})
    live_tune = pd.DataFrame({"FL_DATE": pd.date_range("2024-01-01", "2024-01-30")})

    fit, tune = choose_flights(flights, LIVE_PARAMS, live_tune)

    assert len(fit) == 80
    assert fit.FL_DATE.max() >= pd.Timestamp("2023-04-01")
    assert tune is live_tune


def test_too_few_live_flights_leave_the_tuning_to_the_2023_months():
    live = pd.DataFrame({"FL_DATE": pd.date_range("2024-01-01", "2024-01-10")})

    older, tune = split_live_tuning(live, LIVE_PARAMS)  # 10 flights, 20 needed

    assert tune is None and len(older) == 10
    fit, tune = choose_flights(pd.DataFrame({"FL_DATE": pd.date_range("2023-01-01", "2023-06-30")}),
                               LIVE_PARAMS, None)
    assert fit.FL_DATE.max() < pd.Timestamp("2023-04-01") <= tune.FL_DATE.min()


@pytest.mark.parametrize("imbalance, model", [("gradient_weights", "decision_forest"),
                                              ("decision_weights", "most_frequent")])
def test_without_decision_weights_every_live_flight_trains_the_model(imbalance, model):
    live = pd.DataFrame({"FL_DATE": pd.date_range("2024-01-01", "2024-02-29")})

    older, tune = split_live_tuning(live, {**LIVE_PARAMS, "imbalance": imbalance, "model": model})

    assert tune is None and len(older) == len(live)


def test_the_last_days_of_live_flights_are_kept_for_the_quality_gate():
    flights = pd.DataFrame({"FL_DATE": pd.date_range("2024-02-01", "2024-02-20")})

    older, recent = split_recent(flights, days=7)

    assert recent.FL_DATE.dt.strftime("%m-%d").tolist() == [f"02-{day}" for day in range(14, 21)]
    assert older.FL_DATE.max() == pd.Timestamp("2024-02-13")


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
