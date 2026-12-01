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
