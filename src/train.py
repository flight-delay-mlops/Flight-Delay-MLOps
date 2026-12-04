# Trains the model chosen in params.yaml on the prepared data plus the labelled live flights,
# and logs everything to MLflow. The models themselves are in src/models.py.
import json
import os

import mlflow
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import accuracy_score, f1_score

from monitor import drift
from src.export_live import OUT_PATH as LIVE_PATH
from src.features import BASE_PATH, add_offline_features
from src.models import (
    BASELINES,
    CATEGORIES,
    COLUMNS,
    WeightedDecision,
    _macro_f1,
    build_model,
)
from src.prepare import LABELS

MODEL_NAME = "flight-delay"

# The two ways to deal with the rare delay classes (src/README.md)
IMBALANCE = ("gradient_weights", "decision_weights")

# MLflow saves the model with skops, which only loads types it was told are safe: the numpy
# dtype that the one-hot encoder stores, the TensorFlow trees, the decision weights and the
# function that turns dates into calendar features
SKOPS_TRUSTED_TYPES = ["numpy.dtype", "src.models.TensorFlowTrees",
                       "src.models.WeightedDecision", "src.models.calendar"]


def evaluate(y_true, y_pred):
    # Macro-F1 weighs the three classes equally, so a model that ignores
    # the delays scores badly even with a high accuracy
    per_class = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": per_class.mean(),
    }
    for label, f1 in zip(LABELS, per_class):
        metrics[f"f1_{label}"] = f1
    return metrics


def data_md5():
    # Hash of data/prepared as recorded by DVC, to trace each run back to its exact data
    with open("dvc.lock") as f:
        lock = yaml.safe_load(f)
    return lock["stages"]["prepare"]["outs"][0]["md5"]


def load_flights(split):
    # Only the columns the models need, with pyarrow types to keep memory low
    return pd.read_parquet(f"data/prepared/{split}.parquet", dtype_backend="pyarrow",
                           columns=CATEGORIES + ["DISTANCE", "FL_DATE", "label"])


def uses_decision_weights(params):
    # The baselines have nothing to tune
    return params["imbalance"] == "decision_weights" and params["model"] not in BASELINES


def split_newest(flights, min_rows, min_days=1, max_days=None):
    """Split off the newest days of flights: back one day at a time until they hold at least
    min_rows flights and span at least min_days days. Returns (older, newest), or (flights, None)
    if that can't be done within max_days days of the newest one.

    Counting flights instead of days keeps the windows big enough to score on, whatever the
    traffic: with many live flights they are a few days long, with few they reach further back.
    """
    if flights.empty:
        return flights, None
    # numpy dates: the live flights come with Arrow types, which have no day arithmetic
    days = pd.to_datetime(flights.FL_DATE).astype("datetime64[ns]").dt.normalize()
    per_day = days.value_counts().sort_index(ascending=False)  # newest day first
    span = (per_day.index[0] - per_day.index).days + 1
    enough = (per_day.cumsum().to_numpy() >= min_rows) & (span >= min_days)
    if max_days is not None:
        enough &= span <= max_days
    if not enough.any():
        return flights, None
    is_newest = days >= per_day.index[enough.argmax()]
    return flights[~is_newest], flights[is_newest]


def split_live(live, params):
    """The labelled live flights: (to train on, to tune the decision weights on, quality gate).

    The newest ones are the quality gate's, those just before them tune the weights, and the
    rest train the model. Tune or gate are None when there are too few live flights for them.
    """
    older, gate = split_newest(live, params["gate_min_rows"], params["gate_min_days"])
    if not uses_decision_weights(params):
        return older, None, gate
    older, tune = split_newest(older, params["tune_min_rows"], max_days=params["tune_max_days"])
    return older, tune, gate


def historical_splits(params, live_gate):
    # The 2023 holdout (Jul-Dec) chooses between models until there are enough live flights for
    # the gate. From then on it isn't needed for that, and as the newest historical flights, the
    # closest to the live ones, it trains the model too (fit_on_holdout: false keeps it out, to
    # compare experiments on it)
    return ["train", "val"] if live_gate and params["fit_on_holdout"] else ["train"]


def load_pool(splits):
    return pd.concat([load_flights(split) for split in splits], ignore_index=True)


def split_for_tuning(flights, params):
    # Without enough live flights, the last tune_fallback_days of the historical flights choose
    # the decision weights, and the model is fitted only on flights before them
    dates = pd.to_datetime(flights.FL_DATE).astype("datetime64[ns]")
    is_tune = dates > dates.max() - pd.Timedelta(params["tune_fallback_days"], unit="D")
    fit, tune = flights[~is_tune], flights[is_tune]
    return (fit.sample(n=params["sample_rows"], random_state=params["seed"]),
            tune.sample(n=params["tune_rows"], random_state=params["seed"]))


def choose_flights(flights, params, live_tune=None):
    # Flights to fit the model on, and to tune the decision weights on (None if not used).
    # Weighted gradients, or weights tuned on live flights, need none of the historical flights,
    # so the model can learn from all of them. Uniform sample: every season counts the same
    # (giving recent months more weight did worse, src/README.md)
    if uses_decision_weights(params) and live_tune is None:
        return split_for_tuning(flights, params)
    return flights.sample(n=params["sample_rows"], random_state=params["seed"]), live_tune


def paired_wins(labels, new, old, rounds=1000, seed=42):
    """Share of bootstrap resamples of the flights in which `new` labels them with a higher
    macro-F1 than `old`. Both label the same flights, so most noise cancels out: only the
    flights they label differently move the difference."""
    classes = np.sort(LABELS)  # searchsorted needs them sorted
    y, a, b = (np.searchsorted(classes, np.asarray(x, dtype=object).astype(str))
               for x in (labels, new, old))
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        wins += _macro_f1(y[i], a[i], len(classes)) > _macro_f1(y[i], b[i], len(classes))
    return wins / rounds


def passes_gate(score, production, params):
    # By a margin: on ~20,000 flights macro-F1 moves by about that much from noise alone
    return production is None or score > production + params["gate_margin"]


def predict_proba(model, X):
    # In chunks of 500k flights, which keeps memory low
    return np.concatenate([model.predict_proba(X[start:start + 500_000])
                           for start in range(0, len(X), 500_000)])


def production_macro_f1(X, y):
    # Macro-F1 of the model the API serves now on these flights, or None before anything was
    # promoted. Loaded like the API loads it, so it picks the columns it was trained on
    try:
        production = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@production")
    except MlflowException:
        return None
    # Live flights have integer distances, and the model's schema only accepts floats there
    return evaluate(y, production.predict(X.astype({"DISTANCE": float})))["macro_f1"]


def production_trained_on_holdout():
    # Whether @production's run fitted on the 2023 holdout (train.fit_on_holdout with a live gate).
    # Its score there would look too good, so the holdout can't be its gate. Retunes keep the
    # trees of the training run they came from (base_run, followed back to the root)
    try:
        version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "production")
    except MlflowException:
        return False
    params = mlflow.get_run(version.run_id).data.params
    for _ in range(50):  # a retune of a retune...: back to the training run (bounded, in case)
        if "base_run" not in params:
            break
        params = mlflow.get_run(params["base_run"]).data.params
    return "val" in params.get("historical", "").split("+")


def report_to_github(name, value):
    # A step output for the workflow (train.yml promotes the model when the gate passed).
    # GITHUB_OUTPUT only exists in GitHub Actions, so locally this does nothing
    path = os.getenv("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as f:
            f.write(f"{name}={value}\n")


def register(model, input_example, passed):
    """Register the model logged in the active run and, if it passed the quality gate, make it
    @staging. Every version stays in the registry, tagged with whether it passed. Promoting
    @staging to @production is a separate step (promote.py), which the workflow runs if it passed.
    """
    # code_paths: the saved model carries src/ with it. The TensorFlow trees need fdt.py and
    # forest.py to load, and the API image only has api/
    info = mlflow.sklearn.log_model(model, name="model", registered_model_name=MODEL_NAME,
                                    input_example=input_example,
                                    skops_trusted_types=SKOPS_TRUSTED_TYPES, code_paths=["src"])
    client = MlflowClient()
    version = info.registered_model_version
    result = "passed" if passed else "failed"
    client.set_model_version_tag(MODEL_NAME, version, "quality_gate", result)
    report_to_github("quality_gate", result)
    if passed:
        client.set_registered_model_alias(MODEL_NAME, "staging", version)
    return version


def main():
    load_dotenv()  # MLflow address and login from .env (in CI they come from secrets)
    with open("params.yaml") as f:
        params = yaml.safe_load(f)["train"]
    if params["imbalance"] not in IMBALANCE:
        raise ValueError(f"unknown imbalance {params['imbalance']!r} in params.yaml")

    # Split the live flights, then fit on a sample of the historical ones (plus the older live
    # ones) and free it before loading anything else: the runner VM has 4 GB. Each flight gets
    # the delay rates from the offline feature store, as they were before its date
    live = pd.read_parquet(LIVE_PATH, dtype_backend="pyarrow")
    live, live_tune, live_gate = split_live(live, params)
    splits = historical_splits(params, live_gate is not None)
    train, tune = choose_flights(load_pool(splits), params, live_tune)
    # For MLflow: which flights chose the decision weights and which ones the gate compared on
    tuned_on = "none" if tune is None else "live" if live_tune is not None else "historical"
    gate_on = "live" if live_gate is not None else "holdout"
    tune_rows = 0 if tune is None else len(tune)
    # All the older live flights are added to the sample: they are the closest to what the API
    # is asked about now
    train = add_offline_features(pd.concat([train, live[train.columns]], ignore_index=True))
    train_rows = len(train)
    power = params["class_weight_power"] if params["imbalance"] == "gradient_weights" else 0.0
    model = build_model(params["model"], params["seed"], power)
    model.fit(train[COLUMNS], train.label)
    del train
    if tune is not None:
        tune = add_offline_features(tune)
        model = WeightedDecision(model).fit(tune[COLUMNS], tune.label)
    del tune

    # The 2023 holdout, for the drift reference and, when the model didn't train on it, its score
    val = add_offline_features(load_flights("val"))
    X_val, y_val = val[COLUMNS], val.label
    probabilities = predict_proba(model, X_val)
    y_pred = model.classes_[probabilities.argmax(axis=1)]
    metrics = evaluate(y_val, y_pred)
    if isinstance(model, WeightedDecision):
        # The untuned score shows how much the decision weights are worth
        untuned = metrics["macro_f1"]
        y_pred = model.classes_[(probabilities * model.weights_).argmax(axis=1)]
        metrics = {**evaluate(y_val, y_pred), "macro_f1_untuned": untuned}
        for label, weight in zip(model.classes_, model.weights_):
            metrics[f"decision_weight_{label}"] = weight
    if "val" in splits:
        # Scores on flights it trained on would only look good: keep the weights, drop the rest
        metrics = {k: v for k, v in metrics.items() if k.startswith("decision_weight_")}

    # Quality gate: the new model and @production on flights neither was trained on. The newest
    # live flights (the traffic we are scored on) once there are enough, the holdout until then
    if live_gate is not None:
        gate = add_offline_features(live_gate)
        gate_f1 = evaluate(gate.label, model.predict(gate[COLUMNS]))["macro_f1"]
        best = production_macro_f1(gate.drop(columns=["label", "ARR_DELAY"]), gate.label)
        gate_rows = len(gate)
    else:
        gate_f1 = evaluate(y_val, y_pred)["macro_f1"]
        best = production_macro_f1(val.drop(columns=["label"]), y_val)
        gate_rows = len(val)
        if best is not None and production_trained_on_holdout():
            # E.g. live.db was reset: the live flights are too few for the gate again, and
            # @production trained on the holdout. Comparing there would be unfair either way,
            # so nothing is promoted automatically: promote by hand if the scores justify it
            print("::warning::@production trained on the 2023 holdout, so the holdout can't "
                  "be the gate: the new model is registered but not made @staging")
            gate_on = "holdout (production trained on it)"
    metrics["recent_macro_f1"] = gate_f1
    if best is not None:
        metrics["production_recent_macro_f1"] = best
    print(json.dumps(metrics, indent=2))

    mlflow.set_experiment(MODEL_NAME)
    with mlflow.start_run(run_name=params["model"]):
        mlflow.log_params({**params, "train_rows": train_rows, "live_train_rows": len(live),
                           "historical": "+".join(splits), "gate_on": gate_on,
                           "gate_rows": gate_rows, "val_rows": len(y_val),
                           "tune_flights": tune_rows, "tuned_on": tuned_on})
        mlflow.set_tag("data_md5", data_md5())
        mlflow.log_metrics(metrics)
        if "val" not in splits:
            confusion = pd.crosstab(y_val, y_pred, rownames=["true"], colnames=["predicted"])
            mlflow.log_text(confusion.to_csv(), "confusion_matrix.csv")
        # What the monitor compares live flights against: how the holdout flights, their
        # labels and this model's answers are spread (monitor/drift.py). When it trained on
        # some of them its answers there are a little better than on new flights, but the
        # flights and labels the monitor mostly watches are the same either way
        watched = val[[column for column in drift.COLUMNS if column in val]]
        mlflow.log_dict(drift.reference(watched.assign(prediction=y_pred)), drift.REFERENCE)
        # Where the API's feature store starts from; it downloads it with the model
        mlflow.log_artifact(BASE_PATH)
        passed = passes_gate(gate_f1, best, params) and not gate_on.startswith("holdout (")
        version = register(model, X_val.head(), passed)

    if passed:
        print(f"Version {version} passed the quality gate and is now @staging")
    elif not gate_on.startswith("holdout ("):
        print(f"Version {version} (macro-F1 {gate_f1:.3f} on the {gate_on} gate) doesn't beat "
              f"@production ({best:.3f}) by {params['gate_margin']}: @staging stays where it was")


if __name__ == "__main__":
    main()
