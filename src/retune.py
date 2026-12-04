# Daily re-tune of the decision weights (retune.yml): the @production trees stay as they are and
# only the weights that turn their probabilities into a label are chosen again, on the newest
# labelled live flights. The weights follow the mix of delays, which changes faster than what
# the trees learned (a stormy week, the holidays), and choosing them takes seconds, against
# minutes and the whole pipeline for a retrain (train.py, only on alerts).
#
# Same live windows as train.py: the newest flights are the quality gate's, those just before
# them tune the weights. The gate is paired: both models share the trees, so they only label
# the borderline flights differently, and a fixed margin (as for retrains) would hide a real
# small gain. The re-tuned model must beat @production in retune_confidence (95%) of bootstrap
# resamples of the gate's flights. Only then is it registered, as @staging, and the workflow
# promotes it; otherwise the run is logged in MLflow and nothing is registered or deployed.
import os
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.sklearn import load_model

from monitor import drift
from src.export_live import OUT_PATH as LIVE_PATH
from src.features import BASE_PATH, add_offline_features
from src.models import COLUMNS, WeightedDecision
from src.train import (
    MODEL_NAME,
    evaluate,
    paired_wins,
    register,
    report_to_github,
    split_live,
    uses_decision_weights,
)


def skip(reason):
    print(f"No re-tune: {reason}")
    report_to_github("quality_gate", "skipped")


def copy_artifacts(run_id):
    # The API loads the base rates, and the monitor the drift reference, from the run of the
    # model it serves: the re-tuned model carries those of the run its trees come from
    with TemporaryDirectory() as folder:
        for name in (os.path.basename(BASE_PATH), drift.REFERENCE):
            try:
                path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=name,
                                                           dst_path=folder)
            except Exception:
                print(f"@production's run has no {name}")
                continue
            mlflow.log_artifact(path)


def main():
    load_dotenv()  # MLflow address and login from .env (in CI they come from secrets)
    with open("params.yaml") as f:
        params = yaml.safe_load(f)["train"]
    if not uses_decision_weights(params):
        return skip(f"train.imbalance is {params['imbalance']}, not decision_weights")

    _, live_tune, live_gate = split_live(pd.read_parquet(LIVE_PATH, dtype_backend="pyarrow"),
                                         params)
    if live_gate is None or live_tune is None:
        return skip(f"fewer than {params['gate_min_rows']:,} + {params['tune_min_rows']:,} "
                    "labelled live flights for the gate and the tuning")

    client = MlflowClient()
    base = client.get_model_version_by_alias(MODEL_NAME, "production")
    production = load_model(f"models:/{MODEL_NAME}@production")
    if not isinstance(production, WeightedDecision):
        return skip(f"@production (v{base.version}) has no decision weights")

    # The training run the trees come from: @production's own, or the one it was re-tuned from
    base_params = mlflow.get_run(base.run_id).data.params
    root_run = base_params.get("base_run", base.run_id)
    root_params = base_params if root_run == base.run_id else mlflow.get_run(root_run).data.params

    tune = add_offline_features(live_tune)
    model = WeightedDecision(production.classifier).fit(tune[COLUMNS], tune.label)
    if np.allclose(model.weights_, production.weights_):
        return skip(f"the newest flights choose the same weights as @production's "
                    f"({np.round(model.weights_, 2).tolist()})")

    gate = add_offline_features(live_gate)
    new, old = model.predict(gate[COLUMNS]), production.predict(gate[COLUMNS])
    gate_f1 = evaluate(gate.label, new)["macro_f1"]
    best = evaluate(gate.label, old)["macro_f1"]
    wins = paired_wins(gate.label, new, old)
    passed = gate_f1 > best and wins >= params["retune_confidence"]
    metrics = {"recent_macro_f1": gate_f1, "production_recent_macro_f1": best,
               "gate_bootstrap_wins": wins, "gate_flights_relabelled": float(np.mean(new != old))}
    for label, old, new in zip(model.classes_, production.weights_, model.weights_):
        metrics[f"decision_weight_{label}"] = new
        print(f"{label}: weight {old:.2f} -> {new:.2f}")
    print(f"macro-F1 on the {len(gate):,} gate flights: {gate_f1:.4f} "
          f"(@production v{base.version}: {best:.4f}), better in {wins:.0%} of resamples")

    mlflow.set_experiment(MODEL_NAME)
    with mlflow.start_run(run_name="retune"):
        mlflow.set_tag("retune_of", f"v{base.version}")
        mlflow.log_params({"model": params["model"], "imbalance": params["imbalance"],
                           "base_version": base.version, "base_run": root_run,
                           "historical": root_params.get("historical", ""),
                           "tuned_on": "live", "tune_flights": len(tune),
                           "tune_from": f"{tune.FL_DATE.min():%Y-%m-%d}",
                           "tune_to": f"{tune.FL_DATE.max():%Y-%m-%d}",
                           "gate_on": "live", "gate_rows": len(gate),
                           "retune_confidence": params["retune_confidence"]})
        mlflow.log_metrics(metrics)
        mlflow.set_tag("quality_gate", "passed" if passed else "failed")
        if not passed:
            # Logged for the record, but not registered: a version a day that nobody can use
            # would only fill the registry
            report_to_github("quality_gate", "failed")
            print("Not better than @production with enough confidence: nothing registered")
            return
        copy_artifacts(base.run_id)
        version = register(model, gate[COLUMNS].head(), passed)
    print(f"Version {version} (re-tuned v{base.version}) passed the gate and is now @staging")


if __name__ == "__main__":
    main()
