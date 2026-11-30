"""Monitor: the API's live performance and drift, as Prometheus metrics on port 9000.

The API keeps every live request of the leaderboard in live.db, with our predictions and, once
they arrive on /labels, the true labels (api/live.py). On every Prometheus scrape this reads the
requests of the last WINDOW_HOURS (read-only) and reports:
  - macro-F1, accuracy and severe-delay recall of the flights whose labels arrived, overall and
    per airline and origin airport
  - the drift (PSI) of the inputs, the predictions and the true labels, against the reference
    saved with the @production model (monitor/drift.py)
  - the version of that @production model
Sandbox requests are left out: they are January test flights, not our real traffic.
"""
import io
import json
import logging
import os
import sqlite3
import time
from contextlib import closing
from functools import cache

import mlflow
import pandas as pd
from mlflow import MlflowClient
from prometheus_client import start_http_server
from prometheus_client.core import REGISTRY, GaugeMetricFamily
from sklearn.metrics import accuracy_score, f1_score, recall_score

from monitor import drift

logger = logging.getLogger("monitor")

LABELS = ["on_time", "moderate_delay", "severe_delay"]
MODEL_NAME = "flight-delay"
WINDOW_HOURS = int(os.getenv("WINDOW_HOURS", "24"))
# A group needs this many labelled flights in the window: F1 on a handful of flights is noise
MIN_FLIGHTS = 200
TOP_ORIGINS = 20  # performance of the 20 busiest origin airports in the window


def load_window():
    """Live flights of the last WINDOW_HOURS, with our prediction and, if it arrived, the label."""
    path = os.path.join(os.getenv("DATA_DIR", "/data"), "live.db")
    if not os.path.exists(path):  # no request has arrived yet
        return pd.DataFrame()
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT flights, predictions, labels FROM requests "
                          "WHERE mode = 'live' AND received_at >= datetime('now', ?)",
                          (f"-{WINDOW_HOURS} hours",)).fetchall()
    frames = []
    for flights, predictions, labels in rows:
        frame = pd.read_json(io.StringIO(flights), orient="records")
        frame["prediction"] = json.loads(predictions)
        frame["label"] = json.loads(labels) if labels else None
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def scores(flights):
    """Macro-F1, accuracy and severe-delay recall of labelled flights."""
    true, predicted = flights.label, flights.prediction
    return {
        "macro_f1": f1_score(true, predicted, labels=LABELS, average="macro", zero_division=0),
        "accuracy": accuracy_score(true, predicted),
        "severe_recall": recall_score(true, predicted, labels=["severe_delay"], average="macro",
                                      zero_division=0),
    }


@cache
def load_reference(run_id):
    # Downloaded once per model: it only changes when @production moves to another version
    return mlflow.artifacts.load_dict(f"runs:/{run_id}/{drift.REFERENCE}")


def production_model():
    """The @production version and its drift reference (None for what can't be had)."""
    try:
        version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "production")
    except Exception:
        # MLflow down: no version or drift this time, but the performance metrics still go out
        logger.warning("Can't reach the @production model in MLflow", exc_info=True)
        return None, None
    try:
        return int(version.version), load_reference(version.run_id)
    except Exception:
        # A model trained before train.py saved references has none
        logger.warning("No drift reference for @production (v%s)", version.version)
        return int(version.version), None


def gauge(name, description, value):
    metric = GaugeMetricFamily(name, description)
    metric.add_metric([], value)
    return metric


def by_group(flights, column, label, groups):
    """Macro-F1 of each group of `column` with enough labelled flights."""
    metric = GaugeMetricFamily(f"flight_macro_f1_by_{label}",
                               f"Live macro-F1 per {label} (groups with {MIN_FLIGHTS}+ flights)",
                               labels=[label])
    for group in groups:
        rows = flights[flights[column] == group]
        if len(rows) >= MIN_FLIGHTS:
            metric.add_metric([str(group)], scores(rows)["macro_f1"])
    return metric


class LiveMetrics:
    """Computes every metric from live.db each time Prometheus asks for them."""

    def collect(self):
        version, reference = production_model()
        if version is not None:
            # On the dashboard, a change of model explains a jump in the other metrics
            yield gauge("flight_production_version", "Version of the @production model", version)

        flights = load_window()
        yield gauge("flight_live_flights", "Live flights received in the window", len(flights))
        if flights.empty:
            return

        labelled = flights.dropna(subset=["label"])
        yield gauge("flight_labelled_flights", "Live flights whose true label arrived",
                    len(labelled))
        if not labelled.empty:
            for name, value in scores(labelled).items():
                yield gauge(f"flight_{name}", f"Live {name.replace('_', ' ')}", value)
            yield by_group(labelled, "OP_UNIQUE_CARRIER", "airline",
                           labelled.OP_UNIQUE_CARRIER.unique())
            yield by_group(labelled, "ORIGIN", "origin",
                           labelled.ORIGIN.value_counts().index[:TOP_ORIGINS])

        if reference is None:
            return
        psi = GaugeMetricFamily("flight_drift_psi", "PSI of live flights against the model's "
                                "validation flights (above 0.25: drift)", labels=["column"])
        for column, spec in reference.items():
            # The true labels only exist for labelled flights; everything else for all of them
            values = (labelled if column == "label" else flights)[column]
            if not values.empty:
                psi.add_metric([column], drift.psi(spec["shares"], drift.shares(values, spec)))
        yield psi


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    REGISTRY.register(LiveMetrics())
    start_http_server(9000)
    logger.info("Serving metrics on :9000/metrics (window: %d hours)", WINDOW_HOURS)
    while True:  # the metrics server runs in a background thread
        time.sleep(3600)
