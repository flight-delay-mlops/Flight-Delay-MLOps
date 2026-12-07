# DVC stage: the live flights the leaderboard sent us whose true labels already arrived, taken
# from the API's live.db (api/live.py) into data/live.parquet. Training learns from them and the
# quality gate compares models on the most recent ones (src/train.py).
# On VM2 the database is on the flight-delay-data Docker volume; train.yml mounts it at /data.
import io
import json
import os
import sqlite3
from contextlib import closing

import pandas as pd

from src.prepare import FEATURES, LABELS

OUT_PATH = "data/live.parquet"


def db_path():
    return os.path.join(os.getenv("DATA_DIR", "/data"), "live.db")


def read_requests(path):
    # Read-only: the API keeps writing to it. Sandbox requests are January test flights, not
    # our real traffic, so they stay out (as in the monitor)
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        return db.execute("SELECT flights, labels, outcomes FROM requests "
                          "WHERE mode = 'live' AND labels IS NOT NULL").fetchall()


def to_flights(rows):
    # One row per flight: its fields, the true label and the arrival delay (which the feature
    # store needs, src/features.py)
    frames = []
    for flights, labels, outcomes in rows:
        frame = pd.read_json(io.StringIO(flights), orient="records")
        frame["label"] = json.loads(labels)
        outcomes = json.loads(outcomes or "[]") or [None] * len(frame)
        frame["ARR_DELAY"] = [(outcome or {}).get("ARR_DELAY") for outcome in outcomes]
        frames.append(frame)
    flights = pd.concat(frames, ignore_index=True)
    flights = flights.reindex(columns=FEATURES + ["label", "ARR_DELAY"])
    flights["FL_DATE"] = pd.to_datetime(flights.FL_DATE).dt.normalize()
    flights["ARR_DELAY"] = flights.ARR_DELAY.astype(float)
    # read_json turns whole-number distances (2475.0) into integers, but training, the API and
    # every saved model's schema have them as floats: a model saved with integer distances
    # rejects every request the API sends it
    flights["DISTANCE"] = flights.DISTANCE.astype(float)
    # Without a date a flight can't be placed in time (features, recent days); the leaderboard
    # may also resend a flight in another request
    flights = flights[flights.FL_DATE.notna() & flights.label.isin(LABELS)]
    return flights.drop_duplicates(subset=FEATURES).sort_values("FL_DATE", ignore_index=True)


def main():
    path = db_path()
    if not os.path.exists(path):
        # Away from VM2 (e.g. a laptop): keep the export that `dvc pull` brought, so the stages
        # after it don't change (dvc.yaml keeps the output with persist)
        if os.path.exists(OUT_PATH):
            print(f"No {path}: keeping the {OUT_PATH} from the DVC remote")
            return
        raise FileNotFoundError(f"no {path} (set DATA_DIR) and no {OUT_PATH} (run dvc pull)")

    rows = read_requests(path)
    if not rows:
        raise ValueError(f"no labelled live requests in {path}: nothing to train or compare on")
    flights = to_flights(rows)
    flights.to_parquet(OUT_PATH, index=False)
    print(f"{len(flights):,} labelled live flights, {flights.FL_DATE.min():%Y-%m-%d} "
          f"to {flights.FL_DATE.max():%Y-%m-%d}")


if __name__ == "__main__":
    main()
