# Feature screening: which candidate features improve macro-F1 over the current ones?
#
# Not part of the pipeline. Every rate is computed point-in-time like the feature store
# (src/features.py): the window ends the day before the flight's date. Each candidate group is
# added on its own to the current features, with the same split as train.py:
#   fit  = 1M flights sampled before 2023-04-01
#   tune = 200k flights of Apr-Jun 2023 (decision weights)
#   val  = all flights of Jul-Dec 2023
#
#   python -m experiments.feature_screen                      # builds the table once, then screens
#   python -m experiments.feature_screen --only tail_rates    # some groups only
#   python -m experiments.feature_screen --combine a b        # also groups a and b together
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.models import TensorFlowTrees, WeightedDecision
from src.prepare import LABELS, label_delays

CACHE = os.path.join(os.getenv("SCREEN_CACHE", "/tmp"), "feature_screen.parquet")
COLUMNS = ["FL_DATE", "OP_UNIQUE_CARRIER", "TAIL_NUM", "ORIGIN", "DEST", "CRS_DEP_TIME",
           "CRS_ARR_TIME", "CRS_ELAPSED_TIME", "DEP_TIME_BLK", "DISTANCE", "ARR_DELAY",
           "CANCELLED", "DIVERTED"]
SEED = 42
BLEND = 50  # like api/features.py BASE_FLIGHTS: sparse keys are pulled to the average rate


def load_raw():
    parts = [pd.read_csv(p, engine="pyarrow", usecols=COLUMNS)
             for p in sorted(glob.glob("data/raw/*.csv.gz"))]
    df = pd.concat(parts, ignore_index=True)
    df["FL_DATE"] = pd.to_datetime(df.FL_DATE)
    for c in ("OP_UNIQUE_CARRIER", "TAIL_NUM", "ORIGIN", "DEST", "DEP_TIME_BLK"):
        df[c] = df[c].astype("category")
    df["arrived"] = (df.CANCELLED == 0) & (df.DIVERTED == 0) & df.ARR_DELAY.notna()
    return df


def join_keys(df, keys):
    if len(keys) == 1:
        return df[keys[0]].astype(str)
    return df[keys].astype(str).agg("|".join, axis=1)


def window_rates(df, keys, days, name, blend=False):
    """Per key and day: avg delay and share 15+ late over the `days` days before that day."""
    arrived = df[df.arrived]
    key = join_keys(arrived, keys)
    daily = (pd.DataFrame({"k": key.values, "FL_DATE": arrived.FL_DATE.values,
                           "delay": arrived.ARR_DELAY.values,
                           "delayed": (arrived.ARR_DELAY >= 15).values})
             .groupby(["k", "FL_DATE"]).agg(n=("delay", "size"), delay=("delay", "sum"),
                                            delayed=("delayed", "sum"))
             .reset_index().sort_values("FL_DATE"))
    win = (daily.set_index("FL_DATE").groupby("k")[["n", "delay", "delayed"]]
           .rolling(f"{days}D", closed="left").sum().reset_index())
    if blend:
        avg_delay = daily.delay.sum() / daily.n.sum()
        avg_share = daily.delayed.sum() / daily.n.sum()
        n = win.n.fillna(0) + BLEND
        win[f"{name}_avg_delay"] = (win.delay.fillna(0) + BLEND * avg_delay) / n
        win[f"{name}_delayed_share"] = (win.delayed.fillna(0) + BLEND * avg_share) / n
    else:
        win[f"{name}_avg_delay"] = win.delay / win.n
        win[f"{name}_delayed_share"] = win.delayed / win.n
    out = win[["k", "FL_DATE", f"{name}_avg_delay", f"{name}_delayed_share"]]
    # The flights of a key and day: also the cancelled ones, and days the key had no arrivals
    # get the last window seen (as the online store would)
    all_key = join_keys(df, keys)
    left = pd.DataFrame({"k": all_key.values, "FL_DATE": df.FL_DATE.values,
                         "i": np.arange(len(df))})
    merged = pd.merge_asof(left.sort_values("FL_DATE"), out.sort_values("FL_DATE"),
                           on="FL_DATE", by="k", direction="backward")
    merged = merged.sort_values("i")
    return merged[[f"{name}_avg_delay", f"{name}_delayed_share"]].set_index(df.index)


def minutes(hhmm):
    return (hhmm // 100) * 60 + hhmm % 100


def rotation(df):
    """The aircraft's day, from the schedule only (cancelled flights included: known in advance)."""
    has_tail = df.TAIL_NUM.notna()
    s = df.loc[has_tail, ["TAIL_NUM", "FL_DATE", "CRS_DEP_TIME", "CRS_ARR_TIME", "ORIGIN",
                          "CRS_ELAPSED_TIME"]].copy()
    s["dep"] = minutes(s.CRS_DEP_TIME)
    s = s.sort_values(["TAIL_NUM", "FL_DATE", "dep"])
    g = s.groupby(["TAIL_NUM", "FL_DATE"], observed=True)
    s["leg"] = g.cumcount() + 1
    s["legs_today"] = g.dep.transform("size")
    prev_arr = g.CRS_ARR_TIME.shift(1)
    # The previous leg lands where this one leaves, so both times are in the same time zone
    s["turnaround"] = s.dep - minutes(prev_arr)
    s.loc[s.turnaround < -600, "turnaround"] += 1440  # landed before midnight, local
    s["block_before"] = g.CRS_ELAPSED_TIME.cumsum() - s.CRS_ELAPSED_TIME
    out = pd.DataFrame(index=df.index, columns=["leg", "legs_today", "turnaround", "block_before"],
                       dtype="float64")
    out.loc[s.index] = s[["leg", "legs_today", "turnaround", "block_before"]].astype("float64")
    return out


def build_table():
    t0 = time.time()
    df = load_raw()
    print(f"raw: {len(df):,} rows ({time.time() - t0:.0f}s)")
    df["ROUTE"] = (df.ORIGIN.astype(str) + "-" + df.DEST.astype(str)).astype("category")
    feats = {
        # current features
        "carrier30": window_rates(df, ["OP_UNIQUE_CARRIER"], 30, "OP_UNIQUE_CARRIER"),
        "origin30": window_rates(df, ["ORIGIN"], 30, "ORIGIN"),
        "route30": window_rates(df, ["ROUTE"], 30, "ROUTE"),
        # candidates
        "dest30": window_rates(df, ["DEST"], 30, "DEST"),
        "carrier_origin30": window_rates(df, ["OP_UNIQUE_CARRIER", "ORIGIN"], 30, "CARRIER_ORIGIN"),
        "carrier_dest30": window_rates(df, ["OP_UNIQUE_CARRIER", "DEST"], 30, "CARRIER_DEST"),
        "carrier7": window_rates(df, ["OP_UNIQUE_CARRIER"], 7, "CARRIER7"),
        "origin7": window_rates(df, ["ORIGIN"], 7, "ORIGIN7"),
        "tail30": window_rates(df, ["TAIL_NUM"], 30, "TAIL", blend=True),
        "flight_num30": window_rates(df, ["OP_UNIQUE_CARRIER", "ROUTE", "DEP_TIME_BLK"], 30,
                                     "SLOT", blend=True),
    }
    for name, f in feats.items():
        df = df.join(f)
        print(f"{name} done ({time.time() - t0:.0f}s)")
    df = df.join(rotation(df))
    df["month"] = df.FL_DATE.dt.month
    df["dow"] = df.FL_DATE.dt.dayofweek
    df["dep_min"] = minutes(df.CRS_DEP_TIME)
    df = df[df.arrived].copy()
    df["label"] = label_delays(df.ARR_DELAY).astype(str)
    df = df.drop(columns=["CANCELLED", "DIVERTED", "arrived", "CRS_DEP_TIME", "CRS_ARR_TIME"])
    df.to_parquet(CACHE)
    print(f"table: {len(df):,} rows -> {CACHE} ({time.time() - t0:.0f}s)")
    return df


def rates(prefix):
    return [f"{prefix}_avg_delay", f"{prefix}_delayed_share"]


BASE_CAT = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST", "DEP_TIME_BLK"]
BASE_NUM = ["DISTANCE"] + rates("OP_UNIQUE_CARRIER") + rates("ORIGIN") + rates("ROUTE")
GROUPS = {
    "dest_rates": rates("DEST"),
    "carrier_x_origin": rates("CARRIER_ORIGIN"),
    "carrier_x_dest": rates("CARRIER_DEST"),
    "carrier_7d": rates("CARRIER7"),
    "origin_7d": rates("ORIGIN7"),
    "tail_rates": rates("TAIL"),
    "slot_rates": rates("SLOT"),  # carrier + route + departure block: ~ the flight number
    "rotation": ["leg", "legs_today", "turnaround", "block_before"],
    "calendar": ["month", "dow", "dep_min"],
    # rotation pieces, for the ablation
    "leg_only": ["leg", "legs_today"],
    "turnaround_only": ["turnaround"],
    "block_before_only": ["block_before"],
    # turnaround without the impossible plans (< 30 min): those come from aircraft swapped
    # after a delay, since BTS records the tail that flew, not the one planned
    "turnaround_30plus": ["turnaround_30plus"],
}


def split(df):
    before = df[df.FL_DATE < "2023-04-01"].sample(n=1_000_000, random_state=SEED)
    tune = df[(df.FL_DATE >= "2023-04-01") & (df.FL_DATE < "2023-07-01")].sample(
        n=200_000, random_state=SEED)
    val = df[df.FL_DATE >= "2023-07-01"]
    return before, tune, val


class HGB:
    """Gradient boosting with the categories ordinal-encoded (top 254, the rest one bucket)."""

    def __init__(self, cats, nums):
        self.cats, self.nums = cats, nums

    def _x(self, df):
        return np.column_stack([self.enc.transform(df[self.cats].astype(str)),
                                df[self.nums].to_numpy("float64", na_value=np.nan)])

    def fit(self, df):
        self.enc = OrdinalEncoder(max_categories=254, handle_unknown="use_encoded_value",
                                  unknown_value=np.nan, encoded_missing_value=np.nan)
        self.enc.fit(df[self.cats].astype(str))
        self.model = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, max_leaf_nodes=63, early_stopping=False,
            categorical_features=list(range(len(self.cats))), random_state=SEED)
        self.model.fit(self._x(df), df.label)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self._x(X))


class Forest:
    """The production model (src/models.py decision_forest) on any set of columns."""

    def __init__(self, cats, nums):
        columns = ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore"), cats),
            ("numbers", make_pipeline(SimpleImputer(), StandardScaler()), nums),
        ])
        self.cols = cats + nums
        self.model = make_pipeline(columns, TensorFlowTrees(trees=5, depth=5, seed=SEED))

    def fit(self, df):
        X = df[self.cols].copy()
        for c in X.select_dtypes("category"):
            X[c] = X[c].astype(str)
        self.model.fit(X, df.label)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        X = X[self.cols].copy()
        for c in X.select_dtypes("category"):
            X[c] = X[c].astype(str)
        return np.concatenate([self.model.predict_proba(X[i:i + 500_000])
                               for i in range(0, len(X), 500_000)])


def score(name, model, tune, val, cols):
    tuned = WeightedDecision(model).fit(tune[cols], tune.label)
    pred = tuned.predict(val[cols])
    f1 = f1_score(val.label, pred, labels=LABELS, average=None)
    rec = recall_score(val.label, pred, labels=LABELS, average=None)
    row = {"features": name, "macro_f1": f1.mean(),
           **{f"f1_{label}": v for label, v in zip(LABELS, f1)},
           "recall_moderate": rec[1], "recall_severe": rec[2]}
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    return row


def screen(df, groups, model_type=HGB):
    fit, tune, val = split(df)
    rows = []
    for name, extra in [("current", [])] + list(groups.items()):
        t0 = time.time()
        nums = BASE_NUM + extra
        model = model_type(BASE_CAT, nums).fit(fit)
        rows.append(score(name, model, tune, val, BASE_CAT + nums))
        print(f"  {name}: {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--only", nargs="*", help="group names to screen (default all)")
    parser.add_argument("--combine", nargs="*", help="also screen these groups together")
    parser.add_argument("--forest", action="store_true", help="the TF forest instead of HGB")
    args = parser.parse_args()
    df = build_table() if args.rebuild or not os.path.exists(CACHE) else pd.read_parquet(CACHE)
    df["turnaround_30plus"] = df.turnaround.where(df.turnaround >= 30)
    groups = {k: v for k, v in GROUPS.items() if not args.only or k in args.only}
    if args.combine:
        groups["+".join(args.combine)] = sum((GROUPS[g] for g in args.combine), [])
    result = screen(df, groups, Forest if args.forest else HGB)
    base = result.loc[result.features == "current", "macro_f1"].item()
    result["delta"] = result.macro_f1 - base
    print(result.sort_values("delta", ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
