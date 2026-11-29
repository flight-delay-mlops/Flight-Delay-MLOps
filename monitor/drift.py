"""Drift: how far the live flights are from the flights the model was validated on.

train.py saves a reference with each model: for every watched column, its bins and the share of
validation flights in each one. The monitor puts the live flights in the same bins and compares
the two with the PSI (Population Stability Index).
"""
import numpy as np

REFERENCE = "drift_reference.json"  # name of the reference in the model's MLflow run

# The inputs we watch, plus the true class (label) and the model's answer (prediction)
CATEGORIES = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEP_TIME_BLK", "label", "prediction"]
NUMBERS = ["DISTANCE"]
COLUMNS = CATEGORIES + NUMBERS

# ORIGIN has about 350 airports: the biggest ones get a bin each, the rest share one
TOP_ORIGINS = 20


def reference(flights):
    """Bins and shares of each watched column of `flights` (a DataFrame with COLUMNS)."""
    ref = {}
    for column in CATEGORIES:
        counts = flights[column].value_counts()
        if column == "ORIGIN":
            counts = counts.head(TOP_ORIGINS)
        ref[column] = {"bins": [str(value) for value in counts.index]}
    for column in NUMBERS:
        # Ten bins with the same number of flights (deciles)
        deciles = np.quantile(flights[column].dropna().astype(float), np.linspace(0.1, 0.9, 9))
        ref[column] = {"edges": np.unique(deciles).tolist()}
    for column, spec in ref.items():
        spec["shares"] = shares(flights[column], spec)
    return ref


def shares(values, spec):
    """Share of `values` in each bin of `spec`, plus a last bin for everything else."""
    values = values.dropna()
    if "edges" in spec:
        index = np.digitize(values.astype(float), spec["edges"])
        counts = np.bincount(index, minlength=len(spec["edges"]) + 1)
    else:
        # A value the reference never saw (e.g. a new airline) falls in the last bin
        position = {value: i for i, value in enumerate(spec["bins"])}
        index = values.astype(str).map(position).fillna(len(spec["bins"])).astype(int)
        counts = np.bincount(index, minlength=len(spec["bins"]) + 1)
    return (counts / max(counts.sum(), 1)).tolist()


def psi(expected, actual):
    """PSI between two lists of shares: 0 is no change, above 0.25 usually counts as drift."""
    # An empty bin would make the log infinite, so it counts as a tiny share instead
    expected = np.clip(expected, 1e-4, None)
    actual = np.clip(actual, 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))
