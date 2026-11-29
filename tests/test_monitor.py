import pandas as pd
import pytest

from api import live
from monitor import drift, main


def flights(n, carrier="AA", origin="JFK"):
    return pd.DataFrame({"OP_UNIQUE_CARRIER": [carrier] * n, "ORIGIN": [origin] * n,
                         "DEP_TIME_BLK": ["0900-0959"] * n, "DISTANCE": range(100, 100 + n)})


def metrics(collected):
    # {name: value} for plain gauges, {name: {label: value}} for gauges with a label
    out = {}
    for metric in collected:
        for sample in metric.samples:
            if sample.labels:
                out.setdefault(sample.name, {})[next(iter(sample.labels.values()))] = sample.value
            else:
                out[sample.name] = sample.value
    return out


def test_psi_is_zero_for_the_same_shares_and_large_for_a_shift():
    assert drift.psi([0.5, 0.5], [0.5, 0.5]) == 0
    assert drift.psi([0.9, 0.1], [0.1, 0.9]) > 0.25


def test_unknown_categories_fall_in_the_last_bin():
    spec = {"bins": ["AA", "DL"]}
    assert drift.shares(pd.Series(["AA", "AA", "XX", "YY"]), spec) == [0.5, 0, 0.5]


def test_reference_flights_have_no_drift_against_themselves():
    data = flights(300).assign(label="on_time", prediction="on_time")
    reference = drift.reference(data)
    assert set(reference) == set(drift.COLUMNS)
    for column, spec in reference.items():
        assert drift.psi(spec["shares"], drift.shares(data[column], spec)) == pytest.approx(0)


def test_metrics_cover_live_requests_only(monkeypatch):
    # 300 live AA flights, all right, and 300 sandbox flights that must not count
    live.save_request("live-1", "live", flights(300), ["on_time"] * 300)
    live.save_labels("live-1", ["on_time"] * 300, [0] * 300)
    live.save_request("sandbox-1", "sandbox", flights(300, carrier="DL"), ["on_time"] * 300)
    reference = drift.reference(flights(300, carrier="DL").assign(label="severe_delay",
                                                                   prediction="severe_delay"))
    monkeypatch.setattr(main, "production_model", lambda: (7, reference))

    values = metrics(main.LiveMetrics().collect())

    assert values["flight_live_flights"] == 300
    assert values["flight_labelled_flights"] == 300
    assert values["flight_accuracy"] == 1
    assert values["flight_production_version"] == 7
    assert values["flight_macro_f1_by_airline"] == {"AA": pytest.approx(1 / 3)}  # 1 of 3 classes
    # Live is all AA and on time, the reference all DL and severe: clear drift
    assert values["flight_drift_psi"]["OP_UNIQUE_CARRIER"] > 0.25
    assert values["flight_drift_psi"]["label"] > 0.25


def test_metrics_without_traffic(monkeypatch):
    # The model's version shows even before the first request
    monkeypatch.setattr(main, "production_model", lambda: (7, None))
    assert metrics(main.LiveMetrics().collect()) == {"flight_production_version": 7,
                                                     "flight_live_flights": 0}


def test_api_metrics_are_served_with_latencies_up_to_30_s(client):
    # /metrics must not be empty (Feast once made it so), and the dashboard and the slow-API
    # alert need latency buckets above 1 s, up to the leaderboard's 30 s timeout
    client.get("/health")
    assert 'http_request_duration_seconds_bucket{handler="/health",le="30.0"' in \
        client.get("/metrics").text
