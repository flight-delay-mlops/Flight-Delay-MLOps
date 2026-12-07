import pandas as pd
import pytest

from api import live
from src import export_live


def flights(*dates):
    return pd.DataFrame({"FL_DATE": [pd.Timestamp(day).date() for day in dates],
                         "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DEST": "LAX",
                         "OP_CARRIER_FL_NUM": range(len(dates)), "DISTANCE": 2475.0})


def test_exports_only_labelled_live_flights():
    # conftest points DATA_DIR at an empty folder, so the API writes a fresh live.db there
    live.save_request("labelled", "live", flights("2024-02-01", "2024-02-02"),
                      ["on_time", "on_time"])
    live.save_labels("labelled", ["on_time", "severe_delay"],
                     [{"ARR_DELAY": -3.0}, {"ARR_DELAY": 95.0}])
    live.save_request("no-labels-yet", "live", flights("2024-02-03"), ["on_time"])
    live.save_request("sandbox", "sandbox", flights("2024-01-05"), ["on_time"])
    live.save_labels("sandbox", ["on_time"], [{"ARR_DELAY": 0.0}])

    exported = export_live.to_flights(export_live.read_requests(export_live.db_path()))

    assert exported.label.tolist() == ["on_time", "severe_delay"]
    assert exported.ARR_DELAY.tolist() == [-3.0, 95.0]
    assert exported.FL_DATE.tolist() == [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-02-02")]
    # Floats like in training and the API, though the leaderboard sends 2475.0 as JSON
    assert exported.DISTANCE.dtype == float


def test_a_flight_sent_twice_is_exported_once_and_labels_without_outcomes_are_kept():
    for request_id in ("first", "again"):
        live.save_request(request_id, "live", flights("2024-02-01"), ["on_time"])
        live.save_labels(request_id, ["moderate_delay"], [])

    exported = export_live.to_flights(export_live.read_requests(export_live.db_path()))

    assert len(exported) == 1
    assert exported.label[0] == "moderate_delay"
    assert pd.isna(exported.ARR_DELAY[0])


def test_without_live_db_the_pulled_export_is_kept(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    with pytest.raises(FileNotFoundError):
        export_live.main()

    (tmp_path / "data" / "live.parquet").write_bytes(b"pulled")
    export_live.main()

    assert (tmp_path / "data" / "live.parquet").read_bytes() == b"pulled"
