import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pv_forecast_arena.config import load_config

ROOT = Path(__file__).resolve().parents[1]
TZ = "America/Los_Angeles"


@pytest.fixture
def export(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("export_forecasts")


def test_build_keeps_only_whole_local_days_including_the_dst_day(export):
    index = pd.date_range("2024-11-01 00:00", "2024-11-05 23:00", freq="1h", tz="UTC")
    frame = pd.DataFrame({"ac_power_kw": 1.0, "is_daytime": True, "flag_bad": False}, index=index)
    series = pd.Series(np.arange(len(index), dtype=float), index=index)
    quantiles = pd.DataFrame({"q10": series, "q50": series, "q90": series})

    out = export.build(frame, {"physics_kw": series, "hybrid_kw": series}, quantiles, TZ)

    hours = out.groupby("local_day").size()
    assert hours.to_dict() == {
        "2024-11-01": 24,
        "2024-11-02": 24,
        "2024-11-03": 25,
        "2024-11-04": 24,
    }
    assert (out["hybrid_kw"] == series.loc[out.index]).all()


def test_latest_run_ignores_dirty_and_holdout_runs(export):
    rows = pd.DataFrame(
        {
            "run_id": ["1_m", "2_m", "3_m"],
            "name": "m",
            "period": ["development", "development", "holdout"],
            "dirty": [False, True, False],
        }
    )
    assert export.latest_run(rows, "m") == "1_m"


def test_committed_csv_holds_development_hours_only():
    cfg = load_config(ROOT / "configs" / "base.yaml")
    data = pd.read_csv(ROOT / "results" / "dev_forecasts.csv", parse_dates=["time_utc"])
    assert data["local_day"].max() < cfg["evaluation"]["holdout_start"]
    assert data["time_utc"].max() < pd.Timestamp(cfg["evaluation"]["holdout_start"], tz="UTC")
    assert data["time_utc"].is_unique
