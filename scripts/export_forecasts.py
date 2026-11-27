"""Export hourly development forecasts to results/dev_forecasts.csv for the results viewer.

Takes the newest clean (committed code) development run of each model from the registry and joins its
saved forecasts with the measured power. The hold-out is cut on reading and never exported.

Run after run_experiment.py and run_quantiles.py: python scripts/export_forecasts.py
"""

from pathlib import Path

import pandas as pd

from pv_forecast_arena.config import load_config
from pv_forecast_arena.data.loading import load_dataset
from pv_forecast_arena.evaluation import registry

OUTPUT = Path("results/dev_forecasts.csv")
POINT = {"physics_kw": "physics_static_erbs_perez", "hybrid_kw": "hybrid_lgbm_residual"}
QUANTILE = "quantile_lgbm_residual"
LEVELS = {"p10_kw": "q10", "p50_kw": "q50", "p90_kw": "q90"}


def latest_run(rows: pd.DataFrame, name: str) -> str:
    """Run id of the newest development run of `name` made on a clean git tree."""
    clean = rows["dirty"].astype(str) == "False"
    found = rows[(rows["name"] == name) & (rows["period"] == "development") & clean]
    if found.empty:
        raise SystemExit(f"no clean development run of {name}: run its config first")
    return found["run_id"].max()  # ids start with a UTC timestamp


def whole_local_days(index: pd.DatetimeIndex, timezone: str) -> pd.Series:
    """Local date of each hour-ending UTC stamp, kept only for days with all their hours."""
    start = (index - pd.Timedelta(hours=1)).tz_convert(timezone)
    day = pd.Series(start.strftime("%Y-%m-%d"), index=index)
    midnight = pd.DatetimeIndex(pd.to_datetime(day.unique())).tz_localize(timezone)
    following = pd.DatetimeIndex(pd.to_datetime(day.unique()) + pd.Timedelta(days=1)).tz_localize(
        timezone
    )
    expected = pd.Series(  # 23 or 25 on daylight-saving days
        ((following - midnight) / pd.Timedelta(hours=1)).astype(int), index=day.unique()
    )
    counts = day.value_counts()
    return day[day.map(counts) == day.map(expected)]


def build(
    frame: pd.DataFrame, point: dict[str, pd.Series], quantiles: pd.DataFrame, timezone: str
) -> pd.DataFrame:
    """One row per forecast hour; `time_utc` is the end of the hour."""
    index = quantiles.index
    for series in point.values():
        index = index.intersection(series.index)
    index = index.intersection(frame.index).sort_values()
    days = whole_local_days(index, timezone)
    index = days.index

    out = pd.DataFrame(index=index.rename("time_utc"))
    out["local_day"] = days
    out["actual_kw"] = frame.loc[index, "ac_power_kw"]
    for column, series in point.items():
        out[column] = series.loc[index]
    for column, level in LEVELS.items():
        out[column] = quantiles.loc[index, level]
    out["is_daytime"] = frame.loc[index, "is_daytime"].astype(int)
    out["flag_bad"] = frame.loc[index, "flag_bad"].astype(int)
    return out.round(1)


def main() -> None:
    cfg = load_config("configs/base.yaml")
    rows = pd.read_csv(registry.REGISTRY_PATH)
    point = {}
    for column, name in POINT.items():
        run_id = latest_run(rows, name)
        point[column] = pd.read_parquet(Path("runs") / run_id / "forecast.parquet")["forecast"]
        print(f"{column}: {run_id}")
    run_id = latest_run(rows, QUANTILE)
    quantiles = pd.read_parquet(Path("runs") / run_id / "quantiles.parquet")
    print(f"quantiles: {run_id}")

    out = build(load_dataset(cfg), point, quantiles, cfg["site"]["local_timezone"])
    out.to_csv(OUTPUT, date_format="%Y-%m-%dT%H:%MZ", lineterminator="\n")
    print(f"{OUTPUT}: {len(out)} hours, {out['local_day'].nunique()} days")


if __name__ == "__main__":
    main()
