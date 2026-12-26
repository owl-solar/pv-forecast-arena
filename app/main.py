"""Streamlit viewer of the benchmark results. Reads results/*.csv and figures only; the only numbers
computed here are the daily errors of the day picked in "Forecast vs actual".

Run: streamlit run app/main.py
"""

from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
DIAGRAMS = ROOT / "docs" / "img"
AC_CAPACITY_KW = 708  # configs/base.yaml: site.ac_capacity_kw

st.set_page_config(page_title="PV Forecast Arena", layout="wide")

T = {
    "caption": (
        "PVDAQ 2107 (Arbuckle, CA) + archived GFS forecasts. All metrics are normalised by AC "
        "capacity and computed on daytime hours. Development: data from 2024-02, tests June-December "
        "2024; the 2025 hold-out is not independent any more."
    ),
    "hours": "Hours",
    "hours_help": "clean drops hours flagged bad",
    "table_note": "★ selected by the rule · config = file name in configs/experiments/",
    "horizon_axis": "horizon, hours ahead",
    "skill_dayahead_axis": "skill vs day-ahead",
    "tile_dayahead": "Day-ahead error",
    "tile_dayahead_delta": "{change} vs smart persistence",
    "tile_dayahead_note": "Share of AC capacity (nRMSE), 2025 hold-out.",
    "tile_intraday": "Error 1 hour ahead",
    "tile_intraday_delta": "{change} vs day-ahead",
    "tile_intraday_note": "Share of AC capacity (nRMSE), 2025 hold-out.",
    "tile_cost": "Imbalance cost",
    "tile_cost_note": (
        "Bidding a quantile instead of the point forecast when a shortfall costs twice as much. "
        "2024 development period, scenario prices."
    ),
    "tile_interval": "90% bootstrap interval of the change: {low} to {high}.",
    "week_title": "A typical week",
    "week_note": (
        "{start} to {end}, 2024. Chosen by rule, not by hand: the 7-day window with the median "
        "hybrid error. Click the legend to add the physics model."
    ),
    "rule": "Selection rule: if the skill interval includes 0, the simpler model wins.",
    "tabs": [
        "About",
        "Forecast vs actual",
        "Day-ahead",
        "Intraday",
        "Quantiles & cost",
        "Deep learning",
        "Hold-out 2025",
        "Caveats",
    ],
    "about": """
**Question.** How well can the output of a solar plant be forecast for tomorrow (issued 10:00 on the
previous day) and 1-6 hours ahead, and which method is worth using? Very different methods are run
under identical, leak-free conditions on one real plant (23 months of data).

**Main findings**

1. **Physics + ML wins.** A physical model (pvlib) whose residual is learned by LightGBM forecasts
   tomorrow with an error of 14.8% of capacity on the 2025 hold-out: 28% better than smart
   persistence, 11% better than physics alone.
2. **Most of the remaining error is the weather input** (about 80% of the squared error), not the
   model.
3. **For 1-6 h a fresher weather forecast matters most**: -28% error at 1 h, -10% at 6 h against
   the day-ahead model.
4. **LSTM and Transformer did not beat it** on this amount of data.
5. **Quantile forecasts save money when a shortfall is expensive** (-9% imbalance cost in a
   scenario analysis), but the bands are too narrow (nominal 80% covers 63%).
6. **The plant drifted at the end of 2025** (output per unit of sunlight -8..13%): all models
   over-forecast in Nov-Dec 2025.

**For plant owners and traders.** The same method can audit the forecast you already have: its
accuracy against a simple baseline, whether physics + ML does better on your plant, and what the
error costs. It needs your measured power, plant parameters, past forecasts and, for a cost in
money, your prices. This is not a self-service upload: the code is set up for one public plant.
Paid work also needs weather data licensed for commercial use (the free Open-Meteo API used here
is non-commercial).
    """,
    "diagrams": "How it works",
    "day_title": "Day-ahead forecast against the measured power",
    "day_intro": (
        "Forecasts issued at 10:00 local time on the previous day, development test period "
        "June-December 2024. The day shown first is the one with the median hybrid error, "
        "not the best one."
    ),
    "day_pick": "Day",
    "day_axis": "local time (end of hour)",
    "power_axis": "AC power, kW",
    "actual": "Measured",
    "physics": "Physics",
    "hybrid": "Hybrid (physics + ML)",
    "median": "Quantile median (P50)",
    "band": "P10-P90 band",
    "err_physics": "Physics: mean error",
    "err_hybrid": "Hybrid: mean error",
    "err_help": "mean absolute error on daytime hours, % of AC capacity",
    "inside": "Measured inside P10-P90",
    "inside_value": "{inside} of {total} h",
    "band_note": (
        "The band is nominally 80%, but over the whole development period it contained the "
        "measured power in only 63% of daytime hours. P50 comes from a separate quantile "
        "model, so it differs from the hybrid line."
    ),
    "bad_hours": "{n} daytime hours of this day are flagged bad (e.g. outage or stuck meter).",
    "dayahead_title": "Models vs smart persistence (development)",
    "monthly": "error by month",
    "sky": "error by sky condition",
    "window": "training-window length",
    "skill_axis": "skill, 90% day-block bootstrap interval",
    "nrmse_title": "nRMSE by horizon (full day, development)",
    "models_pick": "Models (plain persistence, nRMSE 0.3-0.56, is off by default: it flattens the rest)",
    "skill_pick": "Skill against the day-ahead hybrid",
    "quantile_title": "Quantile forecasts (development)",
    "cost_title": "Imbalance cost of a bid",
    "cost_caption": "Prices are scenario parameters, not market data. q* = c_surplus / (c_short + c_surplus).",
    "scenario": "Scenario",
    "calibration": "calibration: the bands under-cover",
    "dl_title": "LSTM / TFT vs the hybrid (development)",
    "holdout_warn": (
        "The 2025 hold-out was used once for the frozen finalists. It is a report, not a basis "
        "for further decisions."
    ),
    "intraday": "Intraday",
    "quantiles": "Quantiles",
    "holdout_month": "error by month: the end of 2025 stands out",
    "caveats": """
- **Station drift at the end of 2025.** Output per unit of measured POA fell ~8-13% year over
  year (performance ratio down); every model has a positive bias (MBE) in Nov-Dec 2025. Soiling,
  degradation, sensor drift or unmodelled losses cannot be told apart from the data.
- **Quantile bands under-cover.** The nominal 80% band of the LightGBM quantiles covers ~63%.
- **Wide intervals.** About 210 test days in development; intervals are day-block bootstraps.
- **Hyper-parameters are fixed**, not tuned, to avoid overfitting the development period.
- **Imbalance prices are scenarios**, not market data.
- **One station, 11 months of development data**: conclusions about deep learning are specific to it.
    """,
}

SOURCES = (
    "[Weather data by Open-Meteo.com](https://open-meteo.com/) "
    "([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) · Plant data: "
    "[NREL PVDAQ](https://doi.org/10.25984/1846021) (CC BY 4.0)"
)


# Readable names for the experiment ids (configs/experiments/<id>.yaml). Oracle runs use observed
# (reanalysis) weather, diagnostic runs use measured irradiance: neither is a real forecast.
MODEL_LABELS = {
    "baseline_persistence": "Persistence",
    "baseline_smart_persistence": "Smart persistence",
    "diagnostic_measured_poa_raw": "Measured irradiance, raw [diagnostic]",
    "diagnostic_measured_poa_static": "Measured irradiance, static calibration [diagnostic]",
    "oracle_physics_raw_erbs_perez": "Physics, raw [oracle weather]",
    "oracle_physics_static_erbs_perez": "Physics, static calibration [oracle weather]",
    "oracle_physics_rollfc30_erbs_perez": "Physics, rolling 30 d calibration [oracle weather]",
    "oracle_hybrid_lgbm_residual": "Hybrid, residual [oracle weather]",
    "physics_raw_erbs_isotropic": "Physics, raw (Erbs, isotropic)",
    "physics_raw_erbs_haydavies": "Physics, raw (Erbs, Hay-Davies)",
    "physics_raw_erbs_perez": "Physics, raw (Erbs, Perez)",
    "physics_raw_gfsdirect_perez": "Physics, raw (GFS direct, Perez)",
    "physics_static_erbs_isotropic": "Physics, static calibration (Erbs, isotropic)",
    "physics_static_erbs_perez": "Physics, static calibration (Erbs, Perez)",
    "physics_static_gfsdirect_perez": "Physics, static calibration (GFS direct, Perez)",
    "physics_rollfc14_erbs_perez": "Physics, 14 d calibration on forecast",
    "physics_rollfc30_erbs_perez": "Physics, 30 d calibration on forecast",
    "physics_rollpoa14_erbs_perez": "Physics, 14 d calibration on measured irradiance",
    "physics_rollpoa30_erbs_perez": "Physics, 30 d calibration on measured irradiance",
    "ml_lgbm_ac": "LightGBM on power",
    "ml_xgb_ac": "XGBoost on power",
    "ml_lgbm_csi": "LightGBM on clear-sky index",
    "hybrid_lgbm_feature": "Hybrid: physics as a LightGBM feature",
    "hybrid_lgbm_residual": "Hybrid: physics + LightGBM on residual",
    "hybrid_lgbm_residual_doy": "Hybrid: residual + day of year",
    "hybrid_lgbm_residual_nopast": "Hybrid: residual, no past measurements",
    "hybrid_lgbm_csi": "Hybrid: LightGBM on clear-sky index",
    "hybrid_expanding": "Hybrid, expanding training window",
    "hybrid_train_once": "Hybrid, trained once",
    "hybrid_win2": "Hybrid, 2-month window",
    "hybrid_win3": "Hybrid, 3-month window",
    "hybrid_win4": "Hybrid, 4-month window",
    "hybrid_win6": "Hybrid, 6-month window",
    "intraday_persistence": "Persistence (last hour)",
    "intraday_smartpers_1h": "Smart persistence, 1 h window",
    "intraday_smartpers_3h": "Smart persistence, 3 h window",
    "intraday_physics_lead1": "Physics, fresher weather forecast",
    "intraday_physics_nowcast": "Physics + measurement correction",
    "intraday_lgbm_nonwp": "LightGBM, measurements only",
    "intraday_lgbm_residual": "LightGBM on residual, one model",
    "intraday_lgbm_residual_nowcast": "LightGBM on corrected residual, one model",
    "intraday_lgbm_csi": "LightGBM on clear-sky index, intraday",
    "intraday_lgbm_perh": "LightGBM on residual, one per horizon",
    "intraday_lgbm_perh_nowcast": "LightGBM on corrected residual, per horizon",
    "quantile_empirical": "Physics + empirical quantiles",
    "quantile_lgbm_residual": "LightGBM quantiles on residual",
    "quantile_lgbm_residual_conformal": "LightGBM quantiles, recalibrated",
    "dl_lstm": "LSTM",
    "dl_tft_quantile": "Transformer (TFT), median",
    "LightGBM": "LightGBM quantiles",
    "TFT": "Transformer (TFT) quantiles",
}

# Picked by the selection rule at their stage.
SELECTED = (
    "physics_static_erbs_perez",
    "hybrid_lgbm_residual",
    "intraday_lgbm_perh",
    "quantile_lgbm_residual",
)

SCENARIO_LABELS = {
    "symmetric": "Symmetric (1:1)",
    "shortfall_dear": "Shortfall costs twice as much (2:1)",
    "surplus_dear": "Surplus costs twice as much (1:2)",
}

# Shares of AC capacity (or of hours) shown as percent: column -> (header, decimals).
PERCENT_COLUMNS = {
    "nrmse": ("nRMSE", 1),
    "nmae": ("nMAE", 1),
    "mbe": ("MBE", 1),
    "nrmse_median": ("nRMSE of median", 1),
    "mbe_median": ("MBE of median", 1),
    "dayahead_nrmse": ("Day-ahead nRMSE", 1),
    "pinball": ("Pinball", 2),
    "coverage": ("Hours covered", 0),
    "coverage_80": ("80% band covers", 0),
    "width_80": ("80% band width", 1),
    "coverage_90": ("90% band covers", 0),
    "width_90": ("90% band width", 1),
}

# Skill columns with their bootstrap interval: (value, low, high, header).
SKILL_COLUMNS = (
    ("skill", "skill_lo", "skill_hi", "Skill"),
    ("skill_phys", "skill_phys_lo", "skill_phys_hi", "Skill vs physics"),
    ("skill_smart", "skill_smart_lo", "skill_smart_hi", "Skill vs smart persistence"),
    ("skill_hybrid", "skill_hybrid_lo", "skill_hybrid_hi", "Skill vs hybrid"),
    ("skill_dayahead", "skill_dayahead_lo", "skill_dayahead_hi", "Skill vs day-ahead"),
    ("skill_pinball", "skill_pinball_lo", "skill_pinball_hi", "Pinball skill"),
    ("saving_vs_mean (point hybrid)", "saving_lo", "saving_hi", "Saving vs point hybrid"),
)

HIDDEN_COLUMNS = (
    "variant",
    "oracle",
    "diagnostic",
    "scenario",
    "c_short",
    "c_surplus",
    "ref_nrmse",
    "ref_pinball",
    "phys_nrmse",
)

PLAIN_COLUMNS = {"n_hours": "Hours", "lead_h": "Horizon, h", "scope": "Scope", "strategy": "Bid"}


def label(name: str) -> str:
    text = MODEL_LABELS.get(name, name)
    return f"{text} ★" if name in SELECTED else text


def pretty(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Readable copy of a result table and its column formats; numbers stay numeric."""
    out, config, ids = {}, {}, {}
    skills = {value: (lo, hi, header) for value, lo, hi, header in SKILL_COLUMNS}
    bounds = {column for _, lo, hi, _ in SKILL_COLUMNS for column in (lo, hi)}
    for column in df.columns:
        if column in HIDDEN_COLUMNS or column in bounds:
            continue
        if column in ("name", "model", "against"):
            header = "Compared with" if column == "against" else "Model"
            out[header] = df[column].map(label)
            ids["compared config" if column == "against" else "config"] = df[column]
        elif column in PERCENT_COLUMNS:
            header, decimals = PERCENT_COLUMNS[column]
            out[header] = df[column] * 100
            config[header] = st.column_config.NumberColumn(format=f"%.{decimals}f%%")
        elif column in skills:
            lo, hi, header = skills[column]
            out[header] = df[column] * 100
            config[header] = st.column_config.NumberColumn(format="%+.1f%%")
            out[f"{header}, 90% interval"] = [
                f"[{a:+.1%}; {b:+.1%}]" if pd.notna(a) else "" for a, b in zip(df[lo], df[hi])
            ]
        elif column == "cost_per_kwh":
            out["Cost per kWh"] = df[column]
            config["Cost per kWh"] = st.column_config.NumberColumn(format="%.3f")
        elif column == "q_star":
            out["q*"] = df[column] * 100
            config["q*"] = st.column_config.NumberColumn(format="%.0f%%")
        else:
            out[PLAIN_COLUMNS.get(column, column)] = df[column]
    return pd.DataFrame({**out, **ids}), config


def show_table(df: pd.DataFrame) -> None:
    view, config = pretty(df)
    st.dataframe(view, column_config=config, hide_index=True, width="stretch")
    st.caption(T["table_note"])


@st.cache_data
def table(name: str) -> pd.DataFrame | None:
    path = RESULTS / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def figure(name: str, caption: str = "") -> None:
    path = FIGURES / f"{name}.png"
    if path.exists():
        st.image(str(path), caption=caption)


def diagram(name: str) -> None:
    path = DIAGRAMS / f"{name}.png"
    if path.exists():
        st.image(str(path))


@st.cache_data
def day_forecasts() -> tuple[pd.DataFrame, str] | None:
    """Hourly development forecasts and the day with the median hybrid error."""
    data = table("dev_forecasts")
    if data is None:
        return None
    data = data.copy()
    local = pd.to_datetime(data["time_utc"], utc=True).dt.tz_convert("America/Los_Angeles")
    data["local_time"] = local.dt.tz_localize(None)
    scored = data[(data["is_daytime"] == 1) & data["actual_kw"].notna()]
    error = (scored["hybrid_kw"] - scored["actual_kw"]).abs().groupby(scored["local_day"]).mean()
    return data, error.sort_values().index[len(error) // 2]


def day_chart(
    day: pd.DataFrame, skip: tuple[str, ...] = (), hidden: tuple[str, ...] = ()
) -> go.Figure:
    x = day["local_time"]
    fig = go.Figure()
    edge = {"mode": "lines", "line": {"width": 0}, "hoverinfo": "skip"}
    fig.add_scatter(x=x, y=day["p90_kw"], showlegend=False, **edge)
    fig.add_scatter(
        x=x,
        y=day["p10_kw"],
        name=T["band"],
        fill="tonexty",
        fillcolor="rgba(108,192,207,0.18)",
        **edge,
    )
    for column, name, line in (
        ("p50_kw", "median", {"color": "#6cc0cf", "width": 1, "dash": "dot"}),
        ("physics_kw", "physics", {"color": "#aeb9c4", "width": 2, "dash": "dash"}),
        ("hybrid_kw", "hybrid", {"color": "#6cc0cf", "width": 2}),
        ("actual_kw", "actual", {"color": "#e3a1b3", "width": 3}),
    ):
        if name in skip:
            continue
        shown = "legendonly" if name in hidden else True
        fig.add_scatter(x=x, y=day[column], name=T[name], mode="lines", line=line, visible=shown)
    fig.update_layout(
        xaxis_title=T["day_axis"],
        yaxis_title=T["power_axis"],
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12},
    )
    return fig


def typical_week(data: pd.DataFrame) -> pd.DataFrame:
    """Hours of the 7 consecutive days with the median mean absolute error of the hybrid."""
    scored = data[(data["is_daytime"] == 1) & data["actual_kw"].notna()]
    error = (scored["hybrid_kw"] - scored["actual_kw"]).abs()
    daily = error.groupby(scored["local_day"]).agg(["sum", "count"])
    daily.index = pd.to_datetime(daily.index)
    weekly = daily.asfreq("D").rolling(7).sum().dropna()
    weekly = (weekly["sum"] / weekly["count"]).sort_values()
    end = weekly.index[len(weekly) // 2]
    days = pd.date_range(end=end, periods=7).strftime("%Y-%m-%d")
    return data[data["local_day"].isin(days)]


def pick(source: str, **filters: str) -> pd.Series:
    """The single row of a result table matching all filters."""
    df = table(source)
    for column, value in filters.items():
        df = df[df[column].astype(str) == value]
    assert len(df) == 1, (source, filters, len(df))
    return df.iloc[0]


def headline() -> None:
    """Three headline numbers, read from the result tables, and one typical week."""
    day = pick("holdout_comparison", name="hybrid_lgbm_residual", variant="all")
    hour = pick("holdout_frozen_intraday", scope="fullday", variant="all", lead_h="1")
    cost = pick(
        "stage6_cost",
        scenario="shortfall_dear",
        variant="all",
        strategy="LightGBM quantiles: q*",
    )
    columns = st.columns(3)
    for column, key, row, skill in (
        (columns[0], "tile_dayahead", day, "skill"),
        (columns[1], "tile_intraday", hour, "skill_dayahead"),
    ):
        interval = T["tile_interval"].format(
            low=f"{-row[skill + '_hi']:+.0%}", high=f"{-row[skill + '_lo']:+.0%}"
        )
        column.metric(
            T[key],
            f"{row['nrmse']:.1%}",
            T[f"{key}_delta"].format(change=f"{-row[skill]:+.0%}"),
            delta_color="inverse",
            help=interval,
        )
        column.caption(T[f"{key}_note"])
    columns[2].metric(
        T["tile_cost"],
        f"{-cost['saving_vs_mean (point hybrid)']:+.1%}",
        help=T["tile_interval"].format(
            low=f"{-cost['saving_hi']:+.1%}", high=f"{-cost['saving_lo']:+.1%}"
        ),
    )
    columns[2].caption(T["tile_cost_note"])

    loaded = day_forecasts()
    if loaded is None:
        return
    week = typical_week(loaded[0])
    start, end = (pd.Timestamp(d) for d in (week["local_day"].min(), week["local_day"].max()))
    st.subheader(T["week_title"])
    st.caption(T["week_note"].format(start=f"{start:%d %B}", end=f"{end:%d %B}"))
    fig = day_chart(week, skip=("median",), hidden=("physics",))
    st.plotly_chart(fig, width="stretch", key="week")


def day_view() -> None:
    loaded = day_forecasts()
    if loaded is None:
        return
    data, typical = loaded
    st.subheader(T["day_title"])
    st.caption(T["day_intro"])
    picked = st.date_input(
        T["day_pick"],
        value=date.fromisoformat(typical),
        min_value=date.fromisoformat(data["local_day"].min()),
        max_value=date.fromisoformat(data["local_day"].max()),
        key="day",
    )
    day = data[data["local_day"] == picked.isoformat()]
    st.plotly_chart(day_chart(day), width="stretch")

    scored = day[(day["is_daytime"] == 1) & day["actual_kw"].notna()]
    inside = scored["actual_kw"].between(scored["p10_kw"], scored["p90_kw"])
    columns = st.columns(3)
    for column, name in zip(columns, ("physics", "hybrid")):
        error = (scored[f"{name}_kw"] - scored["actual_kw"]).abs().mean() / AC_CAPACITY_KW
        column.metric(T[f"err_{name}"], f"{error:.1%}", help=T["err_help"])
    columns[2].metric(T["inside"], T["inside_value"].format(inside=inside.sum(), total=len(scored)))
    st.caption(T["band_note"])
    bad = int(((day["flag_bad"] == 1) & (day["is_daytime"] == 1)).sum())
    if bad:
        st.info(T["bad_hours"].format(n=bad))


def skill_bars(df: pd.DataFrame, name: str, lo: str, hi: str, value: str) -> None:
    df = df.assign(model=df[name].map(label))
    errors = {"error_y": df[hi] - df[value], "error_y_minus": df[value] - df[lo]}
    fig = px.bar(df, x="model", y=value, **errors)
    fig.update_layout(yaxis_title=T["skill_axis"], xaxis_title="", yaxis_tickformat="+.0%")
    st.plotly_chart(fig, width="stretch")


st.html(ROOT / "app" / "style.css")
st.html(
    '<div class="kicker">// solar forecasting benchmark · day-ahead + intraday</div>'
    '<h1 class="hero">PV Forecast Arena<span>.</span></h1>'
)
st.caption(T["caption"])
variant = st.sidebar.radio(T["hours"], ["all", "clean"], help=T["hours_help"])
st.sidebar.markdown(T["rule"])

tabs = st.tabs(T["tabs"])

with tabs[0]:
    headline()
    st.markdown(T["about"])
    st.subheader(T["diagrams"])
    for name in (
        "diagram_pipeline",
        "diagram_hybrid",
        "diagram_timeline",
        "diagram_walkforward",
        "diagram_error_budget",
    ):
        diagram(name)

with tabs[1]:
    day_view()

with tabs[2]:
    parts = [t for t in (table("stage2_comparison"), table("stage3_comparison")) if t is not None]
    if parts:
        df = pd.concat(parts, ignore_index=True)
        df = df[(df["variant"] == variant) & ~df.get("oracle", False).astype(bool)]
        df = df[~df.get("diagnostic", False).astype(bool)].drop_duplicates("name", keep="last")
        df = df.sort_values("nrmse")
        st.subheader(T["dayahead_title"])
        cols = ["name", "n_hours", "nrmse", "nmae", "mbe", "skill", "skill_lo", "skill_hi"]
        show_table(df[cols])
        skill_bars(df.head(12), "name", "skill_lo", "skill_hi", "skill")
    c1, c2 = st.columns(2)
    with c1:
        figure("stage3_monthly", T["monthly"])
    with c2:
        figure("stage3_sky", T["sky"])
    figure("stage4_window_curve", T["window"])

with tabs[3]:
    df = table("stage5_comparison")
    if df is not None:
        df = df[(df["variant"] == variant) & (df["scope"] == "fullday")]
        st.subheader(T["nrmse_title"])
        all_names = sorted(df["name"].unique())
        default = [
            n
            for n in (
                "intraday_smartpers_1h",
                "intraday_physics_lead1",
                "intraday_lgbm_nonwp",
                "intraday_lgbm_perh",
            )
            if n in all_names
        ]
        shown = st.multiselect(
            T["models_pick"], all_names, default, format_func=label, key="nrmse_models"
        )
        df = df.assign(model=df["name"].map(label))
        axes = {"lead_h": T["horizon_axis"], "nrmse": "nRMSE", "model": ""}
        axes["skill_dayahead"] = T["skill_dayahead_axis"]
        sub = df[df["name"].isin(shown)]
        fig = px.line(sub, x="lead_h", y="nrmse", color="model", markers=True, labels=axes)
        fig.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        names = st.multiselect(
            T["skill_pick"], all_names, ["intraday_lgbm_perh"], format_func=label
        )
        sub = df[df["name"].isin(names)]
        if len(sub):
            fig = px.line(
                sub, x="lead_h", y="skill_dayahead", color="model", markers=True, labels=axes
            )
            fig.update_layout(yaxis_tickformat="+.0%")
            st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        figure("stage5_horizon")
    with c2:
        figure("stage5_hour")

with tabs[4]:
    cmp_ = table("stage6_comparison")
    if cmp_ is not None:
        st.subheader(T["quantile_title"])
        show_table(cmp_[cmp_["variant"] == variant])
    cost = table("stage6_cost")
    if cost is not None:
        st.subheader(T["cost_title"])
        st.caption(T["cost_caption"])
        scenario = st.selectbox(
            T["scenario"], cost["scenario"].unique(), format_func=SCENARIO_LABELS.get
        )
        sub = cost[(cost["scenario"] == scenario) & (cost["variant"] == variant)]
        show_table(sub)
    c1, c2 = st.columns(2)
    with c1:
        figure("stage6_calibration", T["calibration"])
    with c2:
        figure("stage6_fan")

with tabs[5]:
    df = table("stage7_comparison")
    if df is not None:
        st.subheader(T["dl_title"])
        show_table(df[df["variant"] == variant])
    pairs = table("stage7_pairs")
    if pairs is not None:
        show_table(pairs[pairs["variant"] == variant])
    c1, c2 = st.columns(2)
    with c1:
        figure("stage7_month")
    with c2:
        figure("stage7_calibration")

with tabs[6]:
    st.warning(T["holdout_warn"])
    df = table("holdout_comparison")
    if df is not None:
        show_table(df[df["variant"] == variant])
    for name, key in (
        ("holdout_frozen_intraday", "intraday"),
        ("holdout_frozen_quantiles", "quantiles"),
    ):
        extra = table(name)
        if extra is not None:
            st.subheader(T[key])
            show_table(extra[extra["variant"] == variant])
    c1, c2 = st.columns(2)
    with c1:
        figure("holdout_monthly", T["holdout_month"])
    with c2:
        figure("holdout_sky")

with tabs[7]:
    st.markdown(T["caveats"])

st.caption(SOURCES)
