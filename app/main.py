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


def day_chart(day: pd.DataFrame) -> go.Figure:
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
        fig.add_scatter(x=x, y=day[column], name=T[name], mode="lines", line=line)
    fig.update_layout(
        xaxis_title=T["day_axis"],
        yaxis_title=T["power_axis"],
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12},
    )
    return fig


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


def skill_bars(df: pd.DataFrame, label: str, lo: str, hi: str, value: str) -> None:
    df = df.copy()
    fig = px.bar(df, x=label, y=value, error_y=df[hi] - df[value], error_y_minus=df[value] - df[lo])
    fig.update_layout(yaxis_title=T["skill_axis"], xaxis_title="")
    st.plotly_chart(fig, width="stretch")


st.html(ROOT / "app" / "style.css")
st.html(
    '<div class="kicker">// solar forecasting benchmark · day-ahead + intraday</div>'
    '<h1 class="hero">PV Forecast Arena<span>.</span></h1>'
)
st.caption(T["caption"])
st.caption(SOURCES)
variant = st.sidebar.radio(T["hours"], ["all", "clean"], help=T["hours_help"])
st.sidebar.markdown(T["rule"])

tabs = st.tabs(T["tabs"])

with tabs[0]:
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
        st.dataframe(df[cols], hide_index=True, width="stretch")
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
        shown = st.multiselect(T["models_pick"], all_names, default, key="nrmse_models")
        fig = px.line(df[df["name"].isin(shown)], x="lead_h", y="nrmse", color="name", markers=True)
        st.plotly_chart(fig, width="stretch")
        names = st.multiselect(T["skill_pick"], all_names, ["intraday_lgbm_perh"])
        sub = df[df["name"].isin(names)]
        if len(sub):
            fig = px.line(sub, x="lead_h", y="skill_dayahead", color="name", markers=True)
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
        st.dataframe(cmp_[cmp_["variant"] == variant], hide_index=True, width="stretch")
    cost = table("stage6_cost")
    if cost is not None:
        st.subheader(T["cost_title"])
        st.caption(T["cost_caption"])
        scenario = st.selectbox(T["scenario"], cost["scenario"].unique())
        sub = cost[(cost["scenario"] == scenario) & (cost["variant"] == variant)]
        st.dataframe(sub.drop(columns=["scenario", "variant"]), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        figure("stage6_calibration", T["calibration"])
    with c2:
        figure("stage6_fan")

with tabs[5]:
    df = table("stage7_comparison")
    if df is not None:
        st.subheader(T["dl_title"])
        st.dataframe(df[df["variant"] == variant], hide_index=True, width="stretch")
    pairs = table("stage7_pairs")
    if pairs is not None:
        st.dataframe(pairs[pairs["variant"] == variant], hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        figure("stage7_month")
    with c2:
        figure("stage7_calibration")

with tabs[6]:
    st.warning(T["holdout_warn"])
    df = table("holdout_comparison")
    if df is not None:
        st.dataframe(df[df["variant"] == variant], hide_index=True, width="stretch")
    for name, key in (
        ("holdout_frozen_intraday", "intraday"),
        ("holdout_frozen_quantiles", "quantiles"),
    ):
        extra = table(name)
        if extra is not None:
            st.subheader(T[key])
            st.dataframe(extra[extra["variant"] == variant], hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        figure("holdout_monthly", T["holdout_month"])
    with c2:
        figure("holdout_sky")

with tabs[7]:
    st.markdown(T["caveats"])
