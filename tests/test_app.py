import ast
import datetime
from pathlib import Path

import pandas as pd
import pytest

from pv_forecast_arena.config import load_config

pytest.importorskip("plotly")
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "main.py"


def test_app_renders_and_changes_day():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert len(app.metric) == 3

    app.date_input[0].set_value(datetime.date(2024, 11, 3)).run()  # 25-hour day
    assert not app.exception
    assert app.date_input[0].value == datetime.date(2024, 11, 3)
    assert len(app.metric) == 3
    assert not any("nan" in m.value for m in app.metric)


def test_app_capacity_matches_config():
    capacity = load_config(ROOT / "configs" / "base.yaml")["site"]["ac_capacity_kw"]
    assert f"AC_CAPACITY_KW = {capacity} " in APP.read_text(encoding="utf-8")


def test_every_model_in_results_has_a_readable_name():
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    labels = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "MODEL_LABELS"
    )
    names = set()
    for path in (ROOT / "results").glob("*.csv"):
        if path.name == "experiments.csv":
            continue
        data = pd.read_csv(path)
        for column in ("name", "model", "against"):
            if column in data:
                names |= set(data[column].dropna())
    assert names - set(labels) == set()
    assert len(set(labels.values())) == len(labels)
