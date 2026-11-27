import importlib
from pathlib import Path

import pytest

from pv_forecast_arena.evaluation import registry

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.parametrize("script", ["run_experiment", "run_intraday", "run_quantiles"])
def test_git_state_is_taken_before_any_work(script, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = importlib.import_module(script)
    calls = []

    class Stop(Exception):
        pass

    def git_state():
        calls.append("git_state")
        return "abc1234", False

    def load_dataset(*args, **kwargs):
        calls.append("load_dataset")
        raise Stop

    monkeypatch.setattr(registry, "git_state", git_state)
    monkeypatch.setattr(module, "load_dataset", load_dataset)
    with pytest.raises(Stop):
        module.run({"name": "x"})
    assert calls == ["git_state", "load_dataset"]
