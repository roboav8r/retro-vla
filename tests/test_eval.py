import numpy as np
import pandas as pd
import pytest

from rvla.config import load_config, load_eval_config
from rvla.episodes import Episode
from rvla.eval import EvalReport, comparison_table, human_report, paired_difference
from rvla.session import StartPoint


def report(label, distances, frames=100) -> EvalReport:
    rows = [
        {
            "start_state": state, "frames": frames, "distance": d, "sections_gained": 0,
            "damage": 1, "deaths": 0, "frames_survived": frames, "boss_damage": 0,
        }
        for state, values in distances.items()
        for d in values
    ]  # fmt: skip
    return EvalReport(label, None, "step_locked", frames, 0, "x", "y", rows, {})


def test_differences_are_paired_by_state():
    base = report("base", {"a": [100, 200], "b": [1000], "only-base": [5]})
    new = report("new", {"a": [170], "b": [1010]})
    change, error = paired_difference(new, base, "distance")
    assert change == pytest.approx(15) and error == pytest.approx(5)


def test_table_compares_with_the_first_player(tmp_path):
    base, new = report("base", {"a": [100], "b": [200]}), report("new", {"a": [110], "b": [230]})
    table = comparison_table([base, new])
    assert "165 (+" not in table and "170 (+20 ± 10)" in table
    assert "| a | 100 | 110 |" in table
    assert EvalReport.load(new.save(tmp_path)) == new
    with pytest.raises(ValueError, match="frame budgets"):
        comparison_table([base, report("other", {"a": [1]}, frames=50)])


def test_people_are_scored_from_where_they_passed_the_state(tmp_path):
    config = load_config()
    settings = load_eval_config().model_copy(update={"frames": 50})
    x = np.concatenate([np.full(20, 100), np.arange(100, 200)])  # waits, then walks right
    rows = {f"ram.{name}": np.full(120, 5) for name in config.ram_vars}
    rows["ram.x"] = x
    rows["source"] = np.zeros(120, int)
    sidecar = {"start_state": "Start", "events": []}
    person = Episode(tmp_path, 0, 60, sidecar, pd.DataFrame(rows), tmp_path / "v.mp4", 0.0)
    ram = {name: 5 for name in config.ram_vars} | {"x": 100}
    starts = [StartPoint("near", b"", np.zeros(0), ram), StartPoint("far", b"", x, ram | {"x": 9})]
    (row,) = human_report([person], starts, config, settings).episodes
    assert row["start_state"] == "near"
    assert row["distance"] == 49, "counted from the moment of leaving, not the wait"
