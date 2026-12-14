from types import SimpleNamespace

from rvla.config import load_config
from rvla.metrics import EpisodeMetrics, MetricsListener
from rvla.session import EpisodeInfo


def test_counts_losses_and_furthest_point():
    listener = MetricsListener(load_config())
    info = EpisodeInfo(0, "Start", b"")
    listener.on_start(info)
    # (section, x, health, lives, score): a hit, reaching section 1, then a death
    for section, x, health, lives, score in [
        (0, 100, 16, 5, 0),
        (0, 900, 14, 5, 10),
        (1, 50, 14, 5, 10),
        (1, 80, 0, 5, 10),
        (1, 40, 16, 4, 10),
    ]:
        ram = {"section": section, "x": x, "health": health, "lives": lives, "score": score}
        listener.on_step(SimpleNamespace(ram=ram))
    listener.on_end(info, [])
    result = listener.as_dicts()[0]
    assert (result["frames"], result["deaths"], result["damage"]) == (5, 1, 16)
    assert (result["max_section"], result["max_position"]) == (1, 80)
    assert (result["score_gain"], result["block"]) == (10, "1-1")


def test_distance_adds_up_over_sections_and_ignores_ground_already_covered():
    config = load_config()
    assert config.progress.continued_sections == [7]
    result, last = EpisodeMetrics(0, "Start"), None
    path = [(6, 100), (6, 300), (6, 200), (6, 300), (7, 1000), (7, 1100), (8, 50), (8, 60)]
    for section, x in path:
        now = {"section": section, "x": x, "boss_health": 16 if section < 8 else 0, "lives": 3}
        result.update(config, now, last)
        last = now
    # Section 7 carries on from 6; a new section starts again from wherever it is entered.
    assert result.distance == 200 + 700 + 100 + 10
    assert (result.sections_gained, result.boss_damage, result.frames_survived) == (2, 0, 8)
