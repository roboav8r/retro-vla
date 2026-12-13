from types import SimpleNamespace

from rvla.config import load_config
from rvla.metrics import MetricsListener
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
