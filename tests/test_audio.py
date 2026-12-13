import numpy as np
import pytest

from rvla.audio import AudioQueue


def tone(start, count):
    wave = 8000 * np.sin(2 * np.pi * 440 * np.arange(start, start + count) / 32000)
    return np.repeat(wave.astype(np.int16)[:, None], 2, axis=1)


@pytest.mark.parametrize("drain", [530, 534])
def test_clock_mismatch_never_runs_dry_or_grows(drain):
    """The device uses up up to 0.4% more or less than is made (really about 0.15%)."""
    queue = AudioQueue(target=1600)
    for i in range(10):
        queue.push(tone(i * 532, 532))
    fills = []
    for i in range(10, 36_000):
        queue.push(tone(i * 532, 532))
        queue.pull(drain)
        fills.append(len(queue))
    assert queue.underruns == 0
    assert 0 < min(fills[1000:]) and max(fills[1000:]) < 3 * 1600


def test_chunks_join_without_clicks():
    queue = AudioQueue(target=1600)
    for i in range(8):
        queue.push(tone(i * 532, 532))
    out = queue.pull(4000)[:, 0].astype(int)
    largest_natural_step = 8000 * 2 * np.pi * 440 / 32000
    assert np.abs(np.diff(out)).max() <= largest_natural_step * 1.02 + 2


def test_silent_until_filled_and_after_clear():
    queue = AudioQueue(target=1000)
    queue.push(tone(1, 900))
    assert not queue.pull(100).any()
    queue.push(tone(901, 200))
    assert queue.pull(100).any()
    queue.clear()
    assert not queue.pull(100).any()
    queue.push(np.zeros((0, 2), np.int16))
    assert len(queue) == 0
