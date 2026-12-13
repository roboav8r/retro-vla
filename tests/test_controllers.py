import numpy as np
import pytest

from rvla.actions import ACTION_DIM
from rvla.config import load_policy_config
from rvla.controllers import ActionQueue, RealtimeController, StepLockedController

FRAME = np.zeros((224, 256, 3), np.uint8)
HORIZON = 18


def chunk(value: float) -> np.ndarray:
    return np.full((HORIZON, ACTION_DIM), value, np.float32)


def policy_config(**changes):
    return load_policy_config().model_copy(update=changes)


class FakeBackend:
    """Labels each chunk with the number of requests so far."""

    def __init__(self):
        self.seeds = []
        self.ready = True

    def predict(self, frame, seed):
        self.seeds.append(seed)
        return chunk(len(self.seeds))

    def submit(self, frame, seed):
        self.seeds.append(seed)

    def poll(self):
        return chunk(len(self.seeds)) if self.ready else None

    def close(self):
        pass


def test_queue_puts_actions_on_their_target_frames():
    queue = ActionQueue(exec_offset=2)
    queue.add(chunk(1), observed=10)
    assert queue.pop(11) is None
    first = queue.pop(12)
    assert (first.chunk_step, first.observed) == (0, 10)
    assert queue.pop(29).chunk_step == HORIZON - 1
    assert queue.pop(30) is None


def test_newer_chunk_wins_and_old_one_covers_the_gap():
    queue = ActionQueue(exec_offset=3)
    queue.add(chunk(1), observed=0)
    queue.add(chunk(2), observed=12)
    values = [queue.pop(i).action[0] for i in range(3, 18)]
    assert values == [1] * 12 + [2] * 3


def test_step_locked_replans_on_schedule_and_is_repeatable():
    config = policy_config(exec_offset=2, replan_every=12)

    def run():
        backend = FakeBackend()
        controller = StepLockedController(config, 0, backend)
        controller.reset()
        steps = [controller.decide(FRAME, i).chunk_step for i in range(40)]
        return backend.seeds, steps, controller.stats

    seeds, steps, stats = run()
    assert len(seeds) == 4 and len(set(seeds)) == 4
    assert steps[:4] == [-1, -1, 0, 1]
    assert -1 not in steps[2:]
    assert stats.empty == 2
    assert max(stats.staleness) == 13
    assert run()[:2] == (seeds, steps)


def test_realtime_drops_late_actions_and_counts_empty_frames():
    backend = FakeBackend()
    controller = RealtimeController(policy_config(exec_offset=2, replan_every=12), 0, backend)
    controller.reset()
    backend.ready = False
    assert all(controller.decide(FRAME, i).chunk_step == -1 for i in range(5))
    backend.ready = True
    assert controller.decide(FRAME, 5).chunk_step == 3  # 0 to 2 were for frames 2 to 4
    assert controller.stats.empty == 5
    assert len(backend.seeds) == 1


def test_realtime_discards_a_chunk_from_before_a_reset():
    backend = FakeBackend()
    controller = RealtimeController(policy_config(exec_offset=0, replan_every=12), 0, backend)
    controller.reset()
    controller.decide(FRAME, 0)
    controller.reset()
    assert controller.decide(FRAME, 0).chunk_step == -1
    assert controller.decide(FRAME, 1).action[0] == pytest.approx(2)
