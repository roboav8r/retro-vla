import json

import numpy as np
import pytest
import stable_retro as retro
import torch

from rvla.actions import ActionMapper, make_action
from rvla.config import load_config, load_play_config, load_policy_config, load_train_config
from rvla.policy import prepare_frame, resolve_checkpoint
from rvla.session import Decision, Session, Source
from rvla.train.dataset import ChunkDataset, chunk_starts, load_split
from rvla.train.finetune import learning_rate_scale, score_play


def test_chunks_stay_inside_their_range():
    active = np.ones(200, bool)
    frames = chunk_starts([(10, 60), (100, 121), (150, 160)], active, 2, 18, 0.5)
    assert frames.tolist() == [*range(10, 41), 100, 101]
    # The last action of the last chunk is the last frame of the range.
    assert 40 + 2 + 18 == 60


def test_mostly_empty_chunks_are_skipped():
    active = np.zeros(60, bool)
    active[30:] = True
    frames = chunk_starts([(0, 60)], active, 2, 18, 0.5)
    assert frames[0] + 2 + 9 == 30, "half of the chunk is active"
    assert len(chunk_starts([(0, 60)], active, 2, 18, 0.0)) == 41


def test_learning_rate_warms_up_and_decays():
    optim = load_train_config().optim
    scale = [learning_rate_scale(s, optim) for s in range(optim.steps + 1)]
    assert max(scale) == pytest.approx(1.0) and scale[0] < 0.1
    assert scale[-1] == pytest.approx(0.1)


def test_score_play():
    actual = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]])
    predicted = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0]])
    score = score_play(predicted, actual, ["B", "Y", "X"])
    assert score.f1 == {"B": pytest.approx(2 / 3), "Y": 1.0}, "never-pressed buttons do not count"
    assert score.match == 0.75


@pytest.fixture
def tokenizer():
    from nitrogen.mm_tokenizers import NitrogenTokenizer, NitrogenTokenizerConfig

    return NitrogenTokenizer(NitrogenTokenizerConfig(training=True, action_horizon=18))


class _Person:
    """Changes buttons often, so a shift by one frame cannot go unnoticed."""

    def __init__(self) -> None:
        self._rng = np.random.default_rng(3)

    def decide(self, frame, frame_index):
        names = ["DPAD_LEFT", "DPAD_RIGHT", "DPAD_UP", "DPAD_DOWN", "SOUTH", "WEST"]
        pressed = [n for n in names if self._rng.random() < 0.4]
        return Decision(make_action(pressed), Source.HUMAN)

    def reset(self):
        pass


@pytest.mark.rom
@pytest.mark.parametrize("directions", ["stick", "dpad"])
def test_samples_match_the_emulator_frame_by_frame(tmp_path, tokenizer, directions):
    """Record, load through the dataset, and compare with the frames and buttons seen live."""
    from rvla.env import GameEnv
    from rvla.recorder import EpisodeContext, Recorder

    config, play, policy = load_config(), load_play_config(), load_policy_config()
    try:
        retro.data.get_romfile_path(config.game.id, retro.data.Integrations.ALL)
    except FileNotFoundError:
        pytest.skip("ROM not imported; run scripts/import_rom.py")

    class Live:
        def __init__(self):
            self.episodes = []

        def on_start(self, info):
            self.episodes.append([])

        def on_step(self, step):
            self.episodes[-1].append((step.frame.copy(), step.emulator_action.copy()))

        def on_end(self, info, events):
            pass

    live = Live()
    env = GameEnv(config)
    record = play.record.model_copy(update={"data_dir": tmp_path})
    recorder = Recorder(config, record, "test", EpisodeContext())
    session = Session(env, ActionMapper(config), _Person(), play.rewind, (live, recorder))
    for _ in range(2):  # the second episode starts in the middle of the video file
        for _ in range(80):
            session.step()
        session.reset()
    session.end_episode()
    recorder.close()
    env.close()

    split_path = tmp_path / "split.json"
    entry = {"recording": recorder.root.name, "ranges": [[0, 80]]}
    episodes = [{**entry, "episode": i} for i in range(2)]
    split_path.write_text(json.dumps({"game": config.game.id, "episodes": episodes}))
    data = load_train_config().data.model_copy(update={"directions": directions, "min_active": 0})
    split = load_split(split_path, tmp_path, config)
    dataset = ChunkDataset(split, config, data, tokenizer, "stretch", policy.exec_offset)
    assert len(dataset) == 2 * (80 - policy.exec_offset - 18 + 1)

    mapper = ActionMapper(config)
    for i in range(0, len(dataset), 7):
        number, t = dataset.index[i]
        sample = dataset[i]
        seen = prepare_frame(live.episodes[number][t][0], "stretch")
        image = sample["images"][0].permute(1, 2, 0).numpy()
        assert np.abs(image.astype(int) - seen).mean() < 1.5
        # Decode what the model is trained on the way its own output is decoded.
        decoded = tokenizer.decode({"action_tensor": sample["actions"][None]})
        chunk = torch.cat([decoded[k][0] for k in ("buttons", "j_left", "j_right")], -1).numpy()
        for step, action in enumerate(chunk):
            pressed = live.episodes[number][t + policy.exec_offset + step][1]
            np.testing.assert_array_equal(mapper.to_emulator(action), pressed)


@pytest.mark.gpu
@pytest.mark.weights
def test_gpu_normalization_matches_the_image_processor():
    from transformers import AutoImageProcessor

    from rvla.train.finetune import to_batch

    try:
        path = resolve_checkpoint(None, load_policy_config().base_checkpoint)
    except FileNotFoundError as error:
        pytest.skip(str(error))
    name = torch.load(path, weights_only=True, mmap=True)["ckpt_config"]["model_cfg"]
    processor = AutoImageProcessor.from_pretrained(name["vision_encoder_name"])
    image = np.random.default_rng(0).integers(0, 255, (256, 256, 3), np.uint8)
    expected = processor([image], return_tensors="pt")["pixel_values"]
    batch = to_batch({"images": torch.from_numpy(image).permute(2, 0, 1)[None, None]}, processor)
    torch.testing.assert_close(batch["images"][0].cpu(), expected, atol=1e-5, rtol=0)
