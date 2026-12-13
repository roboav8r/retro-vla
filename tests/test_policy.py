import numpy as np
import pytest

from rvla.actions import split_action
from rvla.config import load_policy_config
from rvla.policy import IMAGE_SIZE, InProcessBackend, prepare_frame, resolve_checkpoint


def test_prepare_frame_shapes_and_bars():
    frame = np.full((224, 256, 3), 200, np.uint8)
    assert (prepare_frame(frame, "stretch") == 200).all()
    boxed = prepare_frame(frame, "pillarbox")
    assert boxed.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert boxed[:, 0].max() == 0 and boxed[:, IMAGE_SIZE // 2].min() == 200


@pytest.fixture(scope="module")
def backend():
    config = load_policy_config()
    try:
        checkpoint = resolve_checkpoint(None, config.base_checkpoint)
    except FileNotFoundError as error:
        pytest.skip(str(error))
    backend = InProcessBackend(config, checkpoint)
    yield backend
    backend.close()


@pytest.fixture
def frame():
    return np.random.default_rng(0).integers(0, 255, (224, 256, 3), np.uint8)


@pytest.mark.gpu
@pytest.mark.weights
def test_chunks_are_valid_and_repeatable(backend, frame):
    first = backend.predict(frame, seed=1)
    assert first.shape == (18, 25)
    buttons, j_left, j_right = split_action(first)
    assert set(np.unique(buttons)) <= {0.0, 1.0}
    assert np.abs(np.concatenate([j_left, j_right])).max() <= 1
    np.testing.assert_array_equal(first, backend.predict(frame, seed=1))
    assert not np.array_equal(first, backend.predict(frame, seed=2))


@pytest.mark.gpu
@pytest.mark.weights
def test_matches_upstream_inference(backend, frame):
    """Our loader and sampler against NitroGen's InferenceSession, on the same noise."""
    import torch
    from nitrogen.inference_session import InferenceSession

    loaded = backend.loaded
    session = InferenceSession(
        loaded.model, "ng.pt", loaded.tokenizer, loaded.image_processor, loaded.ckpt_config,
        None, None, False, 1.0, 1,
    )  # fmt: skip
    image = prepare_frame(frame, "stretch")
    shape = (1, loaded.model.action_horizon, loaded.model.action_dim)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(7)).cuda()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch, "randn", lambda **_: noise)
        theirs = session.predict(image)
    buttons, j_left, j_right = split_action(backend.predict_prepared(image, seed=7))
    np.testing.assert_array_equal(buttons, theirs["buttons"])
    np.testing.assert_allclose(j_left, theirs["j_left"], atol=1e-6)
    np.testing.assert_allclose(j_right, theirs["j_right"], atol=1e-6)
