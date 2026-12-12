"""Guards the version pins: these break if transformers moves past 5.5."""


def test_siglip_exposes_vision_model():
    from transformers import SiglipVisionConfig, SiglipVisionModel

    cfg = SiglipVisionConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        image_size=32, patch_size=16,
    )  # fmt: skip
    assert hasattr(SiglipVisionModel(cfg), "vision_model")


def test_nitrogen_model_code_imports():
    from nitrogen.cfg import CkptConfig, ModalityConfig
    from nitrogen.inference_session import InferenceSession

    assert ModalityConfig().action_shift >= 1
    assert CkptConfig and InferenceSession
