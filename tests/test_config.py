import pytest
import yaml
from pydantic import ValidationError

from rvla.config import DEFAULT_CONFIG, GameConfig, load_config


def raw():
    return yaml.safe_load(DEFAULT_CONFIG.read_text())


def test_hash_is_stable_and_tracks_content():
    assert load_config().hash == load_config().hash
    changed = raw()
    changed["stick"]["threshold"] = 0.6
    assert GameConfig.model_validate(changed).hash != load_config().hash


def test_unknown_key_is_rejected():
    bad = raw()
    bad["stick"]["treshold"] = 0.4
    with pytest.raises(ValidationError):
        GameConfig.model_validate(bad)
