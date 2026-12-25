import pytest

from malleable.config import Config


def test_roundtrip(tmp_path):
    cfg = Config(steps=7, mode="malleable")
    path = tmp_path / "c.json"
    cfg.save(path)
    assert Config.load(path) == cfg


def test_overrides_skip_none(tmp_path):
    path = tmp_path / "c.json"
    Config(steps=7).save(path)
    assert Config.load(path, steps=None, seed=3).steps == 7


def test_unknown_key_rejected():
    with pytest.raises(ValueError):
        Config.from_dict({"stepz": 1})
