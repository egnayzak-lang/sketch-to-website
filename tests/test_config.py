from pathlib import Path

import pytest

from sketch2web.config import Config


def test_defaults_are_typed():
    cfg = Config()
    assert cfg.page.target_width == 1600
    assert isinstance(cfg.render.accent, str)
    assert cfg.content.language == "ar"


def test_overrides_parse_values():
    cfg = Config().with_overrides(["page.target_width=1200", "content.language=en", "content.ocr=true"])
    assert cfg.page.target_width == 1200
    assert cfg.content.language == "en"
    assert cfg.content.ocr is True


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError):
        Config().with_overrides(["page.nope=1"])


def test_yaml_round_trip(tmp_path: Path):
    path = tmp_path / "c.yaml"
    path.write_text("render:\n  accent: '#ff0000'\npage:\n  target_width: 800\n", encoding="utf-8")
    cfg = Config.load(path)
    assert cfg.render.accent == "#ff0000"
    assert cfg.page.target_width == 800
    assert cfg.ink.sauvola_k == Config().ink.sauvola_k


def test_to_dict_is_plain_data():
    data = Config().to_dict()
    assert data["page"]["target_width"] == 1600
    assert isinstance(data["segment"]["diagonal_angle"], list)
