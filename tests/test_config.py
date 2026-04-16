import pytest
from transcriber.config import load_config


def test_load_config_missing_hf_token_raises(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(ValueError, match="HF_TOKEN"):
        load_config()


def test_load_config_defaults(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "fake-token")
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    monkeypatch.delenv("DEVICE", raising=False)
    monkeypatch.delenv("COMPUTE_TYPE", raising=False)
    config = load_config()
    assert config.hf_token == "fake-token"
    assert config.whisper_model == "base"
    assert config.device == "cpu"
    assert config.compute_type == "int8"
    assert config.language is None


def test_load_config_env_overrides(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "fake")
    monkeypatch.setenv("WHISPER_MODEL", "large-v2")
    monkeypatch.setenv("DEVICE", "cuda")
    monkeypatch.setenv("COMPUTE_TYPE", "float16")
    config = load_config()
    assert config.whisper_model == "large-v2"
    assert config.device == "cuda"
    assert config.compute_type == "float16"


def test_load_config_language_override(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "fake")
    config = load_config(language="fr")
    assert config.language == "fr"


def test_load_config_language_defaults_to_none(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "fake")
    config = load_config()
    assert config.language is None
