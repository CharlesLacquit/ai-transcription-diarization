import pytest
import os
from transcriber.audio import validate_audio_file, SUPPORTED_EXTENSIONS


def test_validate_missing_file():
    with pytest.raises(FileNotFoundError):
        validate_audio_file("/nonexistent/path/audio.wav")


def test_validate_unsupported_extension(tmp_path):
    fake_file = tmp_path / "audio.xyz"
    fake_file.write_bytes(b"x" * 5000)
    with pytest.raises(ValueError, match="Unsupported audio format"):
        validate_audio_file(str(fake_file))


def test_validate_file_too_small(tmp_path):
    small_file = tmp_path / "audio.wav"
    small_file.write_bytes(b"x" * 10)
    with pytest.raises(ValueError, match="too small"):
        validate_audio_file(str(small_file))


def test_validate_supported_extensions():
    assert ".wav" in SUPPORTED_EXTENSIONS
    assert ".mp3" in SUPPORTED_EXTENSIONS
    assert ".xyz" not in SUPPORTED_EXTENSIONS
