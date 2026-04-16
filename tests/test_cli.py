import json
import os
from unittest.mock import patch
import pytest
from click.testing import CliRunner
from cli import transcribe


@pytest.fixture
def fake_audio(tmp_path):
    path = tmp_path / "fake.wav"
    path.write_bytes(b"RIFF" + b"\x00" * 5000)
    return str(path)


@pytest.fixture
def cli_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "fake-token")
    monkeypatch.chdir(tmp_path)


def _patch_pipeline(audio_path):
    """Replace the heavy pipeline stages with stubs so tests don't load models."""
    return [
        patch("cli.prepare_audio", return_value=audio_path),
        patch(
            "cli.transcribe_audio",
            return_value={
                "segments": [{"start": 0.0, "end": 1.0, "text": "hello", "confidence": 0.9}],
                "language": "en",
                "language_source": "detected",
                "transcription_time": 1.0,
                "alignment_time": 0.5,
            },
        ),
        patch("cli.diarize_audio", return_value=[]),
    ]


def test_cli_happy_path_json(cli_env, fake_audio, tmp_path):
    out_path = str(tmp_path / "out.json")
    patches = _patch_pipeline(fake_audio)
    for p in patches:
        p.start()
    try:
        result = CliRunner().invoke(
            transcribe,
            [fake_audio, "--output", out_path, "--skip-diarization"],
        )
    finally:
        for p in patches:
            p.stop()

    assert result.exit_code == 0, result.output
    assert os.path.exists(out_path)
    with open(out_path, encoding="utf-8") as f:
        data = json.load(f)
    assert data["metadata"]["language"] == "en"
    assert data["segments"][0]["text"] == "hello"


def test_cli_missing_audio_file_fails(cli_env, tmp_path):
    out_path = str(tmp_path / "out.json")
    result = CliRunner().invoke(
        transcribe,
        ["/no/such/file.wav", "--output", out_path],
    )
    assert result.exit_code != 0


def test_cli_format_extension_mismatch_fails(cli_env, fake_audio, tmp_path):
    out_path = str(tmp_path / "out.json")
    result = CliRunner().invoke(
        transcribe,
        [fake_audio, "--format", "srt", "--output", out_path, "--skip-diarization"],
    )
    assert result.exit_code == 2


def test_cli_mutex_speaker_flags_fails(cli_env, fake_audio, tmp_path):
    out_path = str(tmp_path / "out.json")
    result = CliRunner().invoke(
        transcribe,
        [fake_audio, "--num-speakers", "3", "--min-speakers", "2", "--output", out_path],
    )
    assert result.exit_code == 2


def test_cli_language_flag_propagates(cli_env, fake_audio, tmp_path):
    out_path = str(tmp_path / "out.json")
    captured = {}

    def fake_transcribe(audio_path, config):
        captured["language"] = config.language
        return {
            "segments": [{"start": 0.0, "end": 1.0, "text": "bonjour", "confidence": 0.9}],
            "language": "fr",
            "language_source": "forced",
            "transcription_time": 1.0,
            "alignment_time": 0.5,
        }

    with patch("cli.prepare_audio", return_value=fake_audio), \
         patch("cli.transcribe_audio", side_effect=fake_transcribe), \
         patch("cli.diarize_audio", return_value=[]):
        result = CliRunner().invoke(
            transcribe,
            [fake_audio, "--language", "fr", "--skip-diarization", "--output", out_path],
        )

    assert result.exit_code == 0, result.output
    assert captured["language"] == "fr"
    with open(out_path, encoding="utf-8") as f:
        data = json.load(f)
    assert data["metadata"]["language_source"] == "forced"


def test_cli_skip_diarization_does_not_call_diarize(cli_env, fake_audio, tmp_path):
    out_path = str(tmp_path / "out.json")
    with patch("cli.prepare_audio", return_value=fake_audio), \
         patch("cli.transcribe_audio", return_value={
             "segments": [{"start": 0.0, "end": 1.0, "text": "hi", "confidence": 0.9}],
             "language": "en",
             "language_source": "detected",
             "transcription_time": 1.0,
             "alignment_time": 0.5,
         }), \
         patch("cli.diarize_audio") as mock_diarize:
        result = CliRunner().invoke(
            transcribe,
            [fake_audio, "--skip-diarization", "--output", out_path],
        )
    assert result.exit_code == 0, result.output
    mock_diarize.assert_not_called()


def test_cli_srt_output_written(cli_env, fake_audio, tmp_path):
    out_path = str(tmp_path / "out.srt")
    with patch("cli.prepare_audio", return_value=fake_audio), \
         patch("cli.transcribe_audio", return_value={
             "segments": [{"start": 0.0, "end": 1.0, "text": "hello", "confidence": 0.9}],
             "language": "en",
             "language_source": "detected",
             "transcription_time": 1.0,
             "alignment_time": 0.5,
         }), \
         patch("cli.diarize_audio", return_value=[]):
        result = CliRunner().invoke(
            transcribe,
            [fake_audio, "--format", "srt", "--output", out_path, "--skip-diarization"],
        )
    assert result.exit_code == 0, result.output
    content = open(out_path, encoding="utf-8").read()
    assert "00:00:00,000 --> 00:00:01,000" in content
    assert "hello" in content
