import json
import os
from transcriber.output import build_output, write_output
from transcriber.config import Config


def _make_config():
    return Config(
        hf_token="test_token",
        whisper_model="base",
        device="cpu",
        compute_type="int8",
    )


def _make_segments():
    return [
        {"start": 0.0, "end": 3.0, "text": "Hello there", "speaker": "SPEAKER_00"},
        {"start": 3.5, "end": 6.0, "text": "How are you", "speaker": "SPEAKER_01"},
    ]


def test_build_output_structure():
    output = build_output(
        segments=_make_segments(),
        language="en",
        audio_path="/audio/meeting.wav",
        config=_make_config(),
        processing_time_seconds=42.5,
    )
    assert "metadata" in output
    assert "segments" in output
    assert len(output["segments"]) == 2


def test_build_output_metadata_fields():
    output = build_output(
        segments=_make_segments(),
        language="en",
        audio_path="/audio/meeting.wav",
        config=_make_config(),
        processing_time_seconds=42.5,
    )
    meta = output["metadata"]
    assert meta["language"] == "en"
    assert meta["language_source"] == "detected"
    assert meta["whisper_model"] == "base"
    assert meta["device"] == "cpu"
    assert meta["processing_mode"] == "cpu"
    assert meta["segment_count"] == 2
    assert meta["audio_file"] == "meeting.wav"
    assert meta["processing_time_seconds"] == 42.5
    assert "created_at" in meta


def test_build_output_forced_language_source():
    output = build_output(
        segments=[],
        language="en",
        audio_path="/audio/meeting.wav",
        config=_make_config(),
        processing_time_seconds=1.0,
        language_source="forced",
    )
    assert output["metadata"]["language_source"] == "forced"


def test_build_output_speaker_hints_default_null():
    output = build_output(
        segments=[],
        language="en",
        audio_path="/audio/x.wav",
        config=_make_config(),
        processing_time_seconds=1.0,
    )
    hints = output["metadata"]["speaker_hints"]
    assert hints == {"num_speakers": None, "min_speakers": None, "max_speakers": None}


def test_build_output_speaker_hints_recorded():
    output = build_output(
        segments=[],
        language="en",
        audio_path="/audio/x.wav",
        config=_make_config(),
        processing_time_seconds=1.0,
        speaker_hints={"num_speakers": 3, "min_speakers": None, "max_speakers": None},
    )
    assert output["metadata"]["speaker_hints"]["num_speakers"] == 3


def test_build_output_timing_breakdown():
    output = build_output(
        segments=[],
        language="en",
        audio_path="/audio/x.wav",
        config=_make_config(),
        processing_time_seconds=42.5,
        timing_seconds={
            "total": 42.5,
            "audio_prep": 0.5,
            "transcription": 20.0,
            "alignment": 2.0,
            "diarization": 15.0,
            "speaker_assignment": 0.1,
        },
    )
    t = output["metadata"]["timing_seconds"]
    assert t["total"] == 42.5
    assert t["transcription"] == 20.0
    assert t["diarization"] == 15.0
    assert output["metadata"]["processing_time_seconds"] == 42.5


def test_build_output_timing_defaults_when_omitted():
    output = build_output(
        segments=[],
        language="en",
        audio_path="/audio/x.wav",
        config=_make_config(),
        processing_time_seconds=5.0,
    )
    t = output["metadata"]["timing_seconds"]
    assert t["total"] == 5.0
    assert t["transcription"] is None
    assert t["diarization"] is None


def test_build_output_gpu_mode():
    config = Config(
        hf_token="test",
        whisper_model="large-v2",
        device="cuda",
        compute_type="float16",
    )
    output = build_output(
        segments=[],
        language="fr",
        audio_path="/audio/test.wav",
        config=config,
        processing_time_seconds=10.0,
    )
    assert output["metadata"]["processing_mode"] == "gpu"


def test_write_output(tmp_path):
    output = build_output(
        segments=_make_segments(),
        language="en",
        audio_path="/audio/meeting.wav",
        config=_make_config(),
        processing_time_seconds=42.5,
    )
    output_file = str(tmp_path / "output" / "result.json")
    written_path = write_output(output, output_file)

    assert os.path.exists(written_path)
    with open(written_path, encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["metadata"]["language"] == "en"
    assert len(loaded["segments"]) == 2


def test_write_output_creates_directories(tmp_path):
    output = build_output(
        segments=[],
        language="en",
        audio_path="/audio/test.wav",
        config=_make_config(),
        processing_time_seconds=1.0,
    )
    nested_path = str(tmp_path / "a" / "b" / "c" / "result.json")
    written_path = write_output(output, nested_path)
    assert os.path.exists(written_path)
