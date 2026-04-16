from transcriber.formatters import to_srt, to_vtt, _format_timestamp


def _segments():
    return [
        {"start": 0.0, "end": 2.5, "text": "Hello there", "speaker": "SPEAKER_00"},
        {"start": 2.5, "end": 5.125, "text": "How are you?", "speaker": "SPEAKER_01"},
    ]


def test_format_timestamp_srt():
    assert _format_timestamp(0.0, srt=True) == "00:00:00,000"
    assert _format_timestamp(1.5, srt=True) == "00:00:01,500"
    assert _format_timestamp(3661.123, srt=True) == "01:01:01,123"


def test_format_timestamp_vtt_uses_dot():
    assert _format_timestamp(1.5, srt=False) == "00:00:01.500"


def test_format_timestamp_negative_clamped_to_zero():
    assert _format_timestamp(-1.0, srt=True) == "00:00:00,000"


def test_to_srt_basic():
    out = to_srt(_segments())
    assert "1\n00:00:00,000 --> 00:00:02,500\n[SPEAKER_00] Hello there" in out
    assert "2\n00:00:02,500 --> 00:00:05,125\n[SPEAKER_01] How are you?" in out


def test_to_vtt_basic():
    out = to_vtt(_segments())
    assert out.startswith("WEBVTT\n")
    assert "00:00:00.000 --> 00:00:02.500\n[SPEAKER_00] Hello there" in out
    assert "00:00:02.500 --> 00:00:05.125\n[SPEAKER_01] How are you?" in out


def test_to_srt_empty_segments():
    assert to_srt([]) == ""


def test_to_vtt_empty_segments():
    assert to_vtt([]).strip() == "WEBVTT"


def test_to_srt_special_chars_preserved():
    out = to_srt([{"start": 0.0, "end": 1.0, "text": "Café — déjà vu", "speaker": "SPEAKER_00"}])
    assert "Café — déjà vu" in out


def test_to_srt_no_speaker_omits_prefix():
    out = to_srt([{"start": 0.0, "end": 1.0, "text": "No speaker"}])
    assert "[" not in out.splitlines()[2]
    assert "No speaker" in out


def test_to_srt_trims_whitespace():
    out = to_srt([{"start": 0.0, "end": 1.0, "text": "   padded   ", "speaker": "X"}])
    assert "[X] padded" in out
