from transcriber.align import assign_speakers, _compute_overlap

def test_compute_overlap_full():
    assert _compute_overlap(0.0, 5.0, 0.0, 5.0) == 5.0

def test_compute_overlap_partial():
    assert _compute_overlap(0.0, 3.0, 2.0, 5.0) == 1.0

def test_compute_overlap_none():
    assert _compute_overlap(0.0, 2.0, 3.0, 5.0) == 0.0

def test_compute_overlap_adjacent():
    assert _compute_overlap(0.0, 2.0, 2.0, 4.0) == 0.0

def test_assign_speakers_basic():
    segments = [
        {"start": 0.0, "end": 3.0, "text": "Hello there"},
        {"start": 4.0, "end": 7.0, "text": "How are you"},
    ]
    turns = [
        {"start": 0.0, "end": 3.5, "speaker": "SPEAKER_00"},
        {"start": 3.5, "end": 8.0, "speaker": "SPEAKER_01"},
    ]
    result = assign_speakers(segments, turns)
    assert result[0]["speaker"] == "SPEAKER_00"
    assert result[1]["speaker"] == "SPEAKER_01"
    assert result[0]["text"] == "Hello there"

def test_assign_speakers_no_turns():
    segments = [{"start": 0.0, "end": 3.0, "text": "Hello"}]
    result = assign_speakers(segments, [])
    assert result[0]["speaker"] == "UNKNOWN"

def test_assign_speakers_unknown_when_no_overlap():
    segments = [{"start": 10.0, "end": 12.0, "text": "Late segment"}]
    turns = [{"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"}]
    result = assign_speakers(segments, turns)
    assert result[0]["speaker"] == "UNKNOWN"

def test_assign_speakers_propagates_confidence():
    segments = [
        {"start": 0.0, "end": 3.0, "text": "Hello", "confidence": 0.92}
    ]
    turns = [{"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"}]
    result = assign_speakers(segments, turns)
    assert result[0]["confidence"] == 0.92

def test_assign_speakers_null_confidence_when_missing():
    segments = [{"start": 0.0, "end": 3.0, "text": "Hello"}]
    turns = [{"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"}]
    result = assign_speakers(segments, turns)
    assert result[0]["confidence"] is None

def test_assign_speakers_no_turns_preserves_confidence():
    segments = [
        {"start": 0.0, "end": 3.0, "text": "Hello", "confidence": 0.5}
    ]
    result = assign_speakers(segments, [])
    assert result[0]["speaker"] == "UNKNOWN"
    assert result[0]["confidence"] == 0.5
