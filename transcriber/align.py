import logging

logger = logging.getLogger(__name__)

def assign_speakers(
    transcript_segments: list[dict],
    speaker_turns: list[dict],
) -> list[dict]:
    """Match transcript segments to speaker turns by time overlap.
    Falls back to UNKNOWN if no match.
    """
    if not speaker_turns:
        logger.warning("No speaker turns found, all segments will be UNKNOWN")
        return [_build_enriched(seg, "UNKNOWN") for seg in transcript_segments]

    enriched = []
    for segment in transcript_segments:
        seg_start = segment.get("start", 0.0)
        seg_end = segment.get("end", 0.0)
        speaker = _find_best_speaker(seg_start, seg_end, speaker_turns)
        enriched.append(_build_enriched(segment, speaker))

    return enriched


def _build_enriched(segment: dict, speaker: str) -> dict:
    return {
        "start": round(segment.get("start", 0.0), 3),
        "end": round(segment.get("end", 0.0), 3),
        "text": segment.get("text", "").strip(),
        "speaker": speaker,
        "confidence": segment.get("confidence"),
    }

def _find_best_speaker(
    seg_start: float,
    seg_end: float,
    speaker_turns: list[dict],
) -> str:
    best_speaker = "UNKNOWN"
    best_overlap = 0.0

    for turn in speaker_turns:
        overlap = _compute_overlap(
            seg_start, seg_end,
            turn["start"], turn["end"]
        )
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = turn["speaker"]

    return best_speaker

# interval overlap in seconds
def _compute_overlap(
    start_a: float, end_a: float,
    start_b: float, end_b: float,
) -> float:
    overlap_start = max(start_a, start_b)
    overlap_end = min(end_a, end_b)
    return max(0.0, overlap_end - overlap_start)
