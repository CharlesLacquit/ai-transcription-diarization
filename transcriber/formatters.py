"""Subtitle format exporters (SRT, WebVTT) for transcript segments."""


def to_srt(segments: list[dict]) -> str:
    """Render segments as SRT. Speaker label is prefixed to the cue text."""
    lines = []
    for idx, seg in enumerate(segments, start=1):
        start = _format_timestamp(seg.get("start", 0.0), srt=True)
        end = _format_timestamp(seg.get("end", 0.0), srt=True)
        text = _format_cue_text(seg)
        lines.append(str(idx))
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def to_vtt(segments: list[dict]) -> str:
    """Render segments as WebVTT. Speaker label is prefixed to the cue text."""
    lines = ["WEBVTT", ""]
    for seg in segments:
        start = _format_timestamp(seg.get("start", 0.0), srt=False)
        end = _format_timestamp(seg.get("end", 0.0), srt=False)
        text = _format_cue_text(seg)
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def _format_cue_text(seg: dict) -> str:
    text = (seg.get("text") or "").strip()
    speaker = seg.get("speaker")
    if speaker:
        return f"[{speaker}] {text}"
    return text


def _format_timestamp(seconds: float, srt: bool) -> str:
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    sep = "," if srt else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{millis:03d}"
