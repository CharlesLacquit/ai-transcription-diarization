import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional
from transcriber.config import Config

logger = logging.getLogger(__name__)

def build_output(
    segments: list[dict],
    language: str,
    audio_path: str,
    config: Config,
    processing_time_seconds: float,
    language_source: str = "detected",
    speaker_hints: Optional[dict] = None,
    timing_seconds: Optional[dict] = None,
) -> dict:
    """Build the structured JSON output."""
    return {
        "metadata": _build_metadata(
            audio_path=audio_path,
            language=language,
            config=config,
            processing_time_seconds=processing_time_seconds,
            segment_count=len(segments),
            language_source=language_source,
            speaker_hints=speaker_hints,
            timing_seconds=timing_seconds,
        ),
        "segments": segments,
    }

def _build_metadata(
    audio_path: str,
    language: str,
    config: Config,
    processing_time_seconds: float,
    segment_count: int,
    language_source: str,
    speaker_hints: Optional[dict],
    timing_seconds: Optional[dict],
) -> dict:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "audio_file": os.path.basename(audio_path),
        "language": language,
        "language_source": language_source,
        "whisper_model": config.whisper_model,
        "device": config.device,
        "compute_type": config.compute_type,
        "processing_mode": "cpu" if config.device == "cpu" else "gpu",
        "processing_time_seconds": round(processing_time_seconds, 2),
        "timing_seconds": _normalize_timings(timing_seconds, processing_time_seconds),
        "segment_count": segment_count,
        "speaker_hints": _normalize_speaker_hints(speaker_hints),
    }


def _normalize_timings(timings: Optional[dict], total: float) -> dict:
    base = {
        "total": round(total, 2),
        "audio_prep": None,
        "transcription": None,
        "alignment": None,
        "diarization": None,
        "speaker_assignment": None,
    }
    if timings:
        base.update({k: v for k, v in timings.items() if k in base})
    return base

def _normalize_speaker_hints(hints: Optional[dict]) -> dict:
    if not hints:
        return {"num_speakers": None, "min_speakers": None, "max_speakers": None}
    return {
        "num_speakers": hints.get("num_speakers"),
        "min_speakers": hints.get("min_speakers"),
        "max_speakers": hints.get("max_speakers"),
    }

def write_output(output: dict, output_path: str) -> str:
    """Write output dict to a JSON file."""
    abs_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)

    try:
        with open(abs_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        logger.info(f"Output written to: {abs_path}")
        return abs_path
    except OSError as e:
        raise RuntimeError(f"Failed to write output file: {abs_path}\nDetails: {e}")
