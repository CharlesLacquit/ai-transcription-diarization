import json
import logging
import os
from datetime import datetime, timezone
from transcriber.config import Config

logger = logging.getLogger(__name__)

def build_output(
    segments: list[dict],
    language: str,
    audio_path: str,
    config: Config,
    processing_time_seconds: float,
    language_source: str = "detected",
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
        "segment_count": segment_count,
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
