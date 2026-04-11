import logging
from typing import Any
import torch
from pyannote.audio import Pipeline
from transcriber.config import Config

logger = logging.getLogger(__name__)

def load_diarization_pipeline(config: Config) -> Any:
    """Load pyannote diarization pipeline."""
    logger.info("Loading pyannote diarization pipeline")
    try:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=config.hf_token,
        )
        pipeline.to(torch.device(config.device))
        logger.info("Diarization pipeline loaded successfully")
        return pipeline
    except Exception as e:
        raise RuntimeError(f"Failed to load diarization pipeline: {e}")

def diarize_audio(audio_path: str, config: Config) -> list[dict]:
    """Run diarization and return speaker turns."""
    pipeline = load_diarization_pipeline(config)

    logger.info(f"Running diarization on: {audio_path}")
    diarization = pipeline(audio_path)

    # pyannote 4.x wraps this differently
    annotation = getattr(diarization, "speaker_diarization", diarization)

    turns = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        turns.append({
            "start": round(turn.start, 3),
            "end": round(turn.end, 3),
            "speaker": speaker,
        })

    logger.info(f"Diarization complete. Found {len(turns)} speaker turns")
    return turns
