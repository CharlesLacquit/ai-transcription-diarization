import logging
from typing import Any, Optional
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

def diarize_audio(
    audio_path: str,
    config: Config,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
) -> list[dict]:
    """Run diarization and return speaker turns.

    num_speakers: exact speaker count hint (mutually exclusive with min/max).
    min_speakers, max_speakers: bounds on speaker count when exact is unknown.
    """
    pipeline = load_diarization_pipeline(config)

    pipeline_kwargs = {}
    if num_speakers is not None:
        pipeline_kwargs["num_speakers"] = num_speakers
        logger.info(f"Diarization hint: num_speakers={num_speakers}")
    else:
        if min_speakers is not None:
            pipeline_kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            pipeline_kwargs["max_speakers"] = max_speakers
        if pipeline_kwargs:
            logger.info(f"Diarization hints: {pipeline_kwargs}")

    logger.info(f"Running diarization on: {audio_path}")
    diarization = pipeline(audio_path, **pipeline_kwargs)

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
