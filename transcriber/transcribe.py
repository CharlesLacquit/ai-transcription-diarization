import logging
import os
import time
from typing import Any
import whisperx
from transcriber.config import Config

logger = logging.getLogger(__name__)

MODELS_DIR = "/app/models"

# faster-whisper caches under models--Systran--faster-whisper-{name}/snapshots/
def _get_model_path(model_name: str) -> str:
    repo_dir = os.path.join(
        MODELS_DIR,
        f"models--Systran--faster-whisper-{model_name}",
        "snapshots",
    )
    if os.path.exists(repo_dir):
        snapshots = os.listdir(repo_dir)
        if snapshots:
            snapshot_path = os.path.join(repo_dir, snapshots[0])
            logger.info(f"Using local model at: {snapshot_path}")
            return snapshot_path

    logger.warning(f"Local model not found, will attempt download for: {model_name}")
    return model_name

def load_whisper_model(config: Config) -> Any:
    logger.info(
        f"Loading Whisper model '{config.whisper_model}' "
        f"on {config.device} with compute type {config.compute_type}"
    )

    model_path = _get_model_path(config.whisper_model)
    model = whisperx.load_model(
        model_path,
        device=config.device,
        compute_type=config.compute_type,
        download_root=MODELS_DIR,
    )
    logger.info("Whisper model loaded successfully")
    return model

def transcribe_audio(audio_path: str, config: Config) -> dict:
    """Run whisperx transcription and alignment.

    Returns segments, language, language_source, and per-stage timings
    (transcription_time, alignment_time) in seconds.
    """
    logger.info(f"Starting transcription: {audio_path}")

    audio = whisperx.load_audio(audio_path)

    model = load_whisper_model(config)

    transcribe_kwargs = {"batch_size": 4}
    if config.language:
        transcribe_kwargs["language"] = config.language
        logger.info(f"Forcing language: {config.language} (auto-detection skipped)")

    transcribe_start = time.time()
    result = model.transcribe(audio, **transcribe_kwargs)
    transcription_time = time.time() - transcribe_start

    language = result.get("language", "unknown")
    language_source = "forced" if config.language else "detected"
    logger.info(
        f"Transcription complete in {transcription_time:.1f}s. "
        f"Language: {language} ({language_source})"
    )

    align_start = time.time()
    align_model, align_metadata = whisperx.load_align_model(
        language_code=language,
        device=config.device,
        model_dir=MODELS_DIR,
    )

    aligned_result = whisperx.align(
        result["segments"],
        align_model,
        align_metadata,
        audio,
        config.device,
        return_char_alignments=False,
    )
    alignment_time = time.time() - align_start
    segments = aligned_result.get("segments", [])
    segments = _attach_confidence(segments)
    logger.info(f"Alignment complete in {alignment_time:.1f}s. Got {len(segments)} segments")

    return {
        "segments": segments,
        "language": language,
        "language_source": language_source,
        "transcription_time": transcription_time,
        "alignment_time": alignment_time,
    }


def _attach_confidence(segments: list[dict]) -> list[dict]:
    """Compute per-segment confidence as the mean of word-level alignment
    scores. Null when no word scores are available (e.g. segment with no
    aligned words)."""
    enriched = []
    for seg in segments:
        words = seg.get("words") or []
        word_scores = [w.get("score") for w in words if isinstance(w.get("score"), (int, float))]
        confidence = round(sum(word_scores) / len(word_scores), 4) if word_scores else None
        seg_out = dict(seg)
        seg_out["confidence"] = confidence
        enriched.append(seg_out)
    return enriched
