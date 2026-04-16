import logging
import os
import sys
import time
from typing import Optional
import click
from transcriber.config import load_config
from transcriber.audio import prepare_audio
from transcriber.transcribe import transcribe_audio
from transcriber.diarize import diarize_audio
from transcriber.align import assign_speakers
from transcriber.output import build_output, write_output
from transcriber.formatters import to_srt, to_vtt

# Configure logging once at the entry point
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

@click.command()
@click.argument("audio_file", type=click.Path(exists=True))
@click.option(
    "--output",
    "-o",
    default="outputs/result.json",
    show_default=True,
    help="Path to the output JSON file.",
)
@click.option(
    "--skip-diarization",
    is_flag=True,
    default=False,
    help="Skip speaker diarization. Useful for single-speaker audio or testing.",
)
@click.option(
    "--language",
    "-l",
    default=None,
    help=(
        "ISO language code (e.g. 'en', 'fr') to skip auto-detection and "
        "improve accuracy on known monolingual audio. "
        "WARNING: Whisper does not support code-switching. For bilingual "
        "audio (e.g. French+English in the same file), omit this flag so "
        "auto-detection picks the dominant language."
    ),
)
@click.option(
    "--num-speakers",
    type=int,
    default=None,
    help=(
        "Exact number of speakers in the audio. Improves diarization "
        "accuracy when known. Mutually exclusive with --min-speakers/--max-speakers."
    ),
)
@click.option(
    "--min-speakers",
    type=int,
    default=None,
    help="Minimum number of speakers. Use when exact count is unknown.",
)
@click.option(
    "--max-speakers",
    type=int,
    default=None,
    help="Maximum number of speakers. Use when exact count is unknown.",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["json", "srt", "vtt"], case_sensitive=False),
    default="json",
    show_default=True,
    help=(
        "Output format. The --output path extension must match the chosen "
        "format (.json, .srt, .vtt)."
    ),
)
def transcribe(
    audio_file: str,
    output: str,
    skip_diarization: bool,
    language: Optional[str],
    num_speakers: Optional[int],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
    output_format: str,
) -> None:
    """Transcribe an audio file and identify speakers.

    AUDIO_FILE: Path to the input audio file (WAV, MP3, M4A, etc.)

    Example:
        python cli.py meeting.wav
        python cli.py meeting.wav --output results/meeting.json
        python cli.py meeting.wav --skip-diarization
        python cli.py meeting.wav --language en
        python cli.py meeting.wav --num-speakers 3
        python cli.py meeting.wav --min-speakers 2 --max-speakers 5
    """
    start_time = time.time()
    logger.info(f"Starting transcription pipeline for: {audio_file}")

    output_format = output_format.lower()
    expected_ext = f".{output_format}"
    actual_ext = os.path.splitext(output)[1].lower()
    if actual_ext != expected_ext:
        logger.error(
            f"Output path extension '{actual_ext}' does not match --format "
            f"'{output_format}'. Expected extension: '{expected_ext}'"
        )
        sys.exit(2)

    if num_speakers is not None and (min_speakers is not None or max_speakers is not None):
        logger.error(
            "--num-speakers is mutually exclusive with --min-speakers/--max-speakers"
        )
        sys.exit(2)

    if (
        min_speakers is not None
        and max_speakers is not None
        and min_speakers > max_speakers
    ):
        logger.error("--min-speakers cannot be greater than --max-speakers")
        sys.exit(2)

    try:
        config = load_config(language=language)
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        sys.exit(1)

    try:
        working_dir = os.path.join("outputs", "tmp")
        os.makedirs(working_dir, exist_ok=True)
        audio_prep_start = time.time()
        audio_path = prepare_audio(audio_file, working_dir)
        audio_prep_time = time.time() - audio_prep_start
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        logger.error(f"Audio preparation failed: {e}")
        sys.exit(1)

    try:
        transcription = transcribe_audio(audio_path, config)
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        sys.exit(1)

    speaker_turns = []
    diarization_time = 0.0
    if not skip_diarization:
        try:
            diarize_start = time.time()
            speaker_turns = diarize_audio(
                audio_path,
                config,
                num_speakers=num_speakers,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
            )
            diarization_time = time.time() - diarize_start
        except Exception as e:
            logger.error(f"Diarization failed: {e}")
            logger.warning("Continuing without speaker labels")

    assign_start = time.time()
    enriched_segments = assign_speakers(
        transcription["segments"],
        speaker_turns,
    )
    speaker_assignment_time = time.time() - assign_start

    processing_time = time.time() - start_time
    timings = {
        "total": round(processing_time, 2),
        "audio_prep": round(audio_prep_time, 2),
        "transcription": round(transcription.get("transcription_time", 0.0), 2),
        "alignment": round(transcription.get("alignment_time", 0.0), 2),
        "diarization": round(diarization_time, 2),
        "speaker_assignment": round(speaker_assignment_time, 2),
    }
    output_data = build_output(
        segments=enriched_segments,
        language=transcription["language"],
        audio_path=audio_file,
        config=config,
        processing_time_seconds=processing_time,
        language_source=transcription.get("language_source", "detected"),
        speaker_hints={
            "num_speakers": num_speakers,
            "min_speakers": min_speakers,
            "max_speakers": max_speakers,
        },
        timing_seconds=timings,
    )

    try:
        if output_format == "json":
            written_path = write_output(output_data, output)
        else:
            rendered = to_srt(enriched_segments) if output_format == "srt" else to_vtt(enriched_segments)
            written_path = _write_text_output(rendered, output)
        logger.info(f"Pipeline complete in {processing_time:.1f}s")
        logger.info(f"Output written to: {written_path}")
        click.echo(f"\nDone. Output: {written_path}")
    except RuntimeError as e:
        logger.error(f"Failed to write output: {e}")
        sys.exit(1)


def _write_text_output(content: str, output_path: str) -> str:
    abs_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    try:
        with open(abs_path, "w", encoding="utf-8") as f:
            f.write(content)
    except OSError as e:
        raise RuntimeError(f"Failed to write output file: {abs_path}\nDetails: {e}")
    return abs_path

if __name__ == "__main__":
    transcribe()
