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
def transcribe(
    audio_file: str,
    output: str,
    skip_diarization: bool,
    language: Optional[str],
    num_speakers: Optional[int],
    min_speakers: Optional[int],
    max_speakers: Optional[int],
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
        audio_path = prepare_audio(audio_file, working_dir)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        logger.error(f"Audio preparation failed: {e}")
        sys.exit(1)

    try:
        transcription = transcribe_audio(audio_path, config)
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        sys.exit(1)

    speaker_turns = []
    if not skip_diarization:
        try:
            speaker_turns = diarize_audio(
                audio_path,
                config,
                num_speakers=num_speakers,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
            )
        except Exception as e:
            logger.error(f"Diarization failed: {e}")
            logger.warning("Continuing without speaker labels")

    enriched_segments = assign_speakers(
        transcription["segments"],
        speaker_turns,
    )

    processing_time = time.time() - start_time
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
    )

    try:
        written_path = write_output(output_data, output)
        logger.info(f"Pipeline complete in {processing_time:.1f}s")
        logger.info(f"Output written to: {written_path}")
        click.echo(f"\nDone. Output: {written_path}")
    except RuntimeError as e:
        logger.error(f"Failed to write output: {e}")
        sys.exit(1)

if __name__ == "__main__":
    transcribe()
