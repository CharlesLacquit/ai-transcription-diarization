import os
import logging
import ffmpeg

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".mp4", ".flac", ".ogg", ".wma"}
MIN_FILE_SIZE_BYTES = 1000  # anything smaller is almost certainly empty or corrupt

def validate_audio_file(file_path: str) -> str:
    """Check the file exists and has a supported extension."""
    abs_path = os.path.abspath(file_path)

    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Audio file not found: {abs_path}")

    if not os.path.isfile(abs_path):
        raise ValueError(f"Path is not a file: {abs_path}")

    if os.path.getsize(abs_path) < MIN_FILE_SIZE_BYTES:
        raise ValueError(
            f"File is too small to be a valid audio file: {abs_path} "
            f"({os.path.getsize(abs_path)} bytes)"
        )

    ext = os.path.splitext(abs_path)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported audio format: '{ext}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    return abs_path


# Convert to 16kHz mono WAV for whisper
def convert_to_wav(input_path: str, output_path: str) -> str:
    logger.info(f"Converting audio to 16kHz mono WAV: {input_path} -> {output_path}")
    try:
        (
            ffmpeg
            .input(input_path)
            .output(
                output_path,
                ar=16000,      # 16kHz sample rate - required by Whisper
                ac=1,          # mono channel
                acodec="pcm_s16le",  # standard WAV encoding
            )
            .overwrite_output()
            .run(quiet=True)
        )
    except ffmpeg.Error as e:
        raise RuntimeError(
            f"FFmpeg failed to convert audio file: {input_path}\n"
            f"Details: {e.stderr.decode() if e.stderr else 'unknown error'}"
        )

    logger.info(f"Conversion complete: {output_path}")
    return output_path


def prepare_audio(file_path: str, working_dir: str) -> str:
    """Validate input and convert to WAV if needed."""
    validated_path = validate_audio_file(file_path)

    ext = os.path.splitext(validated_path)[1].lower()
    if ext == ".wav":
        return validated_path

    base_name = os.path.splitext(os.path.basename(validated_path))[0]
    output_path = os.path.join(working_dir, f"{base_name}_converted.wav")
    return convert_to_wav(validated_path, output_path)
