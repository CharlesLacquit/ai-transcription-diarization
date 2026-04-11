# ai-transcription

CLI tool that transcribes an audio file and identifies speakers. Uses WhisperX for speech recognition and word-level alignment, then pyannote.audio for diarization. Output is a single JSON file. Runs in Docker.

Also includes env-based config, CLI flags, structured logging, unit tests for non-AI logic under `tests/`, and containerization.

## 1. Setup and run

Requires Docker and a Hugging Face token with access to `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`.

```
git clone https://github.com/CharlesLacquit/ai-transcription-diarization.git
cd ai-transcription
cp .env.example .env   # then edit and put your real HF_TOKEN
docker build -t ai-transcription .
```

```
docker run --rm \
    --env-file .env \
    -v ${PWD}:/app \
    ai-transcription \
    python cli.py /app/data/sample.mp3 --output /app/outputs/result.json
```

Available flags: `--output PATH` (default `outputs/result.json`), `--skip-diarization`. `HF_TOKEN` must be set to any non-empty value even with `--skip-diarization`.

Output format:

```json
{
  "metadata": {
    "audio_file": "sample.mp3",
    "language": "fr",
    "whisper_model": "base",
    "device": "cpu",
    "processing_time_seconds": 191.05,
    "segment_count": 18
  },
  "segments": [
    { "start": 0.031, "end": 1.151,  "text": "parents et des élèves.",             "speaker": "SPEAKER_00" },
    { "start": 1.191, "end": 7.613,  "text": "Donc, si vous avez... mon rapport.", "speaker": "SPEAKER_00" },
    { "start": 8.213, "end": 10.133, "text": "Merci beaucoup.",                    "speaker": "SPEAKER_02" }
  ]
}
```

Full metadata also includes `created_at`, `compute_type`, and `processing_mode`. Speaker assignment uses maximum overlap between transcript segments and diarization turns.

## 2. Assumptions and limitations

- Docker is the only supported environment because the Python stack is pinned against `whisperx==3.8.5` and is not practical to install outside Docker.
- Speaker labels are local to one run and not stable across runs.
- The wav2vec2 alignment model is downloaded on first use per language (~360 MB for French) and needs network on that first run.
- No batch mode, no language override, and the output file is overwritten silently if it already exists.
- Tests cover non-AI logic only; transcription, diarization, and the CLI are exercised by manual end-to-end runs.

## 3. CPU or GPU

CPU only. A 2-minute clip takes about 3:11 on CPU (`base` model, `int8`), mostly diarization.

To switch to GPU: change the PyTorch wheel index to `whl/cuXXX` in the Dockerfile, set `DEVICE=cuda` and `COMPUTE_TYPE=float16` in `.env`, add `--gpus all` to `docker run`. Both values pass straight through to whisperx and pyannote with no code changes needed. This has not been tested in this repo.

## 4. Production hardening

- Load models once in a worker process. Every CLI run reloads the models from scratch.
- Bake diarization and alignment models into the image for fully offline use.
- Pass `num_speakers` and `language` hints to improve accuracy and speed.
- Harden the image: multi-stage build to drop the compiler toolchain, non-root user, base image pinned by digest instead of floating tag.
- Move `HF_TOKEN` into a secrets manager instead of a file on disk.
