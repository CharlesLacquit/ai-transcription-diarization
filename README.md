# ai-transcription

CLI tool that transcribes an audio file and identifies speakers. Uses WhisperX for speech recognition and word-level alignment, then pyannote.audio for diarization. Output is JSON, SRT, or WebVTT. Runs in Docker.

Also includes env-based config, CLI flags, structured logging, per-stage timing in the output, per-segment confidence scores, unit tests for non-AI logic under `tests/`, and containerization.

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

Available flags: `--output PATH` (default `outputs/result.json`), `--format json|srt|vtt` (default `json`, extension must match), `--language CODE` / `-l CODE` (ISO code like `en` or `fr`, skips auto-detection on known monolingual audio), `--num-speakers N` (exact speaker count hint), `--min-speakers N` / `--max-speakers N` (bounds, mutually exclusive with `--num-speakers`), `--skip-diarization`. `HF_TOKEN` must be set to any non-empty value even with `--skip-diarization`.

Note on `--language`: Whisper does not support code-switching. For bilingual Senate audio (French and English in the same file), omit the flag so auto-detection picks the dominant language. Only force a language when you know the audio is monolingual.

Output format:

```json
{
  "metadata": {
    "audio_file": "sample.mp3",
    "language": "fr",
    "language_source": "detected",
    "whisper_model": "base",
    "device": "cpu",
    "processing_time_seconds": 188.79,
    "timing_seconds": {
      "total": 188.79,
      "audio_prep": 0.28,
      "transcription": 11.72,
      "alignment": 14.75,
      "diarization": 160.79,
      "speaker_assignment": 0.0
    },
    "segment_count": 18,
    "speaker_hints": { "num_speakers": 3, "min_speakers": null, "max_speakers": null }
  },
  "segments": [
    { "start": 0.031, "end": 1.151,  "text": "parents et des élèves.",             "speaker": "SPEAKER_00", "confidence": 0.3815 },
    { "start": 1.191, "end": 7.613,  "text": "Donc, si vous avez... mon rapport.", "speaker": "SPEAKER_00", "confidence": 0.5259 },
    { "start": 8.213, "end": 10.133, "text": "Merci beaucoup.",                    "speaker": "SPEAKER_02", "confidence": 0.4150 }
  ]
}
```

Full metadata also includes `created_at`, `compute_type`, and `processing_mode`. `language_source` is `detected` by default or `forced` when `--language` is passed. `confidence` is the mean of word-level alignment scores on the segment (null when no word is aligned). Speaker assignment uses maximum overlap between transcript segments and diarization turns.

For SRT or WebVTT, segments render with the speaker label prefixed in brackets:

```
1
00:00:00,031 --> 00:00:01,151
[SPEAKER_00] parents et des élèves.

2
00:00:08,213 --> 00:00:10,133
[SPEAKER_02] Merci beaucoup.
```

## 2. Assumptions and limitations

- Docker is the only supported environment because the Python stack is pinned against `whisperx==3.8.5` and is not practical to install outside Docker.
- Speaker labels are local to one run and not stable across runs.
- The wav2vec2 alignment model is downloaded on first use per language (~360 MB for French) and needs network on that first run.
- No batch mode. The output file is overwritten silently if it already exists.
- `--language` forces a single ISO code. Whisper cannot handle code-switched bilingual audio in one pass.
- `confidence` measures how well the alignment model matched each word on the segment, not ASR correctness. `base` model scores are lower on non-English audio and should be read as relative, not absolute.
- Tests cover non-AI logic only; transcription and diarization are exercised by manual end-to-end runs.

## 3. CPU or GPU

CPU only. A 2-minute clip takes about 3:11 on CPU (`base` model, `int8`), mostly diarization.

To switch to GPU: change the PyTorch wheel index to `whl/cuXXX` in the Dockerfile, set `DEVICE=cuda` and `COMPUTE_TYPE=float16` in `.env`, add `--gpus all` to `docker run`. Both values pass straight through to whisperx and pyannote with no code changes needed. This has not been tested in this repo.

## 4. Production hardening

- Load models once in a worker process. Every CLI run reloads the models from scratch.
- Bake diarization and alignment models into the image for fully offline use.
- Harden the image: multi-stage build to drop the compiler toolchain, non-root user, base image pinned by digest instead of floating tag.
- Move `HF_TOKEN` into a secrets manager instead of a file on disk.
