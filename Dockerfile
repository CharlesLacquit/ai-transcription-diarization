FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Basic system setup: Python, ffmpeg, git, and build tools.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 \
        python3.10-dev \
        python3-pip \
        ffmpeg \
        git \
        build-essential \
        pkg-config \
        ca-certificates \
        wget \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

WORKDIR /app

RUN pip install --upgrade pip setuptools wheel

# Install CPU-only PyTorch first to avoid pulling CUDA packages.
RUN pip install \
        torch==2.8.0+cpu \
        torchaudio==2.8.0+cpu \
        torchvision==0.23.0+cpu \
        --index-url https://download.pytorch.org/whl/cpu

# Install the main transcription/AI dependencies with pinned versions.
RUN pip install \
        "numpy==2.1.3" \
        "ctranslate2==4.7.1" \
        "faster-whisper==1.2.1" \
        "torchcodec==0.7.0" \
        "transformers==4.48.3"

# These are pinned to keep pyannote install more stable.
RUN pip install \
        "lightning==2.6.1" \
        "torchmetrics==1.9.0" \
        "pyannote.audio==4.0.4"

RUN pip install "whisperx==3.8.5"

# App dependencies.
RUN pip install \
        "ffmpeg-python==0.2.0" \
        "click==8.1.7" \
        "python-dotenv==1.0.1" \
        "pytest==7.4.4"

# Download the base model during build so runtime does not depend on internet.
RUN mkdir -p /app/models && \
    python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8', download_root='/app/models')"

# Copy project files last to keep dependency layers cached.
COPY . .

CMD ["python", "cli.py", "--help"]
