import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass
class Config:
    hf_token: str
    whisper_model: str
    device: str
    compute_type: str

def load_config() -> Config:
    """Load configuration from environment variables."""
    hf_token = os.getenv("HF_TOKEN", "")
    if not hf_token:
        raise ValueError(
            "HF_TOKEN is required for speaker diarization."
            "Set it in your .env file"
        )

    return Config(
        hf_token=hf_token,
        whisper_model=os.getenv("WHISPER_MODEL", "base"),
        device=os.getenv("DEVICE", "cpu"),
        compute_type=os.getenv("COMPUTE_TYPE", "int8"),
    )
