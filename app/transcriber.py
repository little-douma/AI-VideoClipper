"""MLX Whisper transcription and transcript persistence."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .utils import OUTPUT_DIR, write_json


LOGGER = logging.getLogger(__name__)
MODEL_NAME = "mlx-community/whisper-small-mlx"


class TranscriptionError(RuntimeError):
    """Raised when MLX Whisper cannot transcribe audio."""


def transcribe_audio(audio_path: Path, model_name: str = MODEL_NAME) -> dict[str, Any]:
    """Transcribe audio with language detection and segment/word timestamps."""
    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)
    try:
        import mlx_whisper
    except Exception as exc:
        raise TranscriptionError(f"Unable to load MLX Whisper: {exc}") from exc

    LOGGER.info("Transcribing audio with %s", model_name)
    try:
        result = mlx_whisper.transcribe(
            str(audio_path),
            path_or_hf_repo=model_name,
            word_timestamps=True,
            verbose=False,
        )
    except Exception as exc:
        raise TranscriptionError(f"MLX Whisper transcription failed: {exc}") from exc
    if not isinstance(result, dict):
        raise TranscriptionError("MLX Whisper returned an unexpected result")
    return result


def save_transcript(transcript: dict[str, Any], destination: Path = OUTPUT_DIR / "transcript.json") -> Path:
    """Persist a Whisper result as JSON."""
    write_json(transcript, destination)
    LOGGER.info("Transcript saved to %s", destination)
    return destination

