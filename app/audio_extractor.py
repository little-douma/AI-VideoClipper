"""Extract normalized speech audio through FFmpeg."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

from .utils import TEMP_DIR


LOGGER = logging.getLogger(__name__)


class AudioExtractionError(RuntimeError):
    """Raised when FFmpeg cannot extract audio."""


def extract_audio(video_path: Path, output_dir: Path = TEMP_DIR) -> Path:
    """Extract mono, 16 kHz PCM WAV audio from ``video_path``."""
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioExtractionError("FFmpeg was not found on PATH")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{video_path.stem}.wav"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    LOGGER.info("Extracting 16 kHz mono audio")
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.strip() or "unknown FFmpeg error"
        raise AudioExtractionError(detail)
    return output_path

