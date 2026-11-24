"""Command-line entry point for the Phase 1 local video pipeline."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .audio_extractor import extract_audio
from .downloader import download_video
from .transcriber import save_transcript, transcribe_audio
from .utils import OUTPUT_DIR, configure_logging, ensure_project_directories, validate_youtube_url


LOGGER = logging.getLogger(__name__)


def _summary(transcript: dict[str, object]) -> str:
    text = str(transcript.get("text", "")).strip().replace("\n", " ")
    segments = transcript.get("segments", [])
    language = transcript.get("language", "unknown")
    preview = text[:240] + ("..." if len(text) > 240 else "")
    return f"Language: {language} | Segments: {len(segments) if isinstance(segments, list) else 0}\n{preview}"


def run(url: str, output_dir: Path = OUTPUT_DIR) -> Path:
    """Run download, extraction, transcription, persistence, and cleanup."""
    if not validate_youtube_url(url):
        raise ValueError(f"Invalid YouTube URL: {url}")
    ensure_project_directories()
    video_path = download_video(url)
    audio_path = extract_audio(video_path)
    transcript = transcribe_audio(audio_path)
    transcript_path = save_transcript(transcript, output_dir / "transcript.json")
    print(_summary(transcript))
    if audio_path.exists():
        audio_path.unlink()
        LOGGER.info("Removed temporary audio: %s", audio_path)
    return transcript_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and transcribe an authorized YouTube video locally.")
    parser.add_argument("url", help="YouTube video URL")
    args = parser.parse_args()
    configure_logging()
    try:
        run(args.url)
    except (ValueError, FileNotFoundError, OSError, RuntimeError) as exc:
        LOGGER.error("Pipeline failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

