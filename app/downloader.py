"""YouTube video download wrapper using the local yt-dlp executable."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

from .utils import DOWNLOADS_DIR, validate_youtube_url


LOGGER = logging.getLogger(__name__)
OUTPUT_TEMPLATE = "%(title).180B [%(id)s].%(ext)s"


class DownloadError(RuntimeError):
    """Raised when yt-dlp cannot retrieve a video."""


def _yt_dlp_path() -> str:
    executable = shutil.which("yt-dlp")
    if executable is None:
        raise DownloadError("yt-dlp was not found on PATH")
    return executable


def _planned_path(url: str, output_dir: Path, executable: str) -> Path:
    result = subprocess.run(
        [executable, "--no-warnings", "--get-filename", "-o", OUTPUT_TEMPLATE, url],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        detail = result.stderr.strip() or "unable to determine the output filename"
        raise DownloadError(detail)
    return output_dir / Path(result.stdout.strip().splitlines()[-1]).name


def _video_id(url: str, executable: str) -> str:
    result = subprocess.run(
        [executable, "--no-warnings", "--get-id", url],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        detail = result.stderr.strip() or "unable to determine the video ID"
        raise DownloadError(detail)
    return result.stdout.strip().splitlines()[-1]


def download_video(
    url: str,
    output_dir: Path = DOWNLOADS_DIR,
    confirm_existing: bool = False,
) -> Path:
    """Download a YouTube video and return its local path.

    Existing files are never overwritten unless ``confirm_existing`` is true.
    """
    if not validate_youtube_url(url):
        raise ValueError(f"Invalid YouTube URL: {url}")
    executable = _yt_dlp_path()
    output_dir.mkdir(parents=True, exist_ok=True)
    planned_path = _planned_path(url, output_dir, executable)
    video_id = _video_id(url, executable)
    existing_paths = [planned_path, *output_dir.glob(f"*[{video_id}].*")]
    existing_path = next((path for path in existing_paths if path.exists()), None)
    if existing_path is not None and not confirm_existing:
        raise FileExistsError(
            f"Download already exists: {existing_path}. "
            "Pass confirm_existing=True to replace it."
        )

    command = [
        executable,
        "--no-playlist",
        "--no-overwrites" if not confirm_existing else "--force-overwrites",
        "-f",
        "bestvideo*+bestaudio/best",
        "--merge-output-format",
        "mp4",
        "-o",
        str(output_dir / OUTPUT_TEMPLATE),
        url,
    ]
    LOGGER.info("Downloading video with yt-dlp")
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise DownloadError(f"yt-dlp failed with exit code {result.returncode}")
    if not planned_path.exists():
        candidates = sorted(output_dir.glob("*"), key=lambda path: path.stat().st_mtime, reverse=True)
        if not candidates:
            raise DownloadError("yt-dlp completed but no video file was found")
        return candidates[0]
    return planned_path

