"""Shared paths, validation, logging, and filesystem helpers."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS_DIR = PROJECT_ROOT / "downloads"
OUTPUT_DIR = PROJECT_ROOT / "output"
TEMP_DIR = PROJECT_ROOT / "temp"
LOGS_DIR = PROJECT_ROOT / "logs"
CONFIG_DIR = PROJECT_ROOT / "config"


def ensure_project_directories() -> None:
    """Create the application directories when they are first needed."""
    for directory in (DOWNLOADS_DIR, OUTPUT_DIR, TEMP_DIR, LOGS_DIR, CONFIG_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure concise console logging and a persistent application log."""
    ensure_project_directories()
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(LOGS_DIR / "app.log", encoding="utf-8"),
        ],
        force=True,
    )


def validate_youtube_url(url: str) -> bool:
    """Return whether *url* identifies a supported YouTube video URL."""
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    hostname = (parsed.hostname or "").lower().removeprefix("www.")
    if parsed.scheme not in {"http", "https"}:
        return False
    if hostname == "youtu.be":
        return bool(parsed.path.strip("/"))
    if hostname not in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
        return False
    path = parsed.path.rstrip("/")
    if path == "/watch":
        return bool(parse_qs(parsed.query).get("v", [""])[0])
    return bool(re.fullmatch(r"/(shorts|live|embed)/[^/]+", path))


def write_json(data: object, destination: Path) -> None:
    """Write JSON data using UTF-8 and a stable, readable representation."""
    import json

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

