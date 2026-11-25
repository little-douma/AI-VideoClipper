"""Remove generated downloads, run artifacts, logs, temp files, and caches."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from .utils import DOWNLOADS_DIR, LOGS_DIR, OUTPUT_DIR, PROJECT_ROOT, TEMP_DIR, ensure_project_directories


ARTIFACT_DIRS = (DOWNLOADS_DIR, OUTPUT_DIR, TEMP_DIR, LOGS_DIR)


def _clear_directory(directory: Path) -> int:
    """Delete everything inside *directory*, keep the folder, restore `.gitkeep`."""
    if not directory.exists():
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ".gitkeep").touch()
        return 0
    removed = 0
    for child in directory.iterdir():
        if child.name == ".gitkeep":
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink(missing_ok=True)
        removed += 1
    (directory / ".gitkeep").touch()
    return removed


def _clear_pycache(root: Path = PROJECT_ROOT) -> int:
    """Remove `__pycache__` and `.pytest_cache` dirs under the repo (skip `.venv`)."""
    removed = 0
    skip_parts = {".venv", "venv", "env", "ENV"}
    for path in root.rglob("*"):
        if not path.is_dir():
            continue
        if skip_parts.intersection(path.parts):
            continue
        if path.name in {"__pycache__", ".pytest_cache"}:
            shutil.rmtree(path, ignore_errors=True)
            removed += 1
    return removed


def clean_generated(*, caches: bool = True) -> dict[str, int]:
    """Clear generated project artifacts. Returns counts of top-level items removed."""
    ensure_project_directories()
    counts = {directory.name: _clear_directory(directory) for directory in ARTIFACT_DIRS}
    counts["caches"] = _clear_pycache() if caches else 0
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clear generated downloads, output runs, logs, temp files, and Python caches."
    )
    parser.add_argument(
        "--keep-caches",
        action="store_true",
        help="Leave __pycache__ / .pytest_cache directories in place.",
    )
    args = parser.parse_args()
    counts = clean_generated(caches=not args.keep_caches)
    total = sum(counts.values())
    details = ", ".join(f"{name}={count}" for name, count in counts.items())
    print(f"Cleared generated files ({total} items): {details}")


if __name__ == "__main__":
    main()
