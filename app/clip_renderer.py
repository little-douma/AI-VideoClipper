"""Render validated highlight timestamps into vertical MP4 clips with FFmpeg."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .utils import DOWNLOADS_DIR, OUTPUT_DIR, configure_logging, write_json


LOGGER = logging.getLogger(__name__)
DEFAULT_PLAN = OUTPUT_DIR / "clips_plan.json"
DEFAULT_CLIPS_DIR = OUTPUT_DIR / "clips"
DEFAULT_REPORT = OUTPUT_DIR / "render_report.json"
MIN_DURATION = 15.0
MAX_DURATION = 60.0
VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}


class RenderError(RuntimeError):
    """Raised when a clip cannot be safely rendered or verified."""


@dataclass(frozen=True)
class MediaInfo:
    duration: float
    width: int | None
    height: int | None
    has_audio: bool


def locate_source_video(downloads_dir: Path = DOWNLOADS_DIR) -> Path:
    """Locate the only downloaded source video, refusing ambiguous input."""
    if not downloads_dir.is_dir():
        raise FileNotFoundError(f"Downloads directory not found: {downloads_dir}")
    candidates = sorted(
        (path for path in downloads_dir.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No source video found in {downloads_dir}")
    if len(candidates) > 1:
        names = ", ".join(path.name for path in candidates)
        raise RenderError(f"Multiple source videos found; refusing to guess: {names}")
    return candidates[0]


def _load_plan(plan_path: Path) -> list[dict[str, Any]]:
    if not plan_path.is_file():
        raise FileNotFoundError(plan_path)
    try:
        payload = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RenderError(f"Unable to read clips plan: {exc}") from exc
    clips = payload.get("clips") if isinstance(payload, dict) else None
    if not isinstance(clips, list):
        raise RenderError("Clips plan must contain a clips list")
    if len(clips) > 5:
        raise RenderError("Clips plan contains more than five clips")
    return clips


def validate_clip_plan(clips: list[dict[str, Any]], source_duration: float) -> list[dict[str, Any]]:
    """Validate plan timestamps without trusting declared durations."""
    if source_duration <= 0:
        raise RenderError("Source video has no positive duration")
    validated: list[dict[str, Any]] = []
    for index, clip in enumerate(clips, start=1):
        if not isinstance(clip, dict):
            raise RenderError(f"Clip {index} is not an object")
        try:
            start = float(clip["start"])
            end = float(clip["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RenderError(f"Clip {index} is missing numeric start/end timestamps") from exc
        if start < 0 or end <= start:
            raise RenderError(f"Clip {index} has invalid timestamp order")
        if end > source_duration + 0.05:
            raise RenderError(f"Clip {index} ends beyond source duration")
        duration = end - start
        if duration < MIN_DURATION - 0.001 or duration > MAX_DURATION + 0.001:
            raise RenderError(f"Clip {index} duration {duration:.3f}s is outside 15-60 seconds")
        validated.append({"index": index, "start": start, "end": end, "duration": duration})

    for previous, current in zip(validated, validated[1:]):
        if current["start"] < previous["end"]:
            raise RenderError(f"Clips {previous['index']} and {current['index']} overlap")
    return validated


def probe_media(path: Path, ffprobe: str | None = None) -> MediaInfo:
    """Read duration, dimensions, and audio presence using ffprobe."""
    executable = ffprobe or shutil.which("ffprobe")
    if executable is None:
        raise RenderError("ffprobe was not found on PATH")
    result = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RenderError(f"ffprobe failed for {path.name}: {result.stderr.strip()}")
    try:
        payload = json.loads(result.stdout)
        duration = float(payload["format"]["duration"])
        streams = payload.get("streams", [])
        video = next((stream for stream in streams if stream.get("codec_type") == "video"), {})
        has_audio = any(stream.get("codec_type") == "audio" for stream in streams)
        return MediaInfo(duration, video.get("width"), video.get("height"), has_audio)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RenderError(f"ffprobe returned invalid metadata for {path.name}") from exc


def _encoder_args(ffmpeg: str, prefer_hardware: bool = True) -> list[str]:
    result = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=False)
    if prefer_hardware and "h264_videotoolbox" in result.stdout:
        return ["-c:v", "h264_videotoolbox", "-b:v", "8M", "-allow_sw", "1"]
    if "libx264" not in result.stdout:
        raise RenderError("No usable H.264 encoder was found in FFmpeg")
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]


def _filter_graph() -> str:
    return (
        "[0:v]split=2[background][foreground];"
        "[background]scale=1080:1920:force_original_aspect_ratio=increase,"
        "crop=1080:1920,boxblur=luma_radius=20:luma_power=2[blurred];"
        "[foreground]scale=1080:1920:force_original_aspect_ratio=decrease,"
        "format=rgba,pad=1080:1920:(ow-iw)/2:(oh-ih)/2:color=black@0[centered];"
        "[blurred][centered]overlay=0:0,format=yuv420p[video]"
    )


def _render_one(
    source: Path,
    clip: dict[str, Any],
    destination: Path,
    ffmpeg: str,
    run_command: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> None:
    def command_for(encoder_args: list[str]) -> list[str]:
        return [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{clip['start']:.6f}",
            "-i",
            str(source),
            "-t",
            f"{clip['duration']:.6f}",
            "-filter_complex",
            _filter_graph(),
            "-map",
            "[video]",
            "-map",
            "0:a:0",
            *encoder_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-avoid_negative_ts",
            "make_zero",
            str(destination),
        ]

    encoder_args = _encoder_args(ffmpeg)
    command = command_for(encoder_args)
    LOGGER.info("Rendering clip %02d: %.3f-%.3f", clip["index"], clip["start"], clip["end"])
    result = run_command(command, capture_output=True, text=True, check=False)
    if result.returncode != 0 and "h264_videotoolbox" in encoder_args:
        LOGGER.warning("VideoToolbox encoder failed; retrying clip %02d with libx264", clip["index"])
        destination.unlink(missing_ok=True)
        software_args = _encoder_args(ffmpeg, prefer_hardware=False)
        result = run_command(command_for(software_args), capture_output=True, text=True, check=False)
    if result.returncode != 0:
        detail = (result.stderr or "").strip() or "unknown FFmpeg error"
        raise RenderError(f"FFmpeg failed for clip {clip['index']}: {detail}")


def render_clips(
    plan_path: Path = DEFAULT_PLAN,
    downloads_dir: Path = DOWNLOADS_DIR,
    clips_dir: Path = DEFAULT_CLIPS_DIR,
    report_path: Path = DEFAULT_REPORT,
    *,
    overwrite: bool = False,
) -> Path:
    """Render and verify every plan entry, then save a render report."""
    source = locate_source_video(downloads_dir)
    if not source.is_file():
        raise FileNotFoundError(source)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RenderError("FFmpeg was not found on PATH")
    source_info = probe_media(source)
    if not source_info.has_audio:
        raise RenderError(f"Source video has no audio stream: {source.name}")
    clips = validate_clip_plan(_load_plan(plan_path), source_info.duration)
    clips_dir.mkdir(parents=True, exist_ok=True)
    destinations = [clips_dir / f"clip_{clip['index']:02d}.mp4" for clip in clips]
    if not overwrite:
        existing = [path for path in [*destinations, report_path] if path.exists()]
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing output: {existing[0]}")

    report: dict[str, Any] = {
        "source_video": source.name,
        "output_resolution": "1080x1920",
        "clips": [],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="clip-render-", dir=str(clips_dir)) as temporary_dir:
            for clip, destination in zip(clips, destinations):
                temporary_output = Path(temporary_dir) / destination.name
                try:
                    _render_one(source, clip, temporary_output, ffmpeg)
                    info = probe_media(temporary_output)
                    tolerance = 0.25
                    if (info.width, info.height) != (1080, 1920):
                        raise RenderError(f"Output dimensions were {info.width}x{info.height}, expected 1080x1920")
                    if not info.has_audio:
                        raise RenderError("Output has no audio stream")
                    if abs(info.duration - clip["duration"]) > tolerance:
                        raise RenderError(
                            f"Output duration {info.duration:.3f}s differs from expected {clip['duration']:.3f}s"
                        )
                    if destination.exists() and not overwrite:
                        raise FileExistsError(destination)
                    temporary_output.rename(destination)
                    report["clips"].append(
                        {
                            "clip_number": clip["index"],
                            "start": clip["start"],
                            "end": clip["end"],
                            "duration": clip["duration"],
                            "output_filename": destination.name,
                            "output_resolution": "1080x1920",
                            "file_size": destination.stat().st_size,
                            "status": "success",
                        }
                    )
                except Exception as exc:
                    report["clips"].append(
                        {
                            "clip_number": clip["index"],
                            "start": clip["start"],
                            "end": clip["end"],
                            "duration": clip["duration"],
                            "output_filename": destination.name,
                            "output_resolution": "1080x1920",
                            "file_size": 0,
                            "status": "failed",
                            "error": str(exc),
                        }
                    )
                    raise
    except Exception:
        write_json(report, report_path)
        raise
    write_json(report, report_path)
    LOGGER.info("Rendered %d clips to %s", len(report["clips"]), clips_dir)
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Render validated clips as vertical MP4 files.")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--downloads", type=Path, default=DOWNLOADS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_CLIPS_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    configure_logging()
    try:
        render_clips(args.plan, args.downloads, args.output_dir, args.report, overwrite=args.overwrite)
    except (FileNotFoundError, FileExistsError, RenderError, OSError) as exc:
        LOGGER.error("Clip rendering failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
