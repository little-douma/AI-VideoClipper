"""Generate and burn word-timed ASS subtitles into rendered vertical clips."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .clip_renderer import MediaInfo, _encoder_args, probe_media
from .utils import OUTPUT_DIR, configure_logging


LOGGER = logging.getLogger(__name__)
DEFAULT_TRANSCRIPT = OUTPUT_DIR / "transcript.json"
DEFAULT_PLAN = OUTPUT_DIR / "clips_plan.json"
DEFAULT_CLIPS_DIR = OUTPUT_DIR / "clips"
DEFAULT_FINAL_DIR = OUTPUT_DIR / "final"
MIN_DURATION = 0.01
MAX_LINES = 2
# Keep lines short enough that 58pt bold text fits inside the padded caption box.
MAX_LINE_CHARS = 26


class SubtitleError(RuntimeError):
    """Raised when subtitle timing, layout, or FFmpeg rendering fails."""


@dataclass(frozen=True)
class WordTiming:
    text: str
    start: float
    end: float


def _number(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SubtitleError(f"Invalid {field} timestamp") from exc
    if number != number or number in (float("inf"), float("-inf")):
        raise SubtitleError(f"Invalid {field} timestamp")
    return number


def load_word_timings(transcript_path: Path = DEFAULT_TRANSCRIPT) -> list[WordTiming]:
    """Load word timestamps produced by the Phase 1 MLX Whisper transcript."""
    if not transcript_path.is_file():
        raise FileNotFoundError(transcript_path)
    try:
        payload = json.loads(transcript_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SubtitleError(f"Unable to read transcript: {exc}") from exc
    timings: list[WordTiming] = []
    for segment in payload.get("segments", []) if isinstance(payload, dict) else []:
        for raw_word in segment.get("words", []) if isinstance(segment, dict) else []:
            if not isinstance(raw_word, dict):
                continue
            text = str(raw_word.get("word", "")).strip()
            if not text:
                continue
            start = _number(raw_word.get("start"), "word start")
            end = _number(raw_word.get("end"), "word end")
            if end <= start:
                continue
            timings.append(WordTiming(text, start, end))
    if not timings:
        raise SubtitleError("Transcript contains no MLX Whisper word timestamps")
    return timings


def align_words_to_clip(words: list[WordTiming], clip_start: float, clip_end: float) -> list[WordTiming]:
    """Clip global word timestamps to a clip and convert them to local time."""
    if clip_start < 0 or clip_end <= clip_start:
        raise SubtitleError("Invalid clip subtitle boundaries")
    aligned: list[WordTiming] = []
    for word in words:
        if word.end <= clip_start or word.start >= clip_end:
            continue
        start = max(word.start, clip_start) - clip_start
        end = min(word.end, clip_end) - clip_start
        if end - start >= MIN_DURATION:
            aligned.append(WordTiming(word.text, start, end))
    return aligned


def wrap_words(words: list[WordTiming], max_chars: int = MAX_LINE_CHARS) -> list[list[WordTiming]]:
    """Wrap words into cues with no more than two readable lines."""
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if not words:
        return []
    total_length = sum(len(word.text) for word in words) + max(0, len(words) - 1)
    if total_length <= max_chars:
        return [words]
    target = total_length / 2
    first: list[WordTiming] = []
    first_length = 0
    split_at = 1
    for index, word in enumerate(words[:-1], start=1):
        first.append(word)
        first_length += len(word.text) + (1 if index > 1 else 0)
        split_at = index
        if first_length >= target:
            break
    return [first, words[split_at:]]


def _cue_groups(words: list[WordTiming]) -> list[list[WordTiming]]:
    groups: list[list[WordTiming]] = []
    current: list[WordTiming] = []
    for word in words:
        proposed = current + [word]
        proposed_length = sum(len(item.text) for item in proposed) + max(0, len(proposed) - 1)
        if current and (proposed_length > MAX_LINE_CHARS * MAX_LINES or len(proposed) > 8):
            groups.append(current)
            current = []
        current.append(word)
    if current:
        groups.append(current)
    return groups


def build_overlay_specs(words: list[WordTiming], clip_duration: float) -> list[dict[str, Any]]:
    """Create per-active-word overlay specifications for native rasterization."""
    if clip_duration <= 0:
        raise SubtitleError("Subtitle clip duration must be positive")
    specs: list[dict[str, Any]] = []
    for cue_index, cue in enumerate(_cue_groups(words)):
        lines = wrap_words(cue)
        for active_index in range(len(cue)):
            active_word = cue[active_index]
            specs.append(
                {
                    "filename": f"overlay_{len(specs):05d}.png",
                    "start": active_word.start,
                    "end": min(clip_duration, active_word.end),
                    "lines": [
                        [
                            {"text": word.text, "active": word is active_word}
                            for word in line
                        ]
                        for line in lines[:MAX_LINES]
                    ],
                }
            )
    if not specs:
        raise SubtitleError("No word timings fall within clip boundaries")
    return specs


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _ass_time(seconds: float) -> str:
    total_centiseconds = max(0, round(seconds * 100))
    hours, remainder = divmod(total_centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    centiseconds, seconds_part = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{seconds_part:02d}.{centiseconds:02d}"


def _karaoke_text(lines: list[list[WordTiming]]) -> str:
    rendered_lines: list[str] = []
    for line in lines[:MAX_LINES]:
        rendered_words = []
        for word in line:
            duration = max(1, round((word.end - word.start) * 100))
            rendered_words.append(f"{{\\kf{duration}}}{_escape_ass_text(word.text)}")
        rendered_lines.append(" ".join(rendered_words))
    return r"\N".join(rendered_lines)


def build_ass(words: list[WordTiming], clip_duration: float) -> str:
    """Build a styled ASS subtitle script with karaoke word highlighting."""
    if clip_duration <= 0:
        raise SubtitleError("Subtitle clip duration must be positive")
    if not words:
        raise SubtitleError("No word timings fall within clip boundaries")
    events: list[str] = []
    cue_words: list[WordTiming] = []
    cue_start = 0.0
    for word in words:
        proposed = cue_words + [word]
        lines = wrap_words(proposed)
        if cue_words and (len(lines) > MAX_LINES or (len(lines) == MAX_LINES and len(lines[-1]) > 1)):
            events.append(
                f"Dialogue: 0,{_ass_time(cue_start)},{_ass_time(cue_words[-1].end)},Default,,0,0,0,,{_karaoke_text(wrap_words(cue_words))}"
            )
            cue_words = []
            cue_start = word.start
        if not cue_words:
            cue_start = word.start
        cue_words.append(word)
    if cue_words:
        events.append(
            f"Dialogue: 0,{_ass_time(cue_start)},{_ass_time(min(clip_duration, cue_words[-1].end))},Default,,0,0,0,,{_karaoke_text(wrap_words(cue_words))}"
        )
    if not events:
        raise SubtitleError("Unable to create subtitle events")
    return """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, TertiaryColour, BackColour, Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,62,&H00FFFFFF,&H0000FFFF,&H00000000,&H99000000,-1,0,1,4,2,2,48,48,330,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
""" + "\n".join(events) + "\n"


def _subtitle_filter_path(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace(":", r"\:").replace("'", r"\'")


def _render_subtitled(
    source: Path,
    overlay_dir: Path,
    overlays: list[dict[str, Any]],
    destination: Path,
    ffmpeg: str,
    duration: float,
    run_command: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> None:
    def command_for(encoder_args: list[str]) -> list[str]:
        filter_parts = []
        current = "[0:v]"
        for index, overlay in enumerate(overlays, start=1):
            next_label = f"[v{index}]"
            enable = f"between(t\\,{overlay['start']:.3f}\\,{overlay['end']:.3f})"
            filter_parts.append(
                f"{current}[{index}:v]overlay=0:0:enable={enable}:eof_action=repeat{next_label}"
            )
            current = next_label
        filter_graph = ";".join(filter_parts)
        return [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source),
            *sum((["-loop", "1", "-i", str(overlay_dir / overlay["filename"])] for overlay in overlays), []),
            "-filter_complex",
            f"{filter_graph};{current}format=yuv420p[video]",
            "-map",
            "[video]",
            "-map",
            "0:a:0",
            "-t",
            f"{duration:.6f}",
            *encoder_args,
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(destination),
        ]

    encoder_args = _encoder_args(ffmpeg)
    result = run_command(command_for(encoder_args), capture_output=True, text=True, check=False)
    if result.returncode != 0 and "h264_videotoolbox" in encoder_args:
        LOGGER.warning("VideoToolbox subtitle encoder failed; retrying with libx264")
        destination.unlink(missing_ok=True)
        result = run_command(command_for(_encoder_args(ffmpeg, prefer_hardware=False)), capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SubtitleError(f"FFmpeg subtitle rendering failed: {(result.stderr or '').strip()}")


def _rasterize_overlays(
    overlays: list[dict[str, Any]],
    temporary_dir: Path,
    run_command: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> Path:
    swift = shutil.which("swift")
    if swift is None:
        raise SubtitleError("Swift is required for native subtitle rasterization on macOS")
    script = Path(__file__).with_name("subtitle_rasterizer.swift")
    overlay_dir = temporary_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    specs_path = temporary_dir / "overlay_specs.json"
    specs_path.write_text(json.dumps(overlays), encoding="utf-8")
    cache_dir = temporary_dir / "swift-module-cache"
    cache_dir.mkdir(exist_ok=True)
    environment = os.environ.copy()
    environment["CLANG_MODULE_CACHE_PATH"] = str(cache_dir)
    result = run_command(
        [swift, str(script), str(specs_path), str(overlay_dir)],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    if result.returncode != 0:
        raise SubtitleError(f"Native subtitle rasterization failed: {(result.stderr or '').strip()}")
    missing = [overlay["filename"] for overlay in overlays if not (overlay_dir / overlay["filename"]).is_file()]
    if missing:
        raise SubtitleError(f"Native subtitle rasterizer did not create overlays: {missing[0]}")
    return overlay_dir


def generate_subtitles(
    transcript_path: Path = DEFAULT_TRANSCRIPT,
    plan_path: Path = DEFAULT_PLAN,
    clips_dir: Path = DEFAULT_CLIPS_DIR,
    final_dir: Path = DEFAULT_FINAL_DIR,
    *,
    overwrite: bool = False,
) -> list[Path]:
    """Burn aligned subtitles into all rendered clips and return final paths."""
    words = load_word_timings(transcript_path)
    try:
        plan_payload = json.loads(plan_path.read_text(encoding="utf-8"))
        clips = plan_payload["clips"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise SubtitleError(f"Unable to read clips plan: {exc}") from exc
    if not isinstance(clips, list):
        raise SubtitleError("Clips plan must contain a clips list")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SubtitleError("FFmpeg was not found on PATH")
    final_dir.mkdir(parents=True, exist_ok=True)
    output_paths = [final_dir / f"clip_{index:02d}.mp4" for index in range(1, len(clips) + 1)]
    if not overwrite:
        existing = next((path for path in output_paths if path.exists()), None)
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing subtitled clip: {existing}")

    results: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="subtitle-render-", dir=str(final_dir)) as temporary_dir:
        for index, clip in enumerate(clips, start=1):
            try:
                start = _number(clip["start"], "clip start")
                end = _number(clip["end"], "clip end")
            except (KeyError, TypeError) as exc:
                raise SubtitleError(f"Clip {index} has invalid boundaries") from exc
            source = clips_dir / f"clip_{index:02d}.mp4"
            if not source.is_file():
                raise FileNotFoundError(source)
            media: MediaInfo = probe_media(source)
            aligned = align_words_to_clip(words, start, end)
            overlays = build_overlay_specs(aligned, end - start)
            overlay_dir = _rasterize_overlays(overlays, Path(temporary_dir))
            temporary_output = Path(temporary_dir) / f"clip_{index:02d}.mp4"
            _render_subtitled(source, overlay_dir, overlays, temporary_output, ffmpeg, media.duration)
            rendered_info = probe_media(temporary_output)
            if (rendered_info.width, rendered_info.height) != (media.width, media.height):
                raise SubtitleError(f"Subtitle output dimensions changed for clip {index}")
            if not rendered_info.has_audio:
                raise SubtitleError(f"Subtitle output has no audio for clip {index}")
            if abs(rendered_info.duration - media.duration) > 0.25:
                raise SubtitleError(f"Subtitle output duration changed for clip {index}")
            destination = output_paths[index - 1]
            if destination.exists() and not overwrite:
                raise FileExistsError(destination)
            temporary_output.rename(destination)
            results.append(destination)
            LOGGER.info("Saved subtitled clip %02d to %s", index, destination)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Burn animated word-by-word subtitles into rendered clips.")
    parser.add_argument("--transcript", type=Path, default=DEFAULT_TRANSCRIPT)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS_DIR)
    parser.add_argument("--final-dir", type=Path, default=DEFAULT_FINAL_DIR)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    configure_logging()
    try:
        generate_subtitles(args.transcript, args.plan, args.clips_dir, args.final_dir, overwrite=args.overwrite)
    except (FileNotFoundError, FileExistsError, SubtitleError, OSError) as exc:
        LOGGER.error("Subtitle generation failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
