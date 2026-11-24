"""Adaptive speech and visual-context analysis for finished clips.

This module is deliberately conservative: absent a reachable local vision model,
it returns no visual facts rather than guessing from the filename or transcript.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable


LOGGER = logging.getLogger(__name__)
SPEECH_RICH = "speech_rich"
SPEECH_LIGHT = "speech_light"
SILENT = "silent"
FILLER_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "do", "for", "get",
    "have", "i", "in", "is", "it", "just", "me", "my", "of", "oh", "on", "or",
    "so", "that", "the", "this", "to", "uh", "um", "was", "we", "with", "you",
}
REACTION_WORDS = {"ah", "hey", "huh", "no", "oh", "ouch", "whoa", "wow", "yeah"}
PROFANITY = {"asshole", "bastard", "bitch", "bullshit", "fuck", "fucking", "shit", "slut", "whore"}
UNCERTAIN_VISUAL_LANGUAGE = re.compile(r"\b(?:might|maybe|possibly|probably|appears?|seems?|looks like|could be|likely)\b", re.I)


class ContentAnalysisError(RuntimeError):
    """Raised when adaptive context cannot be safely constructed."""


def _words(text: str) -> list[str]:
    return [word.casefold() for word in re.findall(r"[A-Za-z0-9']+", text)]


def analyze_speech(excerpt: str, speech_duration: float, clip_duration: float) -> dict[str, Any]:
    """Classify speech using semantic density, not raw word count alone."""
    words = _words(excerpt)
    meaningful = [
        word for word in words
        if len(word.strip("'")) >= 3
        and word not in FILLER_WORDS
        and word not in REACTION_WORDS
    ]
    lexical_diversity = len(set(meaningful)) / len(meaningful) if meaningful else 0.0
    profanity_count = sum(word in PROFANITY or word.startswith(("fuck", "shit")) for word in words)
    profanity_ratio = profanity_count / len(words) if words else 0.0
    speech_ratio = min(1.0, max(0.0, speech_duration / max(clip_duration, 0.001)))
    semantic_context = (
        len(meaningful) >= 8
        and lexical_diversity >= 0.45
        and profanity_ratio < 0.45
        and speech_ratio >= 0.12
    )
    some_context = (
        len(meaningful) >= 2
        and lexical_diversity >= 0.30
        and speech_ratio >= 0.03
    )
    mode = SPEECH_RICH if semantic_context else SPEECH_LIGHT if some_context else SILENT
    return {
        "total_spoken_words": len(words),
        "meaningful_word_count": len(meaningful),
        "speech_duration": round(max(0.0, speech_duration), 3),
        "speech_ratio": round(speech_ratio, 4),
        "lexical_diversity": round(lexical_diversity, 4),
        "profanity_ratio": round(profanity_ratio, 4),
        "semantic_context": semantic_context,
        "content_mode": mode,
    }


def extract_representative_frames(
    video_path: Path,
    start: float,
    end: float,
    output_dir: Path,
    *,
    count: int = 3,
    ffmpeg: str | None = None,
    run_command: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[Path]:
    """Extract a small, evenly spaced frame sample without loading video in Python."""
    executable = ffmpeg or shutil.which("ffmpeg")
    if executable is None:
        raise ContentAnalysisError("ffmpeg was not found on PATH")
    if not video_path.is_file() or end <= start or count < 1:
        raise ContentAnalysisError("Invalid video or frame extraction interval")
    output_dir.mkdir(parents=True, exist_ok=True)
    duration = end - start
    fps = max(0.05, count / max(duration, 1.0))
    pattern = output_dir / "frame_%02d.jpg"
    result = run_command(
        [
            executable, "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}",
            "-i", str(video_path), "-t", f"{duration:.3f}", "-vf",
            f"fps={fps:.6f},scale=640:-2:force_original_aspect_ratio=decrease",
            "-frames:v", str(count), "-q:v", "4", str(pattern),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise ContentAnalysisError(f"Representative frame extraction failed: {result.stderr.strip()}")
    frames = sorted(output_dir.glob("frame_*.jpg"))
    if not frames:
        raise ContentAnalysisError("FFmpeg extracted no representative frames")
    return frames


def select_vision_model(
    tags_payload: Any,
    *,
    preferred: str | None = None,
) -> str | None:
    """Select a locally installed vision model, never assuming one exists."""
    models: list[dict[str, Any]] = []
    if isinstance(tags_payload, dict):
        for item in tags_payload.get("models", []):
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                models.append(item)
    names = [item["name"] for item in models]
    if preferred and preferred in names:
        return preferred
    # Ollama exposes capabilities on each model entry. This is authoritative
    # even when the model name does not contain a vision marker.
    for item in models:
        capabilities = item.get("capabilities", [])
        if isinstance(capabilities, list) and any(str(capability).casefold() == "vision" for capability in capabilities):
            return item["name"]
    markers = ("vision", "llava", "minicpm-v", "qwen2.5-vl", "gemma3")
    return next((name for name in names if any(marker in name.casefold() for marker in markers)), None)


def _parse_visual_response(raw: str) -> dict[str, Any] | None:
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    description = payload.get("description")
    confidence = payload.get("confidence")
    observations = payload.get("observations", [])
    if not isinstance(description, str) or not description.strip():
        return None
    if not isinstance(confidence, (int, float)) or not 0.0 <= float(confidence) <= 1.0:
        return None
    if not isinstance(observations, list) or not all(isinstance(item, str) and item.strip() for item in observations):
        return None
    if UNCERTAIN_VISUAL_LANGUAGE.search(description):
        return None
    return {
        "description": description.strip(),
        "observations": [item.strip() for item in observations[:8]],
        "confidence": round(float(confidence), 3),
    }


def request_visual_context(
    frames: list[Path],
    *,
    ollama_url: str,
    model: str,
    timeout: float,
    post: Callable[..., Any],
) -> dict[str, Any] | None:
    """Ask a local vision model for observable facts only."""
    images = [base64.b64encode(frame.read_bytes()).decode("ascii") for frame in frames]
    prompt = (
        "Inspect these representative frames from one video clip. Return JSON only: "
        '{"description":"...","observations":["..."],"confidence":0.0}. '
        "Describe only clearly visible objects, people, interface elements, and actions. "
        "Do not infer intent, outcomes, emotions, identities, locations, or events not directly visible. "
        "Use confidence below 0.5 when the frames do not establish useful context."
    )
    try:
        response = post(
            ollama_url,
            json={"model": model, "prompt": prompt, "images": images, "stream": False, "format": "json"},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        raw = payload.get("response") if isinstance(payload, dict) else None
        return _parse_visual_response(raw) if isinstance(raw, str) else None
    except Exception as exc:  # request implementations and test doubles vary
        LOGGER.warning("Visual context unavailable: %s", exc)
        return None


def build_content_context(
    clip: dict[str, Any],
    *,
    final_dir: Path,
    ollama_url: str,
    vision_model: str | None,
    timeout: float,
    post: Callable[..., Any],
    frame_extractor: Callable[..., list[Path]] = extract_representative_frames,
) -> dict[str, Any]:
    """Create structured, verified context for one clip."""
    speech = clip.get("speech_analysis") or analyze_speech(
        clip.get("excerpt", ""), float(clip.get("speech_duration", 0.0)), float(clip["end"]) - float(clip["start"])
    )
    context: dict[str, Any] = {
        "content_mode": speech["content_mode"],
        "transcript_context": clip.get("excerpt", ""),
        "visual_context": "",
        "source_context": clip.get("source_context", ""),
        "confidence": 0.85 if speech["content_mode"] == SPEECH_RICH else 0.35,
        "speech_analysis": speech,
    }
    if speech["content_mode"] == SPEECH_RICH or not vision_model:
        return context
    try:
        with tempfile.TemporaryDirectory(prefix="clip_context_") as temp:
            frames = frame_extractor(
                final_dir / clip["clip_filename"],
                0.0,
                float(clip["end"]) - float(clip["start"]),
                Path(temp),
                count=3,
            )
            visual = request_visual_context(frames, ollama_url=ollama_url, model=vision_model, timeout=timeout, post=post)
        if visual and visual["confidence"] >= 0.5:
            context["visual_context"] = visual["description"]
            context["visual_observations"] = visual["observations"]
            context["confidence"] = visual["confidence"]
    except (OSError, ContentAnalysisError) as exc:
        LOGGER.warning("No visual context for %s: %s", clip["clip_filename"], exc)
    return context
