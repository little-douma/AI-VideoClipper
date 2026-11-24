"""Select short-form video moments from a timestamped transcript with Ollama."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import math
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import requests

from .content_analyzer import extract_representative_frames, select_vision_model
from .utils import DOWNLOADS_DIR, OUTPUT_DIR, configure_logging, write_json


LOGGER = logging.getLogger(__name__)
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"
VISION_MODEL = "qwen2.5vl:3b"
DEFAULT_TRANSCRIPT = OUTPUT_DIR / "transcript.json"
DEFAULT_OUTPUT = OUTPUT_DIR / "clips_plan.json"
MIN_DURATION = 15.0
MAX_DURATION = 60.0
VISUAL_SCAN_WINDOW = 45.0
MAX_VISUAL_CANDIDATES = 14


class MomentSelectionError(RuntimeError):
    """Raised when Ollama or its response cannot produce a valid clip plan."""


def _truncate(value: object, limit: int = 2000) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... [truncated]"


@dataclass(frozen=True)
class TranscriptSegment:
    """Original Whisper segment data used for deterministic clip calculation."""

    segment_id: int
    start: float
    end: float
    text: str


def _load_segments(transcript: dict[str, Any]) -> list[TranscriptSegment]:
    raw_segments = transcript.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise MomentSelectionError("Transcript has no usable segments")
    segments: list[TranscriptSegment] = []
    seen_ids: set[int] = set()
    for index, raw in enumerate(raw_segments):
        if not isinstance(raw, dict):
            continue
        try:
            segment_id = int(raw.get("id", index))
            start = float(raw["start"])
            end = float(raw["end"])
            text = str(raw.get("text", "")).strip()
        except (KeyError, TypeError, ValueError) as exc:
            raise MomentSelectionError(f"Invalid transcript segment at index {index}") from exc
        if segment_id in seen_ids:
            raise MomentSelectionError(f"Duplicate transcript segment ID: {segment_id}")
        if not all(math.isfinite(value) for value in (start, end)) or end < start:
            raise MomentSelectionError(f"Invalid timestamps in transcript segment {index}")
        seen_ids.add(segment_id)
        segments.append(TranscriptSegment(segment_id, start, end, text))
    if not segments:
        raise MomentSelectionError("Transcript has no valid segments")
    return segments


def _transcript_for_prompt(segments: list[TranscriptSegment]) -> str:
    return "\n".join(f"[{segment.segment_id}] {segment.text}" for segment in segments)


def _build_prompt(segments: list[TranscriptSegment]) -> str:
    transcript_text = _transcript_for_prompt(segments)
    return f"""You select highlights for Instagram Reels and YouTube Shorts from a transcript.

Return JSON only, with this exact top-level shape:
{{"clips": [{{"segment_ids": [12, 13, 14], "suggested_hook": "...", "why_engaging": "...", "engagement_score": 8}}]}}

Rules:
- Select at most five non-overlapping moments.
- Return segment_ids only; never return timestamps.
- Every segment_ids list must contain valid IDs from the transcript and must be contiguous in the order shown.
- Python will calculate timestamps from the first and last selected original segments.
- The calculated duration must be 15 to 60 seconds inclusive.
- Include complete context and prefer self-contained moments.
- Look for interesting conversations, humour, unexpected events, strong reactions, surprising information, stories, and curiosity-provoking moments.
- engagement_score must be an integer from 1 to 10. Do not claim virality.
- If a candidate range would be shorter than 15 seconds or longer than 60 seconds, do not return it.
- If there are fewer than five valid moments, return fewer. If none qualify, return an empty clips array.

Numbered transcript segments:
{transcript_text}
"""


def _parse_json_response(raw_response: str) -> Any:
    cleaned = raw_response.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        object_start = cleaned.find("{")
        object_end = cleaned.rfind("}")
        array_start = cleaned.find("[")
        array_end = cleaned.rfind("]")
        ranges = []
        if object_start >= 0 and object_end > object_start:
            ranges.append(cleaned[object_start : object_end + 1])
        if array_start >= 0 and array_end > array_start:
            ranges.append(cleaned[array_start : array_end + 1])
        for candidate in ranges:
            try:
                LOGGER.debug("Parsed JSON after removing model explanatory text")
                return json.loads(candidate)
            except json.JSONDecodeError:
                normalized = re.sub(r",(\s*[}\]])", r"\1", candidate)
                if normalized != candidate:
                    try:
                        LOGGER.debug("Parsed JSON after removing trailing commas")
                        return json.loads(normalized)
                    except json.JSONDecodeError:
                        pass
    LOGGER.error("Ollama response was not valid JSON")
    LOGGER.debug("Invalid Ollama response: %s", _truncate(raw_response))
    raise MomentSelectionError("Ollama returned invalid JSON")


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise MomentSelectionError(f"Candidate field {name!r} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise MomentSelectionError(f"Candidate field {name!r} must be numeric") from exc
    if not math.isfinite(number):
        raise MomentSelectionError(f"Candidate field {name!r} must be finite")
    return number


def _segment_ids(value: Any) -> list[int]:
    if not isinstance(value, list) or not value:
        raise MomentSelectionError("missing or empty segment_ids list")
    ids: list[int] = []
    for item in value:
        if isinstance(item, bool):
            raise MomentSelectionError("segment IDs must be integers")
        try:
            segment_id = int(item)
        except (TypeError, ValueError) as exc:
            raise MomentSelectionError("Segment IDs must be integers") from exc
        if str(item).strip() not in {str(segment_id), f"{segment_id}.0"}:
            raise MomentSelectionError("segment IDs must be integers")
        ids.append(segment_id)
    if len(ids) != len(set(ids)):
            raise MomentSelectionError("segment_ids contains duplicates")
    return ids


def _clip_from_candidate(
    candidate: Any,
    index: int,
    segments: list[TranscriptSegment],
    positions: dict[int, int],
) -> dict[str, Any]:
    if not isinstance(candidate, dict):
        raise MomentSelectionError("candidate is not an object")
    forbidden_fields = {"start", "end", "duration", "original_transcript_excerpt"}
    if forbidden_fields.intersection(candidate):
        raise MomentSelectionError("model returned forbidden timestamps or transcript excerpt fields")
    ids = _segment_ids(candidate.get("segment_ids"))
    if any(segment_id not in positions for segment_id in ids):
        raise MomentSelectionError("contains an invalid segment ID")
    selected_positions = [positions[segment_id] for segment_id in ids]
    if selected_positions != list(range(selected_positions[0], selected_positions[-1] + 1)):
        raise MomentSelectionError("contains non-contiguous segment IDs")

    selected = segments[selected_positions[0] : selected_positions[-1] + 1]
    start = selected[0].start
    end = selected[-1].end
    duration = end - start
    if duration < MIN_DURATION:
        raise MomentSelectionError(f"invalid duration {duration:.3f}s: shorter than 15 seconds")
    if duration > MAX_DURATION:
        raise MomentSelectionError(f"invalid duration {duration:.3f}s: exceeds 60 seconds")

    hook = str(candidate.get("suggested_hook", "")).strip()
    why_engaging = str(candidate.get("why_engaging", "")).strip()
    score = _number(candidate.get("engagement_score"), "engagement_score")
    if not hook or not why_engaging:
        raise MomentSelectionError("missing hook or explanation")
    if not 1 <= score <= 10 or score != int(score):
        raise MomentSelectionError("invalid engagement score; expected integer 1-10")

    excerpt = " ".join(segment.text for segment in selected if segment.text).strip()
    if not excerpt:
        raise MomentSelectionError("selected segments contain no transcript text")
    return {
        "segment_ids": ids,
        "start": start,
        "end": end,
        "duration": duration,
        "suggested_hook": hook,
        "why_engaging": why_engaging,
        "engagement_score": int(score),
        "original_transcript_excerpt": excerpt,
    }


def _validate_candidates(
    raw: Any,
    segments: list[TranscriptSegment],
    *,
    allow_empty: bool = False,
) -> list[dict[str, Any]]:
    if isinstance(raw, dict):
        candidates = raw.get("clips")
    else:
        candidates = raw
    if not isinstance(candidates, list):
        LOGGER.error("Invalid Ollama JSON structure: expected a top-level clips list")
        raise MomentSelectionError("Ollama response must contain a clips list")
    if len(candidates) > 5:
        raise MomentSelectionError("Ollama returned more than five clips")

    positions = {segment.segment_id: position for position, segment in enumerate(segments)}
    validated: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        try:
            validated.append(_clip_from_candidate(candidate, index, segments, positions))
        except MomentSelectionError as exc:
            LOGGER.warning("Rejecting invalid Ollama clip candidate %d: %s", index + 1, exc)
            LOGGER.debug("Rejected candidate %d payload: %s", index + 1, _truncate(candidate, 1200))
            continue
    if candidates and not validated and not allow_empty:
        LOGGER.error("All Ollama candidates were rejected; inspect the preceding candidate diagnostics")
        raise MomentSelectionError("Ollama returned no valid clip candidates")

    validated.sort(key=lambda clip: clip["start"])
    for previous, current in zip(validated, validated[1:]):
        if current["start"] < previous["end"]:
            raise MomentSelectionError("Selected clips overlap")
    return validated


def _locate_source_video() -> Path | None:
    candidates = sorted(path for path in DOWNLOADS_DIR.iterdir() if path.is_file() and path.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}) if DOWNLOADS_DIR.is_dir() else []
    if len(candidates) != 1:
        LOGGER.warning("Visual candidate scan requires exactly one source video; found %d", len(candidates))
        return None
    return candidates[0]


def _visual_candidate_ranges(segments: list[TranscriptSegment]) -> list[list[int]]:
    """Create bounded, segment-aligned visual scan intervals across the video."""
    duration = segments[-1].end - segments[0].start
    if duration < MIN_DURATION:
        return []
    window = min(VISUAL_SCAN_WINDOW, MAX_DURATION)
    count = min(MAX_VISUAL_CANDIDATES, max(1, math.ceil(duration / window)))
    ranges: list[list[int]] = []
    for index in range(count):
        start = segments[0].start + index * duration / count
        end = segments[0].start + (index + 1) * duration / count
        positions = [
            position for position, segment in enumerate(segments)
            if segment.end > start and segment.start < end
        ]
        if not positions:
            continue
        selected = segments[min(positions) : max(positions) + 1]
        if MIN_DURATION <= selected[-1].end - selected[0].start <= MAX_DURATION:
            ids = [segment.segment_id for segment in selected]
            if ids not in ranges:
                ranges.append(ids)
    return ranges


def _visual_prompt(clip: dict[str, Any]) -> str:
    return f"""Analyze representative frames from one candidate interval of a gameplay video.
Return JSON only:
{{"event_type":"police_pursuit|high_speed_drive|collision|near_miss|escape|sudden_turn|stunt|environmental_interaction|ordinary_driving|unclear", "visual_description":"factual visible description", "evidence":["specific visible evidence"], "visual_score":1}}

Rules:
- Describe only what is clearly visible in the supplied frames. Do not infer intent, outcome, identity, emotion, or events between frames.
- Use visual_score 1-10 based on visible event distinctiveness, motion, risk, surprise, and story value.
- Ordinary driving, static views, and unclear frames should score 1-4.
- A collision, near miss, pursuit, escape, stunt, or unusual environmental interaction may score higher only when visible evidence supports it.
- Do not increase the score for profanity or a loud reaction in the transcript.
- This candidate's transcript context is included only to align the event, not to invent visual facts.
Transcript context: {clip.get('original_transcript_excerpt', '')}
Candidate interval: {clip.get('start')} to {clip.get('end')} seconds
"""


def _parse_visual_evidence(raw: str) -> dict[str, Any] | None:
    try:
        payload = _parse_json_response(raw)
    except MomentSelectionError:
        return None
    if not isinstance(payload, dict):
        return None
    event_type = payload.get("event_type")
    description = payload.get("visual_description")
    evidence = payload.get("evidence")
    score = payload.get("visual_score")
    if not isinstance(event_type, str) or not event_type.strip():
        return None
    if not isinstance(description, str) or not description.strip():
        return None
    if not isinstance(evidence, list) or not evidence or not all(isinstance(item, str) and item.strip() for item in evidence):
        return None
    try:
        score = float(score)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score) or not 1 <= score <= 10 or score != int(score):
        return None
    if re.search(r"\b(?:might|maybe|possibly|probably|appears?|seems?|looks like|could be|likely)\b", description, re.I):
        return None
    return {
        "event_type": event_type.strip().casefold(),
        "visual_description": description.strip(),
        "evidence": [item.strip() for item in evidence[:5]],
        "visual_score": int(score),
    }


def _request_visual_evidence(
    source: Path,
    clip: dict[str, Any],
    *,
    model: str,
    ollama_url: str,
    timeout: float,
    post: Callable[..., requests.Response],
) -> dict[str, Any] | None:
    """Extract only this candidate's frames and send them to the local vision model."""
    try:
        with tempfile.TemporaryDirectory(prefix="moment_visual_") as temporary:
            frames = extract_representative_frames(
                source, clip["start"], clip["end"], Path(temporary), count=3
            )
            images = [base64.b64encode(frame.read_bytes()).decode("ascii") for frame in frames]
        response = post(
            ollama_url,
            json={
                "model": model,
                "prompt": _visual_prompt(clip),
                "images": images,
                "stream": False,
                "format": "json",
            },
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        raw = payload.get("response") if isinstance(payload, dict) else None
        return _parse_visual_evidence(raw) if isinstance(raw, str) else None
    except (OSError, requests.RequestException, ValueError, MomentSelectionError) as exc:
        LOGGER.warning("Visual analysis failed for candidate %.2f-%.2f: %s", clip["start"], clip["end"], exc)
        return None


def _transcript_signal(clip: dict[str, Any]) -> float:
    words = [word.casefold() for word in re.findall(r"[A-Za-z0-9']+", clip["original_transcript_excerpt"])]
    profanity = {"shit", "fuck", "fucking", "motherfucker", "bitch", "asshole"}
    reactions = {"oh", "whoa", "wow", "ah", "ouch", "yeah"}
    meaningful = [word for word in words if len(word) >= 3 and word not in reactions and word not in profanity]
    diversity = len(set(meaningful)) / len(meaningful) if meaningful else 0.0
    profanity_ratio = sum(word in profanity or word.startswith(("fuck", "shit")) for word in words) / max(1, len(words))
    score = 3.0 + min(4.0, len(meaningful) * 0.45) + diversity
    if profanity_ratio >= 0.25:
        score -= 1.5
    return max(1.0, min(10.0, score))


def _evidence_score(clip: dict[str, Any], visual: dict[str, Any] | None) -> int:
    transcript_score = _transcript_signal(clip)
    model_score = float(clip.get("engagement_score", 1))
    if visual:
        score = 0.65 * visual["visual_score"] + 0.25 * transcript_score + 0.10 * model_score
    else:
        score = 0.65 * transcript_score + 0.35 * model_score
    return max(1, min(10, int(round(score))))


def _visualize_and_rank(
    candidates: list[dict[str, Any]],
    segments: list[TranscriptSegment],
    *,
    source: Path | None,
    vision_model: str | None,
    ollama_url: str,
    timeout: float,
    post: Callable[..., requests.Response],
) -> list[dict[str, Any]]:
    if not candidates or source is None or not vision_model:
        return sorted(candidates, key=lambda item: (-_evidence_score(item, None), item["start"]))[:5]
    LOGGER.info("Analyzing %d candidate intervals with local vision model %s", len(candidates), vision_model)
    enriched: list[dict[str, Any]] = []
    seen_events: set[str] = set()
    for candidate in candidates:
        visual = _request_visual_evidence(source, candidate, model=vision_model, ollama_url=ollama_url, timeout=timeout, post=post)
        item = dict(candidate)
        if visual:
            event_type = visual["event_type"]
            if event_type in seen_events and event_type not in {"collision", "near_miss", "stunt", "escape", "sudden_turn"}:
                LOGGER.info("Skipping visually repetitive %s candidate at %.2fs", event_type, candidate["start"])
                continue
            seen_events.add(event_type)
            if candidate["suggested_hook"] == "Visible gameplay event":
                item["suggested_hook"] = visual["visual_description"][:120]
            item["why_engaging"] = f"{candidate['why_engaging']} Visible evidence: {visual['visual_description']}"
        item["engagement_score"] = _evidence_score(item, visual)
        enriched.append(item)
    enriched.sort(key=lambda item: (-item["engagement_score"], item["start"]))
    selected: list[dict[str, Any]] = []
    for candidate in enriched:
        if any(candidate["start"] < existing["end"] and existing["start"] < candidate["end"] for existing in selected):
            continue
        selected.append(candidate)
        if len(selected) == 5:
            break
    return sorted(selected, key=lambda item: item["start"])


def _discover_vision_model(ollama_url: str, timeout: float) -> str | None:
    tags_url = ollama_url.rsplit("/api/", 1)[0] + "/api/tags"
    try:
        response = requests.get(tags_url, timeout=min(timeout, 10.0))
        response.raise_for_status()
        model = select_vision_model(response.json(), preferred=VISION_MODEL)
        if model:
            LOGGER.info("Using local vision model %s for gameplay candidate analysis", model)
        else:
            LOGGER.warning("No local Ollama vision model is installed; using transcript candidates only")
        return model
    except (requests.RequestException, ValueError) as exc:
        LOGGER.warning("Unable to inspect local Ollama vision models: %s", exc)
        return None


def _candidate_for_ids(ids: list[int], segments: list[TranscriptSegment], positions: dict[int, int]) -> dict[str, Any] | None:
    try:
        return _clip_from_candidate(
            {
                "segment_ids": ids,
                "suggested_hook": "Visible gameplay event",
                "why_engaging": "Candidate interval selected for visual gameplay analysis.",
                "engagement_score": 5,
            },
            0,
            segments,
            positions,
        )
    except MomentSelectionError:
        return None


def select_moments(
    transcript_path: Path = DEFAULT_TRANSCRIPT,
    output_path: Path = DEFAULT_OUTPUT,
    *,
    ollama_url: str = OLLAMA_URL,
    model: str = OLLAMA_MODEL,
    timeout: float = 120.0,
    post: Callable[..., requests.Response] = requests.post,
    vision_model: str | None = None,
    source_video: Path | None = None,
) -> Path:
    """Ask local Ollama for segment IDs, validate them, and save a clips plan."""
    if not transcript_path.is_file():
        raise FileNotFoundError(transcript_path)
    try:
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MomentSelectionError(f"Unable to read transcript: {exc}") from exc
    if not isinstance(transcript, dict):
        raise MomentSelectionError("Transcript JSON must contain an object")
    segments = _load_segments(transcript)
    prompt = _build_prompt(segments)
    LOGGER.info("Asking local Ollama model %s to select segment ranges", model)
    LOGGER.debug(
        "Ollama prompt prepared: %d characters; response schema requires clips[].segment_ids, "
        "suggested_hook, why_engaging, and engagement_score",
        len(prompt),
    )
    try:
        response = post(
            ollama_url,
            json={"model": model, "prompt": prompt, "stream": False, "format": "json"},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        raw_response = payload.get("response") if isinstance(payload, dict) else None
    except (requests.RequestException, ValueError) as exc:
        raise MomentSelectionError(f"Ollama is unavailable or returned an invalid response: {exc}") from exc
    if not isinstance(raw_response, str):
        raise MomentSelectionError("Ollama response did not contain a JSON response string")
    LOGGER.debug("Ollama raw response: %s", _truncate(raw_response))

    # Transcript candidates are useful evidence, but invalid ranges must not
    # prevent the visual scan from running for gameplay-heavy videos.
    clips = _validate_candidates(_parse_json_response(raw_response), segments, allow_empty=True)

    source = source_video if source_video is not None else _locate_source_video()
    if source is not None:
        vision_model = vision_model or _discover_vision_model(ollama_url, timeout)
    if source is not None and vision_model:
        positions = {segment.segment_id: position for position, segment in enumerate(segments)}
        visual_ranges = _visual_candidate_ranges(segments)
        known_ranges = {tuple(clip["segment_ids"]) for clip in clips}
        for ids in visual_ranges:
            if tuple(ids) in known_ranges:
                continue
            candidate = _candidate_for_ids(ids, segments, positions)
            if candidate is not None:
                clips.append(candidate)
        clips = _visualize_and_rank(
            clips,
            segments,
            source=source,
            vision_model=vision_model,
            ollama_url=ollama_url,
            timeout=timeout,
            post=post,
        )
    else:
        clips = _visualize_and_rank(
            clips,
            segments,
            source=None,
            vision_model=None,
            ollama_url=ollama_url,
            timeout=timeout,
            post=post,
        )
    if not clips:
        raise MomentSelectionError("No evidence-backed clip candidates remained")
    result = {"model": model, "source_transcript": str(transcript_path), "clips": clips}
    write_json(result, output_path)
    LOGGER.info("Saved %d validated clips to %s", len(clips), output_path)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Select short-form highlights with local Ollama.")
    parser.add_argument("transcript", nargs="?", type=Path, default=DEFAULT_TRANSCRIPT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--debug", action="store_true", help="Enable diagnostic logging")
    args = parser.parse_args()
    configure_logging(logging.DEBUG if args.debug else logging.INFO)
    try:
        select_moments(args.transcript, args.output)
    except (FileNotFoundError, MomentSelectionError, OSError) as exc:
        LOGGER.error("Moment selection failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
