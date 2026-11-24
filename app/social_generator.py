"""Generate grounded social-media metadata with local Ollama."""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Callable

import requests

from .content_analyzer import (
    SPEECH_RICH,
    analyze_speech,
    build_content_context,
    select_vision_model,
)
from .utils import DOWNLOADS_DIR, OUTPUT_DIR, configure_logging, write_json


LOGGER = logging.getLogger(__name__)
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"
DEFAULT_PLAN = OUTPUT_DIR / "clips_plan.json"
DEFAULT_TRANSCRIPT = OUTPUT_DIR / "transcript.json"
DEFAULT_OUTPUT = OUTPUT_DIR / "social_media_content.json"
DEFAULT_FINAL_DIR = OUTPUT_DIR / "final"
MAX_RETRIES = 2
FORBIDDEN_CLAIMS = {"viral", "guaranteed", "guarantee", "millions of views", "goes viral"}
GENERIC_HASHTAGS = {"#fyp", "#viral", "#trending", "#explore", "#explorepage", "#excited"}
OFFENSIVE_HASHTAG_TERMS = {
    "asshole", "bastard", "bitch", "bullshit", "crap", "fuck", "fucking", "motherfucker",
    "shit", "shithole", "slut", "whore", "profanity",
}
APPROVED_CONTEXT_HASHTAGS: set[str] = set()
PLATFORM_HASHTAGS = {"instagram": "#reels", "youtube": "#shorts"}
UNSUPPORTED_CLAIM_TERMS = {
    "conflict", "conflict ensues", "urgent", "urgency", "shock", "shocking", "loud noise",
    "vehicle dependent", "vehicleless", "violence", "weapon", "weapons", "guaranteed",
    "emergency", "emergencies", "situational", "situation", "impact on viewers",
    "not suitable for all audiences", "explicit language",
}
STOP_WORDS = {"the", "and", "this", "that", "with", "from", "have", "for", "you", "are", "get", "off", "mp4"}
WEAK_HASHTAG_BASES = {"dont", "lets", "son", "god", "whoa", "oh", "go", "get", "off", "clip", "moment"}
WEAK_KEYWORD_BASES = WEAK_HASHTAG_BASES | {"mp4"}
CTA_DISALLOWED_PHRASES = {"contact us", "need help", "call now", "buy now", "sign up", "visit us", "don't post", "do not post"}
PLACEHOLDER_TEXT_RE = re.compile(r"\[(?:redacted|censored|placeholder|unknown)\]", re.IGNORECASE)
GROUNDING_FILLER_WORDS = {"a", "an", "and", "are", "as", "at", "caught", "captures", "in", "is", "it", "moment", "my", "of", "on", "real", "short", "the", "this", "time", "to"}


class SocialGenerationError(RuntimeError):
    """Raised when local Ollama or metadata validation fails."""


def _contains_profanity(value: str) -> bool:
    """Return whether text contains a profane word or an obvious inflection."""
    words = re.findall(r"[a-z0-9]+", value.casefold())
    for word in words:
        if word in OFFENSIVE_HASHTAG_TERMS:
            return True
        if word.startswith(("shit", "fuck")):
            return True
    return False


def _truncate(value: object, limit: int = 1800) -> str:
    text = str(value)
    return text if len(text) <= limit else f"{text[:limit]}... [truncated]"


def _normalise(value: str) -> str:
    return " ".join(value.casefold().split())


def _sanitized_source_context(value: object) -> str:
    """Remove filename-style bracketed IDs before context is tokenized."""
    text = str(value or "")
    return re.sub(r"\s*\[[^]]*\]", "", text)


def _keyword_context(clip: dict[str, Any]) -> set[str]:
    # Only transcript text and the proposed hook are usable context. The
    # Phase 2 explanation can contain speculative labels such as "emergency"
    # or "conflict", so it must not authorize metadata terms.
    keywords: set[str] = set()
    # Keep each verified source component separate. This prevents an ID or
    # filename token from being joined to a real word such as "gameplay".
    content_context = clip.get("content_context", {})
    for source in (
        clip["excerpt"],
        clip.get("suggested_hook", ""),
        _sanitized_source_context(clip.get("source_context", "")),
        content_context.get("transcript_context", "") if isinstance(content_context, dict) else "",
        content_context.get("visual_context", "") if isinstance(content_context, dict) else "",
    ):
        tokens = [re.sub(r"[^a-z0-9]", "", token.casefold()) for token in re.findall(r"[A-Za-z0-9']+", source)]
        tokens = [token for token in tokens if token and not _contains_profanity(token)]
        keywords.update(tokens)
        for size in (2, 3):
            keywords.update("".join(tokens[index : index + size]) for index in range(len(tokens) - size + 1))
    return keywords


def _find_source_context(source_video: Path | None = None) -> str:
    """Return verified context from a single downloaded source filename."""
    if source_video is not None:
        candidates = [source_video] if source_video.is_file() else []
    else:
        candidates = sorted(DOWNLOADS_DIR.glob("*.mp4"))
    if len(candidates) != 1:
        return ""
    stem = re.sub(r"\s*\[[^]]*\]", "", candidates[0].stem)
    return re.sub(r"\s+", " ", stem.replace("_", " ")).strip()


def extract_grounding_terms(excerpt: str, minimum: int = 2, maximum: int = 5) -> list[str]:
    """Extract deterministic, source-traceable terms from a clip excerpt."""
    terms: list[str] = []
    for token in re.findall(r"[A-Za-z0-9']+", excerpt):
        normalized = token.casefold().strip("'")
        if len(normalized) < 3 or normalized in STOP_WORDS or normalized in terms:
            continue
        terms.append(normalized)
        if len(terms) == maximum:
            break
    if len(terms) < minimum:
        raise SocialGenerationError("Transcript excerpt does not contain enough meaningful grounding terms")
    if any(_normalise(term) not in _normalise(excerpt) for term in terms):
        raise SocialGenerationError("Deterministic grounding extraction produced an invalid term")
    return terms


def _parse_model_json(raw: str) -> Any:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        for opener, closer in (("{", "}"), ("[", "]")):
            start, end = cleaned.find(opener), cleaned.rfind(closer)
            if start < 0 or end <= start:
                continue
            candidate = cleaned[start : end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                normalized = re.sub(r",(\s*[}\]])", r"\1", candidate)
                try:
                    return json.loads(normalized)
                except json.JSONDecodeError:
                    pass
    raise SocialGenerationError("Ollama returned invalid JSON")


def _load_inputs(
    plan_path: Path,
    transcript_path: Path,
    final_dir: Path,
    *,
    source_video: Path | None = None,
) -> list[dict[str, Any]]:
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise SocialGenerationError(f"Unable to read Phase 2 inputs: {exc}") from exc
    if not isinstance(plan, dict) or not isinstance(plan.get("clips"), list):
        raise SocialGenerationError("clips_plan.json must contain a clips list")
    if not isinstance(transcript, dict) or not isinstance(transcript.get("segments"), list):
        raise SocialGenerationError("transcript.json must contain a segments list")

    segments: dict[int, str] = {}
    for raw_segment in transcript["segments"]:
        if not isinstance(raw_segment, dict):
            continue
        try:
            segments[int(raw_segment["id"])] = str(raw_segment.get("text", "")).strip()
        except (KeyError, TypeError, ValueError) as exc:
            raise SocialGenerationError("Transcript contains an invalid segment") from exc

    inputs: list[dict[str, Any]] = []
    source_context = _find_source_context(source_video)
    for index, clip in enumerate(plan["clips"], start=1):
        if not isinstance(clip, dict):
            raise SocialGenerationError(f"Clip {index} is not an object")
        try:
            segment_ids = [int(segment_id) for segment_id in clip["segment_ids"]]
            excerpt = " ".join(segments[segment_id] for segment_id in segment_ids if segments[segment_id]).strip()
            start = float(clip["start"])
            end = float(clip["end"])
            try:
                grounding_terms = _clean_grounding_terms(extract_grounding_terms(excerpt))
            except SocialGenerationError:
                # Reaction-only or silent clips are valid inputs; their context
                # may come from verified frames instead of speech.
                grounding_terms = []
            segment_data = [
                raw_segment for raw_segment in transcript["segments"]
                if isinstance(raw_segment, dict) and int(raw_segment.get("id", -1)) in segment_ids
            ]
            speech_duration = sum(
                max(0.0, min(float(item.get("end", end)), end) - max(float(item.get("start", start)), start))
                for item in segment_data
                if isinstance(item.get("start"), (int, float)) and isinstance(item.get("end"), (int, float))
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SocialGenerationError(f"Clip {index} is missing valid plan data") from exc
        if not excerpt or end <= start:
            raise SocialGenerationError(f"Clip {index} has no usable transcript excerpt")
        filename = f"clip_{index:02d}.mp4"
        if not (final_dir / filename).is_file():
            raise FileNotFoundError(final_dir / filename)
        inputs.append(
            {
                "clip_filename": filename,
                "start": start,
                "end": end,
                "excerpt": excerpt,
                "grounding_terms": grounding_terms,
                "suggested_hook": str(clip.get("suggested_hook", "")).strip(),
                "why_engaging": str(clip.get("why_engaging", "")).strip(),
                "source_context": source_context,
                "speech_duration": speech_duration,
                "speech_analysis": analyze_speech(excerpt, speech_duration, end - start),
            }
        )
    if not inputs:
        raise SocialGenerationError("clips_plan.json contains no clips")
    return inputs


def _build_prompt(clip: dict[str, Any], correction: str = "") -> str:
    correction_block = f"\nPrevious validation error: {correction}\nCorrect only that issue.\n" if correction else ""
    context = clip.get("content_context", {})
    return f"""Create social metadata for one finished short video.

Return JSON only with this exact shape. Do not add grounding_terms; Python extracts those from the transcript:
{{"instagram": {{"caption": "...", "hook": "...", "hashtags": ["#tag1"], "cta": "..."}}, "youtube_shorts": {{"title": "...", "description": "...", "hashtags": ["#tag1"], "keywords": ["keyword1"]}}}}

Rules:
- Content mode: {context.get('content_mode', SPEECH_RICH)}
- Use only the verified structured context below. Never invent events, dialogue, people, locations, outcomes, statistics, conflict, urgency, shock, or other unsupported claims.
- In speech-rich mode use transcript context first. In speech-light or silent mode, use only the verified visual context for visible facts; do not infer intent or outcomes.
- Caption, hook, title, and description must be grounded in the combined verified context.
- Hashtags may use meaningful transcript phrases, verified visual observations, and verified source context. Do not fabricate tags to reach a count; return fewer when context is insufficient. Always include the required platform tag.
- Keywords must be meaningful phrases grounded in the combined verified context. Do not split contractions or force keywords when none are supported.
- CTA may be an empty string when no relevant CTA exists. Otherwise use a simple viewer-engagement question or statement with no # hashtags. Never use contact/support/sales CTAs.

Clip: {clip['clip_filename']}
Existing hook: {clip['suggested_hook']}
Existing explanation: {clip['why_engaging']}
Verified structured context:
{json.dumps(context, ensure_ascii=False)}
{correction_block}
"""


def _text_field(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SocialGenerationError(f"Missing non-empty field: {name}")
    text = value.strip()
    lowered = text.casefold()
    if PLACEHOLDER_TEXT_RE.search(text):
        raise SocialGenerationError(f"{name} contains a placeholder")
    if "#" in text:
        raise SocialGenerationError(f"{name} must not contain embedded hashtags")
    if _contains_profanity(text):
        raise SocialGenerationError(f"{name} contains profanity")
    if any(term in lowered for term in FORBIDDEN_CLAIMS | UNSUPPORTED_CLAIM_TERMS):
        raise SocialGenerationError(f"Unsupported claim in field: {name}")
    return text


def _list_field(value: Any, name: str, minimum: int, maximum: int) -> list[str]:
    if not isinstance(value, list) or not minimum <= len(value) <= maximum:
        raise SocialGenerationError(f"{name} must contain {minimum}-{maximum} items")
    result = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise SocialGenerationError(f"{name} contains an empty item")
        result.append(item.strip())
    if len({item.casefold() for item in result}) != len(result):
        raise SocialGenerationError(f"{name} contains duplicates")
    return result


def _validate_hashtags(
    value: Any,
    name: str,
    minimum: int,
    maximum: int,
    *,
    context_keywords: set[str] | None = None,
    platform: str | None = None,
) -> list[str]:
    hashtags = _list_field(value, name, minimum, maximum)
    if any(not tag.startswith("#") or " " in tag or len(tag) == 1 for tag in hashtags):
        raise SocialGenerationError(f"{name} must contain hashtags formatted as #word")
    if any(tag.casefold() in GENERIC_HASHTAGS for tag in hashtags):
        raise SocialGenerationError(f"{name} contains a generic unrelated hashtag")
    for tag in hashtags:
        base = re.sub(r"[^a-z0-9]", "", tag.casefold())
        if base == "tag" or re.fullmatch(r"tag\d+", base):
            raise SocialGenerationError(f"{name} contains a placeholder hashtag: {tag}")
        if base in WEAK_HASHTAG_BASES:
            raise SocialGenerationError(f"{name} contains a weak standalone hashtag: {tag}")
        if base in OFFENSIVE_HASHTAG_TERMS:
            raise SocialGenerationError(f"{name} contains an offensive hashtag")
        if platform == "instagram" and tag.casefold() == "#shorts":
            raise SocialGenerationError("Instagram hashtags cannot contain #shorts")
        if platform == "youtube" and tag.casefold() == "#reels":
            raise SocialGenerationError("YouTube hashtags cannot contain #reels")
        is_platform_tag = platform and tag.casefold() == PLATFORM_HASHTAGS[platform]
        if context_keywords is not None and not is_platform_tag and tag.casefold() not in APPROVED_CONTEXT_HASHTAGS:
            if base not in context_keywords:
                raise SocialGenerationError(f"{name} contains an ungrounded hashtag: {tag}")
    if platform and PLATFORM_HASHTAGS[platform] not in {tag.casefold() for tag in hashtags}:
        raise SocialGenerationError(f"{name} must include {PLATFORM_HASHTAGS[platform]}")
    return hashtags


def _validate_repaired_hashtags(
    value: Any,
    name: str,
    minimum: int,
    maximum: int,
    *,
    context_keywords: set[str],
    platform: str,
) -> list[str]:
    """Validate a repaired list after adding its required platform tag.

    A repair is allowed to omit only the deterministic platform tag. It is
    inserted when there is room, then the complete list is strictly validated.
    No unrelated or fabricated tag is repaired here.
    """
    if not isinstance(value, list):
        raise SocialGenerationError(f"{name} must contain a list of hashtags")
    mandatory = PLATFORM_HASHTAGS[platform]
    repaired = list(value)
    if mandatory not in {item.casefold() for item in repaired if isinstance(item, str)}:
        if len(repaired) >= maximum:
            raise SocialGenerationError(f"{name} must include {mandatory}")
        repaired.append(mandatory)
    return _validate_hashtags(
        repaired,
        name,
        minimum,
        maximum,
        context_keywords=context_keywords,
        platform=platform,
    )


def _require_grounding(text: str, field: str, terms: list[str]) -> str:
    value = _text_field(text, field)
    if not any(_normalise(term) in _normalise(value) for term in terms):
        raise SocialGenerationError(f"{field} is not grounded in the supplied transcript")
    return value


def _validate_grounded_text(text: Any, field: str, clip: dict[str, Any]) -> str:
    """Validate content words against transcript and verified source context."""
    value = _text_field(text, field)
    source_tokens = _keyword_context(clip)
    value_tokens = {
        re.sub(r"[^a-z0-9]", "", token.casefold())
        for token in re.findall(r"[A-Za-z0-9']+", value)
    }
    content_tokens = {token for token in value_tokens if token and token not in GROUNDING_FILLER_WORDS}
    unknown = content_tokens - source_tokens
    if unknown:
        raise SocialGenerationError(f"{field} contains unsupported content: {', '.join(sorted(unknown))}")
    if not (content_tokens & source_tokens):
        raise SocialGenerationError(f"{field} is not grounded in the supplied transcript or source context")
    return value


def _clean_grounding_terms(terms: list[str]) -> list[str]:
    return [term for term in terms if not _contains_profanity(term)]


def _validate_grounded_keywords(value: Any, clip: dict[str, Any], *, allow_safe_fallback: bool = False) -> list[str]:
    keywords = _list_field(value, "youtube_shorts.keywords", 0, 12)
    terms = _clean_grounding_terms(clip["grounding_terms"])
    context_keywords = _keyword_context(clip)
    for keyword in keywords:
        clean = _text_field(keyword, "youtube_shorts.keywords")
        normalized_tokens = {
            re.sub(r"[^a-z0-9]", "", token.casefold())
            for token in re.findall(r"[A-Za-z0-9']+", clean)
        }
        if len(normalized_tokens) == 1 and next(iter(normalized_tokens), "") in WEAK_KEYWORD_BASES:
            raise SocialGenerationError(f"youtube_shorts.keywords contains a weak standalone keyword: {keyword}")
        grounded = any(_normalise(term) in _normalise(clean) for term in terms)
        grounded = grounded or bool(normalized_tokens & context_keywords)
        if not grounded:
            raise SocialGenerationError(f"youtube_shorts.keywords contains an ungrounded keyword: {keyword}")
    return keywords


def _validate_cta(value: Any, *, allow_empty: bool = False) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        if allow_empty:
            return ""
        raise SocialGenerationError("Missing non-empty field: instagram.cta")
    cta = _text_field(value, "instagram.cta")
    if "#" in cta:
        raise SocialGenerationError("instagram.cta must not contain hashtags")
    if any(phrase in cta.casefold() for phrase in CTA_DISALLOWED_PHRASES):
        raise SocialGenerationError("instagram.cta is unrelated to viewer engagement")
    return cta


def _emoji_count(text: str) -> int:
    return sum(1 for character in text if ord(character) >= 0x1F300)


def _sanitized_clip_phrase(clip: dict[str, Any]) -> str:
    """Return a concise, clip-specific phrase from verified transcript metadata."""
    source = clip.get("suggested_hook", "") or clip.get("excerpt", "")
    words: list[str] = []
    for token in re.findall(r"[A-Za-z0-9']+", source):
        if _contains_profanity(token):
            continue
        normalized = token.casefold()
        if words and words[-1].casefold() == normalized:
            continue
        if normalized == "son":
            continue
        words.append(token)
    return " ".join(words[:8]).strip()


def _deterministic_hook(clip: dict[str, Any]) -> str:
    clean_terms = _clean_grounding_terms(clip["grounding_terms"])
    sentences = re.split(r"(?<=[.!?])\s+", clip["excerpt"].strip())
    for sentence in sentences:
        candidate = sentence.strip()
        candidate_tokens = {
            re.sub(r"[^a-z0-9]", "", token.casefold())
            for token in re.findall(r"[A-Za-z0-9']+", candidate)
        }
        meaningful_candidate = candidate_tokens - WEAK_KEYWORD_BASES - GROUNDING_FILLER_WORDS
        if (
            candidate
            and meaningful_candidate
            and not _contains_profanity(candidate)
            and any(_normalise(term) in _normalise(candidate) for term in clean_terms)
        ):
            return candidate[:90].strip()
    # Preserve a short, clip-specific phrase from the transcript after
    # removing profane tokens. This keeps reaction-only clips distinct without
    # inventing an event or adding generic gaming language.
    sanitized_phrase = _sanitized_clip_phrase(clip)
    if len(re.findall(r"[A-Za-z0-9']+", sanitized_phrase)) >= 2:
        return sanitized_phrase[:90]
    sanitized_words = [token for token in re.findall(r"[A-Za-z0-9']+", clip.get("excerpt", "")) if not _contains_profanity(token)]
    if len(sanitized_words) >= 2:
        return " ".join(sanitized_words[:6]).strip()[:90]
    if clean_terms:
        for term in clean_terms:
            normalized = re.sub(r"[^a-z0-9]", "", term.casefold())
            if normalized not in WEAK_KEYWORD_BASES:
                return term
    source_phrases = _source_phrase_candidates(clip)
    if source_phrases:
        return source_phrases[0].title()
    return "This moment"


def _fallback_value(field: str, clip: dict[str, Any]) -> Any:
    hook = _deterministic_hook(clip)
    terms = clip["grounding_terms"]
    if field == "hook":
        return hook
    if field == "caption":
        return hook
    if field == "title":
        return hook[:70]
    if field == "description":
        return hook
    if field == "cta":
        return "What do you think?" if _clean_grounding_terms(terms) else ""
    if field == "keywords":
        clean_terms = _clean_grounding_terms(terms)
        keyword_terms = [term for term in clean_terms if re.sub(r"[^a-z0-9]", "", term.casefold()) not in WEAK_KEYWORD_BASES]
        return list(dict.fromkeys([*(_source_phrase_candidates(clip)), *keyword_terms]))[:12]
    raise SocialGenerationError(f"No fallback exists for field: {field}")


def _grounded_text_candidates(clip: dict[str, Any]) -> list[str]:
    """Return grounded text variants that can uniquify captions/titles."""
    candidates: list[str] = []
    for value in (
        _deterministic_hook(clip),
        _sanitized_clip_phrase(clip),
        *(_source_phrase_candidates(clip)),
        *_clean_grounding_terms(clip.get("grounding_terms", [])),
    ):
        text = str(value or "").strip()
        if text and text not in candidates:
            candidates.append(text)
    return candidates


def _unique_grounded_text(clip: dict[str, Any], used: set[str], *, limit: int | None = None) -> str:
    """Pick a grounded caption/title that has not already been used in this run."""
    field = "youtube_shorts.title" if limit is not None else "instagram.caption"
    for candidate in _grounded_text_candidates(clip):
        text = candidate[:limit] if limit is not None else candidate
        if not text or text.casefold() in used:
            continue
        try:
            return _validate_grounded_text(text, field, clip)
        except SocialGenerationError:
            continue
    # Combine distinct grounded tokens as a last unique variant.
    tokens: list[str] = []
    for candidate in _grounded_text_candidates(clip):
        for token in re.findall(r"[A-Za-z0-9']+", candidate):
            if token.casefold() in {t.casefold() for t in tokens}:
                continue
            tokens.append(token)
            text = " ".join(tokens)
            if limit is not None:
                text = text[:limit]
            if text.casefold() in used:
                continue
            try:
                return _validate_grounded_text(text, field, clip)
            except SocialGenerationError:
                continue
    raise SocialGenerationError(
        f"Unable to build a unique grounded {field} for {clip.get('clip_filename')}"
    )


def _dedupe_text_fields(generated: list[dict[str, Any]], clips: list[dict[str, Any]]) -> None:
    """Rewrite colliding captions/titles with clip-specific grounded text."""
    seen_captions: set[str] = set()
    seen_titles: set[str] = set()
    for item, clip in zip(generated, clips):
        caption = str(item["instagram"]["caption"])
        title = str(item["youtube_shorts"]["title"])
        if caption.casefold() in seen_captions:
            caption = _unique_grounded_text(clip, seen_captions)
            item["instagram"]["caption"] = caption
            item["field_sources"]["instagram"]["caption"] = "fallback"
            LOGGER.warning("Rewrote duplicate caption for %s", clip.get("clip_filename"))
        if title.casefold() in seen_titles:
            title = _unique_grounded_text(clip, seen_titles, limit=70)
            item["youtube_shorts"]["title"] = title
            item["field_sources"]["youtube_shorts"]["title"] = "fallback"
            LOGGER.warning("Rewrote duplicate title for %s", clip.get("clip_filename"))
        seen_captions.add(caption.casefold())
        seen_titles.add(title.casefold())


def _source_vocabulary(clip: dict[str, Any]) -> list[str]:
    """Return safe, normalized vocabulary from transcript and clip metadata."""
    context = clip.get("content_context", {})
    source = " ".join((
        clip.get("excerpt", ""), clip.get("suggested_hook", ""),
        clip.get("source_context", ""),
        context.get("visual_context", "") if isinstance(context, dict) else "",
    ))
    vocabulary: list[str] = []
    for raw_token in re.findall(r"[A-Za-z0-9']+", source):
        token = raw_token.casefold().strip("'")
        normalized = re.sub(r"[^a-z0-9]", "", token)
        if len(normalized) < 3 or normalized in STOP_WORDS or normalized in WEAK_KEYWORD_BASES or normalized.isdigit() or _contains_profanity(token):
            continue
        if token in vocabulary:
            continue
        vocabulary.append(token)
    return vocabulary


def _source_phrase_candidates(clip: dict[str, Any]) -> list[str]:
    """Return meaningful multi-word phrases from verified source components."""
    phrases: list[str] = []
    context = clip.get("content_context", {})
    components = (
        clip.get("excerpt", ""),
        clip.get("suggested_hook", ""),
        _sanitized_source_context(clip.get("source_context", "")),
        context.get("visual_context", "") if isinstance(context, dict) else "",
    )
    for source in components:
        tokens = [token.casefold().strip("'") for token in re.findall(r"[A-Za-z0-9']+", source)]
        for size in (3, 2):
            for index in range(len(tokens) - size + 1):
                phrase_tokens = tokens[index : index + size]
                normalized = [re.sub(r"[^a-z0-9]", "", token) for token in phrase_tokens]
                if any(
                    not token
                    or len(token) < 2
                    or token.isdigit()
                    or token in STOP_WORDS
                    or token in GROUNDING_FILLER_WORDS
                    or token in WEAK_KEYWORD_BASES
                    for token in normalized
                ):
                    continue
                if any(_contains_profanity(token) for token in phrase_tokens):
                    continue
                phrase = " ".join(phrase_tokens)
                if phrase not in phrases:
                    phrases.append(phrase)
    return phrases


def _validate_fallback_text(value: Any, field: str, clip: dict[str, Any]) -> str:
    try:
        return _validate_grounded_text(value, field, clip)
    except SocialGenerationError:
        text = _text_field(value, field)
    safe_values = {
        "instagram.hook": "this moment",
        "instagram.caption": "this moment.",
        "youtube_shorts.title": "this moment",
        "youtube_shorts.description": "this moment is captured in this clip.",
    }
    if _normalise(text) == safe_values.get(field, ""):
        return text
    raise SocialGenerationError(f"{field} fallback is not grounded in the supplied transcript")


def _deterministic_hashtags(clip: dict[str, Any], platform: str) -> list[str]:
    # Insert the mandatory platform tag first so it can never be removed by
    # the maximum-length slice below.
    tags: list[str] = [PLATFORM_HASHTAGS[platform]]
    context_keywords = _keyword_context(clip)
    for base in _source_hashtag_bases(clip):
        tag = f"#{base}"
        if tag not in tags and base in context_keywords:
            tags.append(tag)
    maximum = 12 if platform == "instagram" else 5
    return _validate_hashtags(
        tags[:maximum],
        f"{platform}.hashtags",
        1,
        maximum,
        context_keywords=context_keywords,
        platform=platform,
    )


def _source_hashtag_bases(clip: dict[str, Any]) -> list[str]:
    bases: list[str] = []
    context = clip.get("content_context", {})
    sources = (
        clip.get("excerpt", ""),
        context.get("visual_context", "") if isinstance(context, dict) else "",
        _sanitized_source_context(clip.get("source_context", "")),
    )
    for source in sources:
        tokens = [
            re.sub(r"[^a-z0-9]", "", token.casefold())
            for token in re.findall(r"[A-Za-z0-9]+", source)
        ]
        tokens = [token for token in tokens if len(token) > 1 and not token.isdigit()]
        for size in (3, 2):
            for index in range(len(tokens) - size + 1):
                phrase_tokens = tokens[index : index + size]
                if any(
                    token in GROUNDING_FILLER_WORDS
                    or token in WEAK_HASHTAG_BASES
                    or token in OFFENSIVE_HASHTAG_TERMS
                    for token in phrase_tokens
                ):
                    continue
                base = "".join(phrase_tokens)
                if base in bases or len(base) < 6:
                    continue
                bases.append(base)
    return bases


def _component_prompt(clip: dict[str, Any], platform: str, field: str, error: str) -> str:
    return f"""Repair only the {platform}.{field} field. Return JSON only: {{"value": ...}}.
Do not return any other metadata fields. Preserve strict transcript grounding and fix this exact error: {error}
Original transcript excerpt: {clip['excerpt']}
"""


def _repair_component(
    clip: dict[str, Any],
    platform: str,
    field: str,
    current_error: str,
    ollama_url: str,
    model: str,
    timeout: float,
    post: Callable[..., requests.Response],
) -> Any:
    response = post(
        ollama_url,
        json={
            "model": model,
            "prompt": _component_prompt(clip, platform, field, current_error),
            "stream": False,
            "format": "json",
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    raw = payload.get("response") if isinstance(payload, dict) else None
    if not isinstance(raw, str):
        raise SocialGenerationError(f"{platform}.{field} repair returned no response string")
    parsed = _parse_model_json(raw)
    if not isinstance(parsed, dict) or "value" not in parsed:
        raise SocialGenerationError(f"{platform}.{field} repair must return a value field")
    return parsed["value"]


def _resolve_field(
    raw: dict[str, Any],
    clip: dict[str, Any],
    platform: str,
    field: str,
    validator: Callable[[Any], Any],
    fallback: Any,
    ollama_url: str,
    model: str,
    timeout: float,
    post: Callable[..., requests.Response],
    repair_validator: Callable[[Any], Any] | None = None,
    fallback_validator: Callable[[Any], Any] | None = None,
) -> tuple[Any, str]:
    section = raw.setdefault(platform, {})
    value = section.get(field)
    try:
        return validator(value), "ollama"
    except SocialGenerationError as exc:
        error = str(exc)
    # A missing required platform tag is deterministic. Asking Ollama to fix
    # it repeatedly caused the prior Clip 2 failure; use the local fallback.
    deterministic_errors = (
        field == "hashtags" and "must include" in error,
        field == "keywords" and "ungrounded keyword" in error,
        field == "cta" and "Missing non-empty field" in error,
    )
    if any(deterministic_errors):
        LOGGER.warning("Using deterministic fallback for %s.%s: %s", platform, field, error)
        return validator(fallback() if callable(fallback) else fallback), "fallback"
    for attempt in range(MAX_RETRIES):
        try:
            repaired = _repair_component(clip, platform, field, error, ollama_url, model, timeout, post)
            return (repair_validator or validator)(repaired), "repair"
        except (requests.RequestException, ValueError, SocialGenerationError) as exc:
            error = str(exc)
            LOGGER.warning("%s.%s repair %d/%d failed: %s", platform, field, attempt + 1, MAX_RETRIES, error)
    LOGGER.warning("Using deterministic fallback for %s.%s", platform, field)
    fallback_value = fallback() if callable(fallback) else fallback
    return (fallback_validator or validator)(fallback_value), "fallback"


def _resolve_metadata(raw: Any, clip: dict[str, Any], ollama_url: str, model: str, timeout: float, post: Callable[..., requests.Response]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise SocialGenerationError("Model response must be an object")
    terms = clip["grounding_terms"]
    instagram = raw.setdefault("instagram", {}) if isinstance(raw.get("instagram"), dict) else {}
    youtube = raw.setdefault("youtube_shorts", {}) if isinstance(raw.get("youtube_shorts"), dict) else {}
    raw["instagram"] = instagram
    raw["youtube_shorts"] = youtube
    resolved = {
        "clip_filename": clip["clip_filename"],
        "grounding_terms": terms,
        "instagram": {},
        "youtube_shorts": {},
        "field_sources": {
            "grounding_terms": "deterministic",
            "instagram": {},
            "youtube_shorts": {},
        },
    }
    field_specs = [
        ("instagram", "hook", lambda value: _validate_grounded_text(value, "instagram.hook", clip), lambda: _deterministic_hook(clip), None, lambda value: _validate_fallback_text(value, "instagram.hook", clip)),
        ("instagram", "caption", lambda value: _validate_grounded_text(value, "instagram.caption", clip), lambda: _fallback_value("caption", clip), None, lambda value: _validate_fallback_text(value, "instagram.caption", clip)),
        ("instagram", "cta", _validate_cta, lambda: _fallback_value("cta", clip), None, lambda value: _validate_cta(value, allow_empty=True)),
        ("instagram", "hashtags", lambda value: _validate_hashtags(value, "instagram.hashtags", 1, 12, context_keywords=_keyword_context(clip), platform="instagram"), lambda: _deterministic_hashtags(clip, "instagram"), lambda value: _validate_repaired_hashtags(value, "instagram.hashtags", 1, 12, context_keywords=_keyword_context(clip), platform="instagram"), None),
        ("youtube_shorts", "title", lambda value: _validate_grounded_text(value, "youtube_shorts.title", clip), lambda: _fallback_value("title", clip), None, lambda value: _validate_fallback_text(value, "youtube_shorts.title", clip)),
        ("youtube_shorts", "description", lambda value: _validate_grounded_text(value, "youtube_shorts.description", clip), lambda: _fallback_value("description", clip), None, lambda value: _validate_fallback_text(value, "youtube_shorts.description", clip)),
        ("youtube_shorts", "hashtags", lambda value: _validate_hashtags(value, "youtube.hashtags", 1, 5, context_keywords=_keyword_context(clip), platform="youtube"), lambda: _deterministic_hashtags(clip, "youtube"), lambda value: _validate_repaired_hashtags(value, "youtube.hashtags", 1, 5, context_keywords=_keyword_context(clip), platform="youtube"), None),
        ("youtube_shorts", "keywords", lambda value: _validate_grounded_keywords(value, clip), lambda: _fallback_value("keywords", clip), None, lambda value: _validate_grounded_keywords(value, clip, allow_safe_fallback=True)),
    ]
    for spec in field_specs:
        platform, field, validator, fallback, repair_validator, fallback_validator = spec
        value, source = _resolve_field(raw, clip, platform, field, validator, fallback, ollama_url, model, timeout, post, repair_validator=repair_validator, fallback_validator=fallback_validator)
        resolved[platform][field] = value
        resolved["field_sources"][platform][field] = source
    combined = " ".join(str(value) for section in resolved.values() if isinstance(section, dict) for value in section.values() if isinstance(value, str))
    if _emoji_count(combined) > 2:
        raise SocialGenerationError("Metadata contains more than two emojis")
    return resolved


def audit_clip_metadata(
    metadata: dict[str, Any],
    clip: dict[str, Any],
    *,
    captions: list[str] | None = None,
    titles: list[str] | None = None,
) -> dict[str, Any]:
    """Independently assess quality after structural field validation."""
    warnings: list[str] = []
    checks = {
        "relevance": True,
        "grounding": True,
        "profanity": True,
        "repetition": True,
        "hashtag_quality": True,
        "keyword_quality": True,
        "cta_relevance": True,
        "platform_correctness": True,
    }
    try:
        for platform, field in (
            ("instagram", "hook"), ("instagram", "caption"),
            ("youtube_shorts", "title"), ("youtube_shorts", "description"),
        ):
            _validate_grounded_text(metadata[platform][field], f"{platform}.{field}", clip)
    except (KeyError, SocialGenerationError) as exc:
        checks["grounding"] = False
        warnings.append(str(exc))

    published_sections = {
        "instagram": metadata.get("instagram", {}),
        "youtube_shorts": metadata.get("youtube_shorts", {}),
    }
    all_text = json.dumps(published_sections, ensure_ascii=False)
    if _contains_profanity(all_text) or PLACEHOLDER_TEXT_RE.search(all_text):
        checks["profanity"] = False
        warnings.append("Metadata contains profanity or a placeholder")

    try:
        _validate_hashtags(metadata["instagram"]["hashtags"], "instagram.hashtags", 1, 12, context_keywords=_keyword_context(clip), platform="instagram")
        _validate_hashtags(metadata["youtube_shorts"]["hashtags"], "youtube.hashtags", 1, 5, context_keywords=_keyword_context(clip), platform="youtube")
        if len(metadata["instagram"]["hashtags"]) < 8 or len(metadata["youtube_shorts"]["hashtags"]) < 3:
            checks["hashtag_quality"] = False
            warnings.append("Hashtag count is below the recommended platform target")
    except (KeyError, SocialGenerationError) as exc:
        checks["hashtag_quality"] = False
        checks["platform_correctness"] = False
        warnings.append(str(exc))

    try:
        keywords = _validate_grounded_keywords(metadata["youtube_shorts"]["keywords"], clip)
        if not keywords or not any(len(re.findall(r"[A-Za-z0-9']+", keyword)) >= 2 for keyword in keywords):
            checks["keyword_quality"] = False
            warnings.append("Keywords are empty or lack meaningful multi-word phrases")
    except (KeyError, SocialGenerationError) as exc:
        checks["keyword_quality"] = False
        warnings.append(str(exc))

    try:
        cta = _validate_cta(metadata["instagram"].get("cta", ""), allow_empty=True)
        if not cta:
            checks["cta_relevance"] = False
            warnings.append("CTA is empty")
    except SocialGenerationError as exc:
        checks["cta_relevance"] = False
        warnings.append(str(exc))

    title = str(metadata.get("youtube_shorts", {}).get("title", ""))
    title_tokens = re.findall(r"[A-Za-z0-9']+", title)
    if len(title_tokens) <= 1:
        checks["relevance"] = False
        warnings.append("Title is only a weak one-word title")

    if captions and captions.count(metadata.get("instagram", {}).get("caption", "").casefold()) > 1:
        checks["repetition"] = False
        warnings.append("Caption is repeated across clips")
    if titles and titles.count(metadata.get("youtube_shorts", {}).get("title", "").casefold()) > 1:
        checks["repetition"] = False
        warnings.append("Title is repeated across clips")

    passed = all(checks.values())
    return {"status": "passed" if passed else "incomplete", "checks": checks, "warnings": warnings}


def _discover_vision_model(ollama_url: str, timeout: float) -> str | None:
    """Inspect local Ollama tags and select a vision model if one is installed."""
    tags_url = ollama_url.rsplit("/api/", 1)[0] + "/api/tags"
    try:
        response = requests.get(tags_url, timeout=min(timeout, 10.0))
        response.raise_for_status()
        selected = select_vision_model(response.json())
        if selected:
            LOGGER.info("Using local vision model %s for low-speech clips", selected)
        else:
            LOGGER.warning("No local Ollama vision model is installed; visual context will remain empty")
        return selected
    except (requests.RequestException, ValueError) as exc:
        LOGGER.warning("Unable to inspect local Ollama models: %s", exc)
        return None


def generate_social_content(plan_path: Path = DEFAULT_PLAN, transcript_path: Path = DEFAULT_TRANSCRIPT, output_path: Path = DEFAULT_OUTPUT, final_dir: Path = DEFAULT_FINAL_DIR, *, ollama_url: str = OLLAMA_URL, model: str = OLLAMA_MODEL, timeout: float = 120.0, post: Callable[..., requests.Response] = requests.post, vision_model: str | None = None, source_video: Path | None = None) -> Path:
    """Generate metadata, repairing only invalid fields and saving validated output."""
    clips = _load_inputs(plan_path, transcript_path, final_dir, source_video=source_video)
    if any(clip["speech_analysis"]["content_mode"] != SPEECH_RICH for clip in clips):
        vision_model = vision_model or _discover_vision_model(ollama_url, timeout)
    for clip in clips:
        clip["content_context"] = build_content_context(
            clip,
            final_dir=final_dir,
            ollama_url=ollama_url,
            vision_model=vision_model,
            timeout=timeout,
            post=post,
        )
    generated: list[dict[str, Any]] = []
    for index, clip in enumerate(clips, start=1):
        correction = ""
        for attempt in range(MAX_RETRIES + 1):
            LOGGER.info("Generating social metadata for clip %02d (attempt %d/%d)", index, attempt + 1, MAX_RETRIES + 1)
            try:
                response = post(ollama_url, json={"model": model, "prompt": _build_prompt(clip, correction), "stream": False, "format": "json"}, timeout=timeout)
                response.raise_for_status()
                payload = response.json()
                raw = payload.get("response") if isinstance(payload, dict) else None
                if not isinstance(raw, str):
                    raise SocialGenerationError("Ollama response had no response string")
                LOGGER.debug("Ollama response for clip %02d: %s", index, _truncate(raw))
                generated.append(_resolve_metadata(_parse_model_json(raw), clip, ollama_url, model, timeout, post))
                break
            except (requests.RequestException, ValueError, SocialGenerationError) as exc:
                if attempt == MAX_RETRIES:
                    raise SocialGenerationError(f"Clip {index} failed after {MAX_RETRIES} retries: {exc}") from None
                correction = str(exc)
    _dedupe_text_fields(generated, clips)
    captions = [item["instagram"]["caption"].casefold() for item in generated]
    titles = [item["youtube_shorts"]["title"].casefold() for item in generated]
    if len(set(captions)) != len(captions) or len(set(titles)) != len(titles):
        raise SocialGenerationError("Generated captions or titles are repeated across clips")
    audits = [audit_clip_metadata(item, clip, captions=captions, titles=titles) for item, clip in zip(generated, clips)]
    for item, audit in zip(generated, audits):
        item["quality_audit"] = audit
        if audit["status"] != "passed":
            LOGGER.warning("Quality audit incomplete for %s: %s", item["clip_filename"], "; ".join(audit["warnings"]))
    quality_status = "passed" if all(audit["status"] == "passed" for audit in audits) else "incomplete"
    write_json({"model": model, "quality_status": quality_status, "clips": generated}, output_path)
    LOGGER.info("Saved social metadata for %d clips to %s", len(generated), output_path)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate local social-media metadata for finished clips.")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--transcript", type=Path, default=DEFAULT_TRANSCRIPT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--final-dir", type=Path, default=DEFAULT_FINAL_DIR)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    configure_logging(logging.DEBUG if args.debug else logging.INFO)
    try:
        generate_social_content(args.plan, args.transcript, args.output, args.final_dir)
    except (FileNotFoundError, SocialGenerationError, OSError) as exc:
        LOGGER.error("Social content generation failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
