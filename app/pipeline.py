"""Orchestrate the local video-clipping stages into an isolated run directory."""

from __future__ import annotations

import argparse
import json
import logging
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .audio_extractor import extract_audio
from .clip_renderer import locate_source_video, render_clips
from .downloader import download_video
from .moment_selector import select_moments
from .social_generator import generate_social_content
from .subtitle_generator import generate_subtitles
from .transcriber import MODEL_NAME as WHISPER_MODEL
from .transcriber import save_transcript, transcribe_audio
from .utils import DOWNLOADS_DIR, OUTPUT_DIR, configure_logging, write_json


LOGGER = logging.getLogger(__name__)
TEXT_MODEL = "qwen2.5:3b"
VISION_MODEL = "qwen2.5vl:3b"
DEFAULT_RUNS_DIR = OUTPUT_DIR / "runs"


class PipelineError(RuntimeError):
    """Raised after a failed stage when the run report has been persisted."""

    def __init__(self, message: str, report_path: Path):
        super().__init__(message)
        self.report_path = report_path


class ArtifactValidationError(ValueError):
    """Validation failure carrying structured artifact diagnostics."""

    def __init__(self, message: str, details: dict[str, Any]):
        super().__init__(message)
        self.details = details


def _new_run_dir(runs_dir: Path, requested_id: str | None = None) -> tuple[str, Path]:
    runs_dir.mkdir(parents=True, exist_ok=True)
    base = requested_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = base
    run_dir = runs_dir / run_id
    while run_dir.exists():
        run_id = f"{base}_{uuid.uuid4().hex[:8]}"
        run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    return run_id, run_dir


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _existing_clip_count(directory: Path) -> int:
    return len(_clip_files(directory))


def _clip_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.glob("clip_*.mp4") if path.is_file()) if directory.is_dir() else []


def _expected_clip_names(count: int) -> list[str]:
    return [f"clip_{index:02d}.mp4" for index in range(1, count + 1)]


def _validate_clip_files(directory: Path, count: int, artifact_name: str) -> dict[str, Any]:
    expected = _expected_clip_names(count)
    found = [path.name for path in _clip_files(directory)]
    missing = [name for name in expected if name not in found]
    unexpected = [name for name in found if name not in expected]
    details = {
        "artifact": artifact_name,
        "directory": str(directory),
        "expected_files": expected,
        "found_files": found,
        "missing_files": missing,
        "unexpected_files": unexpected,
        "identity_checks": {"exact_expected_clip_set": not missing and not unexpected},
    }
    if missing or unexpected:
        raise ArtifactValidationError(
            f"{artifact_name} files do not match the clips plan; "
            f"missing={missing or []}, unexpected={unexpected or []}",
            details,
        )
    return details


def _artifact(path: Path | None) -> str | None:
    return str(path) if path is not None else None


def _source_info(source: Path) -> dict[str, Any]:
    stat = source.stat()
    return {"path": str(source), "filename": source.name, "size_bytes": stat.st_size}


def _resolve_path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def _validate_plan(plan_path: Path, transcript_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = _read_json(plan_path)
    transcript_payload = _read_json(transcript_path)
    transcript_segments = transcript_payload.get("segments")
    if not isinstance(transcript_segments, list):
        raise ValueError("transcript.json must contain a segments list")
    transcript_ids = {int(item["id"]) for item in transcript_segments if isinstance(item, dict) and "id" in item}
    clips = payload.get("clips")
    if not isinstance(clips, list) or not clips:
        raise ValueError("clips_plan.json must contain a positive clips list")
    identifiers: set[tuple[int, ...]] = set()
    ranges: list[tuple[float, float]] = []
    for index, clip in enumerate(clips, start=1):
        if not isinstance(clip, dict):
            raise ValueError(f"Clip {index} in clips_plan.json is not an object")
        try:
            start = float(clip["start"])
            end = float(clip["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Clip {index} has invalid start/end boundaries") from exc
        duration = end - start
        if not all(math.isfinite(value) for value in (start, end)) or start < 0 or end <= start:
            raise ValueError(f"Clip {index} has invalid timestamp boundaries")
        if duration < 15.0 or duration > 60.0:
            raise ValueError(f"Clip {index} duration {duration:.3f}s is outside 15-60 seconds")
        raw_ids = clip.get("segment_ids")
        if not isinstance(raw_ids, list) or not raw_ids:
            raise ValueError(f"Clip {index} has no valid segment_ids")
        try:
            ids = tuple(int(value) for value in raw_ids)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Clip {index} has invalid segment identifiers") from exc
        if len(ids) != len(set(ids)) or ids in identifiers:
            raise ValueError(f"Clip {index} has duplicate clip or segment identifiers")
        if any(segment_id not in transcript_ids for segment_id in ids):
            raise ValueError(f"Clip {index} references segment IDs absent from the supplied transcript")
        identifiers.add(ids)
        ranges.append((start, end))
    for previous, current in zip(sorted(ranges), sorted(ranges)[1:]):
        if current[0] < previous[1]:
            raise ValueError("clips_plan.json contains overlapping clips")

    source_transcript = payload.get("source_transcript")
    identity_checks: dict[str, Any] = {"transcript_path_declared": bool(source_transcript)}
    if source_transcript:
        expected = _resolve_path(transcript_path)
        declared = _resolve_path(source_transcript)
        identity_checks["transcript_path_matches"] = declared == expected
        if declared != expected:
            raise ValueError(f"clips_plan.json transcript {source_transcript} does not match {transcript_path}")
    details = {
        "artifact": "clips_plan",
        "path": str(plan_path),
        "expected_clip_count": len(clips),
        "found_clip_count": len(clips),
        "missing_files": [],
        "unexpected_files": [],
        "identity_checks": identity_checks,
    }
    return payload, details


def _validate_render_report(
    report_path: Path,
    plan: dict[str, Any],
    source_video: Path,
) -> dict[str, Any]:
    payload = _read_json(report_path)
    entries = payload.get("clips")
    clips = plan["clips"]
    if not isinstance(entries, list) or len(entries) != len(clips):
        raise ValueError("render report clip count does not match clips_plan.json")
    source_name = payload.get("source_video")
    if source_name != source_video.name:
        raise ValueError(f"render report source {source_name!r} does not match {source_video.name!r}")
    for index, (entry, clip) in enumerate(zip(entries, clips), start=1):
        if not isinstance(entry, dict) or entry.get("status") != "success":
            raise ValueError(f"render report clip {index} is not successful")
        if entry.get("output_filename") != f"clip_{index:02d}.mp4":
            raise ValueError(f"render report clip {index} has an unexpected output filename")
        if abs(float(entry.get("start")) - float(clip["start"])) > 0.01 or abs(float(entry.get("end")) - float(clip["end"])) > 0.01:
            raise ValueError(f"render report clip {index} boundaries do not match clips_plan.json")
    return {
        "artifact": "render_report",
        "path": str(report_path),
        "expected_clip_count": len(clips),
        "found_clip_count": len(entries),
        "missing_files": [],
        "unexpected_files": [],
        "identity_checks": {
            "source_filename_matches": True,
            "plan_boundaries_match": True,
            "successful_entries": True,
        },
    }


def _find_render_report(clips_dir: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    candidates = [clips_dir.parent / f"{clips_dir.name}_report.json", clips_dir.parent / "render_report.json"]
    return next((candidate for candidate in candidates if candidate.is_file()), None)


SOCIAL_REQUIRED_FIELDS = {
    "instagram": {"caption", "hook", "hashtags", "cta"},
    "youtube_shorts": {"title", "description", "hashtags", "keywords"},
}


def _validate_social_metadata(path: Path, count: int) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = _read_json(path)
    quality_status = payload.get("quality_status")
    clips = payload.get("clips")
    expected = _expected_clip_names(count)
    found = [item.get("clip_filename") for item in clips] if isinstance(clips, list) else []
    missing = [name for name in expected if name not in found]
    unexpected = [name for name in found if name not in expected]
    details = {
        "artifact": "social_metadata",
        "path": str(path),
        "expected_clip_count": count,
        "found_clip_count": len(clips) if isinstance(clips, list) else 0,
        "missing_files": missing,
        "unexpected_files": unexpected,
        "identity_checks": {
            "exact_clip_filenames": not missing and not unexpected,
            "quality_status_explicit": quality_status in {"passed", "incomplete"},
            "quality_audits_present": False,
        },
        "quality_status": quality_status,
        "quality_warnings": [],
    }
    if quality_status not in {"passed", "incomplete"}:
        raise ArtifactValidationError("social metadata must declare quality_status as passed or incomplete", details)
    if not isinstance(clips, list) or len(clips) != count or missing or unexpected:
        raise ArtifactValidationError(f"social metadata clips do not match the plan; missing={missing}, unexpected={unexpected}", details)
    for index, item in enumerate(clips, start=1):
        if not isinstance(item, dict):
            raise ArtifactValidationError(f"social metadata clip {index} is not an object", details)
        for platform, fields in SOCIAL_REQUIRED_FIELDS.items():
            section = item.get(platform)
            if not isinstance(section, dict) or not fields.issubset(section):
                raise ArtifactValidationError(f"social metadata clip {index} is missing required {platform} fields", details)
        audit = item.get("quality_audit")
        if not isinstance(audit, dict) or audit.get("status") not in {"passed", "incomplete"}:
            raise ArtifactValidationError(f"social metadata clip {index} is missing quality_audit status", details)
    warnings = [
        str(warning)
        for item in clips
        for warning in (item.get("quality_audit", {}).get("warnings", []) if isinstance(item.get("quality_audit"), dict) else [])
    ]
    details["identity_checks"]["quality_audits_present"] = True
    details["quality_warnings"] = warnings
    if quality_status == "passed" and warnings:
        raise ArtifactValidationError("social metadata is marked passed but contains quality warnings", details)
    return payload, details


def run_pipeline(
    url: str | None = None,
    *,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    source_video: Path | None = None,
    transcript_path: Path | None = None,
    clips_plan_path: Path | None = None,
    clips_dir: Path | None = None,
    final_dir: Path | None = None,
    social_output: Path | None = None,
    render_report_path: Path | None = None,
    run_id: str | None = None,
    download_fn: Callable[..., Path] = download_video,
    extract_audio_fn: Callable[..., Path] = extract_audio,
    transcribe_fn: Callable[..., dict[str, Any]] = transcribe_audio,
    save_transcript_fn: Callable[..., Path] = save_transcript,
    select_fn: Callable[..., Path] = select_moments,
    render_fn: Callable[..., Path] = render_clips,
    subtitle_fn: Callable[..., list[Path]] = generate_subtitles,
    social_fn: Callable[..., Path] = generate_social_content,
) -> Path:
    """Run all stages, or resume from supplied local artifacts, in a new run."""
    if url and source_video is not None:
        raise ValueError("Specify either a YouTube URL or an existing source video, not both")
    if not url and source_video is None:
        source_video = locate_source_video(DOWNLOADS_DIR)

    run_id, run_dir = _new_run_dir(runs_dir, run_id)
    report_path = run_dir / "run_report.json"
    report: dict[str, Any] = {
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_video": {},
        "models": {"transcription": WHISPER_MODEL, "text": TEXT_MODEL, "vision": VISION_MODEL},
        "artifacts": {},
        "artifact_validation": {},
        "stages": {},
        "selected_clip_count": 0,
        "rendered_clip_count": 0,
        "social_metadata_quality_warnings": [],
        "overall_status": "failed",
    }

    def persist() -> None:
        write_json(report, report_path)

    def fail(stage: str, exc: Exception) -> None:
        report["stages"][stage] = {"status": "failed", "error": str(exc), "action": f"Inspect {stage} inputs and rerun this run from the last successful artifact."}
        stage_order = [
            "download", "audio_extraction", "transcription", "moment_selection",
            "rendering", "subtitles", "social_metadata",
        ]
        failed_index = stage_order.index(stage)
        for subsequent_stage in stage_order[failed_index + 1:]:
            report["stages"].setdefault(
                subsequent_stage,
                {
                    "status": "skipped",
                    "reason": f"Skipped because {stage} failed",
                },
            )
        report["overall_status"] = "failed"
        persist()
        raise PipelineError(f"Pipeline failed during {stage}: {exc}", report_path) from exc

    def mark(stage: str, status: str, artifacts: dict[str, Any] | None = None, **details: Any) -> None:
        report["stages"][stage] = {"status": status, **details}
        if artifacts:
            report["artifacts"].update({key: _artifact(value) if isinstance(value, Path) else value for key, value in artifacts.items()})
        persist()

    try:
        if url:
            source_video = download_fn(url, output_dir=run_dir / "downloads")
            mark("download", "passed", {"source_video": source_video})
        else:
            if source_video is None or not source_video.is_file():
                raise FileNotFoundError(f"Existing source video not found: {source_video}")
            mark("download", "reused", {"source_video": source_video}, reason="Existing local source artifact supplied")
        report["source_video"] = _source_info(source_video)
    except Exception as exc:
        fail("download", exc)

    transcript = Path(transcript_path) if transcript_path else run_dir / "transcript.json"
    audio_path: Path | None = None
    if transcript.is_file():
        mark("audio_extraction", "reused", reason="Transcript already exists; audio extraction not needed")
        mark("transcription", "reused", {"transcript": transcript}, reason="Existing transcript artifact supplied")
    else:
        try:
            audio_path = extract_audio_fn(source_video, run_dir / "temp")
            mark("audio_extraction", "passed", {"audio": audio_path})
        except Exception as exc:
            fail("audio_extraction", exc)
        try:
            transcription = transcribe_fn(audio_path)
            transcript = save_transcript_fn(transcription, transcript)
            mark("transcription", "passed", {"transcript": transcript})
        except Exception as exc:
            fail("transcription", exc)

    plan = Path(clips_plan_path) if clips_plan_path else run_dir / "clips_plan.json"
    if not plan.is_file():
        try:
            plan = select_fn(transcript, plan, source_video=source_video)
        except Exception as exc:
            fail("moment_selection", exc)

    try:
        plan_payload, plan_validation = _validate_plan(plan, transcript)
        report["artifact_validation"]["clips_plan"] = plan_validation
        selected_count = len(plan_payload["clips"])
    except Exception as exc:
        report["artifact_validation"].setdefault("clips_plan", {
            "artifact": "clips_plan",
            "path": str(plan),
            "expected_clip_count": None,
            "found_clip_count": None,
            "missing_files": [],
            "unexpected_files": [],
            "identity_checks": {"validation_passed": False},
            "error": str(exc),
        })
        fail("moment_selection", exc)
    if selected_count == 0:
        fail("moment_selection", ValueError("clips_plan.json contains no selected clips; no downstream artifacts can be produced"))
    mark(
        "moment_selection",
        "reused" if clips_plan_path and Path(clips_plan_path).is_file() else "passed",
        {"clips_plan": plan},
        reason="Existing clips plan artifact supplied" if clips_plan_path and Path(clips_plan_path).is_file() else None,
    )
    report["selected_clip_count"] = selected_count

    clips = Path(clips_dir) if clips_dir else run_dir / "clips"
    reused_clips = clips_dir is not None and clips.is_dir()
    if reused_clips:
        try:
            validation = _validate_clip_files(clips, selected_count, "rendered_clips")
            report["artifact_validation"]["rendered_clips"] = validation
            report_path_for_render = _find_render_report(clips, render_report_path)
            if report_path_for_render is None:
                raise ValueError("No render report found for supplied rendered clips")
            report["artifact_validation"]["render_report"] = _validate_render_report(report_path_for_render, plan_payload, source_video)
            report["artifacts"]["render_report"] = str(report_path_for_render)
        except Exception as exc:
            if isinstance(exc, ArtifactValidationError):
                report["artifact_validation"]["rendered_clips"] = exc.details
            report["artifact_validation"].setdefault("render_report", {
                "artifact": "render_report",
                "path": str(report_path_for_render) if "report_path_for_render" in locals() and report_path_for_render else None,
                "missing_files": [],
                "unexpected_files": [],
                "identity_checks": {"validation_passed": False},
                "error": str(exc),
            })
            fail("rendering", exc)
        mark("rendering", "reused", {"clips_dir": clips}, reason="Existing rendered clips supplied")
    else:
        try:
            mark("rendering", "running", {"clips_dir": clips}, reason="Rendering clips from the current run plan")
            render_report = run_dir / "clips_report.json"
            render_fn(plan, source_video.parent, clips, render_report)
            report["artifact_validation"]["rendered_clips"] = _validate_clip_files(clips, selected_count, "rendered_clips")
            report["artifact_validation"]["render_report"] = _validate_render_report(render_report, plan_payload, source_video)
            mark("rendering", "passed", {"clips_dir": clips, "render_report": render_report})
        except Exception as exc:
            if isinstance(exc, ArtifactValidationError):
                report["artifact_validation"]["rendered_clips"] = exc.details
            report["artifact_validation"].setdefault("render_report", {
                "artifact": "render_report",
                "path": str(render_report),
                "missing_files": [],
                "unexpected_files": [],
                "identity_checks": {"validation_passed": False},
                "error": str(exc),
            })
            fail("rendering", exc)
    report["rendered_clip_count"] = _existing_clip_count(clips)
    # Persist the count before invoking the next heavyweight stage. If the
    # subtitle subprocess is interrupted, the report still reflects rendering.
    persist()

    final = Path(final_dir) if final_dir else run_dir / "final"
    reused_final = final_dir is not None and final.is_dir()
    if reused_final:
        try:
            report["artifact_validation"]["final_videos"] = _validate_clip_files(final, selected_count, "final_videos")
            report["artifact_validation"]["final_videos"]["identity_checks"]["derived_from_validated_render_set"] = True
        except Exception as exc:
            if isinstance(exc, ArtifactValidationError):
                report["artifact_validation"]["final_videos"] = exc.details
            fail("subtitles", exc)
        mark("subtitles", "reused", {"final_dir": final}, reason="Existing subtitled clips supplied")
    else:
        try:
            mark("subtitles", "running", {"clips_dir": clips, "final_dir": final}, reason="Generating subtitles for the current run clips")
            subtitle_fn(transcript, plan, clips, final)
            report["artifact_validation"]["final_videos"] = _validate_clip_files(final, selected_count, "final_videos")
            report["artifact_validation"]["final_videos"]["identity_checks"]["derived_from_validated_render_set"] = True
            mark("subtitles", "passed", {"final_dir": final})
        except Exception as exc:
            if isinstance(exc, ArtifactValidationError):
                report["artifact_validation"]["final_videos"] = exc.details
            fail("subtitles", exc)

    social = Path(social_output) if social_output else run_dir / "social_media_content.json"
    reused_social = social_output is not None and social.is_file()
    if not reused_social:
        try:
            mark("social_metadata", "running", {"final_dir": final}, reason="Generating social metadata for the current run finals")
            social_fn(plan, transcript, social, final, source_video=source_video)
        except Exception as exc:
            fail("social_metadata", exc)

    try:
        social_payload, social_validation = _validate_social_metadata(social, selected_count)
        report["artifact_validation"]["social_metadata"] = social_validation
        quality_status = social_validation["quality_status"]
        warnings = social_validation["quality_warnings"]
        report["social_metadata_quality_warnings"] = warnings
        if quality_status == "incomplete" or warnings:
            mark("social_metadata", "incomplete", {"social_metadata": social}, reason="Quality audit is incomplete")
            report["overall_status"] = "incomplete"
        else:
            mark("social_metadata", "reused" if reused_social else "passed", {"social_metadata": social}, reason="Existing social metadata supplied" if reused_social else None)
            report["overall_status"] = "passed"
    except Exception as exc:
        if isinstance(exc, ArtifactValidationError):
            report["artifact_validation"]["social_metadata"] = exc.details
        fail("social_metadata", exc)
    persist()
    LOGGER.info("Pipeline run %s finished with status %s", run_id, report["overall_status"])
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the complete local AI video clipping pipeline.")
    parser.add_argument("url", nargs="?", help="Authorized YouTube URL; omit when resuming from local artifacts")
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--source-video", type=Path)
    parser.add_argument("--transcript", type=Path)
    parser.add_argument("--clips-plan", type=Path)
    parser.add_argument("--clips-dir", type=Path)
    parser.add_argument("--render-report", type=Path)
    parser.add_argument("--final-dir", type=Path)
    parser.add_argument("--social-output", type=Path)
    args = parser.parse_args()
    if not args.url and args.source_video is None:
        parser.error("provide a YouTube URL or --source-video for local resume mode")
    configure_logging()
    try:
        report = run_pipeline(
            args.url,
            runs_dir=args.run_root,
            source_video=args.source_video,
            transcript_path=args.transcript,
            clips_plan_path=args.clips_plan,
            clips_dir=args.clips_dir,
            render_report_path=args.render_report,
            final_dir=args.final_dir,
            social_output=args.social_output,
        )
        LOGGER.info("Run report: %s", report)
        return 0
    except (PipelineError, FileNotFoundError, ValueError, OSError) as exc:
        LOGGER.error("Pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
