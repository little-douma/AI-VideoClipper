import json
import tempfile
import unittest
from pathlib import Path

from app.pipeline import PipelineError, run_pipeline


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.runs = self.root / "runs"

    def tearDown(self):
        self.temp.cleanup()

    def transcript(self):
        return {"segments": [
            {"id": 1, "start": 0, "end": 20, "text": "A meaningful setup."},
            {"id": 2, "start": 20, "end": 40, "text": "A meaningful conclusion."},
        ]}

    def plan_payload(self):
        return {"clips": [
            {"segment_ids": [1], "start": 0, "end": 20},
            {"segment_ids": [2], "start": 20, "end": 40},
        ]}

    def make_stages(self, *, social_quality="passed", fail_transcription=False, fail_render=False):
        def download(url, output_dir):
            output_dir.mkdir(parents=True, exist_ok=True)
            source = output_dir / "source.mp4"
            source.write_bytes(b"source")
            return source

        def extract(source, output_dir):
            output_dir.mkdir(parents=True, exist_ok=True)
            audio = output_dir / "audio.wav"
            audio.write_bytes(b"audio")
            return audio

        def transcribe(audio):
            if fail_transcription:
                raise RuntimeError("Whisper unavailable")
            return self.transcript()

        def save(transcript, destination):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(transcript), encoding="utf-8")
            return destination

        def select(transcript, destination, source_video):
            destination.parent.mkdir(parents=True, exist_ok=True)
            payload = self.plan_payload()
            payload["source_transcript"] = str(transcript)
            destination.write_text(json.dumps(payload), encoding="utf-8")
            return destination

        def render(plan, downloads_dir, clips_dir, report):
            if fail_render:
                raise RuntimeError("FFmpeg failed")
            clips_dir.mkdir(parents=True, exist_ok=True)
            for index in (1, 2):
                (clips_dir / f"clip_{index:02d}.mp4").write_bytes(b"clip")
            report.write_text(json.dumps({
                "source_video": (downloads_dir / "source.mp4").name,
                "clips": [
                    {"status": "success", "output_filename": "clip_01.mp4", "start": 0, "end": 20},
                    {"status": "success", "output_filename": "clip_02.mp4", "start": 20, "end": 40},
                ],
            }), encoding="utf-8")
            return report

        def subtitles(transcript, plan, clips_dir, final_dir):
            final_dir.mkdir(parents=True, exist_ok=True)
            for index in (1, 2):
                (final_dir / f"clip_{index:02d}.mp4").write_bytes(b"final")
            return [final_dir / "clip_01.mp4", final_dir / "clip_02.mp4"]

        def social(plan, transcript, output, final_dir, source_video=None):
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({
                "quality_status": social_quality,
                "clips": [
                    {
                        "clip_filename": "clip_01.mp4",
                        "instagram": {"caption": "a", "hook": "a", "hashtags": [], "cta": ""},
                        "youtube_shorts": {"title": "a", "description": "a", "hashtags": [], "keywords": []},
                        "quality_audit": {"status": social_quality, "warnings": ["low keywords"] if social_quality == "incomplete" else []},
                    },
                    {
                        "clip_filename": "clip_02.mp4",
                        "instagram": {"caption": "b", "hook": "b", "hashtags": [], "cta": ""},
                        "youtube_shorts": {"title": "b", "description": "b", "hashtags": [], "keywords": []},
                        "quality_audit": {"status": social_quality, "warnings": []},
                    },
                ],
            }), encoding="utf-8")
            return output

        return {
            "download_fn": download, "extract_audio_fn": extract,
            "transcribe_fn": transcribe, "save_transcript_fn": save,
            "select_fn": select, "render_fn": render,
            "subtitle_fn": subtitles, "social_fn": social,
        }

    def make_resume_artifacts(self, count=3, *, rendered=None, final=None, render_source="source.mp4", plan_transcript=None, social_payload=None):
        existing = self.root / "resume"
        source = existing / "source.mp4"
        transcript = existing / "transcript.json"
        plan = existing / "clips_plan.json"
        clips = existing / "clips"
        final_dir = existing / "final"
        social = existing / "social.json"
        for directory in (clips, final_dir):
            directory.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"source")
        segments = [{"id": i, "start": (i - 1) * 20, "end": i * 20, "text": f"segment {i}"} for i in range(1, count + 1)]
        transcript.write_text(json.dumps({"segments": segments}), encoding="utf-8")
        plan.write_text(json.dumps({
            "source_transcript": str(plan_transcript or transcript),
            "clips": [{"segment_ids": [i], "start": (i - 1) * 20, "end": i * 20} for i in range(1, count + 1)],
        }), encoding="utf-8")
        rendered = rendered if rendered is not None else list(range(1, count + 1))
        final = final if final is not None else list(range(1, count + 1))
        for index in rendered:
            (clips / f"clip_{index:02d}.mp4").write_bytes(b"clip")
        for index in final:
            (final_dir / f"clip_{index:02d}.mp4").write_bytes(b"final")
        (existing / "clips_report.json").write_text(json.dumps({
            "source_video": render_source,
            "clips": [{"status": "success", "output_filename": f"clip_{i:02d}.mp4", "start": (i - 1) * 20, "end": i * 20} for i in range(1, count + 1)],
        }), encoding="utf-8")
        if social_payload is None:
            social_payload = {
                "quality_status": "passed",
                "clips": [{
                    "clip_filename": f"clip_{i:02d}.mp4",
                    "instagram": {"caption": f"caption {i}", "hook": f"hook {i}", "hashtags": [], "cta": ""},
                    "youtube_shorts": {"title": f"title {i}", "description": f"description {i}", "hashtags": [], "keywords": []},
                    "quality_audit": {"status": "passed", "warnings": []},
                } for i in range(1, count + 1)],
            }
        social.write_text(json.dumps(social_payload), encoding="utf-8")
        return source, transcript, plan, clips, final_dir, social

    def resume_with(self, artifacts):
        source, transcript, plan, clips, final_dir, social = artifacts
        return run_pipeline(
            runs_dir=self.runs, source_video=source, transcript_path=transcript,
            clips_plan_path=plan, clips_dir=clips, final_dir=final_dir,
            social_output=social,
        )

    def test_successful_complete_run(self):
        stages = self.make_stages()
        observed = {}
        original_social = stages["social_fn"]
        original_subtitles = stages["subtitle_fn"]

        def subtitles_with_paths(transcript, plan, clips_dir, final_dir):
            observed["subtitle_paths"] = (transcript, plan, clips_dir, final_dir)
            return original_subtitles(transcript, plan, clips_dir, final_dir)

        def social_with_source(plan, transcript, output, final_dir, source_video=None):
            observed["source_video"] = source_video
            return original_social(plan, transcript, output, final_dir, source_video=source_video)

        stages["social_fn"] = social_with_source
        stages["subtitle_fn"] = subtitles_with_paths
        report_path = run_pipeline("https://youtu.be/example", runs_dir=self.runs, **stages)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["overall_status"], "passed")
        self.assertEqual(report["selected_clip_count"], 2)
        self.assertEqual(report["rendered_clip_count"], 2)
        self.assertTrue((report_path.parent / "final/clip_01.mp4").is_file())
        self.assertEqual(report["stages"]["social_metadata"]["status"], "passed")
        self.assertEqual(observed["source_video"], report_path.parent / "downloads/source.mp4")
        self.assertEqual(observed["subtitle_paths"], (
            report_path.parent / "transcript.json",
            report_path.parent / "clips_plan.json",
            report_path.parent / "clips",
            report_path.parent / "final",
        ))

    def test_transcription_failure_preserves_report_and_audio_stage(self):
        with self.assertRaises(PipelineError) as raised:
            run_pipeline("https://youtu.be/example", runs_dir=self.runs, **self.make_stages(fail_transcription=True))
        report = json.loads(raised.exception.report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["overall_status"], "failed")
        self.assertEqual(report["stages"]["audio_extraction"]["status"], "passed")
        self.assertEqual(report["stages"]["transcription"]["status"], "failed")
        self.assertIn("Whisper unavailable", report["stages"]["transcription"]["error"])
        self.assertEqual(report["stages"]["moment_selection"]["status"], "skipped")
        self.assertEqual(report["stages"]["rendering"]["status"], "skipped")
        self.assertEqual(report["stages"]["subtitles"]["status"], "skipped")
        self.assertEqual(report["stages"]["social_metadata"]["status"], "skipped")
        self.assertTrue((raised.exception.report_path.parent / "temp/audio.wav").is_file())

    def test_render_failure_preserves_selection(self):
        with self.assertRaises(PipelineError) as raised:
            run_pipeline("https://youtu.be/example", runs_dir=self.runs, **self.make_stages(fail_render=True))
        report = json.loads(raised.exception.report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["stages"]["moment_selection"]["status"], "passed")
        self.assertEqual(report["stages"]["rendering"]["status"], "failed")
        self.assertTrue((raised.exception.report_path.parent / "clips_plan.json").is_file())

    def test_subtitle_failure_after_render_records_all_remaining_stages_skipped(self):
        stages = self.make_stages()

        def fail_subtitles(*args, **kwargs):
            raise RuntimeError("subtitle FFmpeg failed")

        stages["subtitle_fn"] = fail_subtitles
        with self.assertRaises(PipelineError) as raised:
            run_pipeline("https://youtu.be/example", runs_dir=self.runs, **stages)
        report = json.loads(raised.exception.report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["rendered_clip_count"], 2)
        self.assertEqual(report["stages"]["rendering"]["status"], "passed")
        self.assertEqual(report["stages"]["subtitles"]["status"], "failed")
        self.assertEqual(report["stages"]["social_metadata"]["status"], "skipped")
        self.assertIn("subtitle FFmpeg failed", report["stages"]["subtitles"]["error"])
        self.assertTrue((raised.exception.report_path.parent / "clips/clip_01.mp4").is_file())

    def test_incomplete_social_quality_is_recorded(self):
        report_path = run_pipeline("https://youtu.be/example", runs_dir=self.runs, **self.make_stages(social_quality="incomplete"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["overall_status"], "incomplete")
        self.assertEqual(report["stages"]["social_metadata"]["status"], "incomplete")
        self.assertEqual(report["social_metadata_quality_warnings"], ["low keywords"])

    def test_resume_reuses_existing_artifacts(self):
        existing = self.root / "existing"
        source = existing / "source.mp4"
        transcript = existing / "transcript.json"
        plan = existing / "clips_plan.json"
        clips = existing / "clips"
        final = existing / "final"
        social = existing / "social.json"
        for directory in (source.parent, clips, final):
            directory.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"source")
        transcript.write_text(json.dumps(self.transcript()), encoding="utf-8")
        plan.write_text(json.dumps(self.plan_payload()), encoding="utf-8")
        for index in (1, 2):
            (clips / f"clip_{index:02d}.mp4").write_bytes(b"clip")
            (final / f"clip_{index:02d}.mp4").write_bytes(b"final")
        plan.write_text(json.dumps({**self.plan_payload(), "source_transcript": str(transcript)}), encoding="utf-8")
        (existing / "clips_report.json").write_text(json.dumps({
            "source_video": source.name,
            "clips": [
                {"status": "success", "output_filename": "clip_01.mp4", "start": 0, "end": 20},
                {"status": "success", "output_filename": "clip_02.mp4", "start": 20, "end": 40},
            ],
        }), encoding="utf-8")
        social.write_text(json.dumps({
            "quality_status": "passed",
            "clips": [
                {"clip_filename": "clip_01.mp4", "instagram": {"caption": "a", "hook": "a", "hashtags": [], "cta": ""}, "youtube_shorts": {"title": "a", "description": "a", "hashtags": [], "keywords": []}, "quality_audit": {"status": "passed", "warnings": []}},
                {"clip_filename": "clip_02.mp4", "instagram": {"caption": "b", "hook": "b", "hashtags": [], "cta": ""}, "youtube_shorts": {"title": "b", "description": "b", "hashtags": [], "keywords": []}, "quality_audit": {"status": "passed", "warnings": []}},
            ],
        }), encoding="utf-8")

        def unexpected(*args, **kwargs):
            raise AssertionError("A reused stage was executed")

        report_path = run_pipeline(
            runs_dir=self.runs, source_video=source, transcript_path=transcript,
            clips_plan_path=plan, clips_dir=clips, final_dir=final, social_output=social,
            download_fn=unexpected, extract_audio_fn=unexpected, transcribe_fn=unexpected,
            save_transcript_fn=unexpected, select_fn=unexpected, render_fn=unexpected,
            subtitle_fn=unexpected, social_fn=unexpected,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["overall_status"], "passed")
        self.assertTrue(all(stage["status"] == "reused" for stage in report["stages"].values()))

    def test_run_directories_are_unique_and_previous_outputs_preserved(self):
        previous = self.runs / "fixed"
        previous.mkdir(parents=True)
        marker = previous / "marker.txt"
        marker.write_text("keep", encoding="utf-8")
        first = run_pipeline("https://youtu.be/example", runs_dir=self.runs, run_id="fixed", **self.make_stages())
        second = run_pipeline("https://youtu.be/example", runs_dir=self.runs, run_id="fixed", **self.make_stages())
        self.assertNotEqual(first.parent, second.parent)
        self.assertEqual(marker.read_text(encoding="utf-8"), "keep")
        self.assertTrue(first.parent.is_dir() and second.parent.is_dir())

    def test_resume_rejects_missing_clip_file(self):
        artifacts = self.make_resume_artifacts(3, rendered=[1, 2])
        with self.assertRaises(PipelineError) as raised:
            self.resume_with(artifacts)
        report = json.loads(raised.exception.report_path.read_text())
        self.assertIn("clip_03.mp4", report["artifact_validation"].get("rendered_clips", {}).get("missing_files", []))

    def test_resume_rejects_unexpected_clip_file(self):
        artifacts = self.make_resume_artifacts(3, rendered=[1, 2, 99])
        with self.assertRaises(PipelineError) as raised:
            self.resume_with(artifacts)
        report = json.loads(raised.exception.report_path.read_text())
        self.assertIn("clip_99.mp4", report["artifact_validation"].get("rendered_clips", {}).get("unexpected_files", []))

    def test_resume_rejects_stale_render_report_boundaries(self):
        artifacts = self.make_resume_artifacts(3)
        report_path = artifacts[3].parent / "clips_report.json"
        payload = json.loads(report_path.read_text())
        payload["clips"][0]["start"] = 100
        report_path.write_text(json.dumps(payload))
        with self.assertRaises(PipelineError):
            self.resume_with(artifacts)

    def test_resume_rejects_mismatched_source_video(self):
        artifacts = self.make_resume_artifacts(3, render_source="different.mp4")
        with self.assertRaises(PipelineError):
            self.resume_with(artifacts)

    def test_resume_rejects_transcript_path_mismatch(self):
        wrong_transcript = self.root / "other-transcript.json"
        wrong_transcript.write_text(json.dumps(self.transcript()), encoding="utf-8")
        artifacts = self.make_resume_artifacts(3, plan_transcript=wrong_transcript)
        with self.assertRaises(PipelineError):
            self.resume_with(artifacts)

    def test_resume_rejects_wrong_social_clip_count(self):
        payload = {"quality_status": "passed", "clips": []}
        artifacts = self.make_resume_artifacts(3, social_payload=payload)
        with self.assertRaises(PipelineError):
            self.resume_with(artifacts)

    def test_resume_rejects_missing_social_quality_status(self):
        payload = {"clips": []}
        artifacts = self.make_resume_artifacts(3, social_payload=payload)
        with self.assertRaises(PipelineError):
            self.resume_with(artifacts)

    def test_resume_rejects_missing_social_quality_audit(self):
        artifacts = self.make_resume_artifacts(3)
        payload = json.loads(artifacts[5].read_text())
        del payload["clips"][0]["quality_audit"]
        artifacts[5].write_text(json.dumps(payload))
        with self.assertRaises(PipelineError):
            self.resume_with(artifacts)

    def test_valid_incomplete_social_metadata_remains_incomplete(self):
        data = json.loads(self.make_resume_artifacts(3)[5].read_text())
        data["quality_status"] = "incomplete"
        data["clips"][0]["quality_audit"] = {"status": "incomplete", "warnings": ["low hashtags"]}
        report = json.loads(self.resume_with(self.make_resume_artifacts(3, social_payload=data)).read_text())
        self.assertEqual(report["overall_status"], "incomplete")
        self.assertEqual(report["stages"]["social_metadata"]["status"], "incomplete")

    def test_valid_passed_social_metadata_remains_passed(self):
        report = json.loads(self.resume_with(self.make_resume_artifacts(3)).read_text())
        self.assertEqual(report["overall_status"], "passed")
        self.assertEqual(report["stages"]["social_metadata"]["status"], "reused")


if __name__ == "__main__":
    unittest.main()
