import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import requests
from unittest.mock import patch

from app.moment_selector import (
    CHUNK_WINDOW_SECONDS,
    MomentSelectionError,
    TranscriptSegment,
    _chunk_segments,
    _evidence_score,
    _parse_visual_evidence,
    _visualize_and_rank,
    select_moments,
)


class MomentSelectorTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.transcript_path = self.root / "transcript.json"
        self.transcript = {
            "segments": [
                {"id": 10, "start": 0, "end": 10, "text": "The setup begins."},
                {"id": 11, "start": 10, "end": 20, "text": "Then the surprising reveal happens."},
                {"id": 12, "start": 20, "end": 40, "text": "Everyone reacts to the unexpected story."},
                {"id": 13, "start": 40, "end": 70, "text": "The complete reaction finally lands."},
            ]
        }
        self.transcript_path.write_text(json.dumps(self.transcript), encoding="utf-8")

    def tearDown(self):
        self.temp_dir.cleanup()

    def response(self, clips):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"response": json.dumps({"clips": clips})}
        return response

    def valid_clip(self, segment_ids=None):
        return {
            "segment_ids": segment_ids or [10, 11, 12],
            "suggested_hook": "The reveal nobody expected",
            "why_engaging": "The story builds context and ends with a strong reaction.",
            "engagement_score": 8,
        }

    def run_with(self, clips):
        return select_moments(
            self.transcript_path,
            self.root / "clips_plan.json",
            post=lambda *args, **kwargs: self.response(clips),
        )

    def test_valid_segment_ids_calculate_original_timestamps_and_excerpt(self):
        path = self.run_with([self.valid_clip()])
        saved = json.loads(path.read_text(encoding="utf-8"))
        clip = saved["clips"][0]
        self.assertEqual(clip["segment_ids"], [10, 11, 12])
        self.assertEqual(clip["start"], 0.0)
        self.assertEqual(clip["end"], 40.0)
        self.assertEqual(clip["duration"], 40.0)
        self.assertEqual(clip["original_transcript_excerpt"], "The setup begins. Then the surprising reveal happens. Everyone reacts to the unexpected story.")

    def test_rejects_invalid_segment_ids(self):
        with self.assertRaises(MomentSelectionError):
            self.run_with([self.valid_clip([10, 999])])

    def test_rejects_non_contiguous_segment_ids(self):
        with self.assertRaises(MomentSelectionError):
            self.run_with([self.valid_clip([10, 12])])

    def test_rejects_duration_below_fifteen_seconds(self):
        with self.assertRaises(MomentSelectionError):
            self.run_with([self.valid_clip([10])])

    def test_rejects_duration_above_sixty_seconds(self):
        with self.assertRaises(MomentSelectionError):
            self.run_with([self.valid_clip([10, 11, 12, 13])])

    def test_rejects_overlapping_clips(self):
        with self.assertRaises(MomentSelectionError):
            self.run_with([self.valid_clip([10, 11]), self.valid_clip([11, 12])])

    def test_handles_ollama_unavailable(self):
        def fail(*args, **kwargs):
            raise requests.ConnectionError("connection refused")

        with self.assertRaises(MomentSelectionError):
            select_moments(self.transcript_path, self.root / "out.json", post=fail)

    def test_rejects_invalid_model_response(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"response": "not valid json"}
        with self.assertRaises(MomentSelectionError):
            select_moments(
                self.transcript_path,
                self.root / "out.json",
                post=lambda *args, **kwargs: response,
            )

    def test_handles_code_fence_and_explanatory_text(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "response": "Here is the JSON:\n```json\n" + json.dumps({"clips": [self.valid_clip()]}) + "\n```"
        }
        path = select_moments(
            self.transcript_path,
            self.root / "out.json",
            post=lambda *args, **kwargs: response,
        )
        self.assertTrue(path.exists())

    def test_handles_trailing_comma_json_formatting(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "response": '{"clips": [{"segment_ids": [10, 11, 12], "suggested_hook": "Hook", "why_engaging": "Reason", "engagement_score": 8,},]}'
        }
        path = select_moments(
            self.transcript_path,
            self.root / "out.json",
            post=lambda *args, **kwargs: response,
        )
        self.assertTrue(path.exists())

    def test_logs_exact_candidate_rejection_reason(self):
        with self.assertLogs("app.moment_selector", level="WARNING") as logs:
            with self.assertRaises(MomentSelectionError):
                self.run_with([self.valid_clip([10, 999])])
        self.assertIn("invalid segment ID", "\n".join(logs.output))

    def test_rejects_model_timestamps_and_excerpt(self):
        candidate = self.valid_clip()
        candidate.update(start=0, end=40, original_transcript_excerpt="invented")
        with self.assertRaises(MomentSelectionError):
            self.run_with([candidate])

    def test_visual_evidence_parser_rejects_uncertain_inference(self):
        raw = json.dumps({
            "event_type": "collision",
            "visual_description": "The car possibly crashes",
            "evidence": ["car near another vehicle"],
            "visual_score": 9,
        })
        self.assertIsNone(_parse_visual_evidence(raw))

    def test_silent_gameplay_can_rank_from_visual_evidence(self):
        segments = [
            TranscriptSegment(1, 0, 20, "Oh!"),
            TranscriptSegment(2, 20, 40, ""),
            TranscriptSegment(3, 40, 60, "Whoa!"),
        ]
        candidates = [
            {"segment_ids": [1], "start": 0.0, "end": 20.0, "original_transcript_excerpt": "Oh!", "suggested_hook": "Oh!", "why_engaging": "reaction", "engagement_score": 8},
            {"segment_ids": [2], "start": 20.0, "end": 40.0, "original_transcript_excerpt": "", "suggested_hook": "Visible gameplay event", "why_engaging": "visual candidate", "engagement_score": 5},
            {"segment_ids": [3], "start": 40.0, "end": 60.0, "original_transcript_excerpt": "Whoa!", "suggested_hook": "Whoa!", "why_engaging": "reaction", "engagement_score": 8},
        ]
        visual = {
            "event_type": "collision", "visual_description": "A car visibly hits a barrier",
            "evidence": ["car against barrier"], "visual_score": 9,
        }
        with patch("app.moment_selector._request_visual_evidence", return_value=visual):
            ranked = _visualize_and_rank(
                candidates, segments, source=self.root / "source.mp4", vision_model="qwen2.5vl:3b",
                ollama_url="http://localhost:11434/api/generate", timeout=1.0, post=Mock(),
            )
        self.assertGreaterEqual(ranked[0]["engagement_score"], 7)
        self.assertIn("barrier", ranked[0]["why_engaging"])
        self.assertTrue(any(item["suggested_hook"] == "A car visibly hits a barrier" for item in ranked))

    def test_reaction_only_speech_does_not_boost_evidence_score(self):
        reaction = {"original_transcript_excerpt": "Oh! Whoa!", "engagement_score": 8}
        dialogue = {"original_transcript_excerpt": "The driver explains the route and avoids the bridge.", "engagement_score": 8}
        self.assertLess(_evidence_score(reaction, None), _evidence_score(dialogue, None))

    def test_near_identical_visual_events_are_deduplicated(self):
        candidates = [
            {"start": 0.0, "end": 20.0, "suggested_hook": "A", "why_engaging": "A", "engagement_score": 8, "original_transcript_excerpt": "A"},
            {"start": 30.0, "end": 50.0, "suggested_hook": "B", "why_engaging": "B", "engagement_score": 7, "original_transcript_excerpt": "B"},
        ]
        visual = {"event_type": "ordinary_driving", "visual_description": "A car travels on a road", "evidence": ["car on road"], "visual_score": 4}
        with patch("app.moment_selector._request_visual_evidence", return_value=visual):
            ranked = _visualize_and_rank(
                candidates, [], source=self.root / "source.mp4", vision_model="qwen2.5vl:3b",
                ollama_url="http://localhost:11434/api/generate", timeout=1.0, post=Mock(),
            )
        self.assertEqual(len(ranked), 1)

    def test_invalid_transcript_candidates_fall_through_to_visual_pipeline(self):
        source = self.root / "gameplay.mp4"
        source.touch()
        visual = {
            "event_type": "collision",
            "visual_description": "A car visibly collides with a barrier",
            "evidence": ["car and barrier contact"],
            "visual_score": 9,
        }
        with patch("app.moment_selector._locate_source_video", return_value=source), patch(
            "app.moment_selector._request_visual_evidence", return_value=visual
        ) as request_visual:
            path = select_moments(
                self.transcript_path,
                self.root / "visual_fallback.json",
                vision_model="qwen2.5vl:3b",
                post=lambda *args, **kwargs: self.response([self.valid_clip([10, 999])]),
            )
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(saved["clips"])
        self.assertTrue(request_visual.called)
        self.assertTrue(all(clip["engagement_score"] >= 7 for clip in saved["clips"]))

    def test_chunk_segments_keeps_short_transcripts_as_one_window(self):
        segments = [
            TranscriptSegment(0, 0.0, 10.0, "a"),
            TranscriptSegment(1, 10.0, 40.0, "b"),
        ]
        chunks = _chunk_segments(segments, window_seconds=600.0, overlap_seconds=30.0)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], segments)

    def test_chunk_segments_splits_long_transcripts_with_overlap(self):
        segments = [
            TranscriptSegment(index, float(index * 60), float(index * 60 + 60), f"seg {index}")
            for index in range(30)  # 30 minutes
        ]
        chunks = _chunk_segments(segments, window_seconds=600.0, overlap_seconds=30.0)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertLessEqual(chunks[0][-1].end - chunks[0][0].start, 600.0 + 60.0)
        # Adjacent chunks should overlap in time.
        self.assertLess(chunks[1][0].start, chunks[0][-1].end)

    def test_long_transcript_queries_ollama_per_chunk(self):
        segments = []
        for index in range(40):
            start = float(index * 60)
            segments.append({"id": index, "start": start, "end": start + 60.0, "text": f"Story beat {index} continues."})
        long_path = self.root / "long_transcript.json"
        long_path.write_text(json.dumps({"segments": segments}), encoding="utf-8")

        calls: list[str] = []

        def post(url, **kwargs):
            prompt = kwargs["json"]["prompt"]
            calls.append(prompt)
            # Return one valid contiguous 3-segment clip from IDs mentioned near the end of the chunk prompt.
            ids = [int(match) for match in __import__("re").findall(r"\[(\d+)\]", prompt)]
            clip_ids = ids[1:4] if len(ids) >= 4 else ids[:3]
            if len(clip_ids) < 2:
                clip_ids = ids[:2]
            # Ensure duration 15-60: our segments are 60s each so need exactly 1 segment... wait 60s is OK max.
            # Single 60s segment is valid; use one id.
            chosen = [clip_ids[0]] if clip_ids else [ids[0]]
            # Prefer two consecutive if available for richer excerpt, but 2*60=120 > 60 — use one.
            return self.response([{
                "segment_ids": chosen,
                "suggested_hook": f"Hook {chosen[0]}",
                "why_engaging": f"Strong beat at segment {chosen[0]}.",
                "engagement_score": 8,
            }])

        path = select_moments(long_path, self.root / "long_plan.json", post=post)
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(calls), 3)
        self.assertLessEqual(len(saved["clips"]), 5)
        self.assertGreaterEqual(saved["selection"]["chunk_count"], 3)
        self.assertEqual(saved["selection"]["chunk_window_seconds"], CHUNK_WINDOW_SECONDS)
        self.assertTrue(saved["clips"])


if __name__ == "__main__":
    unittest.main()
