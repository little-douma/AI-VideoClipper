import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from app.content_analyzer import (
    SILENT,
    SPEECH_LIGHT,
    SPEECH_RICH,
    _parse_visual_response,
    analyze_speech,
    build_content_context,
    extract_representative_frames,
    select_vision_model,
)


class ContentAnalyzerTests(unittest.TestCase):
    def test_speech_rich_requires_semantic_density(self):
        result = analyze_speech(
            "The driver explains how the vehicle turns left, avoids the barrier, and reaches the bridge safely.",
            18.0,
            30.0,
        )
        self.assertEqual(result["content_mode"], SPEECH_RICH)
        self.assertGreater(result["meaningful_word_count"], 8)

    def test_reaction_only_is_speech_light_or_silent(self):
        result = analyze_speech("Oh! Whoa! Oh!", 4.0, 30.0)
        self.assertIn(result["content_mode"], {SPEECH_LIGHT, SILENT})
        self.assertEqual(result["meaningful_word_count"], 0)

    def test_profanity_heavy_clip_is_not_speech_rich(self):
        result = analyze_speech("Oh shit fuck shit whoa", 5.0, 20.0)
        self.assertNotEqual(result["content_mode"], SPEECH_RICH)
        self.assertGreater(result["profanity_ratio"], 0.4)

    def test_silent_clip(self):
        result = analyze_speech("", 0.0, 30.0)
        self.assertEqual(result["content_mode"], SILENT)
        self.assertFalse(result["semantic_context"])

    def test_visual_model_selection_is_local_and_conservative(self):
        payload = {
            "models": [
                {"name": "qwen2.5:3b", "capabilities": ["completion"]},
                {"name": "qwen2.5vl:3b", "capabilities": ["completion", "vision"]},
            ]
        }
        self.assertEqual(select_vision_model(payload), "qwen2.5vl:3b")
        marker_payload = {"models": [{"name": "llava:7b"}]}
        self.assertEqual(select_vision_model(marker_payload), "llava:7b")
        self.assertIsNone(select_vision_model({"models": [{"name": "qwen2.5:3b"}]}))

    def test_detected_vision_model_is_used_for_frames(self):
        clip = {
            "clip_filename": "clip_01.mp4", "start": 10.0, "end": 30.0,
            "excerpt": "Oh! Whoa!", "speech_duration": 2.0,
            "source_context": "Verified Source", "speech_analysis": analyze_speech("Oh! Whoa!", 2.0, 20.0),
        }
        post = Mock()
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"response": json.dumps({
            "description": "A blue interface is visible",
            "observations": ["blue interface"], "confidence": 0.8,
        })}
        post.return_value = response

        def extractor(video, start, end, output_dir, count=3):
            frame = output_dir / "frame_01.jpg"
            frame.write_bytes(b"frame")
            self.assertEqual(start, 0.0)
            self.assertEqual(end, 20.0)
            return [frame]

        context = build_content_context(
            clip, final_dir=Path("."), ollama_url="http://localhost:11434/api/generate",
            vision_model="qwen2.5vl:3b", timeout=1.0, post=post, frame_extractor=extractor,
        )
        self.assertEqual(context["visual_context"], "A blue interface is visible")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "qwen2.5vl:3b")
        self.assertTrue(post.call_args.kwargs["json"]["images"])

    def test_incorrect_or_uncertain_visual_inference_is_rejected(self):
        raw = json.dumps({"description": "A person possibly wins a race", "observations": ["person"], "confidence": 0.9})
        self.assertIsNone(_parse_visual_response(raw))
        raw = json.dumps({"description": "A clearly visible blue interface", "observations": ["blue interface"], "confidence": 0.8})
        self.assertIsNotNone(_parse_visual_response(raw))

    def test_missing_visual_context_does_not_invent_facts(self):
        clip = {
            "clip_filename": "clip_01.mp4", "start": 0.0, "end": 30.0,
            "excerpt": "Oh! Whoa!", "speech_duration": 2.0,
            "source_context": "Verified Source", "speech_analysis": analyze_speech("Oh! Whoa!", 2.0, 30.0),
        }
        context = build_content_context(
            clip, final_dir=Path("."), ollama_url="http://localhost:11434/api/generate",
            vision_model=None, timeout=1.0, post=Mock(),
        )
        self.assertEqual(context["visual_context"], "")
        self.assertNotIn("event", context["visual_context"])

    def test_frame_extraction_uses_small_representative_sample(self):
        with tempfile.TemporaryDirectory() as temp:
            video = Path(temp) / "clip.mp4"
            video.write_bytes(b"video")
            run = Mock(return_value=Mock(returncode=0, stderr=""))
            frame_dir = Path(temp) / "frames"
            frame_dir.mkdir()
            (frame_dir / "frame_01.jpg").write_bytes(b"jpg")
            result = extract_representative_frames(video, 0.0, 30.0, frame_dir, count=3, ffmpeg="ffmpeg", run_command=run)
            command = run.call_args.args[0]
            self.assertEqual(result, [frame_dir / "frame_01.jpg"])
            self.assertIn("-frames:v", command)
            self.assertIn("3", command)


if __name__ == "__main__":
    unittest.main()
