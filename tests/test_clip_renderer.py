import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from app.clip_renderer import RenderError, _render_one, locate_source_video, validate_clip_plan


class ClipRendererTests(unittest.TestCase):
    def test_validates_clip_timestamps(self):
        clips = validate_clip_plan([{"start": 10, "end": 30}], 60)
        self.assertEqual(clips[0]["duration"], 20)

    def test_rejects_duration_below_minimum(self):
        with self.assertRaises(RenderError):
            validate_clip_plan([{"start": 10, "end": 24.9}], 60)

    def test_rejects_duration_above_maximum(self):
        with self.assertRaises(RenderError):
            validate_clip_plan([{"start": 0, "end": 60.1}], 70)

    def test_rejects_overlapping_clips(self):
        with self.assertRaises(RenderError):
            validate_clip_plan([{"start": 0, "end": 20}, {"start": 19, "end": 40}], 60)

    def test_rejects_clip_beyond_source(self):
        with self.assertRaises(RenderError):
            validate_clip_plan([{"start": 50, "end": 70}], 60)

    def test_missing_source_video(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                locate_source_video(Path(directory))

    def test_ffmpeg_failure_is_reported(self):
        completed = Mock(returncode=1, stderr="synthetic ffmpeg failure")
        with self.assertRaisesRegex(RenderError, "synthetic ffmpeg failure"):
            _render_one(
                Path("source.mp4"),
                {"index": 1, "start": 0, "end": 20, "duration": 20},
                Path("output.mp4"),
                shutil.which("ffmpeg") or "ffmpeg",
                run_command=lambda *args, **kwargs: completed,
            )


if __name__ == "__main__":
    unittest.main()
