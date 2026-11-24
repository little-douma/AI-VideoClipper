import shutil
import unittest
from pathlib import Path
from unittest.mock import Mock

from app.subtitle_generator import (
    SubtitleError,
    WordTiming,
    _render_subtitled,
    align_words_to_clip,
    build_ass,
    wrap_words,
)


class SubtitleGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.words = [
            WordTiming("before", 8.0, 10.0),
            WordTiming("inside", 10.0, 11.0),
            WordTiming("after", 20.0, 22.0),
        ]

    def test_aligns_and_clips_word_boundaries(self):
        aligned = align_words_to_clip(self.words, 10.0, 20.0)
        self.assertEqual(aligned, [WordTiming("inside", 0.0, 1.0)])

    def test_clips_word_crossing_video_boundary(self):
        aligned = align_words_to_clip([WordTiming("crossing", 9.5, 10.5)], 10.0, 20.0)
        self.assertEqual(aligned, [WordTiming("crossing", 0.0, 0.5)])

    def test_wraps_to_at_most_two_lines(self):
        words = [WordTiming(str(index), index, index + 0.5) for index in range(8)]
        lines = wrap_words(words, max_chars=5)
        self.assertLessEqual(len(lines), 2)

    def test_builds_karaoke_ass_with_style_and_events(self):
        script = build_ass([WordTiming("hello", 0, 1), WordTiming("world", 1, 2)], 3)
        self.assertIn("SecondaryColour", script)
        self.assertIn("&H0000FFFF", script)
        self.assertIn("{\\kf100}", script)
        self.assertIn("Dialogue:", script)

    def test_rendering_failure_is_reported(self):
        completed = Mock(returncode=1, stderr="synthetic subtitle failure")
        with self.assertRaisesRegex(SubtitleError, "synthetic subtitle failure"):
            _render_subtitled(
                Path("clip.mp4"),
                Path("overlays"),
                [{"filename": "overlay.png", "start": 0.0, "end": 1.0}],
                Path("output.mp4"),
                shutil.which("ffmpeg") or "ffmpeg",
                3.0,
                run_command=lambda *args, **kwargs: completed,
            )


if __name__ == "__main__":
    unittest.main()
