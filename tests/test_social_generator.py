import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from app.social_generator import (
    SocialGenerationError,
    _contains_profanity,
    _text_field,
    _validate_cta,
    _validate_grounded_text,
    _validate_grounded_keywords,
    _validate_hashtags,
    _deterministic_hashtags,
    _deterministic_hook,
    _find_source_context,
    _keyword_context,
    audit_clip_metadata,
    extract_grounding_terms,
    generate_social_content,
)


class SocialGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.final_dir = self.root / "final"
        self.final_dir.mkdir()
        self.downloads_dir = self.root / "downloads"
        self.downloads_dir.mkdir()
        # Social hashtag grounding requires exactly one verified source filename.
        (
            self.downloads_dir
            / "Grand Theft Auto VI Xbox Series X Gameplay Random Action [testid].mp4"
        ).touch()
        self.plan_path = self.root / "clips_plan.json"
        self.transcript_path = self.root / "transcript.json"
        clips = []
        segments = []
        for index in range(3):
            text = ["Funny reaction", "Unexpected reaction escape", "Strong reaction"][index]
            clips.append({
                "segment_ids": [index],
                "start": index * 20,
                "end": index * 20 + 20,
                "suggested_hook": text,
                "why_engaging": "The moment is self-contained.",
                "source_context": "Grand Theft Auto VI Xbox Series X Gameplay Random Action",
            })
            segments.append({"id": index, "start": index * 20, "end": index * 20 + 20, "text": text})
            (self.final_dir / f"clip_{index + 1:02d}.mp4").touch()
        self.plan_path.write_text(json.dumps({"clips": clips}), encoding="utf-8")
        self.transcript_path.write_text(json.dumps({"segments": segments}), encoding="utf-8")
        self._downloads_patch = patch("app.social_generator.DOWNLOADS_DIR", self.downloads_dir)
        self._downloads_patch.start()

    def tearDown(self):
        self._downloads_patch.stop()
        self.temp_dir.cleanup()

    def metadata(self, index):
        word = ["Funny", "Unexpected", "Strong"][index]
        return {
            "instagram": {
                "caption": f"{word} reaction moment.",
                "hook": f"{word} reaction moment",
                "hashtags": ["#reels", "#grandtheftauto", "#theftautovi", "#randomaction", "#xboxseriesx", "#seriesxgameplay", "#gameplay", f"#{word.lower()}reaction"],
                "cta": "What would you do?",
            },
            "youtube_shorts": {
                "title": f"{word} reaction moment",
                "description": f"{word} reaction caught in this moment.",
                "hashtags": ["#shorts", "#grandtheftauto", "#randomaction", "#gameplay"],
                "keywords": ["reaction clip", "random action", f"{word.lower()} reaction"],
            },
        }

    def response(self, payload):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"response": json.dumps(payload)}
        return response

    def execute_generation(self, responses, output_name="out.json"):
        iterator = iter(responses)
        # Keep unit tests offline: a locally installed vision model would otherwise
        # consume mock Ollama responses during content-context analysis.
        with patch("app.social_generator._discover_vision_model", return_value=None):
            return generate_social_content(
                self.plan_path,
                self.transcript_path,
                self.root / output_name,
                self.final_dir,
                post=lambda *args, **kwargs: next(iterator),
            )

    def test_deterministic_grounding_extraction(self):
        terms = extract_grounding_terms("Funny reaction! Unexpected escape.")
        self.assertEqual(terms, ["funny", "reaction", "unexpected", "escape"])
        self.assertTrue(all(term in "funny reaction unexpected escape" for term in terms))

    def test_explicit_source_context_does_not_use_global_download(self):
        old_downloads = self.root / "old_downloads"
        old_downloads.mkdir()
        old_source = old_downloads / "Old Video [old].mp4"
        current_source = self.root / "Current Video [current].mp4"
        old_source.touch()
        current_source.touch()
        with patch("app.social_generator.DOWNLOADS_DIR", old_downloads):
            self.assertIn("Old Video", _find_source_context())
            self.assertIn("Current Video", _find_source_context(current_source))
            self.assertNotIn("Old Video", _find_source_context(current_source))

    def test_model_grounding_terms_are_not_accepted_or_needed(self):
        payload = self.metadata(0)
        payload["grounding_terms"] = ["invented", "conflict", "shock"]
        path = self.execute_generation([self.response(payload), self.response(self.metadata(1)), self.response(self.metadata(2))])
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotIn("invented", saved["clips"][0]["grounding_terms"])
        self.assertEqual(saved["clips"][0]["grounding_terms"], ["funny", "reaction"])
        self.assertEqual(saved["clips"][0]["field_sources"]["grounding_terms"], "deterministic")

    def test_generates_schema_for_all_three_clips(self):
        path = self.execute_generation([self.response(self.metadata(index)) for index in range(3)])
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(saved["clips"]), 3)
        self.assertEqual(saved["clips"][0]["clip_filename"], "clip_01.mp4")
        for clip in saved["clips"]:
            self.assertEqual(clip["field_sources"]["grounding_terms"], "deterministic")
            self.assertEqual(set(clip["field_sources"]["instagram"]), {"caption", "hook", "hashtags", "cta"})
            self.assertEqual(set(clip["field_sources"]["youtube_shorts"]), {"title", "description", "hashtags", "keywords"})
            self.assertTrue(all(source == "ollama" for section in clip["field_sources"].values() if isinstance(section, dict) for source in section.values()))
            self.assertEqual(clip["quality_audit"]["status"], "passed")

    def test_rejects_hashtag_counts_7_and_16(self):
        with self.assertRaises(SocialGenerationError):
            _validate_hashtags([f"#tag{index}" for index in range(7)], "instagram.hashtags", 8, 15)
        with self.assertRaises(SocialGenerationError):
            _validate_hashtags([f"#tag{index}" for index in range(16)], "instagram.hashtags", 8, 15)

    def test_accepts_hashtag_counts_8_and_15(self):
        for count in (8, 15):
            tags = [f"#topic{index}" for index in range(count)]
            self.assertEqual(_validate_hashtags(tags, "instagram.hashtags", 8, 15), tags)

    def test_rejects_placeholder_hashtags(self):
        for placeholder in ("#tag", "#tag1", "#excited"):
            with self.assertRaises(SocialGenerationError):
                _validate_hashtags([placeholder] + [f"#topic{index}" for index in range(7)], "instagram.hashtags", 8, 15)

    def test_shared_profanity_detection_covers_metadata_text(self):
        for value in ("shit", "fucking moment", "motherfucker", "That was shitty"):
            self.assertTrue(_contains_profanity(value))
            with self.assertRaises(SocialGenerationError):
                _text_field(value, "field")

    def test_rejects_embedded_hashtags_in_all_text_fields(self):
        for field in ("#reels", "A moment #shorts", "watch this #clip"):
            with self.assertRaises(SocialGenerationError):
                _text_field(field, "field")
        with self.assertRaises(SocialGenerationError):
            _validate_cta("Watch this #reels")

    def test_rejects_unsupported_events_and_ungrounded_keywords(self):
        with self.assertRaises(SocialGenerationError):
            _text_field("Emergency situation", "youtube_shorts.title")
        clip = {
            "excerpt": "I don't have a vehicle.",
            "suggested_hook": "vehicle",
            "why_engaging": "A reaction moment.",
            "grounding_terms": ["vehicle"],
        }
        with self.assertRaises(SocialGenerationError):
            _validate_grounded_keywords(["emergency", "vehicleless", "reaction"], clip)
        with self.assertRaises(SocialGenerationError):
            _validate_grounded_text("I have a bike", "instagram.caption", clip)

    def test_empty_cta_is_allowed_when_no_relevant_cta_exists(self):
        self.assertEqual(_validate_cta("", allow_empty=True), "")

    def test_unsafe_deterministic_fallback_is_rejected(self):
        clip = {
            "excerpt": "Oh, shit! Fuck!",
            "suggested_hook": "",
            "why_engaging": "",
            "grounding_terms": ["shit", "fuck"],
        }
        from app.social_generator import _deterministic_hook
        self.assertEqual(_deterministic_hook(clip), "This moment")

    def test_exact_gaming_keyword_fallback_failure_is_fixed(self):
        clip = {
            "excerpt": "Whoa!",
            "suggested_hook": "Whoa!",
            "why_engaging": "",
            "clip_filename": "clip_01.mp4",
            "grounding_terms": ["whoa"],
            "source_context": "Grand Theft Auto VI Xbox Series X Gameplay Random Action",
        }
        from app.social_generator import _fallback_value
        keywords = _fallback_value("keywords", clip)
        self.assertNotIn("gaming", keywords)
        self.assertNotIn("gameplay", keywords)
        self.assertEqual(_validate_grounded_keywords(keywords, clip, allow_safe_fallback=True), keywords)

    def test_ungrounded_gaming_keyword_uses_fallback_without_repairs(self):
        invalid = self.metadata(0)
        invalid["youtube_shorts"]["keywords"] = ["gaming", "gaming clip", "gaming reaction"]
        path = self.execute_generation(
            [self.response(invalid), self.response(self.metadata(1)), self.response(self.metadata(2))],
            "gaming-keyword-fallback.json",
        )
        saved = json.loads(path.read_text(encoding="utf-8"))
        keywords = saved["clips"][0]["youtube_shorts"]["keywords"]
        self.assertEqual(saved["clips"][0]["field_sources"]["youtube_shorts"]["keywords"], "fallback")
        self.assertNotIn("gaming", keywords)

    def test_insufficient_vocabulary_uses_safe_generic_keywords(self):
        clip = {
            "excerpt": "Oh!",
            "suggested_hook": "",
            "why_engaging": "",
            "clip_filename": "clip_01.mp4",
            "grounding_terms": [],
        }
        from app.social_generator import _fallback_value
        keywords = _fallback_value("keywords", clip)
        self.assertEqual(keywords, [])
        self.assertEqual(_validate_grounded_keywords(keywords, clip, allow_safe_fallback=True), keywords)

    def test_rejects_duplicate_and_malformed_hashtags(self):
        with self.assertRaises(SocialGenerationError):
            _validate_hashtags(["#same", "#same", *[f"#tag{index}" for index in range(6)]], "instagram.hashtags", 8, 15)
        with self.assertRaises(SocialGenerationError):
            _validate_hashtags(["#good", "bad", *[f"#tag{index}" for index in range(6)]], "instagram.hashtags", 8, 15)

    def test_repairs_hashtags_without_validating_unrelated_fields(self):
        invalid = self.metadata(0)
        invalid["instagram"]["hashtags"] = ["#bad"] * 7
        repair = {"value": ["#reels", "#grandtheftauto", "#theftautovi", "#randomaction", "#xboxseriesx", "#seriesxgameplay", "#gameplay", "#funnyreaction"]}
        path = self.execute_generation([self.response(invalid), self.response(repair), self.response(self.metadata(1)), self.response(self.metadata(2))], "hashtag-repair.json")
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["clips"][0]["instagram"]["hashtags"], repair["value"])
        self.assertEqual(saved["clips"][0]["field_sources"]["instagram"]["hashtags"], "repair")

    def test_falls_back_to_grounded_hook_after_unsupported_hook(self):
        invalid = self.metadata(0)
        invalid["instagram"]["hook"] = "Conflict ensues"
        repair = {"value": "Shock and urgency"}
        path = self.execute_generation([self.response(invalid), self.response(repair), self.response(repair), self.response(self.metadata(1)), self.response(self.metadata(2))], "hook-fallback.json")
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["clips"][0]["instagram"]["hook"], "Funny reaction")

    def test_falls_back_to_hashtags_after_two_failed_repairs(self):
        invalid = self.metadata(0)
        invalid["instagram"]["hashtags"] = ["#bad"] * 7
        bad_repair = {"value": ["#bad"] * 7}
        path = self.execute_generation([self.response(invalid), self.response(bad_repair), self.response(bad_repair), self.response(self.metadata(1)), self.response(self.metadata(2))], "hashtag-fallback.json")
        saved = json.loads(path.read_text(encoding="utf-8"))
        hashtags = saved["clips"][0]["instagram"]["hashtags"]
        self.assertGreaterEqual(len(hashtags), 1)
        self.assertEqual(len(hashtags), len(set(hashtags)))
        self.assertTrue(all(tag.startswith("#") for tag in hashtags))

    def test_clip_two_youtube_fallback_retains_shorts_without_repair_calls(self):
        clip_two = self.metadata(1)
        clip_two["youtube_shorts"]["hashtags"] = ["#reaction", "#unexpectedreaction", "#escape"]
        responses = [self.response(self.metadata(0)), self.response(clip_two), self.response(self.metadata(2))]
        path = self.execute_generation(responses, "clip-two-shorts-fallback.json")
        saved = json.loads(path.read_text(encoding="utf-8"))
        youtube = saved["clips"][1]
        self.assertIn("#shorts", youtube["youtube_shorts"]["hashtags"])
        self.assertEqual(youtube["field_sources"]["youtube_shorts"]["hashtags"], "fallback")
        self.assertEqual(len(youtube["youtube_shorts"]["hashtags"]), len(set(youtube["youtube_shorts"]["hashtags"])))

    def test_deterministic_fallbacks_always_include_platform_tags(self):
        clip = {
            "excerpt": "Funny reaction escape.",
            "suggested_hook": "Funny reaction",
            "why_engaging": "A gameplay moment.",
            "grounding_terms": ["funny", "reaction", "escape"],
            "source_context": "Grand Theft Auto VI Xbox Series X Gameplay Random Action",
        }
        self.assertIn("#reels", _deterministic_hashtags(clip, "instagram"))
        self.assertIn("#shorts", _deterministic_hashtags(clip, "youtube"))

    def test_fallbacks_do_not_use_hardcoded_gameplay_vocabulary(self):
        clip = {
            "excerpt": "Whoa!",
            "suggested_hook": "Whoa!",
            "why_engaging": "",
            "clip_filename": "clip_01.mp4",
            "grounding_terms": ["whoa"],
            "source_context": "Grand Theft Auto VI Xbox Series X Gameplay Random Action",
        }
        from app.social_generator import _fallback_value
        self.assertNotIn("Raw gameplay reaction.", _fallback_value("caption", clip))
        instagram = _deterministic_hashtags(clip, "instagram")
        youtube = _deterministic_hashtags(clip, "youtube")
        self.assertIn("#reels", instagram)
        self.assertIn("#shorts", youtube)
        self.assertNotIn("#gaming", instagram + youtube)

    def test_rejects_weak_standalone_hashtags_and_keywords(self):
        for tag in ("#dont", "#lets", "#son", "#god"):
            with self.assertRaises(SocialGenerationError):
                _validate_hashtags([tag, "#reels"], "instagram.hashtags", 1, 15, context_keywords={tag[1:]}, platform="instagram")
        clip = {
            "excerpt": "I don't have a vehicle.",
            "suggested_hook": "vehicle",
            "why_engaging": "",
            "clip_filename": "clip_01.mp4",
            "grounding_terms": ["vehicle"],
        }
        with self.assertRaises(SocialGenerationError):
            _validate_grounded_keywords(["dont"], clip)

    def test_rejects_unrelated_cta_and_redaction_placeholder(self):
        with self.assertRaises(SocialGenerationError):
            _validate_cta("Need Help? Contact Us Now!")
        with self.assertRaises(SocialGenerationError):
            _text_field("[REDACTED] reaction", "instagram.caption")

    def test_rejects_fabricated_hashtag_suffix_and_cross_clip_context(self):
        clip = {
            "excerpt": "I don't have a vehicle.",
            "suggested_hook": "vehicle",
            "source_context": "Grand Theft Auto VI Xbox Series X Gameplay [otherid]",
            "grounding_terms": ["vehicle"],
        }
        context = _keyword_context(clip)
        self.assertNotIn("gameplayotherid", context)
        with self.assertRaises(SocialGenerationError):
            _validate_hashtags(["#shorts", "#gameplaybvocjcp9eee", "#vehicle"], "youtube.hashtags", 1, 5, context_keywords=context, platform="youtube")

    def test_quality_audit_reports_empty_keywords_and_weak_title(self):
        clip = {
            "excerpt": "Whoa!",
            "suggested_hook": "Whoa!",
            "source_context": "Grand Theft Auto VI Xbox Series X Gameplay Random Action",
            "grounding_terms": ["whoa"],
        }
        metadata = {
            "instagram": {"hook": "Whoa!", "caption": "Whoa!", "cta": "", "hashtags": ["#reels"]},
            "youtube_shorts": {"title": "Whoa", "description": "Whoa!", "hashtags": ["#shorts"], "keywords": []},
        }
        audit = audit_clip_metadata(metadata, clip)
        self.assertEqual(audit["status"], "incomplete")
        self.assertFalse(audit["checks"]["keyword_quality"])
        self.assertFalse(audit["checks"]["relevance"])

    def test_platform_tags_are_inserted_after_repairs(self):
        invalid = self.metadata(0)
        invalid["instagram"]["hashtags"] = ["#gaming"] * 8
        invalid["youtube_shorts"]["hashtags"] = ["#gaming"] * 3
        instagram_repair = {"value": ["#funny", "#grandtheftauto", "#theftautovi", "#randomaction", "#xboxseriesx", "#seriesxgameplay", "#gameplay"]}
        youtube_repair = {"value": ["#funny", "#grandtheftauto"]}
        path = self.execute_generation(
            [
                self.response(invalid),
                self.response(instagram_repair),
                self.response(youtube_repair),
                self.response(self.metadata(1)),
                self.response(self.metadata(2)),
            ],
            "platform-tag-repair.json",
        )
        saved = json.loads(path.read_text(encoding="utf-8"))
        clip = saved["clips"][0]
        self.assertIn("#reels", clip["instagram"]["hashtags"])
        self.assertIn("#shorts", clip["youtube_shorts"]["hashtags"])
        self.assertEqual(clip["field_sources"]["instagram"]["hashtags"], "repair")
        self.assertEqual(clip["field_sources"]["youtube_shorts"]["hashtags"], "repair")

    def test_rejects_offensive_unrelated_and_cross_platform_hashtags(self):
        with self.assertRaises(SocialGenerationError):
            from app.social_generator import _validate_hashtags
            _validate_hashtags(["#shit", "#reels", "#gaming", "#gameplay", "#reaction", "#shortvideo", "#clip", "#gamingclip"], "instagram.hashtags", 8, 15, context_keywords={"reaction"}, platform="instagram")
        with self.assertRaises(SocialGenerationError):
            from app.social_generator import _validate_hashtags
            _validate_hashtags(["#unrelated", "#reels", "#gaming", "#gameplay", "#reaction", "#shortvideo", "#clip", "#gamingclip"], "instagram.hashtags", 8, 15, context_keywords={"reaction"}, platform="instagram")
        with self.assertRaises(SocialGenerationError):
            from app.social_generator import _validate_hashtags
            _validate_hashtags(["#gaming", "#gameplay", "#reels"], "youtube.hashtags", 3, 8, context_keywords={"reaction"}, platform="youtube")

    def test_rejects_cta_with_embedded_hashtag(self):
        invalid = self.metadata(0)
        invalid["instagram"]["cta"] = "Share this #reaction"
        repair = {"value": "What would you do?"}
        path = self.execute_generation([self.response(invalid), self.response(repair), self.response(self.metadata(1)), self.response(self.metadata(2))], "cta-repair.json")
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotIn("#", saved["clips"][0]["instagram"]["cta"])
        self.assertEqual(saved["clips"][0]["field_sources"]["instagram"]["cta"], "repair")

    def test_retries_malformed_full_response(self):
        malformed = Mock()
        malformed.raise_for_status.return_value = None
        malformed.json.return_value = {"response": "not json"}
        path = self.execute_generation([malformed, self.response(self.metadata(0)), self.response(self.metadata(1)), self.response(self.metadata(2))], "full-retry.json")
        self.assertTrue(path.exists())

    def test_rewrites_repeated_captions_and_titles_across_clips(self):
        payloads = []
        for index in range(3):
            payload = self.metadata(index)
            payload["instagram"]["caption"] = "reaction moment"
            payload["youtube_shorts"]["title"] = "reaction moment"
            payloads.append(self.response(payload))
        path = self.execute_generation(payloads, "repeated.json")
        saved = json.loads(path.read_text(encoding="utf-8"))
        captions = [clip["instagram"]["caption"].casefold() for clip in saved["clips"]]
        titles = [clip["youtube_shorts"]["title"].casefold() for clip in saved["clips"]]
        self.assertEqual(len(set(captions)), len(captions))
        self.assertEqual(len(set(titles)), len(titles))

    def test_profanity_heavy_fallbacks_are_distinct_and_sanitized(self):
        clips = [
            {"excerpt": "Oh! Oh, shit! Oh! Whoa!", "grounding_terms": ["whoa"], "source_context": "Source"},
            {"excerpt": "Oh, shit! Oh, shit! Motherfucker! Fucking son! Oh, my God!", "grounding_terms": ["god"], "source_context": "Source"},
        ]
        hooks = [_deterministic_hook(clip) for clip in clips]
        self.assertEqual(len(set(hooks)), 2)
        self.assertTrue(all(not _contains_profanity(hook) for hook in hooks))

    def test_handles_ollama_failure(self):
        def fail(*args, **kwargs):
            raise requests.ConnectionError("connection refused")

        with self.assertRaises(SocialGenerationError):
            generate_social_content(self.plan_path, self.transcript_path, self.root / "out.json", self.final_dir, post=fail)


if __name__ == "__main__":
    unittest.main()
