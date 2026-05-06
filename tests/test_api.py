import unittest

from fastapi.testclient import TestClient

from rstt.core.config import WEB_DEFAULT_OVERRIDES, merged_defaults
from rstt.core.segmentation import SpeechSegmenter
from rstt.core.text import (
    apply_rewrite_rules,
    finalize_output_text,
    normalize_output_text,
    parse_rewrite_rules,
    trim_history,
)
from rstt.core.whisper import build_compute_fallbacks
from rstt.web.api import DEFAULTS, app, merge_config


class RewriteRuleTests(unittest.TestCase):
    def test_parse_rewrite_rules_supports_arrow_and_equals(self):
        rules = parse_rewrite_rules("foo -> bar\nabc=xyz\n# ignore")
        self.assertEqual(rules, [("foo", "bar"), ("abc", "xyz")])

    def test_apply_rewrite_rules(self):
        text = apply_rewrite_rules("foo abc", [("foo", "bar"), ("abc", "xyz")])
        self.assertEqual(text, "bar xyz")

    def test_normalize_output_text(self):
        text = normalize_output_text("hello world", ensure_uppercase=True, ensure_period=True)
        self.assertEqual(text, "Hello world.")

    def test_finalize_output_text(self):
        final = finalize_output_text(
            "hello world",
            rewrite_rules=[("hello", "goodbye")],
            ensure_uppercase=True,
            ensure_period=True,
        )
        self.assertEqual(final, "Goodbye world.")

    def test_trim_history(self):
        self.assertEqual(trim_history(["a", "b", "c"], 2), ["a", "b"])


class ConfigTests(unittest.TestCase):
    def test_defaults_include_builtin_model(self):
        self.assertTrue(DEFAULTS["model"])

    def test_shared_defaults_allow_web_override(self):
        defaults = merged_defaults(WEB_DEFAULT_OVERRIDES)
        self.assertEqual(defaults["model"], DEFAULTS["model"])

    def test_build_compute_fallbacks_cuda(self):
        self.assertEqual(build_compute_fallbacks("cuda", "auto"), ["float16", "int8_float16", "int8", "default"])

    def test_merge_config_preserves_session_defaults(self):
        one = merge_config({"model": "a", "mode": "manual", "history_limit": 99})
        two = merge_config({"model": "b"})
        self.assertEqual(one["mode"], "manual")
        self.assertEqual(one["history_limit"], 99)
        self.assertEqual(two["mode"], "auto")
        self.assertEqual(two["history_limit"], DEFAULTS["history_limit"])


class SegmenterTests(unittest.TestCase):
    def test_short_pause_does_not_finalize(self):
        segmenter = SpeechSegmenter(post_speech_silence_duration=1.0, speech_hold_duration=0.5)
        voice_chunk = (2000).to_bytes(2, "little", signed=True) * 320
        silence_chunk = (0).to_bytes(2, "little", signed=True) * 320
        segmenter.process_chunk(voice_chunk, mic_gain=1.0)
        finalized = []
        for _ in range(20):
            finalized.extend(segmenter.process_chunk(silence_chunk, mic_gain=1.0))
        self.assertEqual(finalized, [])

    def test_long_pause_finalizes(self):
        segmenter = SpeechSegmenter(post_speech_silence_duration=0.8, speech_hold_duration=0.25)
        voice_chunk = (2000).to_bytes(2, "little", signed=True) * 320
        silence_chunk = (0).to_bytes(2, "little", signed=True) * 320
        segmenter.process_chunk(voice_chunk, mic_gain=1.0)
        finalized = []
        for _ in range(70):
            finalized.extend(segmenter.process_chunk(silence_chunk, mic_gain=1.0))
        self.assertTrue(finalized)


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_defaults_endpoint(self):
        response = self.client.get("/api/defaults")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["mode"], "auto")
        self.assertTrue(payload["model"])
        self.assertIn("manual_partial_enabled", payload)

    def test_health_endpoint_shape(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("ffmpeg", payload)
        self.assertIn("index", payload)

    def test_index_route_exists(self):
        response = self.client.get("/")
        self.assertIn(response.status_code, {200, 500})


if __name__ == "__main__":
    unittest.main()
