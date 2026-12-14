import unittest

from inventory_speech.script_metrics import (
    failure_type,
    loop_evidence,
    periodic_mass_v2,
    target_script_share,
)


class ScriptMetricsTests(unittest.TestCase):
    def test_target_script_and_assamese_block(self):
        self.assertEqual(target_script_share("ಕನ್ನಡ", "kannada"), 1.0)
        self.assertEqual(target_script_share("romized kannada", "kannada"), 0.0)
        self.assertEqual(target_script_share("অসমীয়া", "assamese"), 1.0)
        self.assertEqual(target_script_share("हिंदी", "hindi"), 1.0)

    def test_unknown_language_mapping_is_not_inferred(self):
        with self.assertRaises(KeyError):
            target_script_share("Latin text", "nonexistent")

    def test_repetition_loop(self):
        evidence = loop_evidence("one two three four " * 50, ref_chars=10)
        self.assertTrue(evidence["compression_supported"])
        self.assertTrue(evidence["loop_suspect"])
        self.assertGreaterEqual(evidence["repeat4_coverage"], 0.5)

    def test_short_repetition_is_not_resolved_into_a_loop_claim(self):
        evidence = loop_evidence("__loop__ " * 2, ref_chars=2)
        self.assertFalse(evidence["compression_supported"])
        self.assertIsNone(evidence["repetition_score"])
        self.assertFalse(evidence["loop_suspect"])

    def test_display_priority_preserves_underlying_flag(self):
        self.assertEqual(failure_type(True, True, 2.0), "wrong_script")

    def test_v2_ignores_two_natural_repeats_in_short_text(self):
        # mass without the count guard would be 16/len; one doubled 8-gram is not a loop.
        text = "அது எனக்குப் புரியவில்லை, அது நியாயமானதாக இல்லை."
        mass, count = periodic_mass_v2(text)
        self.assertLess(count, 4)
        self.assertEqual(mass, 0.0)

    def test_v2_keeps_a_high_count_loop(self):
        mass, count = periodic_mass_v2("ಇರಿ" * 200)
        self.assertGreaterEqual(count, 4)
        self.assertGreaterEqual(mass, 0.5)


if __name__ == "__main__":
    unittest.main()
