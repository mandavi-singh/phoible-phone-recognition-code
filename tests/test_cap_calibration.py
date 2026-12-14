import unittest

from inventory_speech.cap_calibration import (
    MAX_NEW_TOKENS_LIMIT,
    calibration_record,
    duration_scaled_cap,
    language_cap,
    percentile_nearest_rank,
    reference_token_count,
)


class DurationScaledCapTests(unittest.TestCase):
    def test_cap_scales_with_clip_duration(self):
        # 11 tokens/s at 10 s -> ceil(1.5 * (110 + 1)) = 167.
        self.assertEqual(duration_scaled_cap(11.0, 10.0), 167)

    def test_short_clip_gets_short_cap(self):
        self.assertEqual(duration_scaled_cap(11.0, 5.0), 84)

    def test_hard_cap_still_applies(self):
        self.assertEqual(duration_scaled_cap(11.0, 30.0, hard_cap=440), 440)

    def test_floor_applies(self):
        self.assertEqual(duration_scaled_cap(0.1, 5.0, floor=10), 10)

    def test_missing_inputs_return_none(self):
        self.assertIsNone(duration_scaled_cap(None, 10.0))
        self.assertIsNone(duration_scaled_cap(11.0, None))


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": list(range(len(text)))}


class CapCalibrationTests(unittest.TestCase):
    def test_cap_reserves_eos_slot(self):
        # 100 identical 4-token references: ceil(1.5 * (4 + 1)) = 8, floored to 10.
        self.assertEqual(language_cap([4] * 100), 10)

    def test_cap_applies_margin_above_reference_plus_eos(self):
        self.assertEqual(language_cap([99] * 100, floor=1), 150)

    def test_floor_wins_on_short_clips(self):
        self.assertEqual(language_cap([2] * 100), 10)

    def test_hard_cap_wins_on_long_references(self):
        self.assertEqual(language_cap([400] * 100), 440)

    def test_hard_cap_cannot_exceed_decoder_limit(self):
        with self.assertRaises(ValueError):
            language_cap([10] * 100, hard_cap=MAX_NEW_TOKENS_LIMIT + 1)

    def test_below_hundred_clips_is_unavailable_not_borrowed(self):
        record = calibration_record([12] * 99)
        self.assertEqual(record["calibration_status"], "calibration unavailable")
        self.assertIsNone(record["cap"])
        self.assertIn("+ 1", record["cap_formula"])

    def test_hundred_clips_is_available(self):
        record = calibration_record([12] * 100)
        self.assertEqual(record["calibration_status"], "available")
        self.assertEqual(record["cap"], language_cap([12] * 100))

    def test_nearest_rank_percentile(self):
        self.assertEqual(percentile_nearest_rank(list(range(1, 101)), 0.95), 95)
        self.assertEqual(percentile_nearest_rank([5], 0.95), 5)

    def test_reference_tokens_never_add_special_tokens(self):
        self.assertEqual(reference_token_count(FakeTokenizer(), "abcd"), 4)


if __name__ == "__main__":
    unittest.main()
