import unittest

from inventory_speech.categorical import align, category, score_utterance, summarize_counts, tokenize


class CategoricalTests(unittest.TestCase):
    def test_breathy_is_narrower_than_aspiration(self):
        self.assertEqual(category("ɡʱ"), "breathy")
        self.assertEqual(category("bʱ"), "breathy")
        self.assertEqual(category("kʰ"), "other")
        self.assertEqual(category("mʱ"), "other")
        self.assertEqual(category("ʈ"), "retroflex")
        self.assertEqual(category("aː"), "vowel")

    def test_tied_and_modified_tokens(self):
        self.assertEqual(len(tokenize("t͡ʃ aː ɖʱ")), 3)

    def test_stop_plus_h_is_counted_not_correct(self):
        counts, errors = score_utterance(tokenize("ɡʱ"), tokenize("ɡ h"))
        self.assertEqual(counts["breathy_total"], 1)
        self.assertEqual(counts["breathy_correct"], 0)
        self.assertEqual(counts["breathy_stop_plus_h"], 1)
        self.assertEqual(errors[0]["error"], "voiced_stop_plus_h")

    def test_deletion_is_not_correct(self):
        counts, _ = score_utterance(["ʈ"], [])
        self.assertEqual(summarize_counts(counts)["retroflex_category_accuracy"], 0)

    def test_no_targets_is_missing_not_zero(self):
        import math
        self.assertTrue(math.isnan(summarize_counts({})["breathy_category_accuracy"]))


if __name__ == "__main__":
    unittest.main()
