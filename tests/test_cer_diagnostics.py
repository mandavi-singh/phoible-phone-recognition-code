import unittest

import numpy as np

from inventory_speech.cer_diagnostics import per_clip_diagnostics, repetition_score, summarise_clips


def fake_cer(reference, hypothesis):
    if hypothesis.startswith("LOOP"):
        return 2.0
    if not hypothesis:
        return 1.0
    return 0.1


class CERDiagnosticsTests(unittest.TestCase):
    def test_pooling_dominance_and_median_differ(self):
        refs = ["a", "a", "a" * 100]
        hyps = ["ok", "ok", "LOOP" * 40]
        table = per_clip_diagnostics(refs, hyps, fake_cer)
        result = summarise_clips(table, top_k=1)
        self.assertAlmostEqual(result["median_cer"], 0.1)
        self.assertAlmostEqual(result["hallucination_share"], 1 / 3)
        self.assertGreater(result["top1_clips_edit_share"], 0.99)
        self.assertGreater(result["pooled_cer"], 1.0)

    def test_empty_prediction_is_missing_transcript_not_zero_cer(self):
        table = per_clip_diagnostics(["hello"], [""], fake_cer)
        self.assertEqual(table.iloc[0]["cer"], 1.0)
        self.assertFalse(bool(table.iloc[0]["hallucinated"]))

    def test_repetition_score_compresses_loops(self):
        self.assertGreater(repetition_score("word " * 30), repetition_score("varied transcription here"))


if __name__ == "__main__":
    unittest.main()
