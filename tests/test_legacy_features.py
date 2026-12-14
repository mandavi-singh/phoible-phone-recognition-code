import math
import unittest

import pandas as pd

from inventory_speech.legacy_features import LEGACY104_TOP10, build_existing_features


class LegacyFeatureTests(unittest.TestCase):
    def test_legacy_and_empty_subsystem(self):
        frame = pd.DataFrame([
            ["doc1", "abcd1234", "eng", "a", "vowel", "", "", ""],
            ["doc1", "abcd1234", "eng", "x", "vowel", "", "", ""],
            ["doc1", "abcd1234", "eng", "p", "consonant", "", "", ""],
            ["doc2", "abcd1234", "eng", "a", "vowel", "", "", ""],
        ], columns=["InventoryID", "Glottocode", "ISO6393", "Phoneme", "SegmentClass", "coronal", "anterior", "distributed"])
        sample = pd.DataFrame({"Glottocode": ["abcd1234"]})
        features, ambiguous = build_existing_features(frame, sample, {"english": {"phoible_iso": ["eng"]}}, ["a", "p"])
        self.assertEqual(ambiguous, {})
        row = features.iloc[0]
        self.assertEqual(row["n_phonemes"], 3)  # largest inventory wins
        self.assertEqual(row["legacy104_top10_coverage"], 0.5)
        self.assertTrue(math.isnan(row["w2v_retroflex_coverage"]))
        self.assertGreater(len(LEGACY104_TOP10), 0)


if __name__ == "__main__":
    unittest.main()
