import unittest

import pandas as pd

from inventory_speech.phoible import build_language_features


def synthetic_config(only=None):
    languages = {name: {"phoible_iso": [name]} for name in (only or ["eng", "hin"])}
    return {"languages": languages,
            "paths": {"family_csv": None},
            "experiment": {"rare_language_fraction": 0.51, "pooled_vowel_set_size": 2}}


class PhoibleTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame([
            ["eng", 1, "a", "vowel"], ["eng", 1, "i", "vowel"], ["eng", 1, "p", "consonant"],
            ["eng", 2, "a", "vowel"],
            ["hin", 3, "a", "vowel"], ["hin", 3, "u", "vowel"], ["hin", 3, "b", "consonant"],
        ], columns=["ISO6393", "InventoryID", "Phoneme", "SegmentClass"])

    def test_largest_inventory_wins_and_vowel_index(self):
        features, metadata, missing = build_language_features(self.frame, synthetic_config())
        row = features.set_index("language_key").loc["eng"]
        self.assertEqual(int(row["n_phonemes"]), 3)
        self.assertAlmostEqual(row["vowel_index"], 2 / 3)
        self.assertEqual(missing, [])
        self.assertEqual(metadata.shape[0], 2)

    def test_unknown_language_is_reported(self):
        _, _, missing = build_language_features(self.frame, synthetic_config(["xyz"]))
        self.assertEqual(missing, ["xyz"])


if __name__ == "__main__":
    unittest.main()
