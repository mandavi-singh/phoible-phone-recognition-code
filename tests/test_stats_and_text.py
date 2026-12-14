import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


module = Path(__file__).resolve().parents[1] / "scripts" / "02_asr_tts_roundtrip.py"
spec = importlib.util.spec_from_file_location("roundtrip", module)
roundtrip = importlib.util.module_from_spec(spec)
spec.loader.exec_module(roundtrip)

from inventory_speech.stats import benjamini_hochberg, correlation_table


class StatsTextTests(unittest.TestCase):
    def test_indic_combining_marks_survive(self):
        self.assertEqual(roundtrip.normalize("हिंदी, भाषा!"), "हिंदी भाषा")

    def test_low_n_does_not_create_a_correlation(self):
        frame = pd.DataFrame({"x": [1, 2, 3], "y": [2, 4, 6]})
        self.assertTrue(correlation_table(frame, ["x"], ["y"], min_languages=5).empty)

    def test_bh(self):
        adjusted = benjamini_hochberg([0.01, 0.04, 0.03])
        self.assertTrue(np.allclose(adjusted, [0.03, 0.04, 0.04]))

    def test_perfect_correlation(self):
        frame = pd.DataFrame({"x": range(10), "y": range(10, 20)})
        table = correlation_table(frame, ["x"], ["y"], min_languages=5, replicates=50)
        self.assertAlmostEqual(table.iloc[0]["spearman_rho"], 1.0)


if __name__ == "__main__":
    unittest.main()
