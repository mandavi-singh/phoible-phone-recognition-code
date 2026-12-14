import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

module = Path(__file__).resolve().parents[1] / "scripts" / "07b_bootstrap_existing.py"
spec = importlib.util.spec_from_file_location("boot", module)
boot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(boot)


class BootstrapTests(unittest.TestCase):
    def test_ratio_is_bounded_for_deterministic_binary_values(self):
        frame = pd.DataFrame({"RF_total": [1, 1, 1, 1], "RF_correct": [1, 0, 1, 0]})
        low, high = boot.clip_ci(frame, "RF", replicates=100)
        self.assertTrue(0 <= low <= high <= 1)
        self.assertAlmostEqual(low, 0.0)
        self.assertAlmostEqual(high, 1.0)

    def test_no_targets_is_missing(self):
        frame = pd.DataFrame({"BR_total": [0, 0], "BR_correct": [0, 0]})
        self.assertTrue(all(np.isnan(value) for value in boot.clip_ci(frame, "BR")))


if __name__ == "__main__":
    unittest.main()
