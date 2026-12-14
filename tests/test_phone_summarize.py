import importlib.util
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("summarize_phone", ROOT / "scripts" / "34_summarize_phone.py")
summarize = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summarize)


def make_row(clip_id, sentence_id, *, br=0, rf=10, edits=5, reference=20, sha_ok=True):
    manifest = pd.read_csv(ROOT / "manifests" / "phone" / "ta_in.csv")
    sentence_id = int(sentence_id)
    return {
        "run_id": "test", "split": "test", "fleurs_config": "ta_in", "language": "Tamil",
        "clip_id": clip_id, "sentence_id": sentence_id, "sha256_ok": sha_ok,
        "duration_s": 5.0, "reference_alphabet": "cls", "reference_status": "complete",
        "n_reference_tokens": reference, "n_retroflex_reference": rf,
        "n_breathy_reference": br, "model": "zipa_large", "model_id": "x",
        "model_sha256": "x", "dtype": "int8", "device": "cpu", "config_sha256": "cfg",
        "scoring_sha256": "score", "code_commit": "abc", "code_dirty": True,
        "package_versions": {"numpy": "2"}, "decode_seconds": 1.0,
        "hypothesis": "a", "n_hypothesis_tokens": 1, "hypothesis_status": "ok",
        "BR_total": br, "BR_correct": br, "BR_substituted": 0, "BR_deleted": 0,
        "BR_accuracy": 1.0 if br else None,
        "RF_total": rf, "RF_correct": rf, "RF_substituted": 0, "RF_deleted": 0,
        "RF_accuracy": 1.0 if rf else None,
        "PER_n_reference_classes": reference, "PER_edit_distance": edits,
        "PER": edits / reference,
    }


class PhoneSummarizeTests(unittest.TestCase):
    def setUp(self):
        self.manifest = pd.read_csv(ROOT / "manifests" / "phone" / "ta_in.csv")
        self.rows = []
        for record in self.manifest.itertuples():
            self.rows.append(make_row(
                record.clip_id, record.sentence_id,
                br=int(record.n_breathy), rf=int(record.n_retroflex),
                reference=int(record.n_tokens),
                edits=max(1, int(record.n_tokens) // 10)))
        self.manifests = {"ta_in": self.manifest}

    def test_valid_rows_pass(self):
        by_language, warnings = summarize.check(self.rows, self.manifests, False)
        self.assertEqual(len(by_language["ta_in"]), len(self.manifest))
        self.assertEqual(warnings, [])

    def test_hash_failure_is_fatal(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["sha256_ok"] = False
        with self.assertRaises(SystemExit):
            summarize.check(rows, self.manifests, False)

    def test_count_arithmetic_is_checked(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["BR_total"] = 3
        with self.assertRaises(SystemExit):
            summarize.check(rows, self.manifests, False)

    def test_missing_manifest_clip_is_reported(self):
        rows = self.rows[:1]
        with self.assertRaises(SystemExit):
            summarize.check(rows, self.manifests, False)
        _, warnings = summarize.check(rows, self.manifests, True)
        self.assertTrue(any("no row" in warning for warning in warnings))

    def test_category_threshold_is_not_scored(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["BR_total"] = 10
        rows[0]["BR_correct"] = 10
        rows[0]["BR_accuracy"] = 1.0
        rows[0]["n_breathy_reference"] = 10
        summary = summarize.summarize_language("ta_in", rows, bootstrap_replicates=50, seed=42)
        self.assertEqual(summary["br_status"], "insufficient_reference_tokens")
        self.assertIsNone(summary["br_accuracy"])
        self.assertEqual(summary["rf_status"], "scored")
        self.assertIsNotNone(summary["rf_accuracy"])

    def test_bootstrap_is_deterministic(self):
        units = [{"total": 5, "correct": 3}, {"total": 5, "correct": 5}, {"total": 5, "correct": 1}]
        first = summarize.bootstrap_interval(units, summarize.category_ratio, 200, 42)
        second = summarize.bootstrap_interval(units, summarize.category_ratio, 200, 42)
        self.assertEqual(first, second)

    def test_zero_tokens_is_not_accuracy_zero(self):
        rows = [dict(row) for row in self.rows]
        for row in rows:
            row["RF_total"] = 0
            row["RF_correct"] = 0
            row["RF_accuracy"] = None
        summary = summarize.summarize_language("ta_in", rows, bootstrap_replicates=20, seed=42)
        self.assertEqual(summary["rf_status"], "zero_reference_tokens")
        self.assertIsNone(summary["rf_accuracy"])


if __name__ == "__main__":
    unittest.main()
