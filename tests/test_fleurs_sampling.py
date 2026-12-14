import unittest

import pandas as pd

from inventory_speech.fleurs_sampling import (
    annotate_clip_ids,
    stable_unique_sentences,
    take_unique_sentences,
)
from inventory_speech.stats import (
    cluster_bootstrap_ci,
    cluster_bootstrap_proportion,
    cluster_bootstrap_ratio,
)


class FleursSamplingTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"id": 1, "speaker": "a"}, {"id": 1, "speaker": "b"}, {"id": 1, "speaker": "c"},
            {"id": 2, "speaker": "a"}, {"id": 2, "speaker": "b"},
            {"id": 3, "speaker": "a"},
        ]

    def test_one_recording_per_sentence_first_in_stream(self):
        clips = take_unique_sentences(self.records, 2)
        self.assertEqual([c["id"] for c in clips], [1, 2])
        self.assertEqual([c["speaker"] for c in clips], ["a", "a"])

    def test_hash_selection_is_deterministic_and_unique(self):
        first = stable_unique_sentences(self.records, 3, seed=7, language="kannada")
        second = stable_unique_sentences(self.records, 3, seed=7, language="kannada")
        self.assertEqual([c["id"] for c in first], [c["id"] for c in second])
        self.assertEqual(len({c["id"] for c in first}), 3)

    def test_clip_id_comes_from_audio_and_sentence_id_is_kept(self):
        records = [{"id": 5, "audio": {"bytes": b"abc"}}]
        annotate_clip_ids(records)
        self.assertEqual(records[0]["sentence_id"], 5)
        self.assertEqual(len(records[0]["clip_id"]), 16)


class ClusterBootstrapTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({
            "sentence_id": [1, 1, 1, 2, 2, 2],
            "edits": [1, 0, 1, 5, 6, 5],
            "ref_chars": [10, 10, 10, 12, 12, 12],
        })

    def test_ratio_clusters_by_sentence(self):
        frame = self.frame()
        low, high = cluster_bootstrap_ratio(frame, "edits", "ref_chars", "sentence_id")
        pooled = frame["edits"].sum() / frame["ref_chars"].sum()
        self.assertLessEqual(low, pooled)
        self.assertGreaterEqual(high, pooled)
        # Two clusters of very different ratios must not collapse to a point.
        self.assertGreater(high - low, 0.0)

    def test_single_cluster_cannot_produce_ci(self):
        frame = self.frame()
        frame["sentence_id"] = 1
        self.assertTrue(pd.isna(cluster_bootstrap_ratio(frame, "edits", "ref_chars", "sentence_id")[0]))
        self.assertTrue(pd.isna(cluster_bootstrap_ci(frame, "edits", "sentence_id")[0]))

    def test_cluster_ci_uses_sentence_means(self):
        frame = self.frame()
        low, high = cluster_bootstrap_ci(frame, "edits", "sentence_id")
        self.assertLessEqual(low, high)

    def test_proportion_clusters_by_sentence(self):
        frame = pd.DataFrame({"sentence_id": [1, 1, 1, 2, 2, 2],
                              "wrong": [0, 0, 0, 1, 1, 1]})
        low, high = cluster_bootstrap_proportion(frame, "wrong", "sentence_id")
        self.assertLessEqual(low, 0.5)
        self.assertGreaterEqual(high, 0.5)


if __name__ == "__main__":
    unittest.main()
