import unittest

from inventory_speech.fleurs_api import audio_url, parquet_url


class UrlTests(unittest.TestCase):
    def test_audio_url_handles_list_and_dict(self):
        self.assertEqual(audio_url({"audio": [{"src": "u1"}]}), "u1")
        self.assertEqual(audio_url({"audio": {"src": "u2"}}), "u2")
        self.assertIsNone(audio_url({"audio": []}))
        self.assertIsNone(audio_url({}))

    def test_parquet_url_points_at_single_shard(self):
        self.assertEqual(
            parquet_url("hi_in", "test"),
            "https://huggingface.co/datasets/google/fleurs/resolve/main/"
            "parquet-data/hi_in/test-00000-of-00001.parquet")


if __name__ == "__main__":
    unittest.main()
