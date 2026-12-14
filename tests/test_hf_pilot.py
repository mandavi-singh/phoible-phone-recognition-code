import unittest

import yaml
from pathlib import Path


class DatasetRegistryTests(unittest.TestCase):
    def test_default_public_expansion_sources(self):
        registry = yaml.safe_load(Path("configs/datasets.yaml").read_text(encoding="utf-8"))
        languages = registry["indictts_spring"]["language_repos"]
        self.assertGreaterEqual(len(languages), 13)
        self.assertEqual(languages["assamese"], "SPRINGLab/IndicTTS_Assamese")
        self.assertEqual(languages["telugu"], "SPRINGLab/IndicTTS_Telugu")
        self.assertTrue(all(repo.startswith("SPRINGLab/") for repo in languages.values()))
        self.assertEqual(registry["indictts_spring"]["allosaurus_iso"]["odia"], "ory")
        self.assertEqual(registry["indictts_spring"]["allosaurus_iso"]["telugu"], "tel")


if __name__ == "__main__":
    unittest.main()
