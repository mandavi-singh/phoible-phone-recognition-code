import unittest
from pathlib import Path

from inventory_speech.ctc_backend import curated_mms_snapshot


class ResourceGuardTests(unittest.TestCase):
    def test_explicit_local_dir_does_not_require_download(self):
        self.assertEqual(Path(curated_mms_snapshot("facebook/mms-1b-all", model_dir="tests/fixtures")).as_posix(), "tests/fixtures")

    def test_large_download_requires_opt_in(self):
        with self.assertRaises(RuntimeError):
            curated_mms_snapshot("facebook/mms-1b-all", allow_download=False)


if __name__ == "__main__":
    unittest.main()
