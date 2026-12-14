import unittest

from inventory_speech.legacy_study import checked_cls_reference


class FakeAlignment:
    class _PUNCT:
        @staticmethod
        def sub(_replacement, text):
            return text

    @staticmethod
    def wordparse(word, *_args):
        if word == "invalid":
            raise ValueError("synthetic parser failure")
        return "gh tx" if word == "valid" else "a"


class LegacyAdapterTests(unittest.TestCase):
    def test_reference_and_word_count(self):
        tokens, count = checked_cls_reference("valid two", FakeAlignment)
        self.assertEqual(tokens, ["gh", "tx", "a"])
        self.assertEqual(count, 2)

    def test_parser_failure_is_not_silent(self):
        with self.assertRaises(ValueError):
            checked_cls_reference("invalid", FakeAlignment)


if __name__ == "__main__":
    unittest.main()
