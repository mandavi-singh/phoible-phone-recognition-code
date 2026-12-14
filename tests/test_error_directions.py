import unittest

from inventory_speech.error_directions import candidate_indices, directional_errors


class FakeAlignment:
    @staticmethod
    def classify_cls(token):
        return token

    @staticmethod
    def classify_hyp(_token):
        return "C"

    @staticmethod
    def align(reference, hypothesis):
        if reference == ["BR"] and hypothesis == ["C", "C"]:
            return [(0, None, "del"), (None, 0, "ins"), (None, 1, "ins")]
        if reference == ["BR"] and hypothesis == ["C"]:
            return [(0, 0, "sub")]
        if reference == ["RF"] and hypothesis == ["C"]:
            return [(0, 0, "sub")]
        return [(i, i, "match") for i in range(len(reference))]


class ErrorDirectionTests(unittest.TestCase):
    def test_non_target_tokens_are_excluded(self):
        counters, _ = directional_errors(["V"], ["b", "h"], FakeAlignment, "BR")
        self.assertEqual(counters["total"], 0)

    def test_breathy_split(self):
        counters, examples = directional_errors(["BR"], ["b", "h"], FakeAlignment, "BR")
        self.assertEqual(counters["total"], 1)
        self.assertEqual(counters["voiced_stop_plus_h"], 1)
        self.assertEqual(examples[0]["hypothesis_window"], ["b", "h"])

    def test_no_split_for_plain_single_substitution(self):
        counters, _ = directional_errors(["BR"], ["b"], FakeAlignment, "BR")
        self.assertEqual(counters["total"], 1)
        self.assertEqual(counters["voiced_stop_plus_h"], 0)

    def test_retroflex_explicit_dental(self):
        counters, _ = directional_errors(["RF"], ["d̪"], FakeAlignment, "RF")
        self.assertEqual(counters["dental"], 1)

    def test_retroflex_bare_plain_is_not_assumed_dental(self):
        counters, _ = directional_errors(["RF"], ["t"], FakeAlignment, "RF")
        self.assertEqual(counters["dental"], 0)


if __name__ == "__main__":
    unittest.main()
