import unittest

from inventory_speech.phone_stage import (
    cls_class,
    hypothesis_classes,
    ipa_class,
    error_counts,
    score_counts,
)


class PhoneStageScoringTests(unittest.TestCase):
    def test_cls_mapping(self):
        self.assertEqual(cls_class("dxh"), "BR")   # breathy checked first
        self.assertEqual(cls_class("dx"), "RF")
        self.assertEqual(cls_class("aa"), "V")
        self.assertEqual(cls_class("zh"), "C")     # Tamil zha is not in the CLS set

    def test_ipa_mapping_accepts_lowered_aspiration(self):
        self.assertEqual(ipa_class("b\u02b0"), "BR")
        self.assertEqual(ipa_class("k\u02b0"), "C")
        self.assertEqual(ipa_class("\u0288"), "RF")
        self.assertEqual(ipa_class("a"), "V")

    def test_ipa_mapping_accepts_combining_diaeresis_below(self):
        # The frozen scoring file lists U+0324 as a breathy mark; Allosaurus emits it.
        self.assertEqual(ipa_class("b\u0324"), "BR")      # b̤
        self.assertEqual(ipa_class("\u0261\u0324"), "BR")  # ɡ̤
        self.assertEqual(ipa_class("\u0256\u0324"), "BR")  # ɖ̤, breathy checked before retroflex
        self.assertEqual(ipa_class("t\u0324"), "C")        # voiceless, so not breathy
        self.assertEqual(hypothesis_classes(["b", "\u0324", "a"]), ["BR", "V"])

    def test_hypothesis_rejoins_split_combining_marks(self):
        self.assertEqual(hypothesis_classes(["b", "\u02b0", "a"]), ["BR", "V"])
        self.assertEqual(hypothesis_classes(["\u0288", "\u032a"]), ["RF"])
        self.assertEqual(hypothesis_classes(["\u2581", "a"]), ["V"])

    def test_matches(self):
        counts = score_counts(["dx", "dx"], ["\u0288", "\u0288"], "cls")
        self.assertEqual(counts["RF"], {"total": 2, "correct": 2,
                                        "substituted": 0, "deleted": 0})

    def test_deletions(self):
        counts = score_counts(["dx", "dx"], [], "cls")
        self.assertEqual(counts["RF"]["total"], 2)
        self.assertEqual(counts["RF"]["deleted"], 2)

    def test_substitutions(self):
        counts = score_counts(["dx", "dx"], ["t", "t"], "cls")
        self.assertEqual(counts["RF"]["substituted"], 2)
        self.assertEqual(counts["RF"]["correct"], 0)

    def test_overall_per(self):
        counts = error_counts(["dx", "a"], ["\u0288", "a"], "cls")
        self.assertEqual(counts["n_reference"], 2)
        self.assertEqual(counts["edit_distance"], 0)
        self.assertEqual(counts["per"], 0.0)
        counts = error_counts(["dx", "a"], ["t"], "cls")
        self.assertEqual(counts["edit_distance"], 2)
        self.assertEqual(counts["per"], 1.0)

    def test_no_target_tokens_is_zero_total(self):
        counts = score_counts(["a"], ["a"], "cls")
        self.assertEqual(counts["BR"]["total"], 0)
        self.assertEqual(counts["RF"]["total"], 0)


if __name__ == "__main__":
    unittest.main()
