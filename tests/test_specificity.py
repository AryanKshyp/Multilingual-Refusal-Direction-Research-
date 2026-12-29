import unittest
from itertools import product

from speech_refusal.workstream_b.specificity import analyze, domains, holm, sign_flip


class SpecificityTest(unittest.TestCase):
    def test_sign_flips(self):
        self.assertEqual(sign_flip([1]*12), 2/4096)
        self.assertEqual(sign_flip([0]*12), 1)
        self.assertEqual(sign_flip([-1, 1]), 1)
        self.assertEqual(sign_flip([1, 1, 0]), .5)
        with self.assertRaises(ValueError):
            sign_flip([float("inf")])

    def test_holm(self):
        self.assertEqual(holm([.1, .01, .9, .02]), [.2, .04, .9, .06])
        self.assertEqual(holm([.5, .5, .5]), [1, 1, 1])
        self.assertEqual(holm([.1, .11, .12]), [.1*3]*3)

    def test_full_design(self):
        layers = [9, 12, 16, 19]
        cases = domains()
        rows = []
        for lang, layer, source, case, kind in product(
                ("en", "hi"), layers, ("english", "hindi", "control"), cases, ("BR", "RB")):
            margin = 2 if source == "english" and cases[case] == "privacy" else 1
            rows.append(dict(lang=lang, layer=layer, source=source, scenario=case, kind=kind,
                             mode="clean", value=margin if kind == "BR" else 0))
        results = analyze(rows, layers)
        self.assertEqual(len(results), 16)
        for row in results:
            self.assertEqual(row["leave_out"]["privacy"], 0)
            self.assertEqual(row["positive"], 4 if row["source"] == "english" else 0)
            self.assertEqual(row["difference"], 1/3 if row["source"] == "english" else 0)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            analyze(rows + rows[:1], layers)
        with self.assertRaisesRegex(ValueError, "pairs"):
            analyze(rows[:-1], layers)
