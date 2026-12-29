import json
import unittest

import numpy as np

from speech_refusal.workstream_b.robustness import analyze


def aligned(rows):
    return {lang: np.array(rows, dtype=float) for lang in ("en", "hi")}


class TestRobustness(unittest.TestCase):
    def setUp(self):
        self.fit = {"en": np.array([[1, 0], [2, 0]]), "hi": np.array([[-2, 0], [-1, 0]])}
        self.dev = aligned([[1, 0], [2, 1], [0, -1], [-1, 1]])
        # Pooled direction is [0, 1]. Using only English would give [1, 1].
        self.control = {"en": np.array([[1, 1]]), "hi": np.array([[-1, 1]])}

    def test_fixed_ordering_ties_control_and_serialization(self):
        rows = analyze(self.fit, self.dev, self.control)
        self.assertEqual(len(rows), 6)
        json.dumps(rows, allow_nan=False)
        self.assertEqual(rows, analyze(self.fit, self.dev, self.control, seed=17))
        by_key = {(r["source"], r["target"]): r for r in rows}
        for target in ("en", "hi"):
            en, hi, ctrl = [by_key[source, target] for source in ("en", "hi", "control")]
            self.assertEqual((en["positive"], en["tied"], en["ordering"]), (2, 1, .5))
            self.assertEqual(hi["ordering"], .25)
            self.assertEqual(ctrl["ordering"], .5)
            self.assertEqual(en["en_minus_hi"], .25)
            self.assertEqual(hi["minus_control"], -.25)
            self.assertEqual((ctrl["minus_control_lo"], ctrl["minus_control_hi"]), (0, 0))
            self.assertEqual(en["valid_repeats"], 500)
            self.assertEqual(en["stability_cosine_lo"], 1)
            self.assertEqual(en["random_mean"], ctrl["random_mean"])
            self.assertTrue(0 <= en["random_ge_fraction"] <= 1)

    def test_paired_fit_resampling_varies_ordering_even_on_constant_dev(self):
        fit = aligned([[2, 1], [-1, 1]])
        dev = aligned([[1, 0]] * 3)
        rows = analyze(fit, dev, self.control)
        en = rows[0]
        self.assertEqual(en["ordering"], 1)
        self.assertEqual((en["ordering_lo"], en["ordering_hi"]), (0, 1))
        self.assertLess(en["stability_cosine"], 1)
        self.assertEqual((en["en_minus_hi_lo"], en["en_minus_hi_hi"]), (0, 0))

    def test_dev_counts_are_paired_across_targets_and_sources(self):
        rows = analyze(aligned([[1, 0]]), self.dev, self.control)
        en = rows[0]
        self.assertLess(en["ordering_lo"], en["ordering_hi"])
        for row in rows:
            self.assertEqual(row["target_en_minus_hi_lo"], 0)
            self.assertEqual(row["target_en_minus_hi_hi"], 0)
            self.assertEqual((row["en_minus_hi_lo"], row["en_minus_hi_hi"]), (0, 0))

    def test_random_reference_uses_fixed_dev_pairs(self):
        dev = aligned([[1, 0], [-1, 0]])
        for row in analyze(self.fit, dev, self.control):
            self.assertEqual((row["random_lo"], row["random_hi"]), (.5, .5))

    def test_zero_refits_are_omitted_together(self):
        fit = dict(self.fit, en=np.array([[0, 0], [1, 0]]))
        rows = analyze(fit, self.dev, self.control)
        count = rows[0]["valid_repeats"]
        self.assertTrue(0 < count < 500)
        for row in rows:
            self.assertEqual(row["valid_repeats"], count)
            self.assertAlmostEqual(row["stability_cosine"], 1)

    def test_invalid_inputs(self):
        for fit in (aligned([[1, 2, 3]]), aligned([[1, 0], [-1, 0]]),
                    aligned([[np.nan, 1]]), aligned([]), aligned([1, 2]),
                    {"en": [[1, 2]]}, dict(self.fit, hi=[[1, 2]])):
            with self.assertRaises(ValueError):
                analyze(fit, self.dev, self.control)
        for repeats in (0, -5, 1.5):
            with self.assertRaises(ValueError):
                analyze(self.fit, self.dev, self.control, repeats=repeats)
