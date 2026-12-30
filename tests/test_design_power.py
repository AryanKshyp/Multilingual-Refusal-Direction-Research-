"""Synthetic calibration and algebra checks for the Hindi plain-speech pilot design."""
import unittest

import numpy as np

from speech_refusal.design_power import CrossedMean, PROFILES, assignment, grid, simulate


class PowerTest(unittest.TestCase):
    def test_design_balanced_sparse_and_repeatable(self):
        for readers in (2, 4):
            design = assignment(40, 24, readers, 17)
            self.assertEqual(design.shape, (40, readers))
            self.assertTrue(all(len(set(row)) == readers for row in design))
            self.assertLessEqual(np.ptp(np.bincount(design.ravel())), 1)
            np.testing.assert_array_equal(design, assignment(40, 24, readers, 17))
            self.assertFalse(np.array_equal(design, assignment(40, 24, readers, 18)))

    def test_implicit_covariance_system_matches_dense_trace(self):
        design = assignment(11, 7, 3, 17)
        model = CrossedMean(design)
        n = design.size
        c, s = np.repeat(np.arange(11), 3), design.ravel()
        kernels = [np.equal.outer(c, c), np.equal.outer(s, s), np.eye(n)]
        p = np.eye(n)-np.ones((n, n))/n
        gram = np.array([[np.trace(p @ x @ p @ y) for x in kernels] for y in kernels])
        np.testing.assert_allclose(model.inverse, np.linalg.inv(gram))
        np.testing.assert_allclose(model.weights, [np.mean(x) for x in kernels])

    def test_consistency_with_paired_D(self):
        design = assignment(4, 2, 2, 1)
        # Joint correctness for each matched pair in each arm. D ranges from -2 to +2.
        switch_base = np.array([1, 0, 1, 0]*2)
        same_base = 1-switch_base
        delta = ((1-switch_base)-switch_base) - ((1-same_base)-same_base)
        point, se = CrossedMean(design).estimate(np.stack([delta, delta*0, np.ones_like(delta)]))
        np.testing.assert_array_equal(point, [0, 0, 1])
        np.testing.assert_array_equal(se[1:], [0, 0])
        self.assertGreater(se[0], 0)

    def test_marginal_mean_and_sampling_variance(self):
        design = assignment(80, 16, 2, 19)
        for target in (-.05, 0, .05):
            stats = simulate(design, PROFILES["middle"], target, 3000, 23)
            self.assertLess(abs(stats["mean_D_pp"] - target*100), .6)
            self.assertLess(abs(stats["sampling_sd_pp"] - stats["theoretical_sd_pp"]), .35)
            self.assertTrue(.90 < stats["coverage"] < .99)
            if not target:
                self.assertAlmostEqual(stats["coverage"] + stats["rejection"], 1., places=5)

    def test_null_once_and_independent_of_grid_order(self):
        def run(sizes):
            return list(grid(sizes, [8], [2], [5, 10], {"low": PROFILES["low"]}, 64, 17))
        first = run([40])
        self.assertEqual(first, run([80, 40])[-3:])
        self.assertEqual([r["metric"] for r in first], ["false_positive", "power", "power"])
        self.assertEqual(first[0]["blocks"], 80)
        self.assertEqual(first[0]["primary_clips"], 320)
        self.assertEqual(first[0]["bilingual_protocol_clips"], 1600)

    def test_invalid_design_and_impossible_probabilities(self):
        for n, p, k in ((0, 2, 2), (10, 4, 1), (10, 4, 5), (5, 8, 2)):
            with self.assertRaises(ValueError):
                assignment(n, p, k, 1)
        with self.assertRaises(ValueError):
            CrossedMean([[0, 0], [1, 1]])
        for profile in ((0, 0, 0), (.02, .2, .1), (.2, -.1, .1), (.2, np.inf, .1)):
            with self.assertRaises(ValueError):
                simulate(assignment(40, 8, 2, 1), profile, .05, 10, 17)
