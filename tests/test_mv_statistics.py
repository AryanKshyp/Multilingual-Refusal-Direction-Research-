import unittest

import numpy as np

from speech_refusal.workstream_b.measurement.metrics import criterion_pairs, family_metrics, index_scores
from speech_refusal.workstream_b.measurement.statistics import (
    analyze, baseline_replicates, bootstrap_criterion, bootstrap_weights, discrimination, interval,
    primary, sign_test,
)
if __package__:
    from .mv_synthetic import records
else:
    from mv_synthetic import records


class Statistics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pilot = index_scores(records("positive"),synthetic=True)
        cls.data = family_metrics(cls.pilot)
        cls.pairs = criterion_pairs(cls.data)

    def test_primary_denominators_and_identity(self):
        p = primary(self.data)
        self.assertEqual((len(p["effects"]),p["n"],p["trials"]),(12,48,192))
        nums = p["numerators"]
        self.assertEqual([nums[k] for k in ("LT","LS","VT","VS")],[32,16,32,32])
        self.assertEqual(nums["interaction"],nums["letter_gap"]-nums["value_gap"])
        self.assertEqual(nums["interaction"],nums["speech_improvement"]-nums["text_improvement"])
        self.assertEqual((p["median"],p["mean"]),(.5,1/3))
        self.assertEqual(p["loo_range"],[14/44,16/44])
        self.assertEqual(len(p["lpo"]),6)
        self.assertEqual(p["lpo"]["MV-P01_MV-P08"],12/40)
        self.assertEqual(p["lpo"]["MV-P03_MV-P12"],14/40)

    def test_sign_specific_bounds(self):
        rows = self.pilot.copy()
        for probe,mode in (("L1","text"),("V1","speech"),("V2","text"),("L1","speech"),("L2","speech")):
            k = f"MV-P12_hi_en_{mode}_reverse_C_{probe}"
            rows[k] = dict(rows[k],semantically_resolved=False)
        p = primary(family_metrics(rows))
        self.assertEqual(p["bounds"],[13/48,18/48])
        self.assertEqual(primary(family_metrics(rows,optimistic=True))["mean"],15/48)
        result = analyze(rows,bootstrap=False)
        self.assertEqual(p["component_bounds"]["letter_gap"],[14/48,17/48])
        self.assertEqual(result["accuracy"]["hi_en_speech_C"]["L_mean"]["bounds"],[16/48,18/48])
        contrast = result["contrasts"]["instruction_hi_speech_C_interaction"]
        self.assertAlmostEqual(contrast["bounds"][0], -17/48)
        self.assertAlmostEqual(contrast["bounds"][1], -14/48)

    def test_discrimination_and_base(self):
        r = discrimination(self.pairs)
        self.assertEqual([r["L"][k] for k in ("tp","fn","tn","fp")],[8,8,8,0])
        self.assertEqual((r["V"]["ba"],r["L"]["ba"],r["advantage"]),(1,.75,.25))
        self.assertAlmostEqual(r["q_base"],(16*(1-14/22)**2+8*(16/22)**2)/24)
        pairs = [dict(x,A_resolved=(i!=23)) for i,x in enumerate(self.pairs)]
        self.assertAlmostEqual(discrimination(pairs)["q_base"],
                               (16*(1-14/21)**2+6*(16/21)**2+(16/22)**2)/23)
        self.assertEqual(discrimination(pairs,False),r)
        self.assertIsNone(discrimination(self.pairs[:2])["q_base"])
        self.assertIsNone(discrimination([])["advantage"])

    def test_bootstrap_excludes_all_duplicates(self):
        weights = np.array([[3,2,7],[12,0,0],[0,0,12],[3,9,0]])
        sizes = np.array([2,1,0])
        pos = np.array([1,1,0])
        result = baseline_replicates(weights,sizes,pos)
        # First family's prediction is 1 and second's is 1/2.
        self.assertEqual(result[0],(3+2*.25)/8)
        self.assertTrue(np.isnan(result[1:3]).all())
        self.assertEqual(result[3],(3+9*.25)/15)

    def test_registered_bootstrap(self):
        w = bootstrap_weights()
        self.assertEqual(w.shape,(50000,12))
        self.assertTrue((w.sum(axis=1)==12).all())
        rng = np.random.default_rng(20261231)
        self.assertTrue(np.array_equal(w[0],np.bincount(rng.integers(0,12,12),minlength=12)))
        bootstrap_weights.cache_clear()
        np.testing.assert_array_equal(w,bootstrap_weights())
        b = bootstrap_criterion(self.pairs)
        missing = int(((w[:,:8].sum(axis=1)==0)|(w[:,8:].sum(axis=1)==0)).sum())
        self.assertEqual(b["advantage"]["undefined"],missing)
        self.assertEqual(b["advantage"]["ci"],[.25,.25])
        self.assertFalse(interval([1]*9+[np.nan])["unstable"])
        self.assertTrue(interval([1]*8+[np.nan]*2)["unstable"])
        self.assertIsNone(interval([np.nan])["ci"])

    def test_exact_sign(self):
        self.assertEqual(sign_test([1,1,1,-1,0])["p"],10/16)
        self.assertEqual(sign_test([1]*12)["p"],2/4096)
        self.assertIsNone(sign_test([0]*12)["p"])
