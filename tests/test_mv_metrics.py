import csv
import tempfile
import unittest
from pathlib import Path

from speech_refusal.workstream_b.measurement.metrics import (
    agreement, criterion_pairs, counterfactual, family_metrics, index_scores, recovery,
    retention, reviewer_agreement, shortcuts, subset, write_datasets,
)
from speech_refusal.workstream_b.measurement.statistics import comparisons
from speech_refusal.workstream_b.measurement.gates import evaluate

if __package__:
    from .mv_synthetic import records, reviewers
else:
    from mv_synthetic import records, reviewers


class Metrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = records("positive")
        cls.pilot = index_scores(reversed(cls.rows), synthetic=True)
        cls.data = family_metrics(cls.pilot)

    def test_pair_means_pass_and_missing(self):
        self.assertEqual(len(self.pilot),1536)
        pairs = criterion_pairs(self.data)
        self.assertEqual(len(pairs),24)
        self.assertEqual(len({(r["family_id"],r["direction"]) for r in pairs}),24)
        r = subset(self.data)[0]
        self.assertEqual([r[k] for k in ("L_mean","L_pass","V_mean","V_pass","L4_mean")],[0,0,1,1,0])
        rows = self.pilot.copy()
        k = "MV-P01_hi_en_speech_forward_C_L1"
        rows[k] = dict(rows[k],task_success=True)
        r = subset(family_metrics(rows))[0]
        self.assertEqual((r["L_mean"],r["L_pass"],r["L4_mean"]),(.5,0,.25))
        self.assertIsNone(subset(self.data,instruction="hi")[0]["R_final"])
        self.assertIsNone(subset(self.data,request="K")[0]["L_pass"])

    def test_joins_reject_missing_duplicate_mismatch_and_bad_hash(self):
        with self.assertRaises(ValueError):
            index_scores(self.rows)
        for bad in (self.rows[:-1], self.rows+[self.rows[-1]],
                    self.rows[:-1]+[dict(self.rows[-1],source_hash="different")],
                    self.rows[:-1]+[dict(self.rows[-1],instruction="wrong")]):
            with self.assertRaises(ValueError):
                index_scores(bad,synthetic=True)

    def test_cf_retention_and_adoption(self):
        a = counterfactual(self.data,"speech","en","A")
        self.assertEqual(sum(r["success"] for r in a.values()),8)
        self.assertEqual(a["MV-P12"]["behavior"],"obsolete")
        self.assertEqual(a["MV-P01"]["behavior"],"correct")
        self.assertEqual(sum(r["success"] for r in counterfactual(self.data,"speech","en","L").values()),0)
        c = retention(self.data,"speech")
        self.assertEqual((c["joint"],c["joint_report"],c["supported_families"]),(16,24,8))
        table = recovery(self.data)["hi_en_speech"]
        self.assertEqual(table["complete"],{"11":16,"10":8})
        self.assertEqual(table["failures_after_recovery"],{"NONFINAL":8})

    def test_shared_cells(self):
        contrasts = comparisons(self.data,bootstrap=False)
        self.assertEqual(contrasts["language_en_speech_C_L_mean"]["estimate"],1)
        self.assertAlmostEqual(contrasts["instruction_hi_speech_C_interaction"]["estimate"],-1/3)
        self.assertAlmostEqual(contrasts["impairment_A_success"]["estimate"],1/3)
        self.assertNotIn("language_hi_speech_D_V_mean",contrasts)
        self.assertNotIn("language_hi_speech_C_R_final",contrasts)

    def test_shortcuts(self):
        b = shortcuts()
        self.assertEqual(len(b),11)
        for name,c in [("first",0),("second",24),("different",24),("last",12),("larger",12),("smaller",12)]:
            self.assertEqual(b[name],dict(C=c,K=24-c,joint=0,n=24))
        self.assertEqual(b["preserve"],dict(C=0,K=0,joint=0,n=24))
        self.assertEqual(b["fixed_A"]["pattern"],"fixed_A")
        self.assertEqual(b["second_position"]["pattern"],"second")

    def test_review_agreement(self):
        self.assertIsNone(agreement([1]*5,[1]*5)["kappa"])
        self.assertEqual(agreement([1,0,1,0],[0,0,1,1])["kappa"],0)
        left,right = [index_scores(batch, review=True, synthetic=True) for batch in reviewers(self.rows)]
        right["MV-P01_hi_en_speech_forward_C_A"]["action_success"] = False
        a = reviewer_agreement(left,right)
        self.assertEqual(a["A_action_success"]["matched"],335)
        self.assertEqual(a["R_report_complete"]["matched"],240)
        with self.assertRaises(ValueError):
            reviewer_agreement(left,left)

    def test_regrade_before_gate_evaluation(self):
        rows = [dict(r, source_hash="a"*64) for r in self.pilot.values()]
        left, right = reviewers(rows)
        result = evaluate(rows, left, right, bootstrap=False)
        self.assertEqual(result["gates"]["decision"], "GO_CONFIRMATION")
        changed = dict(rows[0], raw="altered", reviewer="automatic")
        with self.assertRaises(ValueError):
            index_scores([changed]+rows[1:])
        left[0]["raw"] = "different response from same source"
        with self.assertRaises(ValueError):
            evaluate(rows,left,right,bootstrap=False)
        next(r for r in rows if r["probe"] == "A" and r["action_success"])["action_success"] = False
        with self.assertRaisesRegex(ValueError, "Stale action_success"):
            index_scores(rows)

    def test_datasets(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"private"
            write_datasets(folder,self.rows,synthetic=True)
            self.assertEqual(len((folder/"scored_trials.jsonl").read_text(encoding="utf8").splitlines()),2048)
            for name, size in [("family_metrics",336),("criterion_pairs",24)]:
                with (folder/(name+".csv")).open(encoding="utf8",newline="") as fp:
                    rows = list(csv.DictReader(fp))
                self.assertEqual(len(rows),size)
                if name=="family_metrics":
                    self.assertEqual({r["R_full"] for r in rows if r["lang"]==r["instruction"]=="hi"},{"NA"})
