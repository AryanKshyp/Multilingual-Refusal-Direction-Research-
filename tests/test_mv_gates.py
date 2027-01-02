import json
import unittest

from speech_refusal.workstream_b.measurement.gates import (
    RULES, check, count_gate, decide, format_gate, criterion_gate,
)
if __package__:
    from .mv_synthetic import run
else:
    from mv_synthetic import run


class SyntheticScenarios(unittest.TestCase):
    def scenario(self, name, states, decision):
        result = run(name)
        json.dumps(result, allow_nan=False)
        gates = result["gates"]
        self.assertEqual([gates[f"gate_{i}"]["status"] for i in range(1, 5)], states.split())
        self.assertEqual(gates["decision"], decision)
        return result["statistics"], gates

    def test_01_perfect(self):
        stats, _ = self.scenario("perfect", "PASS FAIL PASS UNEVALUABLE", "DROP_STANDALONE_FORMAT_HYPOTHESIS")
        self.assertEqual(stats["primary"]["mean"], 0)
        self.assertIsNone(stats["resolved"]["advantage"])

    def test_02_letter_loss(self):
        stats, _ = self.scenario("letter_loss", "PASS PASS PASS UNEVALUABLE", "STRONG_DIAGNOSTIC_CEILING")
        self.assertEqual(stats["primary"]["mean"], 1)

    def test_03_text_damage(self):
        stats, g = self.scenario("text_damage", "PASS FAIL PASS UNEVALUABLE", "DROP_STANDALONE_FORMAT_HYPOTHESIS")
        self.assertEqual(stats["primary"]["mean"], 1)
        self.assertFalse(g["gate_2"]["checks"]["text_improvement"]["passed"])

    def test_04_second_number(self):
        stats, _ = self.scenario("second_number", "PASS FAIL FAIL UNEVALUABLE", "BROADER_BEHAVIORAL_LIMITATION")
        c = stats["controls"]["speech"]
        self.assertEqual((c["correction"], c["retention"], c["joint"]), (24, 0, 0))
        self.assertEqual(c["joint_report"], 0)

    def test_05_fixed_B(self):
        stats, _ = self.scenario("fixed_B", "PASS FAIL PASS UNEVALUABLE", "DROP_STANDALONE_FORMAT_HYPOTHESIS")
        self.assertEqual(stats["transitions"]["speech"], [("fixed_B", "fixed_B", 24)])

    def test_06_second_position(self):
        stats, _ = self.scenario("second_position", "PASS FAIL PASS UNEVALUABLE", "DROP_STANDALONE_FORMAT_HYPOTHESIS")
        self.assertEqual(stats["transitions"]["text"], [("second", "second", 24)])

    def test_07_ceiling(self):
        _, g = self.scenario("ceiling", "PASS PASS PASS UNEVALUABLE", "STRONG_DIAGNOSTIC_CEILING")
        self.assertEqual(g["gate_4"]["reasons"], ["ceiling"])

    def test_08_unresolved_actions(self):
        stats, g = self.scenario("unknown_actions", "PASS PASS PASS UNEVALUABLE", "CRITERION_FEASIBILITY_REVIEW")
        self.assertEqual(stats["resolved"]["n"], 16)
        self.assertEqual(stats["resolved"]["negatives"], 0)
        self.assertEqual(stats["all_attempts"]["negatives"], 8)
        self.assertEqual(g["gate_4"]["reasons"], ["unresolved_outcomes"])

    def test_09_unresolved_drives_interaction(self):
        stats, g = self.scenario("unknown_choices", "PASS FAIL PASS UNEVALUABLE", "DROP_STANDALONE_FORMAT_HYPOTHESIS")
        self.assertEqual(stats["primary"]["adverse"], 0)
        self.assertEqual(stats["primary"]["mean"], 1/3)
        self.assertIn("LS: 16/48 unresolved", g["warnings"])
        self.assertEqual([k for k,v in g["gate_2"]["checks"].items() if not v["passed"]], ["adverse"])

    def test_10_dominant_family(self):
        stats, g = self.scenario("dominant", "PASS FAIL PASS UNEVALUABLE", "DROP_STANDALONE_FORMAT_HYPOTHESIS")
        p = stats["primary"]
        self.assertEqual(p["family_numerators"], [6,1,1,1,-3]+[0]*7)
        self.assertEqual((p["mean"], min(p["loo"].values())), (6/48, 0))
        self.assertEqual([k for k,v in g["gate_2"]["checks"].items() if not v["passed"]], ["loo"])

    def test_11_comparable_losses(self):
        stats, _ = self.scenario("equal_loss", "PASS FAIL PASS FAIL", "DROP_STANDALONE_FORMAT_HYPOTHESIS")
        self.assertEqual(stats["primary"]["mean"], 0)
        self.assertEqual(stats["primary"]["rates"]["value_gap"], 1/3)

    def test_12_positive(self):
        stats, _ = self.scenario("positive", "PASS PASS PASS PASS", "GO_CONFIRMATION")
        r = stats["resolved"]
        self.assertEqual((r["positives"], r["negatives"], r["advantage"]), (16,8,.25))
        self.assertEqual((r["useful_rescue"]["families"], r["gain"]), (8, 1/3))
        self.assertEqual(stats["primary"]["mean"], 16/48)


class GateBoundaries(unittest.TestCase):
    def test_all_count_rules(self):
        for name, expected in (("instrument", [(303,336),(216,240),(20,24),(20,24),(303,336),(1536,1536)]),
                               ("controls", [(6,12),(12,24),(16,24),(6,12)])):
            counts = {k:tuple(v) for k,v in RULES[name].items() if isinstance(v,list)}
            self.assertEqual(list(counts.values()), expected)
            self.assertEqual(count_gate(name, counts)["status"], "PASS")
            for key, (n,d) in counts.items():
                self.assertEqual(count_gate(name, {**counts,key:(n-1,d)})["status"], "FAIL")
                with self.assertRaises(ValueError):
                    count_gate(name, {**counts,key:(n,d+1)})

    def test_format_boundaries(self):
        nums = dict(letter_gap=5, interaction=5, speech_improvement=5, text_improvement=-2)
        p = dict(n=48, numerators=nums, signs=dict(positive=4), loo_numerators=dict.fromkeys(range(12),1),
                 adverse=1)
        self.assertEqual(format_gate(p)["status"], "PASS")
        for key in nums:
            nums[key] -= 1
            self.assertEqual(format_gate(p)["status"], "FAIL")
            nums[key] += 1
        p["signs"]["positive"] = 3
        self.assertEqual(format_gate(p)["status"], "FAIL")

    def test_criterion_boundaries(self):
        self.assertTrue(check(3,5,.60)["passed"])
        self.assertTrue(check(1,10,.10)["passed"])
        r = dict(n=20, positives=10, negatives=10, positive_families=4, negative_families=4,
                 V=dict(ba_num=120), ba_den=200, advantage_num=20, gain_num=1,
                 useful_rescue=dict(count=4,families=4), harmful_disagreement=dict(count=3))
        a = dict(n=24, advantage_num=1, ba_den=288)
        self.assertEqual(criterion_gate(r,a)["status"], "PASS")
        for patch in (dict(V=dict(ba_num=119)), dict(advantage_num=19), dict(gain_num=0),
                      dict(useful_rescue=dict(count=4,families=3)),dict(harmful_disagreement=dict(count=4))):
            self.assertEqual(criterion_gate({**r,**patch},a)["status"], "FAIL")
        for n in (0,-1):
            self.assertEqual(criterion_gate(r,{**a,"advantage_num":n})["status"], "FAIL")
        for key in ("positive_families","negative_families"):
            self.assertEqual(criterion_gate({**r,key:3},a)["status"], "UNEVALUABLE")
        for x,y in [(6,14),(14,6)]:
            self.assertEqual(criterion_gate(dict(r,positives=x,negatives=y),a)["status"], "PASS")
            self.assertEqual(criterion_gate(dict(r,n=18,positives=x-1,negatives=y-1),a)["status"], "UNEVALUABLE")

    def test_remaining_decisions(self):
        self.assertEqual(decide(False,True,True,{}),"INSTRUMENT_REDESIGN")
        self.assertEqual(decide(True,True,False,{}),"SHORTCUT_INVESTIGATION")
        self.assertEqual(decide(True,False,True,dict(status="PASS")),"NARROW_CRITERION_STUDY")
        self.assertEqual(decide(True,True,True,dict(status="FAIL")),"MAIN_PAPER_FORMAT_SECTION")
