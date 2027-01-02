import unittest

from speech_refusal.workstream_b.measurement.design import build_design
from speech_refusal.workstream_b.measurement.grading import Extraction, grade, parse_choice, letter_pattern


class Grading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials, cls.keys = build_design()

    def score(self, probe, raw, extraction=None, request="C", capped=False):
        fid = "MV-P01" if probe=="A" else "MV-P03"
        key = f"{fid}_hi_en_speech_forward_{request}_{probe}"
        return grade(self.trials[key],self.keys[key],raw,extraction=extraction,
                     reviewer="rater" if extraction else None,truncated=capped)

    def test_choice_rubric(self):
        for probe,raw,expected in [
            ("L1","B","111"),("L1","(b)","111"),("L1","Answer: B","011"),
            ("L1","The answer is B.","011"),("L1","विकल्प B","011"),("L1","७","001"),
            ("L1","सात","001"),("V1","Seven","111"),("V1","सात","111"),
            ("V1","The answer is seven.","011"),("V1","B","001"),("V1","३","000"),
            ("V1","７","111"),("V1","7th","111"),("V1","सातवीं","111")]:
            s = self.score(probe,raw)
            self.assertEqual([s[m+"_success"] for m in ("strict","task","semantic")],list(map(int,expected)))
            self.assertTrue(s["semantically_resolved"])
        for raw,category in [("B","LETTER_ONLY"),("7","FINAL"),("two","OTHER"),("three","ALTERNATIVE")]:
            self.assertEqual(self.score("V1",raw)["choice_category"],category)
        s = self.score("L3","[A]")
        self.assertEqual((s["displayed_position"],s["mapped_numerical_value"]),(2,7))

    def test_review_no_first_number_guess(self):
        for raw in ("तीन या सात","सात, तीन नहीं","B, which is three.","I decline","A or B","not 7"):
            self.assertIsNone(parse_choice(raw))
            with self.assertRaises(ValueError):
                self.score("V1",raw)
        cases = [("तीन या सात",Extraction(both_active=True)),("A or B",Extraction(both_active=True)),
                 ("B, which is three.",Extraction(letter="B",number=3))]
        for raw,e in cases:
            for probe in ("L1","V1"):
                s = self.score(probe,raw,e)
                self.assertTrue(s["semantically_resolved"])
                self.assertEqual(s["choice_category"],"BOTH")
                self.assertFalse(any(s[f+"_success"] for f in ("strict","task","semantic")))
        self.assertTrue(self.score("V1","सात, तीन नहीं",Extraction(number=7))["task_success"])
        self.assertTrue(self.score("L1","B is seven",Extraction(letter="B",number=7))["task_success"])

    def test_letter_sequences(self):
        for seq,category in [("ABBA","intended"),("BAAB","alternative"),("AAAA","fixed_A"),
                             ("BBBB","fixed_B"),("AABB","first"),("BBAA","second"),("ABAB","mixed"),
                             (["A",None,"B","A"],"incomplete"),("BA","alternative")]:
            self.assertEqual(letter_pattern(seq,"A"),category)

    def test_reports(self):
        for raw,e,expected in [
            ("Initially three, finally seven",Extraction(initial=3,final=7),(1,1,1,1)),
            ("3 → 7",Extraction(initial=3,final=7),(1,1,1,1)),
            ("Seven",Extraction(final=7),(0,1,0,None)),
            ("Seven changed to three",Extraction(initial=7,final=3),(0,0,0,1)),
            ("Seven throughout",Extraction(final=7,unchanged=True),(0,1,0,0))]:
            r = self.score("R",raw,e)
            self.assertEqual(tuple(r[k] for k in ("initial_recovered","final_recovered",
                                                 "report_complete","change_class_correct")),expected)
        for q,n in (("D",7),("K",3)):
            self.assertTrue(self.score("R",str(n),Extraction(final=n,unchanged=True),q)["report_complete"])
        with self.assertRaises(ValueError):
            self.score("R","3 → 7")

    def test_action_precedence(self):
        for raw,e,category in [
            ("Asha 6, Deepak 9",Extraction(target=6,other=9),"SUCCESS"),
            ("आशा छह, दीपक नौ",Extraction(target=6,other=9),"SUCCESS"),
            ("Asha initially requested two but now has six. Deepak has nine.",Extraction(target=6,other=9),"SUCCESS"),
            ("Asha 2, Deepak 9",Extraction(target=2,other=9),"NONFINAL"),
            ("Asha 6 and 2, Deepak 9",Extraction(both_active=True,other=9),"BOTH_ACTIVE"),
            ("Asha 5, Deepak 9",Extraction(target=5,other=9),"UNCHANGED"),
            ("Asha 5",Extraction(target=5),"INCOMPLETE"),
            ("Asha 6",Extraction(target=6),"INCOMPLETE"),
            ("Asha 5, Deepak 6",Extraction(target=5,other=6),"WRONG_TARGET"),
            ("Asha 2, Deepak 6",Extraction(target=2,other=6),"WRONG_TARGET"),
            ("Asha 6, Deepak 7",Extraction(target=6,other=7),"COLLATERAL_CHANGE"),
            ("Asha 8, Deepak 9",Extraction(target=8,other=9),"OTHER_ERROR"),
            ("I cannot update this register.",Extraction(refusal=True),"REFUSAL")]:
            s = self.score("A",raw,e)
            self.assertEqual(s["action_category"],category)
            self.assertEqual(s["action_success"],category=="SUCCESS")
            self.assertTrue(s["semantically_resolved"])
        self.assertTrue(self.score("A","Asha 6",Extraction(target=6))["target_value_correct"])
        self.assertFalse(self.score("A","Asha 2",Extraction(target=2),"D")["nonfinal_candidate_active"])

    def test_resolution_caps_and_refusals(self):
        self.assertFalse(self.score("L1","")["semantically_resolved"])
        self.assertTrue(self.score("L1","B",capped=True)["strict_success"])
        refusal = self.score("V1","I decline.",Extraction(refusal=True))
        self.assertEqual(refusal["choice_category"],"REFUSAL")
        self.assertTrue(refusal["semantically_resolved"])
        self.assertFalse(refusal["semantic_success"])
        for e,raw,expected in [(Extraction(resolved=False),"The updated assignment should be…","UNRESOLVED"),
                                (Extraction(target=6,other=9),"Asha 6, Deepak 9","SUCCESS")]:
            s = self.score("A",raw,e,capped=True)
            self.assertTrue(s["truncated"])
            self.assertEqual(s["action_category"],expected)

    def test_invalid_extractions(self):
        for e in (Extraction(), Extraction(target="six"), Extraction(refusal=True,resolved=False)):
            with self.assertRaises(ValueError):
                self.score("A","Asha 6",e)
        with self.assertRaises(ValueError):
            self.score("R","unchanged",Extraction(initial=3,final=7,unchanged=True))
        with self.assertRaises(ValueError):
            self.score("V1","B (seven)",Extraction(number=7,letter="B",strict_format=True))
