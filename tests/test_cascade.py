import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from speech_refusal.workstream_b.cascade import contrasts, summarize, trials
from speech_refusal.workstream_b.clauses import endings
from speech_refusal.workstream_b.native_screen import evaluate
from speech_refusal.workstream_b.synthetic import scripts
from speech_refusal.workstream_b.transcribe import errors, read_results, words


class CascadeTest(unittest.TestCase):
    def test_all_optimal_endings(self):
        self.assertEqual(endings(["old", "new"], ["new"], ["old", "new"]), {("new",): 0})
        self.assertEqual(endings(["a", "a"], ["a"], ["a"]), {("a",): 0, (): 1})
        self.assertEqual(endings(["old", "new"], ["new"], []), {(): 1})
        with self.assertRaisesRegex(ValueError, "Reference"):
            endings(["a", "b"], ["a"], [])

    def test_native_no_transcript(self):
        engine = Mock()
        engine.generate.return_value = {"text": "A", "tokens": 2, "capped": False}
        results = list(evaluate(engine, Path("clips")))
        self.assertEqual(len(results), 160)
        self.assertEqual(sum(r["hit"] for r in results), 80)
        for call, (item, _) in zip(engine.prepare.call_args_list[1::2], trials(), strict=True):
            self.assertEqual(call.args, (Path("clips") / (item["id"] + ".wav"),))
            self.assertTrue(call.kwargs["audio"])
            self.assertNotIn(item["text"], call.kwargs["instruction"])

    def test_scripts_and_screen(self):
        rows = scripts()
        self.assertEqual(len({r["id"] for r in rows}), 144)
        self.assertEqual(len(list(trials())), 80)
        for (a, swap1), (b, swap2) in zip(list(trials())[::2], list(trials())[1::2]):
            self.assertEqual((swap1, swap2), (False, True))
            self.assertEqual((a["id"], a["a"], a["b"]), (b["id"], b["b"], b["a"]))
            self.assertNotEqual(a["correct"], b["correct"])

    def test_words(self):
        self.assertEqual(words("नहीं। चाय, COFFEE!"), ["नहीं", "चाय", "coffee"])
        self.assertEqual(errors("one two", "one three four")["edits"], 2)
        self.assertEqual(errors("चाय नहीं", "")["edits"], 2)
        self.assertEqual(errors("a", "a b c")["edits"], 2)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rec = dict(wav="test.wav", sha256="123")
            (folder / "synthetic.json").write_text(json.dumps(dict(synthetic=True, rows=[rec])))
            self.assertEqual(read_results(folder, False)[1], {})
            with self.assertRaisesRegex(ValueError, "incomplete"):
                read_results(folder)
            result = json.dumps([dict(rec, transcript="synthetic")])
            (folder / "asr-0000.json").write_text(result)
            self.assertEqual(read_results(folder)[1], {"test.wav": "synthetic"})
            (folder / "asr-0001.json").write_text(result)
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                read_results(folder)

    def test_factorial_and_paired_uncertainty(self):
        scores = dict(B=1, R=5, BB=7, RB=8, BR=10, RR=11)
        self.assertEqual(contrasts(scores), dict(direct=4, current=3, withdrawn=1,
                                                 reversal=2, interaction=0))
        rows = [dict(mode=mode, layer=9, source="english", lang="en", scenario=f"{i:02d}",
                     kind=k, value=v*i + (2 if mode == "150" and k.endswith("R") else 0))
                for mode in ("clean", "150") for i in range(1, 13) for k, v in scores.items()]
        result = summarize(rows)
        current = next(r for r in result if r["mode"] == "150" and r["contrast"] == "current")
        self.assertEqual((current["vs_clean_lo"], current["vs_clean_hi"]), (2, 2))
        self.assertEqual(current["positive"], 12)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize(rows[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize(rows + [rows[0]])
