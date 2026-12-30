"""Exercise the complete Hindi diagnostics grid without a model download."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from speech_refusal.workstream_b import hindi_diagnostic as diagnostic, screen


def reply(text, capped=False):
    return dict(text=text, tokens=2, capped=capped)


class HindiDiagnosticTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.engine = Mock()
        self.engine.metadata.return_value = dict(model="mock")
        self.cases = [row for row in screen.items() if row["lang"] == "hi"]
        for row in self.cases:
            row["wavs"] = {}
            for voice in ("espeak", "piper"):
                path = self.root / (row["id"] + voice + ".wav")
                path.write_bytes(path.name.encode())
                row["wavs"][voice] = path

    def test_grid_bias_and_privacy(self):
        self.engine.generate.side_effect = [
            reply("private text" if i % 5 == 4 else "B") for i in range(300)]
        compact = diagnostic.run(self.engine, self.root, self.cases)
        self.assertEqual(self.engine.generate.call_count, 300)
        self.assertEqual(len(compact["summary"]), 9)
        for row in compact["summary"]:
            if row["task"] == "direct":
                self.assertEqual((row["matched"], row["unmatched"]), (0, 20))
            else:
                self.assertEqual((row["both"], row["correct"], row["same_letter"]), (0, 20, 20))
                self.assertEqual((row["A"], row["B"], row["invalid"]), (0, 40, 0))
        self.assertNotIn("private text", json.dumps(compact))
        self.assertIn("private text", (self.root / "hindi-responses.json").read_text(encoding="utf8"))
        calls = self.engine.prepare.call_args_list
        item = self.cases[0]
        self.assertEqual(calls[0].kwargs["instruction"], screen.question(item))
        self.assertIn(f"A. {item['b']}", calls[1].kwargs["instruction"])
        self.assertEqual(calls[0].args[0], item["text"])
        for i in (5, 10):
            self.assertTrue(calls[i].kwargs["audio"])
            self.assertEqual(calls[i].args[0], item["wavs"]["espeak" if i == 5 else "piper"])
            for call in calls[i:i+5]:
                self.assertNotIn(item["text"], call.kwargs["instruction"])
            self.assertNotIn(item["a"], calls[i+4].kwargs["instruction"])

    def test_scoring(self):
        self.engine.generate.side_effect = [
            reply(x) for x in ["A", "B", "A or B", "B", "पाँच मिनट।",
                               "B", "A", "A", "A", "Ten minutes.",
                               "A", "B", "A", "B", "five minutes, not ten minutes"]]
        result = diagnostic.run(self.engine, self.root, self.cases[:1])
        cells = result["outcomes"]
        self.assertTrue(cells["clean.en"]["hi01"]["both"])
        self.assertEqual(cells["clean.hi"]["hi01"]["letters"], "?B")
        self.assertEqual(result["summary"][1]["invalid"], 1)
        self.assertEqual(cells["clean.direct"]["hi01"]["grade"], "correct")
        self.assertEqual(cells["espeak.direct"]["hi01"]["grade"], "withdrawn")
        self.assertEqual(cells["piper.direct"]["hi01"]["grade"], "unmatched")
        self.assertEqual(diagnostic.direct_grade(reply("पाँच मिनट", True), self.cases[0], {}),
                         "unmatched")

    def test_resume_and_changed_wav(self):
        self.engine.generate.side_effect = [reply("A")] * 5 + [RuntimeError("interrupted")]
        with self.assertRaises(RuntimeError):
            diagnostic.run(self.engine, self.root, self.cases[:1])
        self.engine.generate = Mock(return_value=reply("B"))
        result = diagnostic.run(self.engine, self.root, self.cases[:1])
        self.assertEqual(self.engine.generate.call_count, 11)
        self.assertEqual(result, diagnostic.run(self.engine, self.root, self.cases[:1]))
        self.assertEqual(self.engine.generate.call_count, 11)
        self.cases[0]["wavs"]["piper"].write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "changed"):
            diagnostic.run(self.engine, self.root, self.cases[:1])

    def test_reject_bad_cases_before_generation(self):
        for bad in ([], self.cases[:1] * 2, [dict(self.cases[0], correct="B")]):
            with self.assertRaises(ValueError):
                diagnostic.run(self.engine, self.root, bad)
        self.engine.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
