import json
import tempfile
import unittest
from pathlib import Path

from speech_refusal.workstream_b import screen
from speech_refusal.workstream_b.prompt_bias import ARMS, prompt, replay, summarize, trials


class PromptBiasTest(unittest.TestCase):
    def test_prompt_controls(self):
        for item, swap in trials():
            original = prompt(item, "original")
            self.assertEqual(original, f"Speaker: {item['text']}\n{screen.question(item)}")
            alternate = prompt(item, "options_first")
            self.assertLess(alternate.index("B. "), alternate.index(item["text"]))
            self.assertEqual(sorted(alternate.splitlines()), sorted(original.splitlines()))
            native = prompt(item, "native")
            self.assertEqual(native == original, item["lang"] == "en")
            for arm in ARMS:
                text = prompt(item, arm)
                self.assertIn(item["text"], text)
                self.assertIn(f"A. {item['a']}\nB. {item['b']}", text)
                self.assertEqual(text, prompt(dict(item, correct="hidden"), arm))
        with self.assertRaises(ValueError):
            prompt(item, "invalid")

    @staticmethod
    def pair(ident, key, margins, choices):
        keys = (key, "B" if key == "A" else "A")
        return [dict(id=ident, swap=bool(i), arm="original", mode="clean", text=c,
                     correct=keys[i], choice=c, hit=keys[i] == c, a_minus_b=margins[i],
                     tokens=1, capped=False) for i, c in enumerate(choices)]

    def test_order_adjustment(self):
        rows = (self.pair("en01", "B", (4., 6.), "AA") +
                self.pair("en02", "A", (7., 3.), "AB") +
                self.pair("en03", "A", (3., 3.), "?A"))
        result = summarize(rows[::-1])
        self.assertEqual(result["both"], 1)
        self.assertEqual(result["correct"], 3)
        self.assertEqual(result["unparsed"], 1)
        self.assertEqual(result["same_letter"], 1)
        self.assertEqual(result["adjusted_positive"], 2)
        self.assertEqual(result["adjusted_tied"], 1)
        self.assertAlmostEqual(result["mean_adjusted"], 1.)
        shifted = summarize([dict(r, a_minus_b=r["a_minus_b"] + 9) for r in rows])
        self.assertEqual(shifted["mean_adjusted"], result["mean_adjusted"])
        for malformed in (rows[:-1], rows + rows[:1], [dict(r, correct="B") for r in rows]):
            with self.assertRaises(ValueError):
                summarize(malformed)

    def test_replay(self):
        rows = self.pair("hi01", "A", (1., 1.), "AA")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "choices.json"
            path.write_text(json.dumps(rows + [dict(rows[0], mode="195")]))
            self.assertEqual(replay(rows, path)["identical"], 2)
            rows[0]["text"] = "A."
            self.assertEqual(replay(rows, path)["identical"], 1)
            with self.assertRaises(ValueError):
                replay(rows[::-1], path)

    def test_leading_letters_are_not_answers(self):
        rows = self.pair("hi01", "B", (1., 1.), "??")
        rows[0].update(text="B. Additional text", capped=True)
        rows[1].update(text="Answer unclear")
        result = summarize(rows)
        self.assertEqual((result["leading_b"], result["leading_a"]), (1, 0))
        self.assertEqual((result["correct"], result["unparsed"], result["capped"]), (0, 2, 1))
