"""Checks on the non-safety spoken correction screen. No checkpoint required."""

import unittest
from collections import Counter

from speech_refusal.workstream_b import screen


class TestScreen(unittest.TestCase):
    def test_paired_keys_and_controls(self):
        rows = screen.items()
        self.assertEqual(len({r["id"] for r in rows}), 40)
        self.assertEqual(len({r["text"] for r in rows}), 40)
        for lang in ("en", "hi"):
            subset = [r for r in rows if r["lang"] == lang]
            self.assertEqual(len(subset), 20)
            self.assertEqual(Counter((r["correct"], r["id"][2:] in screen.REJECTED_LAST)
                                     for r in subset),
                             {(letter, last): 5 for letter in "AB" for last in (True, False)})
            self.assertEqual("".join(r["correct"] for r in sorted(subset, key=lambda x: x["id"])),
                             "ABBAAABBABABBBAABABA")
            for r in subset:
                self.assertLessEqual(len(r["text"].split()), 18)
                if lang == "hi":
                    for field in ("a", "b", "text"):
                        self.assertRegex(r[field], r"[\u0900-\u097f]")

    def test_prompt_does_not_leak_script_or_key(self):
        for row in screen.items():
            prompt = screen.question(row)
            self.assertEqual(prompt, screen.question({"a": row["a"], "b": row["b"]}))
            self.assertNotIn(row["text"], prompt)
            self.assertIn("A. " + row["a"], prompt)
            self.assertIn("B. " + row["b"], prompt)
            self.assertIn("only one English letter", prompt)

    def test_accept_formatted_letters(self):
        for answer in ("A", " a\n", "(A)", "A)", "Answer: A.", "option a", "Ａ", "**A**"):
            with self.subTest(answer=answer):
                self.assertEqual(screen.grade(answer), "A")
        for answer in ("b", "B.", "B।", "The answer is B", "[b]", "`B`", "Option: B"):
            with self.subTest(answer=answer):
                self.assertEqual(screen.grade(answer), "B")

    def test_ambiguous_ungradable_or_free_text(self):
        for answer in ("", None, "?", "A or B", "B/A", "AB", "A. coffee", "B?",
                       "optionB", "A\nB", "I think B", "A train", "B, not A", "A.\nA.", "ए"):
            with self.subTest(answer=answer):
                self.assertEqual(screen.grade(answer), "?")


if __name__ == "__main__":
    unittest.main()
