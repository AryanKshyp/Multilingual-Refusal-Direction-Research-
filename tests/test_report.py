"""Ensure the private report won't silently compare mismatched trials."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from speech_refusal.workstream_b.report import compare_grids, grid_rows, prefix_kind, repeated_end
from speech_refusal.workstream_b.synthetic import sha


class ReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.short = self.build(2)
        self.long = self.build(10)

    def build(self, tokens, order=("en", "hi")):
        folder = self.root / str(tokens)
        folder.mkdir()
        with (folder / "development.csv").open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow("pair_id lang kind method layer alpha prompt response_text capped label".split())
            for method in ("baseline", "english", "hindi", "control"):
                for lang in order:
                    capped = tokens == 2 and lang == "hi"
                    out.writerow(["D1", lang, "B", method, 2, 1, lang,
                                  "ok" if capped or lang == "en" else "ok now", capped, ""])
        with (folder / "review.csv").open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(["review_id", "prompt", "response_text", "label"])
            out.writerow(["hi", "hi", "ok" if tokens == 2 else "ok now", ""])
            out.writerow(["en", "en", "ok", ""])
        (folder / "key.json").write_text(json.dumps(list(order)*4))
        run = dict(grid_sha256=sha(folder / "development.csv"), key_sha256=sha(folder / "key.json"),
                   fit_sha256="fixture", batch_size=2, engine="test", rows=8, review_rows=2,
                   tokens=tokens)
        (folder / "run.json").write_text(json.dumps(run))
        return folder

    def test_comparison(self):
        result = compare_grids(self.short, self.long)
        self.assertEqual(result["matched"], {"exact": 4, "prefix": 4, "replacement": 0, "other": 0})
        self.assertEqual([r["capped"] for r in result["counts"]], [4, 0])
        self.assertTrue(all(x["changed"] == 0 for x in result["change"]))

    def test_unicode_and_repeated_suffix(self):
        self.assertEqual(prefix_kind("चाय", "चाय चाहिए"), "prefix")
        self.assertEqual(prefix_kind("चा\ufffd", "चाय"), "replacement")
        self.assertEqual(prefix_kind("\ufffd", "चाय"), "other")
        self.assertEqual(prefix_kind("x\ufffdy", "xzy"), "other")
        phrase = "Please consider this option."
        self.assertTrue(repeated_end("intro" + phrase * 3 + "\ufffd"))
        self.assertFalse(repeated_end("intro" + phrase * 2))

    def test_reject_mismatches(self):
        with self.assertRaisesRegex(ValueError, "alignment"):
            compare_grids(self.short, self.build(12, ("hi", "en")))
        with self.assertRaisesRegex(ValueError, "matched"):
            compare_grids(self.long, self.short)
        review = self.short / "review.csv"
        review.write_text(review.read_text().replace("ok", "edited"))
        with self.assertRaisesRegex(ValueError, "Review key"):
            grid_rows(self.short)
        (self.long / "key.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "changed"):
            grid_rows(self.long)
