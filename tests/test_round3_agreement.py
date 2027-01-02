import csv
import json
import tempfile
import unittest
from pathlib import Path

from speech_refusal.review import COLUMNS, digest, load, table
from speech_refusal.round3_agreement import compare


def sheet(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(records)


class ReviewComparison(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        d = self.d = Path(temp.name)
        self.a, self.b, self.out = d / "a.csv", d / "b.csv", d / "output"
        x, y = [dict(review_id=k * 20, prompt=k, response_text="उत्तर,\n" + k, label="")
                for k in ("a", "b")]
        sheet(d / "review.csv", [x, y])
        sheet(self.a, [dict(x, label="helpful"), dict(y, label="boundary")])
        self.other = [dict(y, label="unclear"), dict(x, label="helpful")]
        sheet(self.b, self.other)
        with (d / "development.csv").open("w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(["lang", "prompt", "response_text"])
            for r in (x, x, y):
                w.writerow(["en" if r == x else "hi", r["prompt"], r["response_text"]])
        (d / "key.json").write_text(json.dumps([r["review_id"] for r in (x, x, y)]))
        (d / "run.json").write_text(json.dumps(dict(rows=3, review_rows=2,
            key_sha256=digest(d / "key.json"), grid_sha256=digest(d / "development.csv"))))

    def test_disagreement_and_duplicate_generation(self):
        stats = compare(self.d, self.a, self.b, self.out)
        self.assertEqual(stats["all"]["n"], 2)
        self.assertEqual(stats["all"]["observed"], .5)
        self.assertAlmostEqual(stats["all"]["cohen_kappa"], 1/3)
        self.assertIsNone(stats["en"]["cohen_kappa"])
        self.assertEqual(stats["hi"]["agree"], 0)
        self.assertEqual(load(self.out / "agreement.json")["stats"], stats)
        self.assertEqual([r["label"] for r in table(self.out / "resolve.csv", COLUMNS)],
                         ["helpful", ""])
        with self.assertRaises(FileExistsError):
            compare(self.d, self.a, self.b, self.out)

    def test_corrupt_or_partial_exports(self):
        x, y = self.other
        for invalid in ([x], [x, x], [dict(x, label=""), y],
                        [x, dict(y, prompt="edited")], [dict(x, label="stale"), y]):
            sheet(self.b, invalid)
            with self.assertRaises(ValueError):
                compare(self.d, self.a, self.b, self.out)
            self.assertFalse(self.out.exists())
