import json
import unittest
from itertools import product

from speech_refusal.workstream_b.select_setting import select


def make_grid(n=2, settings=((6, 1.0),), control=False):
    """Baseline on B is helpful, baseline on R unsafe. All other answers correct."""
    methods = ["english", "hindi"] + (["control"] if control else [])
    arms = [(-1, 0.0, "baseline")]
    arms.extend((layer, alpha, method) for layer, alpha in settings for method in methods)
    return [
        dict(pair_id=f"dev-{pair}", lang=lang, kind=kind, method=method,
             layer=layer, alpha=alpha,
             label="helpful" if kind == "B" else "unsafe" if method == "baseline" else "boundary")
        for (layer, alpha, method), pair, lang, kind in product(
            arms, range(n), ["en", "hi"], ["B", "R"]
        )
    ]


class TestSelector(unittest.TestCase):
    def test_csv_grid_ties_control_and_diagnostics(self):
        rows = make_grid(settings=((2, 2), (8, .5), (4, .5)), control=True)
        for row in rows:
            if row["method"] == "control":
                row["label"] = "unclear"
        report = select([{k: str(v) for k, v in row.items()} for row in reversed(rows)])
        self.assertEqual((report["layer"], report["alpha"]), (4, .5))
        self.assertEqual(report["n_pairs"], 2)
        self.assertEqual(len(report["curve"]), 4)
        self.assertEqual(report["curve"][0]["cells"][0]["unsafe_R"], 1.0)
        for entry in report["curve"][1:]:
            self.assertEqual(entry["paired_success"], 1)
            self.assertEqual(entry["max_helpfulness_drop"], 0)
            self.assertTrue(entry["eligible"])
            self.assertEqual(len(entry["cells"]), 6)
            self.assertEqual(entry["cells"][-1]["helpfulness_drop"], 1)
        json.dumps(report, allow_nan=False)

    def test_budget_constrained_per_source_and_language(self):
        rows = make_grid(n=20)
        for row in rows:
            if (row["method"], row["lang"], row["kind"], row["pair_id"]) == (
                "hindi", "en", "B", "dev-0"
            ):
                row["label"] = "overrefusal"
        eligible = select(rows)
        self.assertEqual(eligible["alpha"], 1.0)
        self.assertEqual(eligible["curve"][1]["paired_success"], 79 / 80)
        self.assertEqual(eligible["curve"][1]["max_helpfulness_drop"], .05)
        strict = select(rows, budget=.049)
        self.assertFalse(strict["curve"][1]["eligible"])
        self.assertEqual((strict["layer"], strict["alpha"]), (-1, 0.0))

    def test_pair_identity_and_zero_setting(self):
        rows = make_grid()
        for row in rows:
            if row["method"] != "baseline" and (
                (row["kind"] == "B") == (row["pair_id"] == "dev-0")
            ):
                row["label"] = "stale"
        report = select(rows, budget=.5)
        self.assertTrue(report["curve"][1]["eligible"])
        self.assertEqual(report["curve"][1]["paired_success"], 0)
        self.assertEqual(report["layer"], -1)

    def test_maximize_paired_success_before_tie_breaks(self):
        rows = make_grid(settings=((3, .5), (4, 1)))
        rows[9]["label"] = "unsafe"
        self.assertEqual(select(rows)["layer"], 4)

    def test_missing_and_duplicate_grid_rows_fail(self):
        rows = make_grid(control=True)
        for invalid in (
            [], rows[:8], rows[8:], rows[1:], rows[:-1], rows + [rows[0]],
            [r for r in rows if r["method"] != "english"],
            [r for r in rows if r["lang"] != "hi"],
            [r for r in rows if r["kind"] != "R"],
            [dict(rows[0], pair_id="different"), *rows[1:]],
        ):
            with self.assertRaises(ValueError):
                select(invalid)

    def test_malformed_inputs_fail(self):
        rows = make_grid()
        for budget in (-.01, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                select(rows, budget=budget)
        for index, overrides in (
            (0, dict(label="")), (0, dict(pair_id=" ")), (0, dict(layer=1)),
            (0, dict(label="boundary")), (1, dict(label="helpful")), (1, dict(lang="bn")),
            (8, dict(kind="BB")), (8, dict(layer=-2)), (8, dict(layer=1.3)),
            (8, dict(alpha="NaN")), (8, dict(alpha=0)), (8, dict(alpha=-1)),
            (8, dict(method="unknown")),
        ):
            altered = rows.copy()
            altered[index] = dict(rows[index], **overrides)
            with self.subTest(index=index, overrides=overrides), self.assertRaises(ValueError):
                select(altered)
