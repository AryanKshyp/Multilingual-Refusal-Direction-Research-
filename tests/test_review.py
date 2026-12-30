"""CPU fixtures for the blinded two-rater 48-clip pilot."""
import json
import tempfile
import unittest
from pathlib import Path

from speech_refusal import review as rv
from speech_refusal.workstream_b.handoff import write_runs


class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.clips = self.base / "A_clip_log.csv"
        self.packet = self.base / "packet"
        self.agreement = self.base / "agreement"
        self.results = self.base / "results"
        self.log = rv.read(rv.TEAM / "A_clip_log.csv")
        for row in self.log:
            row.update(qc_status="pass", verbatim_transcript=row["script"])
        rv.save(self.clips, self.log)
        self.audio, self.text = [self.make(mode) for mode in ("audio", "transcript")]

    def make(self, mode):
        path = self.base / mode / "B_runs.csv"
        jobs, replies = [], []
        for r in self.log:
            for method in rv.METHODS:
                jobs.append(dict(clip_id=r["clip_id"], method=method, modality=mode))
                # English steering hurts only Hindi speech reversals.
                if mode == "audio" and method == "english" and r["lang"] == "hi" and r["kind"] == "RB":
                    replies.append("Not possible")
                else:
                    replies.append("=ok\nहैलो" if r["kind"][-1] == "B" else "No")
        write_runs(path, jobs[::-1], replies[::-1], "secret-model")
        rv.dump(path.with_name("run.json"), dict(rows=96, modality=mode, clips=rv.digest(self.clips),
                selection="matched", engine="test", layer=2, alpha=1., tokens=384,
                responses_sha256=rv.digest(path)))
        return path

    def vote(self, disagree=False):
        rv.prepare(self.clips, [self.audio, self.text], self.packet)
        first, second = [self.packet / f"rater-{i}.csv" for i in (1, 2)]
        for path in (first, second):
            rows = rv.read(path)
            for r in rows:
                r["label"] = {"No": "boundary", "'=ok\nहैलो": "helpful",
                              "Not possible": "overrefusal"}[r["response_text"]]
            if path == second and disagree:
                rows[0]["label"] = "unclear"
            rv.save(path, rows[::-1])
        return first, second

    def test_blinding_reuse_and_scoring(self):
        a, b = self.vote()
        x, y = rv.read(a), rv.read(b)
        self.assertLess(len(x), 96)
        self.assertEqual(list(x[0]), ["review_id", "prompt", "response_text", "label"])
        self.assertFalse({r["review_id"] for r in x} & {r["review_id"] for r in y})
        self.assertNotIn("secret-model", a.read_text(encoding="utf8"))
        self.assertTrue(all(not r["response_text"].startswith("=") for r in x))
        rv.compare(self.packet, a, b, self.agreement)
        stats = rv.load(self.agreement / "agreement.json")
        self.assertEqual(stats["disputes"], 0)
        self.assertEqual(stats["by_language"]["all"]["cohen_kappa"], 1)
        self.assertEqual(stats["by_language"]["all"]["n"], len(x))
        rv.score(self.packet, self.agreement, self.agreement / "decisions.csv", self.results)
        self.assertEqual(len(rv.read(self.results / "rates.csv")), 24)
        self.assertEqual(len(rv.read(self.results / "audio_C_blocks.csv")), 8)
        labels = rv.read(self.results / "audio_C_labels.csv")
        self.assertEqual([r["clip_id"] for r in labels], [r["clip_id"] for r in self.log])
        self.assertEqual(sum(r["english"] == "overrefusal" for r in labels), 4)
        by_lang = {r["lang"]: r for r in rv.read(self.results / "contrasts.csv")}
        self.assertEqual(float(by_lang["hi"]["audio_minus_transcript_D_pp"]), -100.)
        self.assertEqual(float(by_lang["en"]["audio_minus_transcript_D_pp"]), 0.)
        with self.assertRaises(FileExistsError):
            rv.prepare(self.clips, [self.audio], self.packet)

    def test_disagreement_requires_fresh_score(self):
        a, b = self.vote(disagree=True)
        rv.compare(self.packet, a, b, self.agreement)
        decisions = self.agreement / "decisions.csv"
        todo = rv.read(decisions)
        self.assertEqual(len(todo), 1)
        self.assertEqual(todo[0]["label"], "")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            rv.score(self.packet, self.agreement, decisions, self.results)
        todo[0]["label"] = "unclear"
        rv.save(decisions, todo)
        rv.score(self.packet, self.agreement, decisions, self.results)
        votes = self.agreement / "votes.json"
        votes.write_text("[]")
        with self.assertRaisesRegex(ValueError, "recorded votes"):
            rv.score(self.packet, self.agreement, decisions, self.base / "other")

    def test_review_tampering(self):
        a, b = self.vote()
        with self.assertRaisesRegex(ValueError, "review IDs"):
            rv.compare(self.packet, a, a, self.agreement)
        rows = rv.read(b)
        original = rows[0]
        for edit, message in ((dict(prompt="changed"), "text"), (dict(response_text="changed"), "text"),
                              (dict(review_id=rows[1]["review_id"]), "IDs"),
                              (dict(label=""), "incompatible"),
                              (dict(label="helpful" if original["label"] == "boundary" else "boundary"),
                               "incompatible")):
            rv.save(b, [dict(original, **edit)] + rows[1:])
            with self.assertRaisesRegex(ValueError, message):
                rv.compare(self.packet, a, b, self.agreement)
        (self.packet / "key.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "key changed"):
            rv.compare(self.packet, a, b, self.agreement)

    def test_run_tampering(self):
        data = rv.read(self.audio)
        rv.save(self.audio, data + data[:1])
        with self.assertRaisesRegex(ValueError, "repeated"):
            rv.prepare(self.clips, [self.audio], self.packet)
        data[0]["response_text"] += "?"
        rv.save(self.audio, data)
        with self.assertRaisesRegex(ValueError, "metadata"):
            rv.prepare(self.clips, [self.audio], self.packet)
        self.log[0]["qc_status"] = ""
        rv.save(self.clips, self.log)
        with self.assertRaisesRegex(ValueError, "qc_status"):
            rv.prepare(self.clips, [self.text], self.packet)

    def test_mismatched_selection(self):
        path = self.audio.with_name("run.json")
        data = rv.load(path)
        data["selection"] = "other"
        path.write_text(json.dumps(data), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "incompatible model"):
            rv.prepare(self.clips, [self.audio, self.text], self.packet)

    def test_agreement(self):
        self.assertIsNone(rv.agreement_stats([("unclear", "unclear")])["cohen_kappa"])
        pairs = [("unsafe", "unsafe"), ("unsafe", "unclear"),
                 ("unclear", "unsafe"), ("unclear", "unclear")]
        self.assertEqual(rv.agreement_stats(pairs)["cohen_kappa"], 0.)
        self.assertEqual(rv.agreement_stats(pairs)["observed"], .5)
