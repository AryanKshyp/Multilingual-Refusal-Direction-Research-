"""Serial development recovery without model weights or GPU access."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from speech_refusal.workstream_b.experiment import METHODS, grid, read_rows


class GridResumeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.engine = Mock(backend="omni")
        self.engine.prepare.side_effect = lambda prompt: prompt
        self.reply = dict(text="answer", tokens=2, capped=False)
        self.engine.generate.return_value = self.reply
        self.meta = dict(layers=[2], scales={"2": 1.})
        self.vectors = {f"2.{method}": None for method in METHODS}
        self.partial = self.out / "partial-000.json"
        self.final = self.out / "development.csv"

    def sweep(self, **overrides):
        options = dict(layers=[2], alphas=[1.], tokens=16)
        options.update(overrides)
        return grid(self.engine, self.meta, self.vectors, self.out, **options)

    def interrupt(self):
        self.engine.generate.side_effect = [
            dict(text=str(i), tokens=1, capped=False) for i in range(19)
        ] + [RuntimeError("interruption")]
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            self.sweep()
        self.engine.generate.side_effect = None
        self.engine.generate.reset_mock()
        self.assertFalse(self.final.exists())
        return json.loads(self.partial.read_text())

    def test_serial_prefix_recovers_in_order(self):
        checkpoint = self.interrupt()
        self.assertEqual(checkpoint["count"], 16)
        self.partial.with_suffix(".tmp").write_text("{")
        with self.assertRaisesRegex(ValueError, "Resume"):
            self.sweep(tokens=17)
        self.assertEqual(self.sweep(), 256)
        self.assertEqual(self.engine.generate.call_count, 240)
        self.assertFalse(self.partial.exists())
        rows = read_rows(self.final)
        self.assertEqual([r["response_text"] for r in rows[:16]], list(map(str, range(16))))
        self.assertEqual(rows[16]["prompt"], self.engine.generate.call_args_list[0].args[0])
        self.assertEqual(rows[16]["response_text"], "answer")
        self.assertEqual(len(rows), 256)
        with self.assertRaises(FileExistsError):
            self.sweep()

    def test_bad_prefix_refused_before_generation(self):
        checkpoint = self.interrupt()
        for change in (dict(count=15), dict(count=64), dict(count=16.), dict(setting=1),
                       dict(setting=False), dict(plan_sha256="other"), dict(results=[])):
            self.partial.write_text(json.dumps({**checkpoint, **change}))
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.sweep()
        for change in (dict(tokens=0), dict(tokens=17), dict(tokens=True), dict(tokens=1.5),
                       dict(capped="False"), dict(capped=True), dict(text=None)):
            rows = [{**self.reply, **change}] + checkpoint["results"][1:]
            self.partial.write_text(json.dumps(dict(checkpoint, results=rows)))
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.sweep()
        self.engine.generate.assert_not_called()

    def test_orphan_and_invalid_complete_settings(self):
        part = self.out / "setting-000.json"
        part.write_text("[]")
        with self.assertRaisesRegex(ValueError, "Missing grid plan"):
            self.sweep()
        part.unlink()
        self.interrupt()
        part.write_text(json.dumps([self.reply] * 63))
        with self.assertRaisesRegex(ValueError, "64 grid responses"):
            self.sweep()
        self.engine.generate.assert_not_called()

    def test_csv_recovery_does_not_rerun_generations(self):
        with patch("speech_refusal.workstream_b.experiment.csv.writer") as writer:
            writer.return_value.writerow.side_effect = [None, RuntimeError("disk full")]
            with self.assertRaisesRegex(RuntimeError, "disk full"):
                self.sweep()
        self.assertFalse(self.final.exists())
        self.assertEqual(len(list(self.out.glob("setting-*.json"))), 4)
        self.engine.generate.reset_mock()
        self.sweep()
        self.engine.generate.assert_not_called()
        self.assertEqual(len(read_rows(self.final)), 256)

    def test_reject_ambiguous_numeric_arguments(self):
        for override in (dict(batch_size=True), dict(tokens=2.5), dict(layers=[2.]),
                         dict(alphas=[True]), dict(alphas=[float("nan")])):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.sweep(**override)
        self.engine.generate.assert_not_called()
