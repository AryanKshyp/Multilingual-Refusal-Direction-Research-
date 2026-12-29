"""Exercise the notebook's resumable paths without a model download."""
import csv
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from speech_refusal.workstream_b import lab
from speech_refusal.workstream_b.report import grid_rows


class LabTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.engine = Mock()
        self.engine.metadata.return_value = dict(backend="omni-test")
        self.engine.generate.return_value = dict(text="A", tokens=2, capped=False)
        self.layers = [10, 14, 19, 23]
        self.meta = dict(layers=self.layers, scales={str(i): 1. for i in self.layers}, seed=17)
        self.vectors = {f"{i}.{name}": torch.ones(1) for name in lab.METHODS for i in self.layers}
        (self.root / "fit").mkdir()
        lab.save(self.root / "fit" / "fit.json", self.meta)

    def test_restart_and_refuse_mismatch(self):
        folder = self.root / "test"
        config = dict(rate=150)
        compute = Mock(side_effect=[[1], RuntimeError("lost VM")])
        with self.assertRaisesRegex(RuntimeError, "lost VM"):
            lab.checkpoint(folder, config, ["a", "b"], compute)
        retry = Mock(return_value=[2])
        self.assertEqual(lab.checkpoint(folder, config, ["a", "b"], retry), [1, 2])
        retry.assert_called_once_with("b")
        with self.assertRaisesRegex(ValueError, "configuration"):
            lab.checkpoint(folder, dict(rate=195), ["a", "b"], retry)

    @patch.object(lab, "validate_clips", return_value={"en01": "mock"})
    def test_screen(self, validate):
        out = self.root / "screen"
        rows = lab.assess(self.engine, self.root, out, True)
        self.assertEqual(len(rows), 4)
        self.assertEqual(self.engine.generate.call_count, 176)
        self.assertTrue(all(r["correct_of_40"] == 20 and r["both_of_20"] == 0 for r in rows))
        lab.assess(self.engine, self.root, out, True)
        self.assertEqual(self.engine.generate.call_count, 176)
        with self.assertRaises(ValueError):
            lab.assess(self.engine, self.root, out, False)

    def test_feature_grid(self):
        self.engine.features.return_value = {i: torch.ones(1) for i in self.layers}
        results = lab.project(self.engine, self.root, self.root, lab.scripts(), self.meta, self.vectors, {})
        self.assertEqual(len(results), 240)
        self.assertEqual(self.engine.features.call_count, 288)
        self.assertTrue(all(r["mean"] == r["vs_clean"] == 0 for r in results))

    def test_review_retry_and_stop(self):
        with patch("speech_refusal.workstream_b.__main__.blind_grid", side_effect=RuntimeError("quota")):
            with self.assertRaisesRegex(RuntimeError, "quota"):
                lab.develop(self.engine, self.root, self.meta, self.vectors)
        self.assertEqual(self.engine.generate.call_count, 2368)
        lab.develop(self.engine, self.root, self.meta, self.vectors)
        lab.develop(self.engine, self.root, self.meta, self.vectors)
        self.assertEqual(self.engine.generate.call_count, 2368)
        run, rows = grid_rows(self.root / "dev")
        self.assertEqual((run["review_rows"], len(rows)), (64, 2368))
        (self.root / "selected").mkdir()
        chosen = dict(layer=-1, alpha=0, tokens=384, fit_sha256=run["fit_sha256"],
                      grid_sha256=run["grid_sha256"])
        lab.save(self.root / "selected" / "selection.json", chosen)
        with self.assertRaisesRegex(ValueError, "baseline won"):
            lab.pilot(self.engine, self.root, self.root / "unused", self.meta, self.vectors)

    def test_zero_guard(self):
        plain = dict(ids=[1], logits=torch.tensor([0.]), applications=0)
        zero = dict(plain, applications=1)
        path = self.root / "probe"
        path.write_text("test")
        self.engine.generate.side_effect = [plain, zero, zero]
        with self.assertRaisesRegex(RuntimeError, "intervention"):
            lab.audit_audio(self.engine, path, self.meta, self.vectors)

    def test_pilot_two_modalities_and_recovery(self):
        # Distinct generated tones exercise file handling only.
        with (lab.TEAM / "A_clip_log.csv").open(encoding="utf-8-sig", newline="") as f:
            clips = list(csv.DictReader(f))
        log = self.root / "clips.csv"
        for i, row in enumerate(clips):
            name = row["clip_id"] + ".wav"
            row.update(wav_path=name, qc_status="pass", verbatim_transcript=row["script"])
            with wave.open(str(self.root / name), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "test"))
                wav.writeframes(bytes([i+1, 2, 0, 0])*400)
        with log.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=clips[0])
            writer.writeheader()
            writer.writerows(clips)
        (self.root / "dev").mkdir()
        (self.root / "selected").mkdir()
        lab.save(self.root / "dev/run.json", dict(grid_sha256="test", rows=2368, tokens=384))
        chosen = dict(layer=19, alpha=1., tokens=384, grid_sha256="test",
                      fit_sha256=lab.digest(self.root / "fit/fit.json"))
        lab.save(self.root / "selected/selection.json", chosen)
        for _ in range(2):
            lab.pilot(self.engine, self.root, log, self.meta, self.vectors)
        self.assertEqual(self.engine.generate.call_count, 192)
        for mode in ("audio", "transcript"):
            folder = self.root / ("pilot-" + mode)
            self.assertEqual(lab.read(folder / "run.json")["rows"], 96)
            with (folder / "B_runs.csv").open(encoding="utf-8-sig", newline="") as f:
                output = list(csv.DictReader(f))
            self.assertEqual(len(output), 96)
            self.assertEqual({r["modality"] for r in output}, {mode})
