"""Exercise the notebook's resumable paths without a model download."""
import json
import tempfile
import unittest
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
