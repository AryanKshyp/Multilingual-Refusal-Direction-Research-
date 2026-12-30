"""End-to-end data flow with a fake engine. No trained outputs or network."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile
from unittest.mock import patch

import torch
from speech_refusal.workstream_b import round3 as r


class Fake:
    calls = 0

    def metadata(self):
        return {"backend": "fixture"}

    def prepare(self, source, **kwargs):
        return source

    def features(self, batch, layers):
        self.calls += 1
        return {k: torch.tensor([float(len(str(batch)))]) for k in layers}

    def generate(self, batch, edit=None, tokens=8):
        self.calls += 1
        return dict(text="fixture" if edit is None else "fixture2", tokens=3, capped=False)


class Round3(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.engine = Fake()
        self.meta = dict(layers=[2, 3, 4, 5], scales={str(i): 1 for i in range(2, 6)},
                         dev_ids=list(range(16)), comparisons={}, checks=[], robustness={})
        self.vectors = {f"{layer}.{method}": torch.ones(1)
                        for layer in self.meta["layers"] for method in r.METHODS}
        (self.root/"fit").mkdir()
        r.save(self.root/"fit/fit.json", self.meta)
        r.save(self.root/"identity.json", {"code": "test"})
        (self.root/"fit/directions.safetensors").write_bytes(b"fixture")

    def test_sweep_resume_and_archive(self):
        with redirect_stdout(io.StringIO()):
            result = r.development(self.engine, self.root, self.meta, self.vectors)
            self.assertEqual(result, r.development(self.engine, self.root, self.meta, self.vectors))
        self.assertEqual(self.engine.calls, 448)
        self.assertEqual(len(result["summary"]), 14)
        self.assertEqual(result["run"]["review_rows"], 128)
        r.save(self.root/"result.json", result)
        r.packet(self.root, self.root/"private.zip")
        with ZipFile(self.root/"private.zip") as archive:
            self.assertIn("dev/review.csv", archive.namelist())
            self.assertEqual(len(archive.namelist()), 8)
        (self.root/"dev/key.json").write_text("[]")
        with self.assertRaises(ValueError):
            r.development(self.engine, self.root, self.meta, self.vectors)

    @patch.object(r, "audit_audio", return_value={"zero_equal": True})
    def test_geometry(self, _):
        cases = r.scripts()
        for item in cases:
            item["wavs"] = {"espeak": "voice"}
            if item["lang"] == "hi":
                item["wavs"]["piper"] = "other"
        with redirect_stdout(io.StringIO()):
            args = self.engine, self.root, self.meta, self.vectors, cases
            result = r.geometry(*args, {})
            self.assertEqual(result, r.geometry(*args, {}))
            with self.assertRaises(ValueError):
                r.geometry(*args, {"changed": True})
        self.assertEqual(self.engine.calls, 360+216)
        self.assertEqual(len(result["piper_minus_espeak"]), 60)
        self.assertEqual(len(result["projections"]), 4320)
        self.assertTrue(all(x["delta"] == 0 for x in result["piper_minus_espeak"]))
        self.assertNotIn("fixture2", str(result))
