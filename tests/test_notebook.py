"""Offline checks for the published notebook and its aggregate-only report."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

BOOK = Path(__file__).resolve().parents[1] / "notebooks" / "Omni_Workstream_B.ipynb"


class NotebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(BOOK.read_text(encoding="utf8"))
        cls.cells = [c for c in cls.notebook["cells"] if c["cell_type"] == "code"]

    def test_clean_notebook(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertEqual(self.notebook["metadata"]["accelerator"], "GPU")
        self.assertEqual(len(self.cells), 6)
        for cell in self.cells:
            self.assertFalse(cell["outputs"])
            self.assertIsNone(cell["execution_count"])
            compile("".join(cell["source"]), cell["id"], "exec")

    def test_aggregate_excludes_raw_replies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def save(name, data):
                path = root / name
                path.parent.mkdir(exist_ok=True)
                path.write_text(json.dumps(data))

            save("screen/summary.json", [{"both_of_20": 5}])
            save("screen/responses.json", [{"text": "PRIVATE"}])
            save("fit/fit.json", dict(layers=[1], robustness={}))
            save("audio-checks.json", {"hi": dict(zero_equal=True, applications=1,
                                                max_abs_logit_change=3.)})
            save("projection/contrasts.json", [dict(mode="native", lang="hi", source="english",
                  layer=1, contrast="reversal", mean=2., vs_clean=1., vs_clean_lo=0., vs_clean_hi=2.)])
            save("timing.json", [dict(seconds=1., capped=False, text="PRIVATE")])
            save("dev/run.json", dict(review_rows=1))
            (root/"dev/development.csv").write_text("response_text,capped\nPRIVATE,True\n")
            save("selected/selection.json", {"layer": 1, "alpha": 1., "budget": .05, "curve": []})
            save("pilot-audio/run.json", {"rows": 96, "capped": []})
            save("pilot-transcript/run.json", {"rows": 96, "capped": []})
            code = "".join(self.cells[-1]["source"])
            import html
            import csv
            scope = dict(ROOT=root, STAGE="pilot", plan={}, read=lambda p: json.loads(p.read_text()),
                         dump=lambda p, data: save(p.name, data), display=Mock(), HTML=str,
                         html=html, csv=csv, CLOUD=False, DOWNLOAD_SUMMARY=False)
            exec(compile(code, "report", "exec"), scope)
            result = (root/"aggregate-pilot.json").read_text()
            self.assertNotIn("PRIVATE", result)
            data = json.loads(result)
            self.assertEqual(data["development"]["capped"], 1)
            self.assertEqual(data["pilot_audio"]["rows"], 96)
            self.assertEqual(data["timing"]["replies"], 1)
