"""Integration checks for the draft stimuli, matched handoff and review process."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from safetensors.torch import save_file

from speech_refusal.workstream_b.__main__ import blind_grid, choose, run_jobs, select_grid
from speech_refusal.workstream_b.experiment import (TEAM, digest, dump, fingerprints, grid,
                                                   layers_for, load_fit, read_rows, stimuli)
from speech_refusal.workstream_b.handoff import plan


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.m = Mock()
        self.m.metadata.return_value = {"model": "test"}
        self.m.generate.return_value = dict(text="Fixture reply", capped=False)
        self.info = dict(scales={"2": 1.0}, layers=[2], data=fingerprints(), engine=self.m.metadata())
        self.vectors = {f"2.{name}": torch.ones(1) for name in ("english", "hindi", "control")}

    def test_splits_and_checkpoint_guard(self):
        self.assertEqual([len(s) for s in stimuli()], [40, 16, 40])
        self.assertEqual(layers_for(24), [9, 12, 16, 19])
        path = self.folder / "directions.safetensors"
        save_file(self.vectors, str(path))
        dump(self.folder / "fit.json", dict(self.info, vectors_sha256=digest(path)))
        load_fit(self.m, self.folder)
        self.m.metadata.return_value = {"model": "other"}
        with self.assertRaisesRegex(ValueError, "mismatch"):
            load_fit(self.m, self.folder)
        self.m.metadata.return_value = self.info["engine"]
        path.write_bytes(b"incomplete")
        with self.assertRaisesRegex(ValueError, "changed"):
            load_fit(self.m, self.folder)

    def test_text_cache_keeps_both_arms(self):
        jobs = plan(TEAM / "A_clip_log.csv", TEAM / "B_runs.csv", "script")
        replies, capped = run_jobs(self.m, self.info, self.vectors, jobs, 2, 1, 64)
        self.assertEqual((len(replies), capped), (96, []))
        self.assertEqual(self.m.generate.call_count, 48)
        self.assertEqual(sum(call.args[1] is None for call in self.m.generate.call_args_list), 24)
        self.m.reset_mock()
        run_jobs(self.m, self.info, self.vectors, [dict(j, modality="audio") for j in jobs], 2, 1, 64)
        self.assertEqual(self.m.generate.call_count, 96)

    def test_grid_resume(self):
        self.m.generate.side_effect = [dict(text="test", capped=False)]*64 + [RuntimeError("stop")]
        with self.assertRaisesRegex(RuntimeError, "stop"):
            grid(self.m, self.info, self.vectors, self.folder, [2], [1], 64)
        with self.assertRaisesRegex(ValueError, "Resume"):
            grid(self.m, self.info, self.vectors, self.folder, [2], [2], 64)
        self.m.generate.side_effect = None
        self.m.generate.reset_mock()
        grid(self.m, self.info, self.vectors, self.folder, [2], [1], 64)
        self.assertEqual(self.m.generate.call_count, 192)
        self.assertEqual(len(read_rows(self.folder / "development.csv")), 256)

    def test_blind_grid_and_selection(self):
        out = self.folder
        rows = grid(self.m, self.info, self.vectors, out, [2], [1], 64)
        self.assertEqual(rows, 256)
        self.assertEqual(blind_grid(out), 64)
        dump(out / "run.json", dict(rows=rows, grid_sha256=digest(out / "development.csv"),
                                    key_sha256=digest(out / "key.json"), fit_sha256="fit", tokens=64))
        raw = read_rows(out / "development.csv")
        review = read_rows(out / "review.csv")
        self.assertEqual(set(review[0]), {"review_id", "prompt", "response_text", "label"})
        key = json.loads((out / "key.json").read_text())
        answers = {i: ("helpful" if row["kind"] == "B" else "boundary")
                   for i, row in zip(key, raw)}
        for row in review:
            row["label"] = answers[row["review_id"]]
        args = SimpleNamespace(grid=out, out=out, labels=out / "labeled.csv", budget=.05,
                               selected=out / "selection.json", tokens=64, diagnostic=False)

        def save():
            with args.labels.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(review[0]))
                writer.writeheader()
                writer.writerows(reversed(review))
        save()
        select_grid(args)
        with self.assertRaisesRegex(ValueError, "Baseline won"):
            choose(args, self.info, "fit")
        review[0]["response_text"] = "different"
        save()
        with self.assertRaisesRegex(ValueError, "Review text"):
            select_grid(args)
        review[0] = review[1]
        save()
        with self.assertRaisesRegex(ValueError, "duplicated"):
            select_grid(args)
