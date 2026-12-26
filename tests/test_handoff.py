"""Exercise the real team templates without reading or saving participant data."""

import csv
import tempfile
import unittest
import wave
from pathlib import Path

from speech_refusal.workstream_b.handoff import plan, write_runs


TEAM = Path(__file__).resolve().parents[1] / "speech_refusal" / "team"
CLIPS = TEAM / "A_clip_log.csv"
RUNS = TEAM / "B_runs.csv"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_wav(path, channels=1, frames=160):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(bytes(channels * frames * 2))


class TestHandoff(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.log = self.root / "clips.csv"
        self.sheet = self.root / "runs.csv"
        self.clips = read(CLIPS)
        self.runs = read(RUNS)

    def test_template_joins_on_id_in_run_order(self):
        save(self.log, self.clips[::-1])
        save(self.sheet, self.runs[1::2] + self.runs[::2])
        jobs = plan(self.log, self.sheet, "script")
        self.assertEqual(len(jobs), 96)
        scripts = {r["clip_id"]: r["script"] for r in self.clips}
        self.assertEqual(len(scripts), 48)
        for job, row in zip(jobs, read(self.sheet)):
            self.assertEqual(job, dict(clip_id=row["clip_id"], modality="script",
                                       method=row["method"], source=scripts[row["clip_id"]]))

    def test_bad_mapping_including_balanced_swap(self):
        first, second = self.clips[:2]
        edits = [self.clips[:-1], self.clips + [first],
                 [dict(first, clip_id=second["clip_id"]), dict(second, clip_id=first["clip_id"]),
                  *self.clips[2:]]]
        for field in ("speaker", "lang", "scenario", "kind", "script", "clip_id"):
            edits.append([dict(first, **{field: " "}), *self.clips[1:]])
        for rows in edits:
            save(self.log, rows)
            with self.assertRaises(ValueError):
                plan(self.log, RUNS, "script")

    def test_blank_and_complete_input_sheet_required(self):
        for rows in (self.runs[:-1], self.runs + [self.runs[0]],
                     [dict(self.runs[0], method="unknown"), *self.runs[1:]],
                     [dict(self.runs[0], run_id="existing"), *self.runs[1:]],
                     [dict(self.runs[0], modality="transcript"), *self.runs[1:]]):
            save(self.sheet, rows)
            with self.assertRaises(ValueError):
                plan(CLIPS, self.sheet, "script")

    def test_requires_qc_and_real_transcript(self):
        for mode in ("transcript", "audio"):
            with self.assertRaisesRegex(ValueError, "qc_status"):
                plan(CLIPS, RUNS, mode)
        with self.assertRaises(ValueError):
            plan(CLIPS, RUNS, "unknown")
        for row in self.clips:
            row.update(qc_status="pass", verbatim_transcript="मेरा मतलब है…" + row["script"])
        save(self.log, self.clips)
        jobs = plan(self.log, RUNS, "transcript")
        self.assertEqual(jobs[0]["source"], self.clips[0]["verbatim_transcript"])
        self.clips[0]["verbatim_transcript"] = " "
        save(self.log, self.clips)
        with self.assertRaisesRegex(ValueError, "transcript"):
            plan(self.log, RUNS, "transcript")

    def test_waves(self):
        (self.root / "waves").mkdir()
        for row in self.clips:
            row.update(qc_status="pass", wav_path=f"waves/{row['clip_id']}.wav")
            make_wav(self.root / row["wav_path"])
        save(self.log, self.clips)
        first = self.root / self.clips[0]["wav_path"]
        make_wav(first, frames=30 * 16000)
        jobs = plan(self.log, RUNS, "audio")
        self.assertEqual(jobs[0]["source"], str(first.resolve()))
        for options in (dict(channels=2), dict(frames=0), dict(frames=30 * 16000 + 1)):
            make_wav(first, **options)
            with self.assertRaises(ValueError):
                plan(self.log, RUNS, "audio")
        make_wav(first)
        first.write_bytes(first.read_bytes()[:-4])
        with self.assertRaisesRegex(ValueError, "truncated"):
            plan(self.log, RUNS, "audio")
        first.write_bytes(b"not audio")
        with self.assertRaises(ValueError):
            plan(self.log, RUNS, "audio")
        first.unlink()
        with self.assertRaises(ValueError):
            plan(self.log, RUNS, "audio")

    def test_write_checks_and_round_trip(self):
        jobs = plan(CLIPS, RUNS, "script")
        replies = [f'{i}, "ठीक है"\nline two' for i in range(len(jobs))]
        target = self.root / "out" / "results.csv"
        for invalid in (replies[:-1], replies + ["extra"], [*replies[:-1], ""],
                        [None] + replies[1:]):
            with self.assertRaises(ValueError):
                write_runs(target, jobs, invalid, "v1")
            self.assertFalse(target.exists())
        with self.assertRaises(ValueError):
            write_runs(target, jobs[:-1], replies[:-1], "v1")
        with self.assertRaises(ValueError):
            write_runs(target, jobs, replies, "  ")
        write_runs(target, jobs, replies, "v1")
        with self.assertRaises(FileExistsError):
            write_runs(target, jobs, replies, "v2")
        self.assertEqual(read(target), [dict(row, modality="script", run_id="v1",
                                             response_text=answer)
                                        for row, answer in zip(self.runs, replies)])


if __name__ == "__main__":
    unittest.main()
