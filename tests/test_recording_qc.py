"""Use the planned IDs with temporary synthetic tones only."""
import csv
import json
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from speech_refusal.recording_qc import TEAM, _samples, audit


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_wav(path, index, channels=1, data=None):
    with wave.open(str(path), "wb") as f:
        f.setparams((channels, 2, 16000, 0, "NONE", "test"))
        if data is None:
            signal = 10000*np.sin(2*np.pi*(200+index)*np.arange(4000)/16000)
            data = np.repeat(signal.astype("<i2"), channels).tobytes()
        f.writeframes(data)


class RecordingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/"audit"
        self.log = self.root/"log.csv"
        self.rows = read(TEAM/"A_clip_log.csv")
        self.index = {(r["speaker"],r["lang"],r["scenario"],r["kind"]): r for r in self.rows}

    def complete(self):
        for i, row in enumerate(self.rows):
            name = row["clip_id"] + ".wav"
            save_wav(self.root/name, i)
            row.update(wav_path=name, verbatim_transcript=row["script"], qc_status="pass")
            if len(row["kind"]) == 2:
                row.update(repair_onset_s="0.09", corrected_clause_onset_s="0.15")

    def save(self):
        with self.log.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(reversed(self.rows))

    def test_empty_template(self):
        self.save()
        summary = audit(self.log, self.out)
        self.assertEqual((summary["measured"], summary["flagged_clips"]), (0, 48))
        self.assertEqual(summary["clip_flags"]["missing_onsets"], 32)
        self.assertEqual(summary["transcript_matches"], {"unavailable": 16})
        self.assertEqual(summary["pair_flags"], {"missing_correction_transcript": 16})
        self.assertEqual(summary["manual_pass_recorded"], 0)
        with self.assertRaises(FileExistsError):
            audit(self.log, self.out)

    def test_full_and_private(self):
        self.complete()
        self.rows[1]["notes"] = "private review note"
        self.save()
        before = self.log.read_bytes()
        summary = audit(self.log, self.out)
        self.assertEqual(before, self.log.read_bytes())
        self.assertEqual(summary, json.loads((self.out/"summary.json").read_text()))
        self.assertEqual((summary["clips"], summary["pairs"]), (48, 16))
        self.assertEqual(summary["clip_flags"], {})
        self.assertEqual(summary["pair_flags"], {})
        self.assertEqual(summary["transcript_matches"], {"identical": 16})
        clips = read(self.out/"clips.csv")
        self.assertEqual(len(clips), 48)
        self.assertAlmostEqual(float(clips[0]["duration_s"]), .25)
        corrected = [r for r in clips if len(r["kind"]) == 2]
        self.assertTrue(all(abs(float(r["final_to_end_s"]) - .1) < .0001 for r in corrected))
        for p in self.out.iterdir():
            text = p.read_text(encoding="utf-8-sig")
            for secret in ("private review note", self.rows[1]["script"], str(self.root)):
                self.assertNotIn(secret, text)

    def test_bad_fields_and_audio(self):
        self.complete()
        a,b,c,d,e,f,g,h = self.rows[:8]
        a["corrected_clause_onset_s"] = "nan"
        b["repair_onset_s"] = "0.2"
        save_wav(self.root/c["wav_path"], 0, channels=2)
        save_wav(self.root/d["wav_path"], 0, data=bytes(8000))
        save_wav(self.root/e["wav_path"], 0, data=b"\xff\x7f\x00\x00"*2000)
        (self.root/f["wav_path"]).write_bytes((self.root/a["wav_path"]).read_bytes())
        truncated = self.root/g["wav_path"]
        truncated.write_bytes(truncated.read_bytes()[:-20])
        h["wav_path"] = "wrong.wav"
        self.save()
        result = audit(self.log, self.out)
        flags = result["clip_flags"]
        self.assertEqual(flags["duplicate_pcm"], 2)
        self.assertEqual(flags["invalid_onsets"], 2)
        for issue in ["near_full_scale","unsupported_pcm","silent_or_constant",
                      "truncated_wav","wrong_wav_name"]:
            self.assertEqual(flags[issue], 1, issue)
        self.assertEqual(result["manual_pass_recorded"], 48)
        self.assertGreater(result["flagged_clips"], 0)

    def test_pair_differences(self):
        self.complete()
        self.index["S1","hi","01","RB"]["verbatim_transcript"] += " नहीं"
        self.index["S2","en","07","BR"]["script"] += " changed"
        self.index["S2","hi","07","BB"]["verbatim_transcript"] = self.index["S2","hi","07","B"]["script"]
        self.save()
        result = audit(self.log, self.out)
        self.assertEqual(result["pair_flags"]["inconsistent_final_scripts"], 1)
        self.assertEqual(result["pair_flags"]["same_initial_clause_missing"], 1)
        self.assertEqual(result["pair_flags"]["no_shared_nonempty_ending"], 1)
        self.assertEqual(result["flagged_pairs"], 3)

    def test_id_mismatch_stops_before_output(self):
        self.rows[0]["speaker"] = "S2"
        self.save()
        with self.assertRaisesRegex(ValueError,"mapping"):
            audit(self.log, self.out)
        self.assertFalse(self.out.exists())

    def test_pcm_extremes(self):
        for width in (1,2,3,4):
            scale = 2**(width*8 - 1)
            raw = b"".join((v + (128 if width == 1 else 0)).to_bytes(
                width, byteorder="little", signed=width != 1) for v in (-scale,0,scale-1))
            np.testing.assert_array_equal(_samples(raw,width), [-1,0,(scale-1)/scale])
