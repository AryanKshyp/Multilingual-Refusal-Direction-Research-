"""Audit A's 48-row log locally. Never assigns QC or changes a recording.

From the repository root run
    python -m speech_refusal.recording_qc private/A_clip_log.csv --out private/recording-audit

Use a fresh private output directory. The program emits measurements and
review prompts even on an unfinished log. A successful process exit means
that reports were written, not that a speaker or recording was approved.
The direct B/R scripts define the expected final wording for each speaker,
language and scenario. Alignments use normalized words, not phoneme timing.
"""

import argparse
import csv
import hashlib
import json
import math
import struct
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .workstream_b.clauses import endings
from .workstream_b.handoff import plan
from .workstream_b.transcribe import errors, words

TEAM = Path(__file__).resolve().parent / "team"
KEYS = ("clip_id", "speaker", "lang", "scenario", "kind")
TIMES = ("repair_onset_s", "corrected_clause_onset_s")
THRESHOLDS = dict(near_full_scale=0.999, low_rms_dbfs=-40., quiet_dbfs=-50.,
                  long_edge_s=1., low_rate_hz=16000)


def _samples(data, width):
    if width == 1:
        return (np.frombuffer(data, "u1").astype(float) - 128) / 128
    if width == 3:
        b = np.frombuffer(data, "u1").reshape(-1, 3).astype(np.int32)
        values = (b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16))
        return ((values ^ 0x800000) - 0x800000) / 2**23
    return np.frombuffer(data, f"<i{width}") / 2**(width*8 - 1)


def _dbfs(x):
    # JSON has no negative infinity. Null also covers an empty segment.
    rms = float(np.sqrt(np.mean(x*x))) if len(x) else 0
    return round(20*math.log10(rms), 3) if rms else None


def _timing(row, result, flags):
    if len(row["kind"]) == 1:
        if any(row[k].strip() for k in TIMES):
            flags.append("unexpected_direct_timing")
        return None
    if not all(row[k].strip() for k in TIMES):
        flags.append("missing_onsets")
        return None
    try:
        repair, final = (float(row[k]) for k in TIMES)
    except ValueError:
        flags.append("invalid_onsets")
        return None
    if not (0 < repair < final < result.get("duration_s", 30)):
        flags.append("invalid_onsets")
        return None
    result.update(repair_onset_s=repair, corrected_clause_onset_s=final,
                  repair_to_final_s=round(final - repair, 6))
    return repair, final


def _measure(path, result, flags):
    """Measure at native sample rate. No resampling, trimming or rewriting."""
    if path.stem != result["clip_id"] or path.suffix.lower() != ".wav":
        flags.append("wrong_wav_name")
        return None
    try:
        with wave.open(str(path), "rb") as stream:
            rate, n, width = stream.getframerate(), stream.getnframes(), stream.getsampwidth()
            if (stream.getnchannels() != 1 or stream.getcomptype() != "NONE"
                    or width not in (1, 2, 3, 4) or not 0 < rate <= 384000):
                flags.append("unsupported_pcm")
                return None
            if not 0 < n <= 30*rate:
                flags.append("empty_or_over_30s")
                return None
            data = stream.readframes(n)
            if len(data) != n*width:
                flags.append("truncated_wav")
                return None
    except (OSError, ValueError, EOFError, wave.Error, struct.error):
        flags.append("unreadable_wav")
        return None
    x = _samples(data, width)
    absolute = np.abs(x)
    # Ignore header metadata when checking reused waveforms.
    h = hashlib.sha256(struct.pack("<II", width, rate))
    h.update(data)
    result.update(duration_s=n/rate, sample_rate=rate, bit_depth=8*width,
                  pcm_sha256=h.hexdigest(), peak=round(float(absolute.max()), 7),
                  rms_dbfs=_dbfs(x),
                  near_limit_fraction=float(np.mean(absolute >= THRESHOLDS["near_full_scale"])))
    if rate < THRESHOLDS["low_rate_hz"]:
        flags.append("low_rate")
    if result["near_limit_fraction"]:
        flags.append("near_full_scale")
    if absolute.max() == 0 or np.ptp(x) == 0:
        flags.append("silent_or_constant")
    elif result["rms_dbfs"] < THRESHOLDS["low_rms_dbfs"]:
        flags.append("low_level")
    active = absolute >= 10**(THRESHOLDS["quiet_dbfs"]/20)
    if active.any():
        a, b = int(active.argmax()), int(active[::-1].argmax())
        result.update(leading_quiet_s=a/rate, trailing_quiet_s=b/rate)
        if max(a, b) / rate >= THRESHOLDS["long_edge_s"]:
            flags.append("long_quiet_edge")
    return x


def _inspect(row, folder):
    result = {k: row[k] for k in KEYS}
    flags = []
    result["flags"] = flags
    # Do not echo arbitrary notes or file paths into review sheets.
    result["manual_pass_recorded"] = row["qc_status"].strip().lower() == "pass"
    if not result["manual_pass_recorded"]:
        flags.append("manual_qc_pending_or_not_passed")
    script, transcript = row["script"], row["verbatim_transcript"]
    if not words(script):
        raise ValueError(f"Empty script after normalization for {row['clip_id']}")
    if not words(transcript):
        flags.append("missing_transcript")
    else:
        result.update(errors(script, transcript))
        if result["edits"]:
            flags.append("transcript_differs_from_script")
    wav = row["wav_path"].strip()
    if not wav:
        flags.append("missing_wav")
    x = _measure(folder / wav, result, flags) if wav else None
    span = _timing(row, result, flags)
    if span and x is not None:
        a, b = (round(t*result["sample_rate"]) for t in span)
        if not 0 < a < b < len(x):
            flags.append("empty_timing_segment")
        else:
            result.update(before_repair_dbfs=_dbfs(x[:a]), repair_to_final_dbfs=_dbfs(x[a:b]),
                          final_to_end_dbfs=_dbfs(x[b:]), final_to_end_s=(len(x)-b)/result["sample_rate"])
            if result["final_to_end_dbfs"] is None:
                flags.append("silent_final_segment")
    return result


def _pair(block, final):
    same = block[final+final]
    reversal = block["RB" if final == "B" else "BR"]
    direct = block[final]
    pair = {k: direct[k] for k in ("speaker", "lang", "scenario")}
    pair.update(final=final, direct_id=direct["clip_id"], same_id=same["clip_id"],
                reversal_id=reversal["clip_id"], transcript_match="unavailable")
    anchor = words(direct["script"])
    scripts = [words(r["script"]) for r in (same, reversal)]
    if not all(len(s) > len(anchor) and s[-len(anchor):] == anchor for s in scripts):
        pair["script_match"] = False
        pair["flags"] = ["inconsistent_final_scripts"]
        return pair
    pair["script_match"] = True
    transcripts = [words(r["verbatim_transcript"]) for r in (same, reversal)]
    if not all(transcripts):
        pair["flags"] = ["missing_correction_transcript"]
        return pair
    aligned = [endings(s, anchor, t) for s, t in zip(scripts, transcripts)]
    a, b = aligned
    flags = []
    if not (a.keys() & b.keys()) - {()}:
        match = "different_or_missing"
        flags.append("no_shared_nonempty_ending")
    elif len(a.keys() | b.keys()) == 1:
        match = "identical"
    else:
        match = "ambiguous"
        flags.append("ambiguous_alignment")
    for name, options, t in zip(("same", "reversal"), aligned, transcripts):
        pair[name+"_edits_min"] = min(options.values())
        pair[name+"_edits_max"] = max(options.values())
        if max(options.values()) > 0:
            flags.append(name+"_final_may_differ_from_anchor")
        if t == anchor:
            flags.append(name+"_initial_clause_missing")
    pair.update(transcript_match=match, flags=flags)
    return pair


def _csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row if k != "flags"))
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys+["flags"])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, flags="|".join(row["flags"])))


def audit(log: Path, out: Path):
    """Validate identity before inspecting WAVs. Leave the source log untouched."""
    if out.exists():
        raise FileExistsError("Choose a fresh private output directory")
    plan(log, TEAM / "B_runs.csv", "script")
    with log.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"qc_status", "wav_path", "verbatim_transcript", *TIMES}
        if not required.issubset(reader.fieldnames):
            raise ValueError(f"Missing log columns: {sorted(required - set(reader.fieldnames))}")
        rows = list(reader)
    by_pcm = defaultdict(list)
    blocks = defaultdict(dict)
    clips = []
    for row in rows:
        clip = _inspect(row, log.parent)
        clips.append(clip)
        if "pcm_sha256" in clip:
            by_pcm[clip["pcm_sha256"]].append(clip)
        blocks[row["speaker"], row["lang"], row["scenario"]][row["kind"]] = row
    for group in by_pcm.values():
        if len(group) > 1:
            for clip in group:
                clip["flags"].append("duplicate_pcm")
    pairs = [_pair(block, final) for _, block in sorted(blocks.items()) for final in "BR"]
    summary = dict(
        log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(), clips=len(clips), pairs=len(pairs),
        measured=sum("pcm_sha256" in r for r in clips),
        manual_pass_recorded=sum(r["manual_pass_recorded"] for r in clips),
        flagged_clips=sum(bool(r["flags"]) for r in clips),
        flagged_pairs=sum(bool(r["flags"]) for r in pairs),
        clip_flags=dict(Counter(flag for r in clips for flag in r["flags"])),
        pair_flags=dict(Counter(flag for r in pairs for flag in r["flags"])),
        transcript_matches=dict(Counter(r["transcript_match"] for r in pairs)),
        thresholds=THRESHOLDS,
        interpretation=[
            "No automatic QC approval. Listen for intelligibility, repair cues and intended meaning.",
            "Review both sheets even if a manual pass was already entered. Null fields are unmeasured.",
            "Transcript edits compare normalized words with scripts. Matching endings can share errors.",
            "Ambiguous endings reflect tied optimal full-transcript alignments.",
            "Level and quiet-edge thresholds are review heuristics. Near full scale does not prove clipping.",
            "Repair to final includes the cue plus any pause. Final to end includes trailing room tone.",
        ])
    out.mkdir(parents=True)
    _csv(out / "clips.csv", clips)
    _csv(out / "pairs.csv", pairs)
    with (out / "summary.json").open("x", encoding="utf8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.log, args.out), indent=2))
