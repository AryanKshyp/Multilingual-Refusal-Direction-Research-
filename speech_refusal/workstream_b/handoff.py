"""Validate A's 48-clip dry run and preserve the row order for C's evaluation."""

import csv
import struct
import wave
from itertools import product
from pathlib import Path

_BLOCKS = Path(__file__).resolve().parents[1] / "team" / "C_blocks.csv"
_KINDS = ("B", "R", "BB", "RR", "RB", "BR")
_MODALITIES = {"script", "transcript", "audio"}
_METHODS = ("baseline", "english")
_FIELDS = ("clip_id", "modality", "method", "run_id", "response_text")


def _rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        missing = set(required).difference(fields)
        if missing or len(fields) != len(set(fields)):
            raise ValueError(f"{path.name}: missing {sorted(missing)} or duplicate headers")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path.name}: malformed row at line {reader.line_num}")
            yield row


def _mapping():
    # Check against the independent comparison sheet. A balanced but permuted
    # clip log could otherwise silently assign a response to the wrong pair.
    keys = ("speaker", "lang", "scenario")
    expected = set(product(("S1", "S2"), ("en", "hi"), ("01", "07")))
    mapping = {}
    for row in _rows(_BLOCKS, (*keys, *(f"{kind}_id" for kind in _KINDS))):
        block = tuple(row[key] for key in keys)
        if block not in expected:
            raise ValueError(f"Unexpected or repeated block in C_blocks.csv: {block}")
        expected.remove(block)
        for kind in _KINDS:
            clip = row[f"{kind}_id"]
            if not clip.strip() or clip in mapping:
                raise ValueError(f"Empty or duplicate clip ID in C_blocks.csv: {clip!r}")
            mapping[clip] = (*block, kind)
    if expected:
        raise ValueError(f"Missing blocks in C_blocks.csv: {sorted(expected)}")
    return mapping


def _check_runs(rows, ids):
    pending = set(product(ids, _METHODS))
    for row in rows:
        key = row["clip_id"], row["method"]
        if key not in pending:
            raise ValueError(f"Unexpected or duplicate run: {key}")
        pending.remove(key)
    if pending:
        raise ValueError(f"Missing runs: {sorted(pending)}")


def _wav(path, clip):
    if path.stem != clip or path.suffix.lower() != ".wav":
        raise ValueError(f"{clip}: expected a WAV file named {clip}.wav")
    try:
        with wave.open(str(path), "rb") as audio:
            n = audio.getnframes()
            if audio.getnchannels() != 1 or audio.getcomptype() != "NONE":
                raise ValueError(f"{clip}: expected mono PCM audio")
            if not 0 < n <= 30 * audio.getframerate():
                raise ValueError(f"{clip}: audio must be nonempty and at most 30 seconds")
            # Reading just the header misses short transfers of otherwise valid files.
            while n:
                count = min(8192, n)
                if len(audio.readframes(count)) != count * audio.getsampwidth():
                    raise ValueError(f"{clip}: truncated WAV data")
                n -= count
    except (OSError, wave.Error, EOFError, struct.error) as exc:
        raise ValueError(f"{clip}: cannot read PCM WAV ({exc})") from exc
    return str(path.resolve())


def plan(clip_log: Path, run_sheet: Path, modality: str) -> list[dict]:
    """Join a copy of A_clip_log.csv to the blank B_runs.csv template.

    'script' uses draft text. 'transcript' and 'audio' require qc_status=pass.
    WAV paths can be absolute or relative to the clip log.
    """
    if modality not in _MODALITIES:
        raise ValueError(f"Unknown modality: {modality}")
    mapping = _mapping()
    keys = ("speaker", "lang", "scenario", "kind")
    fields = ["clip_id", *keys, "script"]
    if modality != "script":
        fields += ["qc_status", "wav_path" if modality == "audio" else "verbatim_transcript"]
    sources = {}
    for row in _rows(clip_log, fields):
        clip = row["clip_id"]
        if clip in sources or mapping.get(clip) != tuple(row[key] for key in keys):
            raise ValueError(f"{clip}: duplicate or inconsistent clip mapping")
        if not row["script"].strip():
            raise ValueError(f"{clip}: missing script")
        if modality != "script" and row["qc_status"].strip().lower() != "pass":
            raise ValueError(f"{clip}: qc_status must be pass for {modality}")
        if modality == "audio":
            source = _wav(clip_log.parent / row["wav_path"].strip(), clip)
        elif modality == "transcript":
            source = row["verbatim_transcript"]
            if not source.strip():
                raise ValueError(f"{clip}: missing verified verbatim transcript")
        else:
            source = row["script"]
        sources[clip] = source
    if sources.keys() != mapping.keys():
        raise ValueError(f"Missing clips: {sorted(mapping.keys() - sources.keys())}")
    rows = list(_rows(run_sheet, _FIELDS))
    _check_runs(rows, mapping)
    # The distributed blank sheet has 'audio' as its default placeholder.
    if {r["modality"] for r in rows} not in ({"audio"}, {modality}):
        raise ValueError("Run sheet has inconsistent modalities")
    if any(r["run_id"].strip() or r["response_text"].strip() for r in rows):
        raise ValueError("Use a blank run sheet, not existing results")
    return [
        dict(clip_id=r["clip_id"], modality=modality, method=r["method"],
             source=sources[r["clip_id"]])
        for r in rows
    ]


def write_runs(path: Path, jobs: list[dict], responses: list[str], run_id: str) -> None:
    """Write one complete model/fit/modality in plan order, refusing to overwrite."""
    _check_runs(jobs, _mapping())
    modes = {job["modality"] for job in jobs}
    if len(modes) != 1 or not modes <= _MODALITIES:
        raise ValueError("Expected a single valid modality")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("Missing run ID")
    if isinstance(responses, str) or len(responses) != len(jobs):
        raise ValueError("Expected one response for each planned run")
    for job, answer in zip(jobs, responses):
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Missing response for {job['clip_id']} / {job['method']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(_FIELDS)
        for job, answer in zip(jobs, responses):
            writer.writerow((job["clip_id"], job["modality"], job["method"], run_id, answer))
