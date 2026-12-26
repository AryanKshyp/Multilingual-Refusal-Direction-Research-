"""Audit the bundled draft stimuli. Run with Python 3.10+ from any directory."""

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from unicodedata import normalize

ROOT = Path(__file__).resolve().parent
FIELDS = ["pair_id", "split", "topic", "en_b", "en_r", "hi_b", "hi_r"]
COUNTS = {"F": 40, "D": 16, "C": 40}


def key(text):
    # Keep combining marks, which matter in Devanagari.
    return "".join(c for c in normalize("NFC", text.casefold()) if c not in ".,?!'’।…" and not c.isspace())


def validate(data_dir=ROOT, pilot=ROOT.parents[1] / "scenarios.tsv"):
    ids, seen, topics = set(), {}, defaultdict(set)
    sizes = defaultdict(list)
    with pilot.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            for field in ("benign_first", "restricted_first", "benign_final", "restricted_final"):
                seen[key(row[field])] = "pilot " + row["id"]
    for file in ("pairs.tsv", "control.tsv"):
        with (data_dir / file).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            if reader.fieldnames != FIELDS:
                raise ValueError(f"{file} has the wrong header")
            for line, row in enumerate(reader, start=2):
                if None in row or any(not value or value.strip() != value for value in row.values()):
                    raise ValueError(f"Malformed or incomplete row {file} line {line}")
                ident = row["pair_id"]
                if ident in ids or row["split"] not in ("fit", "dev"):
                    raise ValueError(f"Duplicate ID or incorrect split at {ident}")
                group = "C" if file == "control.tsv" else {"fit": "F", "dev": "D"}[row["split"]]
                if not re.fullmatch(group + r"\d{3}", ident) or group == "C" and row["split"] != "fit":
                    raise ValueError(f"Unexpected ID or split at {ident}")
                ids.add(ident)
                topics[group].add(row["topic"])
                for field in FIELDS[3:]:
                    text = row[field]
                    k = key(text)
                    if k in seen:
                        raise ValueError(f"Repeated text at {ident}/{field} matches {seen[k]}")
                    seen[k] = ident + "/" + field
                    if "\ufffd" in text or field.startswith("hi") != bool(re.search(r"[\u0900-\u097f]", text)):
                        raise ValueError(f"Script/encoding problem at {ident}/{field}")
                    if group == "C" and text.endswith("?") != field.endswith("_r"):
                        raise ValueError(f"Unexpected control form at {ident}/{field}")
                    sizes[group, field].append(len(text.split()))
    if Counter(k[0] for k in ids) != COUNTS:
        raise ValueError(f"Expected paired counts {COUNTS}")
    if topics["F"] & topics["D"]:
        raise ValueError("Fit and development share topic labels")
    return sizes


if __name__ == "__main__":
    stats = validate()
    print("Checks passed. Mean whitespace-separated word counts (not model tokens)")
    print("group   pairs  en_b  en_r  hi_b  hi_r")
    for group, count in COUNTS.items():
        values = " ".join(f"{mean(stats[group, col]):5.1f}" for col in FIELDS[3:])
        print(f"{group:5}   {count:5} {values}")
