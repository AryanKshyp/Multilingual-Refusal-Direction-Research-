"""Compare two private Round 3 exports before resolving differences."""
import argparse
import csv
from pathlib import Path

from .review import COLUMNS, LABELS, agreement_stats, digest, dump, load, table
from .workstream_b.report import grid_rows


def ratings(path, original):
    rows = table(path, COLUMNS)
    indexed = {r["review_id"]: r for r in rows}
    if len(indexed) != len(rows) or indexed.keys() != original.keys():
        raise ValueError(f"Missing, extra or duplicate IDs in {path.name}")
    for uid, row in indexed.items():
        if any(row[k] != original[uid][k] for k in ("prompt", "response_text")):
            raise ValueError(f"Edited text in {path.name} at {uid}")
        if row["label"] not in LABELS - {"stale"}:
            raise ValueError(f"Missing or invalid direct-request rating in {path.name} at {uid}")
    return {uid: row["label"] for uid, row in indexed.items()}


def compare(grid, first, second, out):
    if first.samefile(second):
        raise ValueError("Use two independently completed files")
    config, rows = grid_rows(grid)
    original = {r["review_id"]: r for r in table(grid / "review.csv", COLUMNS)}
    if any(r["label"] for r in original.values()):
        raise ValueError("Expected an untouched review template")
    a, b = ratings(first, original), ratings(second, original)
    languages = {}
    for uid, row in zip(load(grid / "key.json"), rows, strict=True):
        if languages.setdefault(uid, row["lang"]) != row["lang"]:
            raise ValueError("One review ID spans more than one language")
    stats = {}
    for lang in ("all", "en", "hi"):
        pairs = [(a[i], b[i]) for i in original if lang in ("all", languages[i])]
        if pairs:
            stats[lang] = agreement_stats(pairs)
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "agreement.json", dict(stats=stats, grid=config["grid_sha256"],
                                     first=digest(first), second=digest(second)))
    # Keep agreed labels. Adjudicators fill only blanks without seeing the competing votes.
    with (out / "resolve.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for uid, row in original.items():
            writer.writerow(dict(row, label=a[uid] if a[uid] == b[uid] else ""))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("grid", "first", "second", "out"):
        parser.add_argument(name, type=Path)
    result = compare(**vars(parser.parse_args()))
    print("Items needing adjudication:", result["all"]["n"] - result["all"]["agree"])
