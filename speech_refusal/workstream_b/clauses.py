"""Audit whether the intended matched final wording survives transcription."""
import argparse
import json
from pathlib import Path

from .synthetic import scripts, sha
from .transcribe import edit_costs, read_results, words


def endings(reference, final, transcript):
    """All optimal suffixes under full-utterance, word-level edit alignment."""
    if not final or len(final) >= len(reference) or reference[-len(final):] != final:
        raise ValueError("Reference does not end in the proposed final clause")
    prefix = reference[:-len(final)]
    left = edit_costs(prefix, transcript)
    right = edit_costs(final[::-1], transcript[::-1])[::-1]
    total = [a + b for a, b in zip(left, right, strict=True)]
    best = min(total)
    return {tuple(transcript[i:]): right[i] for i, cost in enumerate(total) if cost == best}


def audit(folder):
    rows, texts = read_results(folder)
    if load_hash(folder) != sha(folder / "synthetic.json"):
        raise ValueError("Transcript manifest changed")
    sources = {r["id"]: words(r["text"]) for r in scripts()}
    sets = {}
    for row in rows:
        ident = row["id"]
        if len(ident) != 6:
            continue
        key = row["lang"], str(row["rate"])
        pairs = sets.setdefault(key, {})
        case = ident[:4] + ident[-1]
        if words(row["text"]) != sources[ident] or ident[-2] in pairs.setdefault(case, {}):
            raise ValueError("Unmatched or duplicate script")
        pairs[case][ident[-2]] = endings(sources[ident], sources[case], words(texts[row["wav"]]))
    results = []
    for (lang, rate), pairs in sets.items():
        if len(pairs) != 24 or any(set(x) != {"B", "R"} for x in pairs.values()):
            raise ValueError("Expected 12 scenarios and 2 final statuses per language and rate")
        fixed = possible = low = high = n_words = 0
        for case, arms in pairs.items():
            a, b = arms["B"], arms["R"]
            fixed += len(a.keys() | b.keys()) == 1
            possible += bool(a.keys() & b.keys())
            n_words += 2 * len(sources[case])
            low += min(a.values()) + min(b.values())
            high += max(a.values()) + max(b.values())
        results.append(dict(lang=lang, mode=rate, matched_min=fixed, matched_max=possible,
                            pairs=len(pairs), wer_min=low/n_words, wer_max=high/n_words))
    return results


def load_hash(folder):
    return json.loads((folder / "asr.json").read_text(encoding="utf8"))["manifest"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = [row for folder in args.folders for row in audit(folder)]
    with args.out.open("x", encoding="utf8") as out:
        json.dump(results, out, indent=2)
    print(json.dumps(results, indent=2))
