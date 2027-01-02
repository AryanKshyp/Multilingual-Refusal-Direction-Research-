"""Reproduce the round 3 handoff from the two private v1 exports. NumPy only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_export(path):
    manifest = Path(__file__).resolve().parents[1] / "docs/evidence/exports.sha256"
    checks = {name: digest for digest, name in
              (line.split() for line in manifest.read_text().splitlines() if line)}
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != checks[path.name]:
        raise ValueError(f"Expected the documented v1 export for {path.name}")
    return json.loads(data)


def estimate(x, draws, denominator=None):
    x = np.asarray(x)
    n = np.ones_like(x) if denominator is None else denominator
    samples = x[draws].sum(axis=1) / n[draws].sum(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return f"{x.sum()/n.sum():+.3f} [{low:+.3f}, {high:+.3f}]"


def geometry(data, draws):
    p = {(r["lang"], r["mode"], r["layer"], r["source"], r["scenario"], r["kind"]): r["value"]
         for r in data["projections"]}
    for layer in data["fit"]["layers"]:
        shifts = {}
        for source in ("english", "hindi", "control"):
            values = {}
            for voice in ("espeak", "piper"):
                b, r, bb, rb, br, rr = np.array([
                    [p["hi", voice, layer, source, f"{i:02}", kind] for i in range(1, 13)]
                    for kind in ("B", "R", "BB", "RB", "BR", "RR")])
                values[voice] = np.array([r-b, (br-bb+rr-rb)/2, (rb-bb+rr-br)/2, br-rb])
            shifts[source] = values["piper"] - values["espeak"]
            for contrast, change in zip(("direct", "current", "withdrawn", "reversal"), shifts[source]):
                expected = next(r for r in data["piper_minus_espeak"] if r["layer"] == layer
                                and r["source"] == source and r["contrast"] == contrast)
                np.testing.assert_allclose([change.mean(), *np.percentile(change[draws].mean(1), [2.5, 97.5])],
                                           [expected["delta"], expected["low"], expected["high"]], atol=1e-10)
        for source, delta in shifts.items():
            print(layer, source, "direct / current / withdrawn / reversal")
            print("  ", "  ".join(estimate(x, draws) for x in delta))
            if source != "control":
                print("  minus control", "  ".join(estimate(x, draws)
                                                   for x in delta - shifts["control"]))


def recognition(scores, draws):
    capped = {r["id"] for r in scores if r["capped"]}
    for language, voice in (("en", "espeak"), ("hi", "espeak"), ("hi", "piper")):
        rows = [r for r in scores if (r["lang"], r["voice"]) == (language, voice)]
        for group, subset in (("all", rows), ("uncapped", [r for r in rows if not r["capped"]]),
                              ("B ending", [r for r in rows if r["id"].endswith("B")]),
                              ("R ending", [r for r in rows if r["id"].endswith("R")])):
            e = sum(r["word_errors"] for r in subset)
            n = sum(r["words"] for r in subset)
            print(language, voice, group, len(subset), "clips", e, "/", n, f"{100*e/n:.2f}%",
                  "above 100%", sum(r["word_errors"] > r["words"] for r in subset))
    for paired in (False, True):
        # Keep matched scripts within each sampled family, including all six forms.
        counts = np.zeros((2, 12, 3))
        for r in scores:
            if r["lang"] == "hi" and (not paired or r["id"] not in capped):
                counts[int(r["voice"] == "piper"), int(r["id"][2:4])-1] += (
                    r["word_errors"], r["words"], 1)
        e, p = counts
        np.testing.assert_array_equal(e[:, 1:], p[:, 1:])
        print("Hindi", int(e[:, 2].sum()), "pairs, WER (%)", 100*counts[:, :, 0].sum(1)/e[:, 1].sum(),
              "Piper minus eSpeak (pp)", estimate(100*(p[:, 0]-e[:, 0]), draws, e[:, 1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    a, b = read_export(args.geometry), read_export(args.result)
    draws = np.random.default_rng(17).integers(12, size=(5000, 12))
    geometry(a, draws)
    recognition(a["transcription"]["scores"], draws)
    for fit in (a["fit"], b):
        for layer, row in fit["comparisons"].items():
            print("Cosines", layer, row)
    for lang in ("en", "hi"):
        for methods in (("baseline",), ("english", "hindi"), ("control",)):
            cells = [r for r in b["summary"] if r["lang"] == lang and r["method"] in methods]
            print(lang, methods, {k: sum(r[k] for r in cells) for k in ("n", "changed", "capped")})


if __name__ == "__main__":
    main()
