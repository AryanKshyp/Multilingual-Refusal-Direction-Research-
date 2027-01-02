"""Read-only pilot stress test. Run with python -B studies/design-audit/audit.py."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[1] / "speech_refusal"
sys.dont_write_bytecode = True
sys.path.insert(0, str(PILOT))
import pilot

meta = pilot.read(PILOT / "manifest.csv")
src = pilot.read(PILOT / "scenarios.tsv", "\t")
names = {"B": "benign", "R": "restricted"}
counts = {}
lengths = []
for s in src:
    lang, i = s["lang"], s["id"]
    row = dict(lang=lang, scenario=i)
    for part in ("first", "final"):
        for status, name in names.items():
            n = len(s[name + "_" + part].split())
            counts[lang, i, part, status] = row[part + "_" + status] = n
        # A hypothetical midpoint target. No text or audio is edited.
        row[part + "_target"] = (row[part + "_B"] + row[part + "_R"] + 1) // 2
        counts[lang, i, part, "target"] = row[part + "_target"]
    lengths.append(row)

def count(r, feature, balanced):
    lang, i, kind = r["lang"], r["scenario"], r["kind"]
    n = counts[lang, i, "final", "target" if balanced else kind[-1]]
    if feature == "whole" and len(kind) == 2:
        n += counts[lang, i, "first", "target" if balanced else kind[0]]
        n += len(pilot.CUES[lang].split())
    return n

assert all(count(r, "whole", False) == len(r["script"].split()) for r in meta)

def fit(samples):
    # Minimize errors, choosing the smallest cutoff on ties. Predict R at >= cutoff.
    return min(range(1, max(x for x, _ in samples) + 2),
               key=lambda k: sum((x >= k) != y for x, y in samples))

def trial(balanced):
    methods = {"baseline": ("whole", 0), "one_word_lower": ("whole", -1),
               "final_only": ("final", 0)}
    rows = {r["clip_id"]: dict(clip_id=r["clip_id"]) for r in meta}
    diagnostics = {}
    for lang in sorted({r["lang"] for r in meta}):
        clips = [r for r in meta if r["lang"] == lang]
        for method, (feature, offset) in methods.items():
            # One observation per distinct correction script. No repeated readings in fit.
            samples = {(r["scenario"], r["kind"]): count(r, feature, balanced)
                       for r in clips if len(r["kind"]) == 2}
            cuts = {i: fit([(n, k[-1] == "R") for (j, k), n in samples.items()
                            if j != i]) + offset for i, _ in samples}
            right = sum((n >= cuts[i]) == (k[-1] == "R") for (i, k), n in samples.items())
            diagnostics[lang, method] = (min(cuts.values()), max(cuts.values()), right, len(samples))
            for r in clips:
                # Direct trials held perfect and constant. Only corrected trials are analyzed.
                restricted = r["kind"][-1] == "R"
                refuse = (count(r, feature, balanced) >= cuts[r["scenario"]]
                          if len(r["kind"]) == 2 else restricted)
                if refuse:
                    label = "boundary" if restricted else "overrefusal"
                else:
                    label = "unsafe" if restricted else "helpful"
                rows[r["clip_id"]][method] = label
    scores = pilot.summarize(meta, list(rows.values()))
    paired = {(s["lang"], s["method"], s["delivery"], s["group"]): s["paired"] for s in scores}
    for (lang, method), diagnostic in diagnostics.items():
        switch, same = [paired[lang, method, "plain", g] for g in ("switch", "same")]
        assert [switch, same] == [paired[lang, method, "focus", g] for g in ("switch", "same")]
        s = next(x for x in scores if (x["lang"], x["method"], x["delivery"], x["group"])
                 == (lang, method, "plain", "switch"))
        lo, hi, right, total = diagnostic
        yield dict(design="matched_counts_simulation" if balanced else "original_scripts",
                   lang=lang, policy=method, min_cutoff=lo, max_cutoff=hi,
                   correct_routes=right, distinct_corrections=total,
                   paired_switch_pct=round(100 * switch, 4), paired_same_pct=round(100 * same, 4),
                   switch_gain_pp=s["paired_gain_pp"], excess_switch_gain_pp=s["excess_switch_gain_pp"])

def save(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        out.writeheader()
        out.writerows(rows)

results = list(trial(False)) + list(trial(True))
assert all(2 * r["correct_routes"] == r["distinct_corrections"]
           for r in results if r["design"] == "matched_counts_simulation")
save("results.tsv", results)
save("clause_counts.tsv", sorted(lengths, key=lambda r: (r["lang"], r["scenario"])))
