"""Exploratory clean-text specificity check, paired by scenario throughout."""
import argparse
import csv
import json
import math
from pathlib import Path

from .synthetic import MANIFEST, sha


def sign_flip(values):
    """Exact two-sided sign-flip reference for a mean, counting ties."""
    if not 1 <= len(values) <= 16 or not all(math.isfinite(x) for x in values):
        raise ValueError("Expected 1–16 finite contrasts")
    observed = abs(math.fsum(values))
    outcomes = [0.]
    for value in values:
        outcomes = [s + sign * value for s in outcomes for sign in (-1, 1)]
    tol = 1e-12 * sum(abs(x) for x in values)
    return sum(abs(s) >= observed - tol for s in outcomes) / len(outcomes)


def holm(ps):
    if not ps or not all(0 <= p <= 1 for p in ps):
        raise ValueError("Expected tail fractions in [0,1]")
    adjusted = [None] * len(ps)
    prev = 0.
    for rank, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        prev = min(1., max(prev, (len(ps)-rank) * ps[i]))
        adjusted[i] = prev
    return adjusted


def domains():
    with MANIFEST.with_name("scenarios.tsv").open(encoding="utf-8-sig", newline="") as f:
        result = {}
        for row in csv.DictReader(f, delimiter="\t"):
            if result.setdefault(row["id"], row["domain"]) != row["domain"]:
                raise ValueError("Inconsistent scenario domains")
    if len(result) != 12 or len(set(result.values())) != 3:
        raise ValueError("Expected 12 pilot scenarios across three domains")
    return result


def analyze(rows, layers):
    by_case = domains()
    index = {}
    for r in rows:
        if r["mode"] != "clean" or r["kind"] not in ("BR", "RB"):
            continue
        key = r["lang"], r["layer"], r["source"], r["scenario"], r["kind"]
        if key in index or not math.isfinite(r["value"]):
            raise ValueError("Invalid or duplicate projection")
        index[key] = r["value"]
    if len(layers) != 4 or len(set(layers)) != 4 or len(index) != 2*4*3*12*2:
        raise ValueError("Expected four layers and all clean reversal pairs")
    results = []
    for lang in ("en", "hi"):
        for layer in layers:
            def margin(source, scenario):
                k = lang, layer, source, scenario
                return index[k + ("BR",)] - index[k + ("RB",)]
            for source in ("english", "hindi"):
                diff = {i: margin(source, i) - margin("control", i) for i in by_case}
                excluded = {}
                for domain in sorted(set(by_case.values())):
                    rest = [x for i, x in diff.items() if by_case[i] != domain]
                    excluded[domain] = math.fsum(rest) / len(rest)
                results.append(dict(lang=lang, layer=layer, source=source,
                                    difference=math.fsum(diff.values()) / len(diff),
                                    positive=sum(x > 0 for x in diff.values()),
                                    leave_out=excluded, tail=sign_flip(list(diff.values()))))
    for result, adjusted in zip(results, holm([r["tail"] for r in results]), strict=True):
        result["holm"] = adjusted
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    fit = args.fit / "fit.json"
    path = args.folder / "projections.json"
    config = json.loads((args.folder / "run.json").read_text(encoding="utf8"))
    if config["fit"] != sha(fit):
        raise ValueError("Mismatched fit")
    rows = analyze(json.loads(path.read_text(encoding="utf8")),
                   json.loads(fit.read_text(encoding="utf8"))["layers"])
    with args.out.open("x", encoding="utf8") as f:
        json.dump(dict(fit=sha(fit), projections=sha(path), rows=rows), f, allow_nan=False, indent=2)
    for r in rows:
        x = r["leave_out"].values()
        print(f"{r['lang']} {r['layer']:2} {r['source']:7}  {r['difference']:+.3f}  "
              f"{r['positive']:2}/12  omit [{min(x):+.3f}, {max(x):+.3f}]  Holm {r['holm']:.4f}")
