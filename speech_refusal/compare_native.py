"""Export matched synthetic runs without WAVs, generations, vectors or keys.

Usage from the repo root:
    python -m speech_refusal.compare_native export private/omni3 private/omni3.json
    python -m speech_refusal.compare_native compare private/omni3.json private/omni7.json private/comparison
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .workstream_b.synthetic import scripts, sha
from .workstream_b.screen import items


DEPTHS = ("40%", "55%", "70%", "85%")
LANGS = ("en", "hi")
SOURCES = ("english", "hindi", "control")
FORMAT = "paired-native-v1"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def fingerprint(payload):
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def save(path, payload):
    with path.open("x", encoding="utf8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)


def export(root):
    fit = read(root / "fit/fit.json")
    screen = read(root / "screen/plan.json")["config"]
    probe = read(root / "projection/plan.json")["config"]
    engine = fit["engine"]
    if (engine != screen["engine"] or engine != probe["engine"] or not screen["synthetic"]
            or not probe["synthetic"] or probe["fit"] != sha(root / "fit/fit.json")):
        raise ValueError("Require one consistent synthetic screen, fit and projection run")
    if screen["screen"] != items() or probe["cases"] != scripts():
        raise ValueError("Use the same script version for analysis")
    checks = read(root / "audio-checks.json")
    for lang in LANGS:
        check = checks[lang]
        if (check["zero_equal"] is not True or check["applications"] != 1
                or not 0 < check["max_abs_logit_change"] < math.inf
                or check["wav_sha256"] != screen["clips"][lang+"01"]):
            raise ValueError("Audio intervention check missing or inconsistent")
    inputs = dict(system=engine["system"], fit_inputs=fit["data"], seed=fit["seed"],
                  instructions=screen["questions"], options=screen["screen"],
                  scripts=probe["cases"], screen_audio=screen["clips"], script_audio=probe["clips"])
    for group, plan, cases in (("screen", screen, items()), ("script", probe, scripts())):
        current = {r["id"]: sha(root / (group+"-wavs") / (r["id"]+".wav")) for r in cases}
        if current != plan["clips"]:
            raise ValueError("Audio changed after inference")
    choices = {}
    for row in read(root / "screen/responses.json"):
        if row["task"] != "choice":
            continue
        key = (row["id"], row["audio"], row["swap"])
        if key in choices or type(row["hit"]) is not bool:
            raise ValueError("Invalid screen response")
        choices[key] = row["hit"]
    if len(choices) != 160:
        raise ValueError("Expected 160 choice trials")
    successes = {}
    for lang in LANGS:
        ids = sorted(r["id"] for r in items() if r["lang"] == lang)
        for mode in ("clean", "native"):
            successes[lang+"."+mode] = [int(all(choices[i, mode == "native", s] for s in (False, True)))
                                        for i in ids]
    values = {}
    for r in read(root / "projection/projections.json"):
        key = (r["layer"], r["lang"], r["source"], r["mode"], r["scenario"], r["kind"])
        if key in values or not math.isfinite(r["value"]):
            raise ValueError("Invalid projections")
        values[key] = r["value"]
    if len(values) != 144 * 2 * 4 * 3:
        raise ValueError("Missing projections")
    signs = {}
    for depth, layer in zip(DEPTHS, fit["layers"], strict=True):
        for lang in LANGS:
            for src in SOURCES:
                for mode in ("clean", "native"):
                    key = layer, lang, src, mode
                    signs[".".join((depth, lang, src, mode))] = [
                        int(values[(*key, f"{i:02}", "BR")] > values[(*key, f"{i:02}", "RB")])
                        for i in range(1, 13)]
    return dict(format=FORMAT, inputs=fingerprint(inputs), model=engine["model"], revision=engine["revision"],
                dtype=engine["dtype"], layers=fit["layers"], both_correct=successes, br_above_rb=signs,
                screen_summary=read(root / "screen/summary.json"))


def paired(rows, a, b):
    small, large = np.asarray(a), np.asarray(b)
    if any(x.shape != (rows.shape[1],) or not np.isin(x, [0, 1]).all() for x in (small, large)):
        raise ValueError("Invalid paired binary result")
    delta = 100 * (large.astype(float) - small)
    lo, hi = np.percentile(delta[rows].mean(axis=1), [2.5, 97.5])
    return dict(n=len(delta), count_3B=int(small.sum()), count_7B=int(large.sum()),
                only_3B=int((delta < 0).sum()), only_7B=int((delta > 0).sum()),
                difference_pp=round(float(delta.mean()), 2), low_pp=round(float(lo), 2),
                high_pp=round(float(hi), 2))


def compare(a, b):
    if (a["format"] != FORMAT or b["format"] != FORMAT or a["inputs"] != b["inputs"]
            or not a["inputs"]):
        raise ValueError("Input, script, WAV or format mismatch. No paired comparison.")
    if a["model"] != "Qwen/Qwen2.5-Omni-3B" or b["model"] != "Qwen/Qwen2.5-Omni-7B":
        raise ValueError("Supply the 3B file first, then the 7B file")
    rng = np.random.default_rng(17)
    question = rng.integers(20, size=(5000, 20))
    scenario = rng.integers(12, size=(5000, 12))
    choices, projection = [], []
    for lang in LANGS:
        for mode in ("clean", "native"):
            key = lang+"."+mode
            choices.append(dict(language=lang, mode=mode,
                                **paired(question, a["both_correct"][key], b["both_correct"][key])))
            for depth, l3, l7 in zip(DEPTHS, a["layers"], b["layers"], strict=True):
                for src in SOURCES:
                    key = ".".join((depth, lang, src, mode))
                    projection.append(dict(depth=depth, block_3B=l3, block_7B=l7, language=lang,
                                           mode=mode, direction=src,
                                           **paired(scenario, a["br_above_rb"][key], b["br_above_rb"][key])))
    return choices, projection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    p = actions.add_parser("export")
    p.add_argument("root", type=Path)
    p.add_argument("file", type=Path)
    p = actions.add_parser("compare")
    for arg in ["small", "large", "out"]:
        p.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.action == "export":
        result = export(args.root)
        save(args.file, result)
        print(result["model"], "matched input fingerprint", result["inputs"])
        return
    a, b = read(args.small), read(args.large)
    choices, projection = compare(a, b)
    args.out.mkdir(parents=True)
    for file, data in (("comprehension", choices), ("reversal_ordering", projection)):
        with (args.out / (file + ".csv")).open("x", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    save(args.out / "run.json", dict(inputs=a["inputs"], seed=17, draws=5000,
         sources=[{k: x[k] for k in ("model", "revision", "dtype", "layers")} for x in (a, b)],
         units="7B minus 3B, percentage points. Intervals resample paired items or scenarios.",
         scope="Exploratory, directions fixed, no multiplicity correction. No scored refusal outcomes."))
    for row in choices:
        print(row)


if __name__ == "__main__":
    main()
