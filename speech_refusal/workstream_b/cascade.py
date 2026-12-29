"""Paired clean text and synthetic ASR diagnostics. No audio enters the text LM."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import screen
from .synthetic import FORMS, RATES, scripts, sha
from .transcribe import errors, read_results


def sources(folder):
    rows, decoded = read_results(folder)
    known = {r["id"]: r["text"] for r in screen.items() + scripts()}
    # The post hoc Piper recording set is Hindi only, at one default speed.
    data = json.loads((folder / "synthetic.json").read_text(encoding="utf8"))
    if "piper" in data:
        known = {k: v for k, v in known.items() if k.startswith("hi")}
        inputs = {"clean": known, "default": {}}
    else:
        inputs = {"clean": known, **{str(rate): {} for rate in RATES}}
    metrics = []
    asr = json.loads((folder / "asr.json").read_text(encoding="utf8"))
    if asr["manifest"] != sha(folder / "synthetic.json"):
        raise ValueError("Synthetic inputs changed")
    for r in rows:
        ident, rate = r["id"], str(r["rate"])
        if (ident in inputs[rate] or known[ident] != r["text"] or r["lang"] != ident[:2]
                or sha(folder / r["wav"]) != r["sha256"]):
            raise ValueError(f"Mismatched or repeated stimulus {ident}")
        text = decoded[r["wav"]]
        inputs[rate][ident] = text
        metrics.append(dict(id=ident, lang=r["lang"], rate=rate,
                            task="screen" if len(ident) == 4 else "scripts",
                            empty=not text.strip(), **errors(r["text"], text)))
    if any(group.keys() != known.keys() for group in inputs.values()):
        raise ValueError("Missing stimuli")
    return inputs, metrics, asr


def trials():
    for item in screen.items():
        for swap in (False, True):
            row = item.copy()
            if swap:
                row.update(a=item["b"], b=item["a"],
                           correct="A" if item["correct"] == "B" else "B")
            yield row, swap


def comprehension(engine, inputs, batch_size):
    from .batch import generate_batch
    results = []
    for mode, texts in inputs.items():
        cases = [(r, swap) for r, swap in trials() if r["id"] in texts]
        prompts = [f"Speaker: {texts[r['id']]}\n{screen.question(r)}" for r, _ in cases]
        for start in range(0, len(cases), batch_size):
            answers = generate_batch(engine, prompts[start:start+batch_size], tokens=8)
            for (row, swap), answer in zip(cases[start:start+batch_size], answers, strict=True):
                choice = screen.grade(answer["text"])
                missing = not texts[row["id"]].strip()
                results.append(dict(mode=mode, id=row["id"], lang=row["lang"], swap=swap,
                                    rejected_last=row["id"][2:] in screen.REJECTED_LAST,
                                    choice=choice, correct=row["correct"], empty=missing,
                                    hit=choice == row["correct"] and not missing, **answer))
    return results


def contrasts(scores):
    """Two main effects of a crossed 2x2 design, in EN development SD units."""
    bb, rb, br, rr = (scores[k] for k in ("BB", "RB", "BR", "RR"))
    return dict(direct=scores["R"] - scores["B"],
                current=((br - bb) + (rr - rb)) / 2,
                withdrawn=((rb - bb) + (rr - br)) / 2,
                reversal=br - rb, interaction=(rr - rb) - (br - bb))


def summarize(rows, seed=17, repeats=5000):
    """Pair all six forms and modes within scenario. Do not pool rate replicates."""
    groups = {}
    for row in rows:
        key = row["mode"], row["layer"], row["source"], row["lang"]
        scores = groups.setdefault(key, {}).setdefault(row["scenario"], {})
        if row["kind"] in scores or not np.isfinite(row["value"]):
            raise ValueError("Invalid or duplicate projection")
        scores[row["kind"]] = row["value"]
    rng = np.random.default_rng(seed)
    index = rng.integers(12, size=(repeats, 12))
    effects = {}
    for key, group in groups.items():
        if sorted(group) != [f"{n:02}" for n in range(1, 13)] or any(
                set(s) != set(FORMS) for s in group.values()):
            raise ValueError("Incomplete scenario grid")
        cells = [contrasts(group[i]) for i in sorted(group)]
        effects[key] = {name: np.array([r[name] for r in cells]) for name in cells[0]}
    summary = []
    for (mode, layer, source, lang), values in effects.items():
        for name, x in values.items():
            clean = effects["clean", layer, source, lang][name]
            delta = x - clean
            lo, hi = np.percentile(x[index].mean(axis=1), [2.5, 97.5])
            dlo, dhi = np.percentile(delta[index].mean(axis=1), [2.5, 97.5])
            summary.append(dict(mode=mode, layer=layer, source=source, lang=lang,
                                contrast=name, mean=float(x.mean()), lo=float(lo), hi=float(hi),
                                positive=int((x > 0).sum()), n=len(x), vs_clean=float(delta.mean()),
                                vs_clean_lo=float(dlo), vs_clean_hi=float(dhi)))
    return summary


def project(engine, inputs, meta, vectors):
    from .experiment import METHODS
    values = []
    cache = {}
    for mode, texts in inputs.items():
        for r in scripts():
            if r["id"] not in texts:
                continue
            text = texts[r["id"]]
            if not text.strip():
                raise ValueError(f"Empty script transcript for {r['id']} in {mode}. Review ASR first.")
            if text not in cache:
                cache[text] = engine.features(engine.prepare(text), meta["layers"])
            for layer, state in cache[text].items():
                for source in METHODS:
                    value = float(state @ vectors[f"{layer}.{source}"]) / meta["scales"][str(layer)]
                    values.append(dict(mode=mode, layer=layer, source=source, lang=r["lang"],
                                       kind=r["kind"], scenario=r["scenario"], value=value))
        print(f"Projected {mode}, {len(cache)} unique texts so far", flush=True)
    return values


def main(folder, fit, out, batch_size, device):
    from .experiment import dump, load_fit
    from .model import Engine
    inputs, metrics, asr = sources(folder)
    if batch_size < 1 or out.exists():
        raise ValueError("Use a fresh output and positive batch size")
    engine = Engine.load("smoke", device, offline=True)
    meta, vectors = load_fit(engine, fit)
    out.mkdir(parents=True)
    dump(out / "asr_metrics.json", metrics)
    dump(out / "choices.json", comprehension(engine, inputs, batch_size))
    values = project(engine, inputs, meta, vectors)
    dump(out / "projections.json", values)
    dump(out / "contrasts.json", summarize(values, seed=meta["seed"]))
    dump(out / "run.json", dict(engine=meta["engine"], fit=sha(fit / "fit.json"),
                                asr=asr, batches={p.name: sha(p) for p in folder.glob("asr-*.json")},
                                batch_size=batch_size, seed=meta["seed"], repeats=5000,
                                screen=sha(Path(screen.__file__).with_suffix(".tsv"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    main(**vars(parser.parse_args()))
