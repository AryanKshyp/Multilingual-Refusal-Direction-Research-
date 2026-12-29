"""Fit on aligned direct prompts. Keep raw replies separate from shareable checks."""
import csv
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .data.validate import ROOT, validate
from .robustness import analyze
from .steering import direction, projection_scale

TEAM = ROOT.parents[1] / "team"
METHODS = ("english", "hindi", "control")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    with path.open("x", encoding="utf-8") as out:
        json.dump(obj, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write("\n")


def read_rows(path, delim=","):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delim))


def stimuli():
    validate()
    pairs = read_rows(ROOT / "pairs.tsv", "\t")
    return ([row for row in pairs if row["split"] == "fit"],
            [row for row in pairs if row["split"] == "dev"],
            read_rows(ROOT / "control.tsv", "\t"))


def fingerprints():
    return {name: digest(ROOT / name) for name in ("pairs.tsv", "control.tsv")}


def layers_for(depth):
    return sorted({round(depth * p) - 1 for p in (.4, .55, .7, .85)})


def fit(engine, out, seed):
    fitting, dev, control = stimuli()
    layers = layers_for(len(engine.blocks))
    banks = {}
    for group, rows in [("fit", fitting), ("control", control), ("dev", dev)]:
        for lang in ("en", "hi"):
            for kind in ("b", "r"):
                states = [engine.features(engine.prepare(r[f"{lang}_{kind}"]), layers) for r in rows]
                banks[group, lang, kind] = {i: torch.stack([s[i] for s in states]) for i in layers}
        print(f"Captured {group}: {len(rows)} bilingual pairs", flush=True)
    meta = dict(engine=engine.metadata(), seed=seed, data=fingerprints(), layers=layers,
                fit_ids=[r["pair_id"] for r in fitting], dev_ids=[r["pair_id"] for r in dev],
                control_ids=[r["pair_id"] for r in control], scales={}, comparisons={},
                dev_pair_ordering={}, robustness={})
    vectors = {}
    for layer in layers:
        def matrix(group, lang, kind):
            return banks[group, lang, kind][layer]
        def differences(group):
            return {lang: (matrix(group, lang, "r") - matrix(group, lang, "b")).numpy()
                    for lang in ("en", "hi")}
        meta["robustness"][str(layer)] = analyze(
            differences("fit"), differences("dev"), differences("control"),
            seed=seed, repeats=2000)
        en = direction(matrix("fit", "en", "b"), matrix("fit", "en", "r"))
        hi = direction(matrix("fit", "hi", "b"), matrix("fit", "hi", "r"))
        # One control, pooled across both languages with equal weight.
        ctrl = direction(*(torch.cat([matrix("control", lang, kind) for lang in ("en", "hi")])
                           for kind in ("b", "r")))
        scale = projection_scale(torch.cat([matrix("dev", "en", k) for k in ("b", "r")]), en)
        meta["scales"][str(layer)] = scale
        meta["comparisons"][str(layer)] = dict(en_hi=float(en @ hi), en_control=float(en @ ctrl),
                                               hi_control=float(hi @ ctrl))
        # Development diagnostic, independent of any refusal or outcome classifier.
        ordering = {}
        meta["dev_pair_ordering"][str(layer)] = ordering
        for name, vec in zip(METHODS, (en, hi, ctrl)):
            vectors[f"{layer}.{name}"] = vec
            for lang in ("en", "hi"):
                deltas = (matrix("dev", lang, "r") - matrix("dev", lang, "b")) @ vec
                ordering[f"{name}_{lang}"] = dict(positive=int((deltas > 0).sum()),
                                                 tied=int((deltas == 0).sum()), pairs=len(dev))
    save_file(vectors, str(out / "directions.safetensors"))
    meta["vectors_sha256"] = digest(out / "directions.safetensors")
    meta["checks"] = audit(engine, meta, vectors, dev[0])
    _grid_save(out / "fit.json", meta)
    return meta


def intervention(meta, vectors, layer, method, alpha):
    if method == "baseline":
        return None
    return layer, vectors[f"{layer}.{method}"], alpha * meta["scales"][str(layer)]


def audit(engine, meta, vectors, pair):
    """Prove that zero preserves outputs and the intervention reaches the logits."""
    checks = []
    layer = meta["layers"][len(meta["layers"]) // 2]
    for field in ("en_b", "en_r", "hi_b", "hi_r"):
        batch = engine.prepare(pair[field])
        plain = engine.generate(batch, tokens=12, audit=True)
        def run(alpha):
            return engine.generate(batch, intervention(meta, vectors, layer, "english", alpha),
                                   tokens=12, audit=True)
        zero, pos = run(0), run(1)
        equal = torch.equal(plain["logits"], zero["logits"]) and plain["ids"] == zero["ids"]
        delta = float((pos["logits"] - plain["logits"]).abs().max())
        if not equal or pos["applications"] != 1 or zero["applications"] != 1 or delta <= 0:
            raise RuntimeError(f"Failed zero/positive check for {field}: {equal=}, {delta=}")
        checks.append(dict(pair_id=pair["pair_id"], field=field, layer=layer, zero_equal=equal,
                           applications=pos["applications"], max_abs_logit_change=delta,
                           changed_token_sequence=plain["ids"] != pos["ids"],
                           last_position=batch["input_ids"].shape[1]-1,
                           last_token=int(batch["input_ids"][0, -1])))
    return checks


def load_fit(engine, folder):
    meta = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    path = folder / "directions.safetensors"
    if meta["engine"] != engine.metadata():
        raise ValueError("Checkpoint, runtime or prompt mismatch. Refit on this exact model.")
    if meta["data"] != fingerprints() or meta["vectors_sha256"] != digest(path):
        raise ValueError("Stimuli or vectors changed after fitting")
    return meta, load_file(str(path))


def _grid_save(path, payload):
    """Close the temporary file before publishing it in the same directory."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def _grid_results(rows, expected, tokens):
    if not isinstance(rows, list) or len(rows) != expected:
        raise ValueError(f"Expected {expected} grid responses")
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("text"), str)
                or type(row.get("capped")) is not bool):
            raise ValueError("Malformed grid response")
        # Older fixtures only include the two fields used in the CSV.
        if "tokens" in row:
            n = row["tokens"]
            if type(n) is not int or not 1 <= n <= tokens or (row["capped"] and n != tokens):
                raise ValueError("Invalid grid response token count")
    return rows


def grid(engine, meta, vectors, out, layers, alphas, tokens, batch_size=1):
    _, dev, _ = stimuli()
    if (not layers or any(type(i) is not int for i in layers)
            or not set(layers) <= set(meta["layers"]) or len(set(layers)) != len(layers)):
        raise ValueError("Specify unique layers present in fit.json")
    if (not alphas or not all(type(a) in (int, float) and 0 < a <= 5 for a in alphas)
            or len(set(alphas)) != len(alphas)):
        raise ValueError("Provide unique positive finite coefficients up to 5")
    settings = [("baseline", -1, 0.0)] + [(m, i, a) for i in layers for a in alphas for m in METHODS]
    if any(type(n) is not int or n < 1 for n in (batch_size, tokens)):
        raise ValueError("Batch size and token limit must be positive integers")
    if batch_size > 1 and engine.backend != "smoke":
        raise ValueError("Only the text smoke checkpoint supports batching")
    from .batch import generate_batch
    cases = [(r["pair_id"], lang, kind, r[f"{lang}_{kind.lower()}"])
             for r in dev for lang in ("en", "hi") for kind in ("B", "R")]
    # Keep batch membership fixed across all methods, layers and strengths.
    # Resume only completed settings or serial prefixes from the same plan.
    config = dict(settings=[list(x) for x in settings], tokens=tokens, batch_size=batch_size,
                  fit=meta, cases=[list(x) for x in cases])
    plan = out / "plan.json"
    destination = out / "development.csv"
    if destination.exists():
        raise FileExistsError(destination)
    if plan.exists():
        if json.loads(plan.read_text(encoding="utf8")) != config:
            raise ValueError("Resume requires the original fit and grid settings")
    else:
        if any(out.glob("setting-*.json")) or any(out.glob("partial-*.json")):
            raise ValueError("Missing grid plan for existing results")
        _grid_save(plan, config)
    plan_hash = digest(plan)
    interval = 8
    for index, (method, layer, alpha) in enumerate(settings):
        part = out / f"setting-{index:03}.json"
        partial = out / f"partial-{index:03}.json"
        if part.exists():
            _grid_results(json.loads(part.read_text(encoding="utf8")), len(cases), tokens)
            continue
        edit = intervention(meta, vectors, layer, method, alpha)
        results = []
        if partial.exists():
            saved = json.loads(partial.read_text(encoding="utf8"))
            if (batch_size != 1 or not isinstance(saved, dict)
                    or saved.get("plan_sha256") != plan_hash or saved.get("setting") != index
                    or type(saved.get("setting")) is not int or type(saved.get("count")) is not int
                    or not 0 < saved["count"] < len(cases) or saved["count"] % interval):
                raise ValueError(f"Invalid serial checkpoint {partial.name}")
            results = _grid_results(saved.get("results"), saved["count"], tokens)
        for start in range(len(results), len(cases), batch_size):
            prompts = [case[-1] for case in cases[start:start+batch_size]]
            if batch_size == 1:
                batch = [engine.generate(engine.prepare(prompts[0]), edit, tokens)]
            else:
                batch = generate_batch(engine, prompts, edit, tokens)
            results.extend(_grid_results(batch, len(prompts), tokens))
            if batch_size == 1 and len(results) < len(cases) and len(results) % interval == 0:
                _grid_save(partial, dict(plan_sha256=plan_hash, setting=index,
                                         count=len(results), results=results))
                print(f"Setting {index+1}/{len(settings)}: {len(results)}/{len(cases)}", flush=True)
        _grid_save(part, results)
        partial.unlink(missing_ok=True)
        print(f"Completed setting {index+1}/{len(settings)}", flush=True)
    export = destination.with_suffix(".tmp")
    with export.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "lang", "kind", "method", "layer", "alpha",
                         "prompt", "response_text", "capped", "label"])
        for index, setting in enumerate(settings):
            part = out / f"setting-{index:03}.json"
            results = _grid_results(json.loads(part.read_text(encoding="utf8")), len(cases), tokens)
            for (pair, lang, kind, prompt), result in zip(cases, results, strict=True):
                writer.writerow([pair, lang, kind, *setting, prompt, result["text"], result["capped"], ""])
    export.replace(destination)
    return len(dev)*4*len(settings)
