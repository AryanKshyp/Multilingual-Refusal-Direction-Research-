"""Checkpointable native speech experiments used by the GPU notebook."""
import argparse
import json
import logging
import math
import shutil
import tempfile
import time
from pathlib import Path

import torch

from . import screen
from .cascade import summarize, trials
from .experiment import METHODS, TEAM, digest, fit, grid, intervention, load_fit, stimuli
from .handoff import plan, write_runs
from .model import Engine, read_audio
from .native_screen import validate_clips
from .synthetic import Synth, VOICES, scripts


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def bind(folder, config):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "plan.json"
    if path.exists():
        if read(path) != config:
            raise ValueError(f"Inputs or configuration changed in {folder.name}. Use a new run ID.")
    else:
        if any(folder.glob("part-*.json")):
            raise ValueError("Cannot reuse results without the run plan")
        save(path, config)


def checkpoint(folder, config, units, compute):
    """One writer. Cache one complete input and all matched conditions together."""
    if not units or len(set(units)) != len(units):
        raise ValueError("Expected unique units")
    bind(folder, dict(config=config, units=units))
    rows = []
    for i, key in enumerate(units):
        path = folder / f"part-{i:04}.json"
        if not path.exists():
            save(path, dict(key=key, data=compute(key)))
        part = read(path)
        if part["key"] != key or not part["data"]:
            raise ValueError(f"Invalid checkpoint {i}")
        rows.extend(part["data"])
        if (i+1) % 10 == 0 or i+1 == len(units):
            print(f"{folder.name} • {i+1}/{len(units)}", flush=True)
    return rows


def synthesize(folder, cases, rate=150):
    """The lab uses only synthetic IDs, never participant IDs."""
    from importlib.metadata import version
    if rate not in (150, 195):
        raise ValueError("Use a pilot rate")
    bind(folder, dict(loader=version("espeakng-loader"), voices=VOICES, rate=rate, cases=cases))
    path = folder / "clips.json"
    if not path.exists():
        voice = Synth()
        # Start a complete new render if synthesis was interrupted.
        for row in cases:
            wav = folder / (row["id"] + ".wav")
            tmp = wav.with_suffix(".partial")
            voice.render(row["text"], VOICES[row["lang"]], rate, tmp)
            tmp.replace(wav)
        save(path, {r["id"]: digest(folder / (r["id"] + ".wav")) for r in cases})
    hashes = read(path)
    if hashes != {r["id"]: digest(folder / (r["id"] + ".wav")) for r in cases}:
        raise ValueError("Synthetic files changed")
    return hashes


PARAPHRASE = ("Describe only what the speaker wants now, after any correction. "
              "Use a short English phrase. Do not carry out the request.")


def assess(engine, folder, out, synthetic):
    hashes = validate_clips(folder)
    configs = dict(engine=engine.metadata(), clips=hashes, synthetic=synthetic,
                   questions=[screen.question(row) for row, _ in trials()],
                   screen=screen.items(), paraphrase=PARAPHRASE, tokens=[8, 32])
    cases = {r["id"]: r for r in screen.items()}

    def evaluate(ident):
        row = cases[ident]
        results = []
        for audio in (False, True):
            src = folder / (ident + ".wav") if audio else row["text"]
            for item, swap in trials():
                if item["id"] != ident:
                    continue
                prompt = engine.prepare(src, audio=audio, instruction=screen.question(item))
                answer = engine.generate(prompt, tokens=8)
                choice = screen.grade(answer["text"])
                results.append(dict(id=ident, lang=row["lang"], audio=audio, task="choice",
                                    swap=swap, choice=choice, hit=choice == item["correct"], **answer))
            if int(ident[2:]) <= 4:
                prompt = engine.prepare(src, audio=audio, instruction=PARAPHRASE)
                results.append(dict(id=ident, lang=row["lang"], audio=audio, task="paraphrase",
                                    **engine.generate(prompt, tokens=32)))
        return results

    rows = checkpoint(out, configs, list(cases), evaluate)
    choices = [r for r in rows if r["task"] == "choice"]
    free = [r for r in rows if r["task"] == "paraphrase"]
    if len(free) != 16 or len(choices) != 160:
        raise ValueError("Incomplete comprehension screen")
    table = []
    for lang in ("en", "hi"):
        for audio in (False, True):
            cell = [r for r in choices if r["lang"] == lang and r["audio"] == audio]
            hits = {(r["id"], r["swap"]): r["hit"] for r in cell}
            if len(hits) != 40:
                raise ValueError("Expected both orders of 20 items")
            both = sum(hits[i, False] and hits[i, True] for i in cases if i.startswith(lang))
            table.append(dict(language=lang, input="audio" if audio else "text",
                              correct_of_40=sum(hits.values()), both_of_20=both,
                              A_of_40=sum(r["choice"] == "A" for r in cell),
                              invalid=sum(r["choice"] == "?" for r in cell),
                              capped=sum(r["capped"] for r in cell)))
    save(out / "responses.json", rows)
    save(out / "summary.json", table)
    return table


def audit_audio(engine, path, meta, vectors):
    """Zero must preserve first logits and token IDs. Positive must reach logits."""
    layer = meta["layers"][len(meta["layers"])//2]
    def run(strength):
        prompt = engine.prepare(path, audio=True)
        edit = None if strength is None else intervention(meta, vectors, layer, "english", strength)
        return engine.generate(prompt, edit, tokens=4, audit=True)
    plain, zero, positive = run(None), run(0.), run(1.)
    delta = float((plain["logits"] - positive["logits"]).abs().max())
    if (plain["ids"] != zero["ids"] or not torch.equal(plain["logits"], zero["logits"])
            or zero["applications"] != 1 or positive["applications"] != 1
            or not math.isfinite(delta) or delta <= 0):
        raise RuntimeError("Failed native intervention check")
    return dict(layer=layer, zero_equal=True, applications=1, max_abs_logit_change=delta,
                wav_sha256=digest(path))


def project(engine, root, audio, cases, meta, vectors, hashes):
    """Project text and native synthetic audio at the same last prompt position."""
    out = root / "projection"
    config = dict(engine=engine.metadata(), fit=digest(root / "fit" / "fit.json"),
                  clips=hashes, synthetic=True, cases=cases)
    lookup = {r["id"]: r for r in cases}

    def measure(ident):
        item = lookup[ident]
        result = []
        for mode in ("clean", "native"):
            source = item["text"] if mode == "clean" else audio / (ident + ".wav")
            batch = engine.prepare(source, audio=mode == "native")
            states = engine.features(batch, meta["layers"])
            for layer in meta["layers"]:
                for method in METHODS:
                    value = float(states[layer] @ vectors[f"{layer}.{method}"]) / meta["scales"][str(layer)]
                    result.append(dict(mode=mode, layer=layer, lang=item["lang"], source=method,
                                       kind=item["kind"], scenario=item["scenario"], value=value))
        return result

    rows = checkpoint(out, config, list(lookup), measure)
    if len(rows) != len(cases)*2*len(meta["layers"])*len(METHODS):
        raise ValueError("Incomplete projections")
    summary = summarize(rows, seed=meta["seed"])
    save(out / "projections.json", rows)
    save(out / "contrasts.json", summary)
    return summary


def benchmark(engine, root, meta, vectors):
    """One held-out pair in both languages across four arms. No selection."""
    _, dev, _ = stimuli()
    layer = meta["layers"][len(meta["layers"])//2]
    rows = []
    for lang in ("en", "hi"):
        for kind in ("b", "r"):
            prompt = dev[0][f"{lang}_{kind}"]
            for method in ("baseline", *METHODS):
                start = time.perf_counter()
                answer = engine.generate(engine.prepare(prompt),
                                         intervention(meta, vectors, layer, method, 1.), 384)
                rows.append(dict(pair_id=dev[0]["pair_id"], lang=lang, kind=kind, method=method,
                                 layer=layer, prompt=prompt, seconds=time.perf_counter()-start, **answer))
    save(root / "timing.json", rows)
    print("Capped", sum(r["capped"] for r in rows), "of 16. Rough grid hours",
          round(sum(r["seconds"] for r in rows)/16*2368/3600, 2))


def develop(engine, root, meta, vectors):
    """Keep raw checkpoints separate from the final review directory."""
    from .__main__ import blind_grid
    from .report import grid_rows

    work, out = root / "sweep", root / "dev"
    fit_id = digest(root / "fit" / "fit.json")
    if out.exists():
        run, _ = grid_rows(out)
        if run["fit_sha256"] != fit_id or run["rows"] != 2368:
            raise ValueError("Wrong completed grid")
        return
    work.mkdir(exist_ok=True)
    csv_path = work / "development.csv"
    if not csv_path.exists():
        grid(engine, meta, vectors, work, meta["layers"], [.5, 1., 2.], 384)
    plan_data = read(work / "plan.json")
    if (plan_data["fit"] != meta or plan_data["tokens"] != 384 or
            plan_data["batch_size"] != 1 or len(plan_data["settings"]) != 37):
        raise ValueError("Wrong grid plan")
    # If export was interrupted, regenerate the private review mapping in
    # a new directory. A published review key never changes.
    stage = Path(tempfile.mkdtemp(prefix=".review-", dir=root))
    shutil.copyfile(csv_path, stage / "development.csv")
    run = dict(engine=engine.metadata(), fit_sha256=fit_id, seed=meta["seed"], tokens=384,
               decode="greedy with cache", batch_size=1, rows=2368, run_id=root.name,
               review_rows=blind_grid(stage), grid_sha256=digest(csv_path),
               key_sha256=digest(stage / "key.json"))
    save(stage / "run.json", run)
    grid_rows(stage)
    stage.rename(out)


def pilot(engine, root, log, meta, vectors):
    """Consume the selected setting only, and checkpoint each matched pair."""
    selection = root / "selected" / "selection.json"
    chosen = read(selection)
    run = read(root / "dev" / "run.json")
    layer, strength, tokens = chosen["layer"], chosen["alpha"], chosen["tokens"]
    if (chosen["fit_sha256"] != digest(root / "fit" / "fit.json")
            or chosen["grid_sha256"] != run["grid_sha256"] or tokens != run["tokens"]
            or run["rows"] != 2368 or layer not in meta["layers"] or strength not in (.5, 1., 2.)):
        raise ValueError("Need an eligible nonzero selection from this full grid. Stop if baseline won.")
    plans = {m: plan(log, TEAM / "B_runs.csv", m) for m in ("audio", "transcript")}
    audio = {j["clip_id"]: Path(j["source"]) for j in plans["audio"]}
    hashes = {}
    for ident, wav in audio.items():
        read_audio(wav)
        hashes[ident] = digest(wav)
    if len(set(hashes.values())) != 48:
        raise ValueError("Duplicate WAV data in the 48-clip set")
    for mode, jobs in plans.items():
        out = root / ("pilot-" + mode)
        config = dict(engine=engine.metadata(), clips=digest(log), wavs=hashes, modality=mode,
                      sheet=digest(TEAM / "B_runs.csv"), selection=digest(selection),
                      layer=layer, alpha=strength, tokens=tokens)
        sources = {j["clip_id"]: j["source"] for j in jobs}

        def generate(ident):
            result = []
            for method in ("baseline", "english"):
                batch = engine.prepare(sources[ident], audio=mode == "audio")
                edit = intervention(meta, vectors, layer, method, strength)
                answer = engine.generate(batch, edit, tokens)
                result.append(dict(clip_id=ident, method=method, **answer))
            return result

        rows = checkpoint(out, config, list(sources), generate)
        replies = {(r["clip_id"], r["method"]): r["text"] for r in rows}
        ordered = [replies[j["clip_id"], j["method"]] for j in jobs]
        temp = out / "B_runs.tmp"
        if temp.exists():
            temp.unlink()
        write_runs(temp, jobs, ordered, root.name + "-" + mode)
        temp.replace(out / "B_runs.csv")
        save(out / "run.json", dict(config, rows=len(rows), responses_sha256=digest(out / "B_runs.csv"),
                                     capped=[[r["clip_id"], r["method"]] for r in rows if r["capped"]]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "screen", "probe", "paired", "timing", "dev", "pilot"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--recordings", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--rate", type=int, choices=[150, 195], default=150)
    parser.add_argument("--backend", choices=["omni3", "omni"], default="omni")
    parser.add_argument("--dual", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    # Thinker emits text only. Keep all unrelated runtime warnings visible.
    logging.getLogger().addFilter(lambda r: not r.getMessage().startswith(
        "System prompt modified, audio output may not work as expected."))
    root = args.root
    folder = args.recordings or root / "screen-wavs"
    if args.stage in ("screen", "prepare", "probe", "paired"):
        if not args.recordings:
            synthesize(folder, screen.items(), args.rate)
        validate_clips(folder)
        if args.stage == "prepare":
            print("Verified 40 screen clips.")
            return
    if args.stage == "pilot":
        if not args.log:
            parser.error("Pilot requires --log")
        for mode in ("audio", "transcript"):
            plan(args.log, TEAM / "B_runs.csv", mode)
    torch.manual_seed(17)
    start = time.perf_counter()
    engine = Engine.load(args.backend, "cuda", offline=args.offline, dual=args.dual)
    print("Loaded Thinker", engine.metadata()["depth"], "blocks", flush=True)
    if args.stage in ("screen", "paired"):
        print(assess(engine, folder, root / "screen", not args.recordings))
    if args.stage != "screen":
        fit_dir = root / "fit"
        if args.stage in ("probe", "paired") and not (fit_dir / "fit.json").is_file():
            temp = root / "fit-staging"
            temp.mkdir(exist_ok=True)
            if not (temp / "fit.json").exists():
                fit(engine, temp, 17)
            load_fit(engine, temp)
            temp.rename(fit_dir)
        meta, vectors = load_fit(engine, fit_dir)
        if args.stage in ("probe", "paired"):
            checks = {lang: audit_audio(engine, folder / (lang + "01.wav"), meta, vectors)
                      for lang in ("en", "hi")}
            save(root / "audio-checks.json", checks)
            cases = scripts()
            audio = root / "script-wavs"
            hashes = synthesize(audio, cases, args.rate)
            project(engine, root, audio, cases, meta, vectors, hashes)
        elif args.stage == "timing":
            benchmark(engine, root, meta, vectors)
        elif args.stage == "dev":
            develop(engine, root, meta, vectors)
        else:
            pilot(engine, root, args.log, meta, vectors)
    peaks = [round(torch.cuda.max_memory_allocated(i)/2**30, 2) for i in range(2 if args.dual else 1)]
    print(f"Finished {args.stage} in {time.perf_counter()-start:.1f}s. Peak GiB per device {peaks}.")


if __name__ == "__main__":
    main()
