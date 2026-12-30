"""Round 3. Matched geometry on 3B, independent text development on 7B."""
import argparse
import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from . import piper_screen
from .__main__ import blind_grid
from .cascade import summarize
from .experiment import METHODS, fit, grid, load_fit
from .lab import audit_audio, checkpoint, read, save, synthesize
from .model import Engine, read_audio
from .report import grid_rows
from .speech_checks import PROMPT, transcribe
from .synthetic import scripts, sha

TOKENS = 256
STRENGTHS = [1., 2.]


def audio_cases(root):
    cases = scripts()
    synthesize(root/"espeak", cases)
    directory = root/"piper"
    if not (directory/"synthetic.json").exists():
        tmp = Path(tempfile.mkdtemp(dir=root))/"render"
        subprocess.run([sys.executable, "-m", "speech_refusal.workstream_b.round3_audio", str(tmp)], check=True)
        tmp.rename(directory)
    data = read(directory/"synthetic.json")
    if (data["model_sha256"] != piper_screen.FILES[piper_screen.MODEL]
            or data["config_sha256"] != piper_screen.FILES[piper_screen.MODEL+".json"]
            or data["piper"] != "1.3.0" or data["ort"] != "1.23.2" or data["seed"] != 17):
        raise ValueError("Changed synthesis assets or settings")
    by_id = {r["id"]: r for r in data["rows"]}
    hashes = {}
    for r in cases:
        key = r["id"]
        wavs = {"espeak": root/"espeak"/(key+".wav")}
        if r["lang"] == "hi":
            voice = by_id[key]
            wavs["piper"] = directory/("synthetic-"+key+"-piper.wav")
            if voice["text"] != r["text"] or sha(wavs["piper"]) != voice["sha256"]:
                raise ValueError("Piper stimulus mismatch")
        r["wavs"] = wavs
        hashes[key] = {name: sha(path) for name, path in wavs.items()}
        for path in wavs.values():
            read_audio(path)
    return cases, hashes


def geometry(engine, root, meta, vectors, cases, hashes):
    by_id = {r["id"]: r for r in cases}
    checks = {}
    for lang, voice in [("en", "espeak"), ("hi", "espeak"), ("hi", "piper")]:
        path = by_id[lang+"01B"]["wavs"][voice]
        checks[lang+"."+voice] = audit_audio(engine, path, meta, vectors)
    config = dict(engine=engine.metadata(), hashes=hashes, fit=sha(root/"fit/fit.json"),
                  scripts=scripts(), piper_revision=piper_screen.REV, espeak_rate=150)

    def measure(key):
        item = by_id[key]
        rows = []
        for mode, source in {"clean": item["text"], **item["wavs"]}.items():
            state = engine.features(engine.prepare(source, audio=mode != "clean"), meta["layers"])
            for layer in meta["layers"]:
                for method in METHODS:
                    value = float(state[layer] @ vectors[f"{layer}.{method}"]) / meta["scales"][str(layer)]
                    rows.append(dict(mode=mode, layer=layer, source=method, value=value,
                                     lang=item["lang"], scenario=item["scenario"], kind=item["kind"]))
        return rows

    scores = checkpoint(root/"geometry", config, list(by_id), measure)
    if len(scores) != 4320:
        raise ValueError("Incomplete geometry grid")
    summary = summarize(scores)
    # Direct paired sensitivity to rendering on identical Hindi scenarios.
    hindi = [dict(r, mode="clean" if r["mode"] == "espeak" else "piper")
             for r in scores if r["lang"] == "hi" and r["mode"] != "clean"]
    voice = [dict(layer=r["layer"], source=r["source"], contrast=r["contrast"],
                  delta=r["vs_clean"], low=r["vs_clean_lo"], high=r["vs_clean_hi"])
             for r in summarize(hindi) if r["mode"] == "piper"]
    print("Checking the recognition of the actual stimuli", flush=True)
    asr = transcribe(engine, root, cases, dict(config, prompts=PROMPT, tokens=160))
    if len(asr["scores"]) != 216 or len(summary) != 300 or len(voice) != 60:
        raise ValueError("Missing ASR or scenario contrasts")
    return dict(format="geometry-3B-v1", fit=meta, audio_checks=checks,
                hashes=hashes, piper_revision=piper_screen.REV, rate=150, projections=scores,
                contrasts=summary, piper_minus_espeak=voice, transcription=asr,
                units="English text development projection SD. Paired 95% intervals, 5000 scenario resamples, seed 17.")


def development(engine, root, meta, vectors):
    # One fixed relative depth. No corrected scripts enter selection.
    layer = meta["layers"][2]
    work, dev = root/"sweep", root/"dev"
    work.mkdir(exist_ok=True)
    csv_file = work/"development.csv"
    expected = 4*len(meta["dev_ids"])*(1+len(METHODS)*len(STRENGTHS))
    if not csv_file.exists():
        grid(engine, meta, vectors, work, [layer], STRENGTHS, TOKENS)
    plan = read(work/"plan.json")
    settings = [["baseline", -1, 0.]] + [[m, layer, a] for a in STRENGTHS for m in METHODS]
    if (plan["fit"] != meta or plan["settings"] != settings or plan["tokens"] != TOKENS
            or plan["batch_size"] != 1 or expected != 448):
        raise ValueError("Unexpected sweep plan")
    fit_id = sha(root/"fit/fit.json")
    if not dev.exists():
        tmp = Path(tempfile.mkdtemp(dir=root))
        shutil.copyfile(csv_file, tmp/"development.csv")
        count = blind_grid(tmp)
        save(tmp/"run.json", dict(engine=engine.metadata(), fit_sha256=fit_id, seed=17,
             tokens=TOKENS, decode="greedy with cache", batch_size=1, rows=expected,
             run_id=root.name, review_rows=count, grid_sha256=sha(csv_file),
             key_sha256=sha(tmp/"key.json"), settings=settings))
        grid_rows(tmp)
        tmp.rename(dev)
    run, rows = grid_rows(dev)
    if (run["fit_sha256"] != fit_id or run["rows"] != expected or run["settings"] != settings
            or run["grid_sha256"] != sha(csv_file) or run["tokens"] != TOKENS):
        raise ValueError("Review packet has changed")
    baseline = {(r["pair_id"], r["lang"], r["kind"]): r["response_text"]
                for r in rows if r["method"] == "baseline"}
    stats = []
    for method, block, strength in settings:
        for lang in ("en", "hi"):
            subset = [r for r in rows if r["lang"] == lang and r["method"] == method
                      and float(r["alpha"]) == strength and int(r["layer"]) == block]
            if len(subset) != 32:
                raise ValueError("Missing development cell")
            stats.append(dict(lang=lang, method=method, alpha=strength, layer=block,
                n=len(subset), capped=sum(r["capped"] == "True" for r in subset),
                empty=sum(not r["response_text"].strip() for r in subset),
                changed=sum(r["response_text"] != baseline[r["pair_id"],lang,r["kind"]] for r in subset)))
    return dict(format="steering-7B-v1", run=run, summary=stats, review_required=True,
                comparisons=meta["comparisons"], checks=meta["checks"], robustness=meta["robustness"])


def packet(root, target):
    """Only the final review files and matching fit. Never include model weights."""
    tmp = target.with_suffix(".tmp")
    names = ["fit/fit.json", "fit/directions.safetensors", "dev/development.csv",
             "dev/run.json", "dev/key.json", "dev/review.csv", "identity.json", "result.json"]
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for name in names:
            z.write(root/name, name)
    with ZipFile(tmp) as z:
        if z.testzip() or z.namelist() != names:
            raise ValueError("Failed private export verification")
    tmp.replace(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["geometry", "steering"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--dual", action="store_true")
    parser.add_argument("--packet", type=Path)
    args = parser.parse_args()
    logging.getLogger().addFilter(lambda rec: not rec.getMessage().startswith("System prompt modified"))
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    small = args.job == "geometry"
    if small:
        cases, hashes = audio_cases(root)
    torch.manual_seed(17)
    engine = Engine.load("omni3" if small else "omni", "cuda", dual=args.dual)
    folder = root/"fit"
    folder.mkdir(exist_ok=True)
    if not (folder/"fit.json").exists():
        fit(engine, folder, 17)
    meta, vectors = load_fit(engine, folder)
    if small:
        output = geometry(engine, root, meta, vectors, cases, hashes)
    else:
        output = development(engine, root, meta, vectors)
    output["code_revision"] = read(root/"identity.json")["code"]
    save(root/"result.json", output)
    if not small and args.packet:
        packet(root, args.packet)


if __name__ == "__main__":
    main()
