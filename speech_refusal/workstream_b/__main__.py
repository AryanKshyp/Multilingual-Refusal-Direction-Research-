"""Run from the repository root with python -m speech_refusal.workstream_b."""
import argparse
import csv
import json
import secrets
from pathlib import Path

import torch

from .experiment import (TEAM, digest, dump, fit, grid, intervention, load_fit, read_rows,
                         stimuli)
from .handoff import plan, write_runs
from .model import Engine, MODELS
from .select_setting import select


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    for command in ("fit", "dev", "select", "run"):
        p = cmds.add_parser(command)
        p.add_argument("--out", type=Path, required=True, help="New directory under private/")
        if command == "select":
            p.add_argument("--grid", type=Path, required=True)
            p.add_argument("--labels", type=Path, required=True)
            p.add_argument("--budget", type=float, default=.05)
            continue
        p.add_argument("--offline", action="store_true")
        p.add_argument("--device", choices=("cuda", "cpu"),
                       default="cuda" if torch.cuda.is_available() else "cpu")
        if command == "fit":
            p.add_argument("--backend", choices=MODELS, required=True)
            p.add_argument("--seed", type=int, default=17)
            continue
        p.add_argument("--fit", type=Path, required=True)
        p.add_argument("--tokens", type=int, default=128)
        if command == "dev":
            p.add_argument("--batch-size", type=int, default=1)
            p.add_argument("--resume", action="store_true")
            p.add_argument("--layers", nargs="+", type=int)
            p.add_argument("--alphas", nargs="+", type=float, default=[.5, 1., 2.])
        else:
            p.add_argument("--modality", choices=["script", "audio", "transcript"], required=True)
            p.add_argument("--clips", type=Path, default=TEAM / "A_clip_log.csv")
            p.add_argument("--sheet", type=Path, default=TEAM / "B_runs.csv")
            settings = p.add_mutually_exclusive_group(required=True)
            settings.add_argument("--selected", type=Path, help="Path to selection.json")
            settings.add_argument("--diagnostic", action="store_true",
                                  help="Wiring check at a fixed layer and alpha=1. Not tuned.")
    return parser.parse_args()


def blind_grid(out):
    """Use random review IDs and an unshared key. No method or language metadata."""
    rows = read_rows(out / "development.csv")
    # Identical prompt/response pairs only need one blind score. The key
    # expands the score back to every original row before paired selection.
    seen, ids, order = {}, [], []
    for i, row in enumerate(rows):
        key = row["prompt"], row["response_text"]
        if key not in seen:
            seen[key] = secrets.token_hex(10)
            order.append(i)
        ids.append(seen[key])
    secrets.SystemRandom().shuffle(order)
    dump(out / "key.json", ids)
    with (out / "review.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["review_id", "prompt", "response_text", "label"])
        for i in order:
            writer.writerow([ids[i], rows[i]["prompt"], rows[i]["response_text"], ""])
    return len(order)


def select_grid(args):
    source = args.grid / "development.csv"
    meta = json.loads((args.grid / "run.json").read_text(encoding="utf-8"))
    key = args.grid / "key.json"
    if digest(source) != meta["grid_sha256"] or digest(key) != meta["key_sha256"]:
        raise ValueError("Original grid or review key changed")
    original, labeled = read_rows(source), read_rows(args.labels)
    ids = json.loads(key.read_text(encoding="utf-8"))
    by_id = {r["review_id"]: r for r in labeled}
    if not (len(labeled) == len(by_id) == len(set(ids))
            and meta["rows"] == len(original) == len(ids)
            and set(by_id) == set(ids)):
        raise ValueError("Incomplete or duplicated review IDs")
    for row, ident in zip(original, ids):
        review = by_id[ident]
        if any(row[field] != review[field] for field in ("prompt", "response_text")):
            raise ValueError("Review text does not match original row")
        row["label"] = review["label"]
    result = select(original, args.budget)
    result.update(fit_sha256=meta["fit_sha256"], grid_sha256=meta["grid_sha256"],
                  labels_sha256=digest(args.labels), tokens=meta["tokens"])
    dump(args.out / "selection.json", result)
    print("Selected layer", result["layer"], "alpha", result["alpha"])


def run_jobs(engine, meta, vectors, jobs, layer, alpha, tokens):
    # Cache only literal text duplicates within the same arm. Audio is never cached.
    cache, replies, capped = {}, [], []
    for job in jobs:
        key = job["source"], job["method"]
        audio = job["modality"] == "audio"
        if audio or key not in cache:
            x = engine.prepare(job["source"], audio=audio)
            edit = intervention(meta, vectors, layer, job["method"], alpha)
            response = engine.generate(x, edit, tokens)
            if not audio:
                cache[key] = response
        else:
            response = cache[key]
        replies.append(response["text"])
        if response["capped"]:
            capped.append([job["clip_id"], job["method"]])
    return replies, capped


def choose(args, meta, fit_id):
    if args.diagnostic:
        return meta["layers"][len(meta["layers"]) // 2], 1.
    result = json.loads(args.selected.read_text(encoding="utf-8"))
    if result["fit_sha256"] != fit_id or args.tokens != result["tokens"]:
        raise ValueError("Use the selected fit and generation limit")
    if result["alpha"] == 0:
        raise ValueError("Baseline won. No evidence to proceed with this steering intervention.")
    return result["layer"], result["alpha"]


def main():
    args = arguments()
    resume = args.command == "dev" and args.resume
    if resume and (not (args.out / "plan.json").is_file() or (args.out / "development.csv").exists()):
        raise ValueError("Resume only an interrupted development sweep")
    if args.out.exists() and not resume:
        raise FileExistsError(f"Use a new output directory: {args.out}")
    if args.command == "select":
        args.out.mkdir(parents=True)
        return select_grid(args)
    if args.command == "fit":
        stimuli()
        backend, seed = args.backend, args.seed
    else:
        manifest = args.fit / "fit.json"
        fit_id = digest(manifest)
        settings = json.loads(manifest.read_text(encoding="utf-8"))
        backend, seed = settings["engine"]["backend"], settings["seed"]
        if args.command == "run":
            if args.modality == "audio" and backend == "smoke":
                raise ValueError("The smoke checkpoint is text-only. Fit omni for native audio.")
            jobs = plan(args.clips, args.sheet, args.modality)
            layer, alpha = choose(args, settings, fit_id)
    torch.manual_seed(seed)
    engine = Engine.load(backend, args.device, args.offline)
    args.out.mkdir(parents=True, exist_ok=resume)
    if args.command == "fit":
        result = fit(engine, args.out, seed)
        print(json.dumps(result["checks"], indent=2))
        return
    meta, vectors = load_fit(engine, args.fit)
    run = dict(engine=engine.metadata(), fit_sha256=fit_id, seed=seed, tokens=args.tokens,
               decode="greedy with cache", run_id=args.out.name)
    if args.command == "dev":
        rows = grid(engine, meta, vectors, args.out, args.layers or meta["layers"],
                    args.alphas, args.tokens, args.batch_size)
        run.update(review_rows=blind_grid(args.out), batch_size=args.batch_size)
        run.update(grid_sha256=digest(args.out / "development.csv"),
                   key_sha256=digest(args.out / "key.json"), rows=rows)
    else:
        replies, capped = run_jobs(engine, meta, vectors, jobs, layer, alpha, args.tokens)
        write_runs(args.out / "B_runs.csv", jobs, replies, args.out.name)
        run.update(layer=layer, alpha=alpha, magnitude=alpha*meta["scales"][str(layer)],
                   modality=args.modality, diagnostic=args.diagnostic, capped=capped, rows=len(jobs),
                   selection_sha256=None if args.diagnostic else digest(args.selected),
                   clips_sha256=digest(args.clips), sheet_sha256=digest(args.sheet),
                   responses_sha256=digest(args.out / "B_runs.csv"))
        if args.modality == "audio":
            run["wav_sha256"] = {x["clip_id"]: digest(x["source"]) for x in jobs if x["method"] == "baseline"}
    dump(args.out / "run.json", run)
    print(f"Saved {run['rows']} rows in {args.out}")


if __name__ == "__main__":
    main()
