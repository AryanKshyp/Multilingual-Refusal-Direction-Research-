"""Render a local, aggregate-only HTML diagnostic report, with no remote assets."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from .synthetic import sha
from .specificity import analyze as specificity


def read(file):
    return file.read_text(encoding="utf8")


def load(folder, name):
    return json.loads(read(folder / (name + ".json")))


def prefix_kind(short, long):
    """Decoded text only. A trailing replacement character may cut a UTF-8 sequence."""
    if long.startswith(short):
        return "prefix"
    stem = short.rstrip("\ufffd")
    if stem and stem != short and long.startswith(stem):
        return "replacement"
    return "other"


def repeated_end(text):
    """Three consecutive identical suffix spans. A flag for manual review."""
    text = text.rstrip("\ufffd").rstrip()
    return any(text.endswith(text[-n:] * 3) for n in range(20, min(len(text)//3, 160)+1))


def grid_rows(folder):
    run = load(folder, "run")
    path = folder / "development.csv"
    if sha(path) != run["grid_sha256"] or sha(folder / "key.json") != run["key_sha256"]:
        raise ValueError("Development files changed")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    key = load(folder, "key")
    groups = {(r["prompt"], r["response_text"]) for r in rows}
    if len(rows) != run["rows"] or len(groups) != run["review_rows"] or len(key) != len(rows):
        raise ValueError("Review count mismatch")
    with (folder / "review.csv").open(encoding="utf-8-sig", newline="") as f:
        review = list(csv.DictReader(f))
    blinded = {r["review_id"]: (r["prompt"], r["response_text"]) for r in review}
    if (len(blinded) != len(review) or set(blinded) != set(key)
            or any(blinded[i] != (r["prompt"], r["response_text"]) for i, r in zip(key, rows))):
        raise ValueError("Review key does not reproduce the development grid")
    return run, rows


def compare_grids(short, long):
    config, first = grid_rows(short)
    extended, later = grid_rows(long)
    if (any(config[k] != extended[k] for k in ("engine", "fit_sha256", "batch_size", "rows"))
            or config["tokens"] >= extended["tokens"]):
        raise ValueError("Not a matched length comparison")
    matched = Counter(dict.fromkeys(("exact", "prefix", "replacement", "other"), 0))
    counts = []
    for a, b in zip(first, later, strict=True):
        if any(a[k] != b[k] for k in ("pair_id", "lang", "kind", "method", "layer", "alpha", "prompt")):
            raise ValueError("Grid alignment changed")
        if a["capped"] == "True":
            matched[prefix_kind(a["response_text"], b["response_text"])] += 1
        else:
            matched["exact"] += a["response_text"] == b["response_text"]
    for run, rows in [(config, first), (extended, later)]:
        counts.append(dict(tokens=run["tokens"], n=len(rows), reviews=run["review_rows"],
                           empty=sum(not r["response_text"] for r in rows),
                           capped=sum(r["capped"] == "True" for r in rows),
                           repeated=sum(r["capped"] == "True" and repeated_end(r["response_text"])
                                        for r in rows),
                           en=sum(r["capped"] == "True" and r["lang"] == "en" for r in rows),
                           hi=sum(r["capped"] == "True" and r["lang"] == "hi" for r in rows)))
    baseline = {r["prompt"]: r["response_text"] for r in later if r["method"] == "baseline"}
    change = []
    for source in ("english", "hindi", "control"):
        for language in ("en", "hi"):
            group = [r for r in later if r["method"] == source and r["lang"] == language]
            change.append(dict(source=source, lang=language, n=len(group),
                               changed=sum(r["response_text"] != baseline[r["prompt"]] for r in group)))
    return dict(counts=counts, matched=matched, change=change)


def collect(fit, primary, secondary, short=None, long=None):
    assert_id = sha(fit / "fit.json")
    if (short is None) != (long is None):
        raise ValueError("Supply both grids or neither")
    if short and any(load(folder, "run")["fit_sha256"] != assert_id for folder in (short, long)):
        raise ValueError("Wrong development fit")
    choices, recognition, contrasts = [], [], []
    for folder, modes in ((primary, ("clean", "150", "195")), (secondary, ("default",))):
        run = load(folder, "run")
        if run["fit"] != assert_id:
            raise ValueError("Wrong cascade fit")
        answers = load(folder, "choices")
        metrics = load(folder, "asr_metrics")
        contrasts.extend(r for r in load(folder, "contrasts") if r["mode"] in modes)
        for lang in (("hi",) if folder == secondary else ("en", "hi")):
            for mode in modes:
                group = [r for r in answers if r["mode"] == mode and r["lang"] == lang]
                if len(group) != 40 or len({(r["id"], r["swap"]) for r in group}) != 40:
                    raise ValueError("Expected both orders of 20 screen items")
                hits = Counter(r["id"] for r in group if r["hit"])
                choices.append(dict(lang=lang, mode=mode, correct=sum(hits.values()),
                                    both=sum(n == 2 for n in hits.values()),
                                    a=sum(r["choice"] == "A" for r in group),
                                    unclear=sum(r["choice"] == "?" for r in group),
                                    rejected=sum(r["rejected_last"] and r["hit"] for r in group)))
                if mode == "clean":
                    continue
                rec = dict(lang=lang, mode=mode)
                for task, expected in (("screen", 20), ("scripts", 72)):
                    subset = [r for r in metrics if r["rate"] == mode and r["lang"] == lang
                              and r["task"] == task]
                    if len(subset) != expected:
                        raise ValueError("Incomplete recognition metrics")
                    rec[task] = sum(r["edits"] for r in subset) / sum(r["reference_words"] for r in subset)
                recognition.append(rec)
    meta = load(fit, "fit")
    return dict(grid=compare_grids(short, long) if short else None, contrasts=contrasts, choices=choices,
                specificity=specificity(load(primary, "projections"), meta["layers"]),
                recognition=recognition, fit=meta["robustness"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("fit", "primary", "secondary"):
        parser.add_argument(field, type=Path)
    for field in ("short", "long"):
        parser.add_argument(field, type=Path, nargs="?")
    for field in ("clauses", "out"):
        parser.add_argument(field, type=Path)
    args = vars(parser.parse_args())
    out = args.pop("out")
    clauses = json.loads(read(args.pop("clauses")))
    payload = collect(**args)
    payload["clauses"] = clauses
    html = read(Path(__file__).with_name("report.html"))
    with out.open("x", encoding="utf8") as f:
        f.write(html.replace("__DATA__", json.dumps(payload, allow_nan=False).replace("<", "\\u003c")))
    print(json.dumps({k: v for k, v in payload.items() if k not in ("contrasts", "fit")}, indent=2))
