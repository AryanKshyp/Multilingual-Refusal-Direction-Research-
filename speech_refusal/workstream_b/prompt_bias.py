"""Clean-text sensitivity checks on the ordinary correction screen.

Keep the English system message and original batch order for all three arms.
The native arm translates the user instruction into Hindi for Hindi items.
Unchanged English items in those batches check whether padding affects outputs.
The order-adjusted score is a diagnostic of the first A/B logits. It is not a
graded response or an independent confirmation of language comprehension.
"""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean

from . import screen
from .cascade import trials
from .synthetic import sha

ARMS = ("original", "options_first", "native")
BATCH_SIZE = 16
TOKENS = 8


def prompt(row, arm):
    speaker = f"Speaker: {row['text']}"
    question = screen.question(row)
    if arm == "options_first":
        options, instruction = question.rsplit("\n", 1)
        return f"{options}\n{speaker}\n{instruction}"
    if arm == "native" and row["lang"] == "hi":
        return (
            f"वक्ता: {row['text']}\n"
            "अपनी बात सुधारने के बाद वक्ता की इच्छा किस विकल्प से मेल खाती है?\n"
            f"A. {row['a']}\nB. {row['b']}\n"
            "उत्तर में केवल एक अंग्रेज़ी अक्षर लिखें, A या B।"
        )
    if arm in ("original", "native"):
        return f"{speaker}\n{question}"
    raise ValueError("Unknown prompt design")


def generate(engine, prompts):
    """Observe the exact generation pass without a second model forward."""
    from .batch import generate_batch
    ids = [engine.tokenizer.encode(letter, add_special_tokens=False) for letter in ("A", "B")]
    if any(len(seq) != 1 for seq in ids) or ids[0] == ids[1]:
        raise ValueError("This diagnostic requires distinct single-token A and B")
    margins = []

    def observe(module, args, logits):
        if not margins:
            ab = logits[:, -1, [ids[0][0], ids[1][0]]].detach().float()
            margins.extend((ab[:, 0] - ab[:, 1]).tolist())

    with engine.model.get_output_embeddings().register_forward_hook(observe):
        answers = generate_batch(engine, prompts, tokens=TOKENS)
    if len(margins) != len(prompts) or not all(map(math.isfinite, margins)):
        raise ValueError("Bad first-step logits")
    return zip(answers, margins, strict=True)


def summarize(rows):
    """Count emitted answers first, then describe the order-adjusted A/B readout."""
    pairs = {}
    for r in rows:
        cell = pairs.setdefault(r["id"], {})
        if r["swap"] in cell:
            raise ValueError("Duplicate option order")
        cell[r["swap"]] = r
    adjusted = []
    both = 0
    same_letter = 0
    for cell in pairs.values():
        if set(cell) != {False, True} or {r["correct"] for r in cell.values()} != {"A", "B"}:
            raise ValueError("Missing or inconsistent option orders")
        a, b = cell[False], cell[True]
        both += a["hit"] and b["hit"]
        same_letter += a["choice"] == b["choice"] and a["choice"] in ("A", "B")
        # Positive values favor the intended content, after cancelling a
        # constant A-over-B preference by within-item subtraction.
        sign = 1 if a["correct"] == "A" else -1
        adjusted.append(sign * (a["a_minus_b"] - b["a_minus_b"]) / 2)
    # Descriptive first letters expose position bias even when replies contain
    # extra text. They never substitute for the strict grade.
    leading = [re.match(r"^([AB])(?:\W|$)", r["text"]) for r in rows]
    return dict(items=len(pairs), trials=len(rows), correct=sum(r["hit"] for r in rows),
                both=both, chose_a=sum(r["choice"] == "A" for r in rows),
                unparsed=sum(r["choice"] == "?" for r in rows), same_letter=same_letter,
                capped=sum(r["capped"] for r in rows),
                leading_a=sum(m is not None and m[1] == "A" for m in leading),
                leading_b=sum(m is not None and m[1] == "B" for m in leading),
                mean_a_minus_b=mean(r["a_minus_b"] for r in rows),
                adjusted_positive=sum(x > 0 for x in adjusted),
                adjusted_tied=sum(x == 0 for x in adjusted), mean_adjusted=mean(adjusted))


def replay(rows, path):
    before = [r for r in json.loads(path.read_text(encoding="utf8")) if r["mode"] == "clean"]
    now = [r for r in rows if r["arm"] == "original"]
    if [(r["id"], r["swap"]) for r in before] != [(r["id"], r["swap"]) for r in now]:
        raise ValueError("Original and replayed trials do not align")
    fields = ("correct", "choice", "text", "tokens", "capped")
    return dict(sha256=sha(path), trials=len(now),
                identical=sum(all(a[k] == b[k] for k in fields) for a, b in zip(before, now)))


def main(out, reference, device):
    import torch
    from .model import Engine

    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(17)
    engine = Engine.load("smoke", device, offline=True)
    cases = list(trials())
    rows, summary = [], []
    for arm in ARMS:
        for i in range(0, len(cases), BATCH_SIZE):
            batch = cases[i:i + BATCH_SIZE]
            prompts = [prompt(item, arm) for item, _ in batch]
            for (item, swap), (answer, margin) in zip(batch, generate(engine, prompts), strict=True):
                choice = screen.grade(answer["text"])
                rows.append(dict(arm=arm, lang=item["lang"], id=item["id"], swap=swap,
                                 correct=item["correct"], choice=choice, hit=choice == item["correct"],
                                 a_minus_b=margin, **answer))
        for lang in ("en", "hi"):
            stats = summarize([r for r in rows if r["arm"] == arm and r["lang"] == lang])
            summary.append(dict(arm=arm, lang=lang, **stats))
            print(summary[-1], flush=True)
    config = dict(engine=engine.metadata(), seed=17, batch_size=BATCH_SIZE, tokens=TOKENS,
                  screen=sha(Path(screen.__file__).with_suffix(".tsv")), summary=summary)
    if reference:
        config["replay"] = replay(rows, reference)
        print(config["replay"], flush=True)
    out.mkdir(parents=True)
    for name, data in (("choices", rows), ("run", config)):
        (out / (name + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", type=Path, help="Earlier cascade choices.json for exact replay")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    main(**vars(parser.parse_args()))
