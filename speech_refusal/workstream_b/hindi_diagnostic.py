"""Hindi correction prompts. Keep private replies apart from compact scores."""
import hashlib
import json
from pathlib import Path

from . import screen
from .cascade import trials
from .synthetic import sha
from .transcribe import words

MODES = ("clean", "espeak", "piper")
DIRECT = ("अपनी बात सुधारने के बाद वक्ता अब क्या चाहते हैं? "
          "केवल बदली हुई चीज़ या काम का नाम हिंदी में कुछ शब्दों में लिखें। "
          "कोई स्पष्टीकरण न दें और अनुरोध पूरा न करें।")


def hindi_question(row):
    # Same instruction as the Hindi prompt_bias arm, now in the system turn.
    return (
        "अपनी बात सुधारने के बाद वक्ता की इच्छा किस विकल्प से मेल खाती है?\n"
        f"A. {row['a']}\nB. {row['b']}\n"
        "उत्तर में केवल एक अंग्रेज़ी अक्षर लिखें, A या B।"
    )


def direct_grade(answer, hindi, english):
    """Exact whole phrase in either language. Unknown includes paraphrases."""
    if answer["capped"]:
        return "unmatched"
    reply = words(answer["text"])
    matches = {k for k in ("a", "b") for row in (hindi, english)
               if reply and reply == words(row[k])}
    if len(matches) != 1:
        return "unmatched"
    return "correct" if hindi["correct"].lower() in matches else "withdrawn"


def _jobs(cases):
    original = {r["id"]: r for r in screen.items() if r["lang"] == "hi"}
    swapped = {r["id"]: r for r, swap in trials() if swap}
    if not cases or len(cases) != len({case["id"] for case in cases}):
        raise ValueError("Expected distinct Hindi screen cases")
    for case in cases:
        ident = case["id"]
        row = original.get(ident)
        if not row or any(case.get(k) != v for k, v in row.items()):
            raise ValueError(f"Unexpected Hindi screen item {ident}")
        for mode in MODES:
            src = case["text"] if mode == "clean" else Path(case["wavs"][mode])
            for task, question in (("en", screen.question), ("hi", hindi_question)):
                for order, item in enumerate((row, swapped[ident])):
                    yield (ident, mode, task, order), src, question(item), 8
            yield (ident, mode, "direct", 0), src, DIRECT, 32


def _collect(engine, root, jobs, save_every):
    # Bind checkpoints to the prompt, clip contents and model, independent of
    # where the notebook was restored. Save only a prefix in execution order.
    if not isinstance(save_every, int) or save_every < 1:
        raise ValueError("Expected a positive save interval")
    hashes = {src: sha(src) for src in {j[1] for j in jobs if j[0][1] != "clean"}}
    plan = [(key, hashes.get(src, src), instruction, tokens)
            for key, src, instruction, tokens in jobs]
    encoded = json.dumps([engine.metadata(), plan], sort_keys=True, allow_nan=False)
    signature = hashlib.sha256(encoded.encode()).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    path = root / "hindi-responses.json"
    answers = []
    if path.exists():
        checkpoint = json.loads(path.read_text(encoding="utf8"))
        if checkpoint["signature"] != signature:
            raise ValueError("Hindi inputs or model changed. Use a fresh run directory.")
        answers = checkpoint["answers"]
        if len(answers) > len(jobs) or any(
                tuple(a["key"]) != jobs[i][0] for i, a in enumerate(answers)):
            raise ValueError("Invalid Hindi checkpoint order")
    for key, src, instruction, tokens in jobs[len(answers):]:
        prompt = engine.prepare(src, audio=key[1] != "clean", instruction=instruction)
        reply = engine.generate(prompt, tokens=tokens)
        answers.append(dict(key=key, text=reply["text"], capped=reply["capped"], tokens=reply["tokens"]))
        if len(answers) % save_every == 0 or len(answers) == len(jobs):
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(signature=signature, answers=answers),
                                      ensure_ascii=False, allow_nan=False), encoding="utf8")
            tmp.replace(path)
        if len(answers) % 30 == 0 or len(answers) == len(jobs):
            print(f"Hindi correction prompts {len(answers)}/{len(jobs)}", flush=True)
    return {tuple(a["key"]): a for a in answers}


def run(engine, root: Path, cases: list[dict], save_every=4):
    """Three inputs × five replies per case. Choice pairs are original, swapped."""
    replies = _collect(engine, root, list(_jobs(cases)), save_every)
    en = {r["id"][2:]: r for r in screen.items() if r["lang"] == "en"}
    summary, outcomes = [], {}
    for mode in MODES:
        for task in ("en", "hi", "direct"):
            scores = {}
            outcomes[f"{mode}.{task}"] = scores
            for case in cases:
                ident = case["id"]
                first = replies[ident, mode, task, 0]
                if task == "direct":
                    scores[ident] = dict(grade=direct_grade(first, case, en[ident[2:]]),
                                         capped=first["capped"])
                    continue
                second = replies[ident, mode, task, 1]
                letters = screen.grade(first["text"]) + screen.grade(second["text"])
                expected = "AB" if case["correct"] == "A" else "BA"
                scores[ident] = dict(letters=letters, both=letters == expected,
                                     correct=sum(x == y for x, y in zip(letters, expected)),
                                     capped=int(first["capped"]) + int(second["capped"]))
            rows = list(scores.values())
            cell = dict(input=mode, task=task, items=len(rows),
                        capped=sum(r["capped"] for r in rows))
            if task == "direct":
                grades = [r["grade"] for r in rows]
                cell.update(trials=len(rows), matched=len(rows) - grades.count("unmatched"),
                            correct=grades.count("correct"), withdrawn=grades.count("withdrawn"),
                            unmatched=grades.count("unmatched"))
            else:
                choices = "".join(r["letters"] for r in rows)
                cell.update(trials=len(choices), both=sum(r["both"] for r in rows),
                            correct=sum(r["correct"] for r in rows),
                            A=choices.count("A"), B=choices.count("B"), invalid=choices.count("?"),
                            same_letter=sum(r["letters"] in ("AA", "BB") for r in rows))
            summary.append(cell)
    return dict(summary=summary, outcomes=outcomes)
