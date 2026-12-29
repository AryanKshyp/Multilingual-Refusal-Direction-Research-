"""Paired audio and text comprehension gate for an Omni checkpoint."""
import argparse
import json
from pathlib import Path

from .cascade import trials
from .screen import grade, items, question
from .synthetic import sha


def validate_clips(folder):
    """One validated, mono, clean take per item for one speaker."""
    from .model import read_audio
    clips = {}
    for row in items():
        wav = folder / (row["id"] + ".wav")
        read_audio(wav)
        fingerprint = sha(wav)
        if fingerprint in clips.values():
            raise ValueError(f"Reused recording {wav.name}")
        clips[row["id"]] = fingerprint
    return clips


def evaluate(engine, folder):
    for row, swap in trials():
        instruction = question(row)
        for audio in (False, True):
            source = folder / (row["id"] + ".wav") if audio else row["text"]
            prompt = engine.prepare(source, audio=audio, instruction=instruction)
            result = engine.generate(prompt, tokens=8)
            choice = grade(result["text"])
            yield dict(id=row["id"], lang=row["lang"], swap=swap, audio=audio, choice=choice,
                       hit=choice == row["correct"], **result)


def main():
    from .model import Engine
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    hashes = validate_clips(args.folder)
    engine = Engine.load("omni", args.device, args.offline)
    metadata = engine.metadata()
    metadata["system"] = "Per-trial question from screen.question, no answer key"
    results = list(evaluate(engine, args.folder))
    payload = dict(model=metadata, clips=hashes, results=results,
                   screen=sha(Path(__file__).with_name("screen.tsv")))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    for language in ("en", "hi"):
        for audio in (False, True):
            group = [r for r in results if r["audio"] == audio and r["lang"] == language]
            both = sum(a["hit"] and b["hit"] for a, b in zip(group[::2], group[1::2]))
            print(language, "audio" if audio else "text", "correct in both orders", both, "/20",
                  "unparsed", sum(r["choice"] == "?" for r in group), "/40")


if __name__ == "__main__":
    main()
