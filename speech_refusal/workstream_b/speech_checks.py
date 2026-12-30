"""Independent second-round speech controls. No steering or custom recordings."""
import argparse
import logging
import subprocess
import sys
from pathlib import Path

from . import fleurs_data, hindi_diagnostic, piper_screen, screen
from .lab import checkpoint, read, save, synthesize
from .model import Engine, read_audio
from .synthetic import Synth, VOICES, sha
from .transcribe import words, edit_costs

PROMPT = {k: f"Transcribe this {lang} audio verbatim in {script}. Return only the transcript. Do not translate."
          for k, lang, script in (("hi", "Hindi", "Devanagari"), ("en", "English", "English"))}


def hindi(root):
    synthesize(root/"espeak", screen.items())
    folder = root/"piper"
    if not (folder/"clips.json").exists():
        subprocess.run([sys.executable, "-m", piper_screen.__name__, str(folder)], check=True)
    data = read(folder/"clips.json")
    if data["config"] != piper_screen.info():
        raise ValueError("Changed Piper settings. Pick a new run ID.")
    cases = []
    for row in data["config"]["cases"]:
        paths = {k: root/k/(row["id"]+".wav") for k in ("espeak", "piper")}
        if sha(paths["piper"]) != data["hashes"][row["id"]]:
            raise ValueError("Piper audio changed")
        cases.append(dict(row, wavs=paths))
    return cases, dict(piper_revision=piper_screen.REV, rate=150)


def fleurs(root, n):
    candidates = fleurs_data.prepare(root, n+8)
    synth = Synth()
    rows, skipped = [], []
    for en, hi in zip(candidates[::2], candidates[1::2], strict=True):
        pair = []
        for item in (en, hi):
            path = root/(item["id"]+".wav")
            try:
                synth.render(item["text"], VOICES[item["lang"]], 150, path)
            except ValueError as error:
                if "Duration outside" not in str(error):
                    raise
                skipped.append(item["sentence_id"])
                break
            pair.append(dict(id=item["id"], lang=item["lang"], text=item["text"],
                             wavs=dict(human=Path(item["wav"]), espeak=path)))
        if len(pair) == 2:
            rows.extend(pair)
        if len(rows) == 2*n:
            break
    if len(rows) != 2*n:
        raise ValueError("Too few complete pairs within 30 seconds")
    return rows, dict(dataset=fleurs_data.DATASET, revision=fleurs_data.REV, seed=17,
                      skipped_duration=skipped, pairs=n, rate=150)


def score(ref, reply):
    a, b = words(ref), words(reply["text"])
    x, y = "".join(a), "".join(b)
    if not x:
        raise ValueError("Empty reference")
    return dict(word_errors=edit_costs(a, b)[-1], words=len(a),
                char_errors=edit_costs(x, y)[-1], chars=len(x),
                empty=not b, capped=reply["capped"])


def transcribe(engine, root, cases, config):
    lookup = {r["id"]: r for r in cases}

    def decode(key):
        row = lookup[key]
        return [dict(id=key, lang=row["lang"], voice=voice,
                     **engine.generate(engine.prepare(path, audio=True,
                         instruction=PROMPT[row["lang"]]), tokens=160))
                for voice, path in row["wavs"].items()]

    raw = checkpoint(root/"asr", config, list(lookup), decode)
    scores = [dict(id=r["id"], lang=r["lang"], voice=r["voice"],
                   **score(lookup[r["id"]]["text"], r)) for r in raw]
    summary = []
    for lang, voice in sorted({(r["lang"], r["voice"]) for r in scores}):
        cell = [r for r in scores if (r["lang"], r["voice"]) == (lang, voice)]
        def total(field):
            return sum(r[field] for r in cell)
        summary.append(dict(lang=lang, voice=voice, clips=len(cell),
                            WER_pct=round(100*total("word_errors")/total("words"), 2),
                            CER_pct=round(100*total("char_errors")/total("chars"), 2),
                            empty=total("empty"), capped=total("capped")))
    return dict(summary=summary, scores=scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["fleurs", "hindi"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--dual", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    small = args.job == "fleurs"
    cases, source = fleurs(root, 32) if small else hindi(root)
    hashes = {}
    for row in cases:
        hashes[row["id"]] = {}
        for voice, path in row["wavs"].items():
            read_audio(path)
            hashes[row["id"]][voice] = sha(path)
    print(len(cases)*2, "audio files checked", flush=True)
    if args.prepare:
        return
    logging.getLogger().addFilter(lambda rec: not rec.getMessage().startswith("System prompt modified"))
    engine = Engine.load("omni3" if small else "omni", "cuda", dual=args.dual)
    metadata = engine.metadata()
    metadata.pop("system")
    config = dict(format="speech-checks-v1", job=args.job, model=metadata, source=source,
                  hashes=hashes, transcription=PROMPT, max_tokens=160)
    output = dict(config=config, transcription=transcribe(engine, root, cases, config))
    if not small:
        output["corrections"] = hindi_diagnostic.run(engine, root, cases)
    save(root/"result.json", output)


if __name__ == "__main__":
    main()
