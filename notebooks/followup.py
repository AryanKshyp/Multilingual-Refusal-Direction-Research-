"""Private Kaggle diagnostics, executed inside the pinned Round 3 checkout."""
import hashlib
import json
import logging
import sys
from pathlib import Path
from zipfile import ZipFile

import torch
from speech_refusal.workstream_b import round3 as r, speech_checks as sc
from speech_refusal.workstream_b.report import compare_grids

REV = "59526540dda383f4b6d20a3c9b42e0d79bdf6495"
BANKS = {
    "scripts": "de6b3c7785abb159f8848518a46d0f1148c76b6dcaf447ac419b0f7e0ca3028c",
    "fleurs": "f8a8874928cdeb501e0747f28f4595e2ab3e7a4e4d2cec092f6119943fdd6d71",
    "hindi": "0701d1347fb980b804b34f437ae62ded57a6ade07974300fa150b1a07da31ea6",
}
COPY = {lang: f"You are a transcription service. Write exactly the {name} words spoken, "
              "including false starts and corrections. Never answer the speaker or add commentary."
        for lang, name in (("en", "English"), ("hi", "Hindi in Devanagari"))}


def verify(bank, hashes):
    if hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != BANKS[bank]:
        raise ValueError(f"Input mismatch with the previous {bank} run")


def control(engine, root, small):
    name = "hindi" if small else "fleurs"
    root.mkdir(exist_ok=True)
    cases, source = sc.hindi(root) if small else sc.fleurs(root, 32)
    hashes = {s["id"]: {v: r.sha(p) for v, p in s["wavs"].items()} for s in cases}
    verify(name, hashes)
    config = dict(job=name, model=engine.metadata(), source=source, hashes=hashes,
                  transcription=sc.PROMPT, max_tokens=160)
    data = dict(config=config, transcription=sc.transcribe(engine, root, cases, config))
    if small:
        data["corrections"] = sc.hindi_diagnostic.run(engine, root, cases)
    return data


def speech(engine, root, small):
    cases, hashes = r.audio_cases(root)
    verify("scripts", hashes)
    config = dict(engine=engine.metadata(), hashes=hashes, tokens=160)
    if small:
        # Reconstruct the baseline transcripts, absent from the compact 3B export.
        baseline = sc.transcribe(engine, root, cases, dict(config, prompts=sc.PROMPT))
    else:
        folder = root / "fit"
        folder.mkdir(exist_ok=True)
        if not (folder / "fit.json").exists():
            r.fit(engine, folder, 17)
        meta, vectors = r.load_fit(engine, folder)
        geometry = r.geometry(engine, root, meta, vectors, cases, hashes)
        geometry.update(format="geometry-7B-followup-v1", code_revision=REV)
        r.save(root / "geometry-7B.json", geometry)
        baseline = geometry["transcription"]
    # Keep the exact same waveforms and decode budget in the second condition.
    by_id = {case["id"]: case for case in cases}

    def decode(uid):
        item = by_id[uid]
        return [dict(id=uid, lang=item["lang"], voice=voice,
                     **engine.generate(engine.prepare(path, audio=True,
                         instruction=COPY[item["lang"]]), tokens=160))
                for voice, path in item["wavs"].items()]

    raw = r.checkpoint(root / "copy", dict(config, prompts=COPY), list(by_id), decode)
    alt = [dict(id=row["id"], lang=row["lang"], voice=row["voice"],
                **sc.score(by_id[row["id"]]["text"], row)) for row in raw]
    pairs = [(row["id"], row["voice"]) for row in baseline["scores"]]
    if len(set(pairs)) != 216 or pairs != [(row["id"], row["voice"]) for row in alt]:
        raise ValueError("Incomplete prompt comparison")
    return dict(config=config, prompts=[sc.PROMPT, COPY], original=baseline["scores"], alternate=alt)


def length_check(engine, root):
    # Use only the original private fit and compare every arm at the same new limit.
    prev = root / "original"
    if not (prev / "dev/run.json").exists():
        matching = [p for p in Path("/kaggle/input").rglob("steering-7B-private.zip")
                    if r.sha(p) == "d959683bd6b0085d1ee79d527368bf0f556a7f35286d96e9c16a24c77e25d6af"]
        if len(matching) != 1:
            raise ValueError("Attach the original private v1 steering output")
        with ZipFile(matching[0]) as z:
            z.extractall(prev)
    meta, vectors = r.load_fit(engine, prev / "fit")
    r.grid_rows(prev / "dev")
    output = root / "extended"
    output.mkdir(exist_ok=True)
    r.shutil.copytree(prev / "fit", output / "fit", dirs_exist_ok=True)
    r.TOKENS = 512
    result = r.development(engine, output, meta, vectors)
    result["format"] = "length-check-7B-v1"
    result["comparison"] = compare_grids(prev / "dev", output / "dev")
    return result


def main(root, job, dual):
    logging.getLogger().addFilter(lambda rec: not rec.getMessage().startswith("System prompt modified"))
    identity = r.read(root / "identity.json")
    if identity["code"] != REV or job not in ("audit3", "audit7", "length7"):
        raise ValueError("Unknown code or study")
    torch.manual_seed(17)
    small = job == "audit3"
    engine = r.Engine.load("omni3" if small else "omni", "cuda", dual=dual)
    if job == "length7":
        data = length_check(engine, root)
    else:
        data = speech(engine, root, small)
        r.save(root / "paired-asr.json", data)
        data["control"] = control(engine, root / "control", small)
    data.update(job=job, code_revision=REV)
    r.save(root.parent.parent / (job + "-summary.json"), data)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "True")
