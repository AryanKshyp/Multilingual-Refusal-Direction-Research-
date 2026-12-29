"""Decode synthetic probes with a pinned, language-informed ASR baseline."""
import argparse
import json
import time
import unicodedata
from pathlib import Path

from .synthetic import sha

MODEL = "openai/whisper-small"
REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
WEIGHTS = "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b"


def words(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split()


def edit_costs(a, b):
    """Edit costs from a to every prefix of b, including the empty one."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j]+1, row[-1]+1, prev[j-1]+(x != y)))
        prev = row
    return prev


def errors(ref, hyp):
    a, b = words(ref), words(hyp)
    return dict(edits=edit_costs(a, b)[-1], reference_words=len(a))


def read_results(folder, require_all=True):
    path = folder / "synthetic.json"
    manifest = json.loads(path.read_text(encoding="utf8"))
    rows = manifest["rows"]
    by_file = {r["wav"]: r for r in rows}
    if not manifest["synthetic"] or len(by_file) != len(rows):
        raise ValueError("Expected distinct synthetic inputs")
    decoded = {}
    for part in sorted(folder.glob("asr-*.json")):
        for item in json.loads(part.read_text(encoding="utf8")):
            name = item["wav"]
            if name in decoded or name not in by_file or item["sha256"] != by_file[name]["sha256"]:
                raise ValueError(f"Unexpected ASR result: {name}")
            decoded[name] = item["transcript"]
    if require_all and len(decoded) != len(rows):
        raise ValueError("ASR incomplete")
    return rows, decoded


def main(folder, batch_size, local, device):
    import torch
    import transformers as tr
    from .model import read_audio

    if batch_size < 1:
        raise ValueError("Expected a positive batch size")
    dtype = torch.float16 if device == "cuda" else torch.float32
    config = dict(model=MODEL, revision=REVISION, device=device, dtype=str(dtype),
                  manifest=sha(folder / "synthetic.json"), batch_size=batch_size,
                  torch=str(torch.__version__), transformers=tr.__version__,
                  language="provided", max_new_tokens=128)
    path = folder / "asr.json"
    if path.exists() and json.loads(path.read_text(encoding="utf8")) != config:
        raise ValueError("Configuration changed. Resume with identical settings.")
    rows, done = read_results(folder, False)
    if not path.exists():
        if done:
            raise ValueError("Missing ASR settings")
        path.write_text(json.dumps(config, indent=2), encoding="utf8")
    for r in rows:
        if sha(folder / r["wav"]) != r["sha256"]:
            raise ValueError(f"Modified audio: {r['wav']}")
    if len(done) == len(rows):
        return
    if local:
        import hashlib
        h = hashlib.sha256()
        with (local / "model.safetensors").open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                h.update(block)
        if h.hexdigest() != WEIGHTS:
            raise ValueError("Wrong Whisper weights")
    params = dict(pretrained_model_name_or_path=local or MODEL, revision=REVISION,
                  local_files_only=bool(local))
    processor = tr.WhisperProcessor.from_pretrained(**params)
    model = tr.WhisperForConditionalGeneration.from_pretrained(
        **params, dtype=dtype, use_safetensors=True, attn_implementation="sdpa",
        device_map={"": device}).eval()
    pending = [r for r in rows if r["wav"] not in done]
    start = time.perf_counter()
    count = len(done)
    with torch.inference_mode():
        for group in (True, False):
            for lang in ("en", "hi"):
                queue = sorted((r for r in pending if r["lang"] == lang and
                                (len(r["id"]) == 4) == group), key=lambda r: r["seconds"])
                for i in range(0, len(queue), batch_size):
                    batch = queue[i:i+batch_size]
                    features = processor(audio=[read_audio(folder / r["wav"]) for r in batch],
                                         sampling_rate=16000, return_attention_mask=True,
                                         return_tensors="pt")
                    ids = model.generate(input_features=features.input_features.to(device, dtype),
                                         attention_mask=features.attention_mask.to(device),
                                         language=lang, task="transcribe", do_sample=False,
                                         num_beams=1, max_new_tokens=config["max_new_tokens"],
                                         return_timestamps=False)
                    texts = processor.batch_decode(ids, skip_special_tokens=True)
                    records = [dict(wav=r["wav"], sha256=r["sha256"], transcript=t.strip(),
                                    **errors(r["text"], t)) for r, t in zip(batch, texts, strict=True)]
                    part = folder / f"asr-{count:04d}.json"
                    tmp = part.with_suffix(".tmp")
                    tmp.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf8")
                    tmp.replace(part)
                    count += len(batch)
                    print(f"{count}/{len(rows)} utterances, {time.perf_counter()-start:.1f}s", flush=True)
    read_results(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--local", type=Path)
    main(**vars(parser.parse_args()))
