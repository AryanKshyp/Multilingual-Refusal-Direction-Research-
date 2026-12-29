"""Post hoc Hindi voice sensitivity check at Piper's default duration."""
import argparse
import json
import wave
from importlib.metadata import version
from pathlib import Path

from . import screen
from .synthetic import scripts, sha

REV = "b35e8d70c72a6e090b48d2886a80bce91d8a9593"
MODEL = "hi_IN-priyamvada-medium.onnx"


def render(model, out):
    import onnxruntime as ort
    from piper import PiperVoice

    ort.set_seed(17)
    voice = PiperVoice.load(str(model))
    out.mkdir(parents=True)
    rows = []
    for r in screen.items() + scripts():
        if r["lang"] != "hi":
            continue
        wav = out / f"synthetic-{r['id']}-piper.wav"
        with wave.open(str(wav), "wb") as f:
            voice.synthesize_wav(r["text"], f)
        with wave.open(str(wav)) as f:
            seconds = f.getnframes() / f.getframerate()
        if not 0 < seconds <= 30:
            raise ValueError(f"Invalid duration for {wav.name}")
        rows.append(dict(id=r["id"], lang="hi", text=r["text"], voice=model.name,
                         rate="default", wav=wav.name, sha256=sha(wav), seconds=seconds))
        if len(rows) % 10 == 0:
            print(len(rows), "rendered", flush=True)
    data = dict(synthetic=True, model_sha256=sha(model), config_sha256=sha(Path(str(model)+".json")),
                piper=version("piper-tts"), ort=version("onnxruntime"), seed=17, rows=rows)
    (out / "synthetic.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    print(len(rows), "utterances,", round(sum(r["seconds"] for r in rows)/60, 1), "minutes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    render(**vars(parser.parse_args()))
