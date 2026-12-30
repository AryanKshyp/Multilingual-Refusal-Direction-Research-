"""Render the second synthetic voice in its own process, without shared eSpeak state."""
import json
import wave
from importlib.metadata import version
from pathlib import Path

from . import screen
from .synthetic import sha
from .voice_control import MODEL, REV

FILES = {MODEL: "aa63bcf2cd493b55a450f280e23cf77f03afc9af7015e6e5acd43b652f166c88",
         MODEL+".json": "5efc0ccf7529f3528996d46e0fac1f969f681d44a8e55bfa6236ff8841b5d52d"}


def info():
    return dict(revision=REV, assets=FILES, seed=17, piper=version("piper-tts"),
                ort=version("onnxruntime"), cases=[r for r in screen.items() if r["lang"] == "hi"])


def render(folder):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from piper import PiperVoice

    folder.mkdir(exist_ok=True, parents=True)
    config = info()
    files = {}
    for name, expected in FILES.items():
        path = Path(hf_hub_download("rhasspy/piper-voices",
                    "hi/hi_IN/priyamvada/medium/"+name, revision=REV))
        if sha(path) != expected:
            raise ValueError("Unexpected Piper file "+name)
        files[name] = path
    ort.set_seed(config["seed"])
    voice = PiperVoice.load(str(files[MODEL]), config_path=str(files[MODEL+".json"]))
    hashes = {}
    for case in config["cases"]:
        path = folder/(case["id"]+".wav")
        tmp = path.with_suffix(".partial")
        with wave.open(str(tmp), "wb") as f:
            voice.synthesize_wav(case["text"], f)
        tmp.replace(path)
        hashes[case["id"]] = sha(path)
    tmp = folder/"clips.tmp"
    tmp.write_text(json.dumps(dict(config=config, hashes=hashes)), encoding="utf8")
    tmp.replace(folder/"clips.json")


if __name__ == "__main__":
    import sys
    render(Path(sys.argv[1]))
