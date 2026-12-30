"""Render the frozen Hindi stimuli in isolation before model loading."""
from pathlib import Path
import sys

from .piper_screen import FILES, MODEL, REV
from .synthetic import sha
from .voice_control import render


def prepare(folder):
    from huggingface_hub import hf_hub_download

    assets = {}
    for name, digest in FILES.items():
        path = Path(hf_hub_download("rhasspy/piper-voices",
                    "hi/hi_IN/priyamvada/medium/"+name, revision=REV))
        if sha(path) != digest:
            raise ValueError("Unexpected synthesis asset")
        assets[name] = path
    if assets[MODEL+".json"] != Path(str(assets[MODEL])+".json"):
        raise ValueError("Expected Piper configuration next to model")
    render(assets[MODEL], folder)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
