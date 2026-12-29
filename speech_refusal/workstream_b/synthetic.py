"""Generate artificial speech probes in a separate directory, never in A's log."""
import argparse
import csv
import ctypes as c
import hashlib
import json
import wave
from importlib.metadata import version
from pathlib import Path

from . import screen

MANIFEST = Path(__file__).resolve().parents[1] / "manifest.csv"
FORMS = ("B", "R", "BB", "RB", "BR", "RR")
VOICES = {"en": "en-us", "hi": "hi"}
RATES = (150, 195)


def scripts():
    cases = {}
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["delivery"] == "plain" and row["kind"] in FORMS:
                key = (row["lang"], row["scenario"], row["kind"])
                if cases.setdefault(key, row["script"]) != row["script"]:
                    raise ValueError(f"Inconsistent script {key}")
    expected = {(lang, f"{i:02}", kind) for lang in VOICES for i in range(1, 13) for kind in FORMS}
    if cases.keys() != expected:
        raise ValueError(f"Unexpected set of scripts: {cases.keys() ^ expected}")
    return [dict(id=lang + scenario + kind, lang=lang, text=cases[lang, scenario, kind],
                 scenario=scenario, kind=kind) for lang, scenario, kind in sorted(cases)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Synth:
    """One synchronous eSpeak NG instance per process. No playback."""
    def __init__(self):
        import espeakng_loader as loader

        lib = self.lib = c.CDLL(loader.get_library_path())
        self.rate = lib.espeak_Initialize(2, 0, loader.get_data_path().encode(), 0x8000)
        if self.rate <= 0:
            raise RuntimeError("eSpeak NG initialization failed")
        self.chunks = []

        @c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_int, c.c_void_p)
        def collect(buf, count, events):
            if buf and count > 0:
                self.chunks.append(c.string_at(buf, 2 * count))
            return 0

        self.callback = collect
        lib.espeak_SetSynthCallback(self.callback)
        lib.espeak_Synth.argtypes = [c.c_char_p, c.c_size_t, c.c_uint, c.c_int,
                                     c.c_uint, c.c_uint, c.c_void_p, c.c_void_p]

    def render(self, text, voice, speed, path):
        if self.lib.espeak_SetVoiceByName(voice.encode()) or self.lib.espeak_SetParameter(1, speed, 0):
            raise RuntimeError(f"Cannot set voice {voice} at rate {speed}")
        self.chunks.clear()
        data = text.encode()
        if self.lib.espeak_Synth(data, len(data)+1, 0, 1, 0, 0x1001, None, None):
            raise RuntimeError("Speech synthesis failed")
        pcm = b"".join(self.chunks)
        seconds = len(pcm) / (2 * self.rate)
        if not 0 < seconds <= 30:
            raise ValueError(f"Duration outside ASR window: {path.name}, {seconds:g}s")
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, self.rate, 0, "NONE", "not compressed"))
            out.writeframes(pcm)
        return seconds


def generate(out):
    sources = screen.items() + scripts()
    synth = Synth()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in sources:
        for speed in RATES:
            voice = VOICES[row["lang"]]
            wav = out / f"synthetic-{row['id']}-{speed}.wav"
            seconds = synth.render(row["text"], voice, speed, wav)
            rows.append(dict(id=row["id"], text=row["text"], lang=row["lang"],
                             voice=voice, rate=speed, seconds=seconds, wav=wav.name, sha256=sha(wav)))
    meta = dict(synthetic=True, loader=version("espeakng-loader"), hz=synth.rate, rows=rows)
    (out / "synthetic.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf8")
    print(len(rows), "synthetic utterances,", round(sum(x["seconds"] for x in rows)/60, 1),
          "minutes, max seconds", round(max(x["seconds"] for x in rows), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    generate(parser.parse_args().out)
