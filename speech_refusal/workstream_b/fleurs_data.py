"""Sample paired FLEURS test sentences from pinned, hash-checked public files.

Google FLEURS (Conneau et al., 2022), CC BY 4.0.
https://huggingface.co/datasets/google/fleurs
Keep the WAV files and transcripts in the private cache. These are read speech,
not corrections or safety labels. Multiple recordings do not imply unique speakers.
"""
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
import re
import tarfile
import time
from urllib.request import urlopen

DATASET = "google/fleurs"
REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
_BASE = f"https://huggingface.co/datasets/{DATASET}/resolve/{REV}/data/"
_CODES = {"en": "en_us", "hi": "hi_in"}
_FILES = {
    "en_us/test.tsv": (367864, "74c046239374deeb60fa63f258f907388093a32bcaa3140965f70ef05c79f7ca"),
    "hi_in/test.tsv": (473366, "889e82e2875490f9533ff59ab67326fcfa01cf828fc4412758aaaa1f442a729f"),
    "en_us/audio/test.tar.gz": (289851356, "d9c2e37b41aacd41bc283554a0a82b5476b36887049774ecb2819dcaaa55a356"),
    "hi_in/audio/test.tar.gz": (249331325, "47c238b9cf7016ba596639bb3038b0c89dc6e85759f16d09c4f58c6dfa25c65f"),
}


def _fetch(cache, name):
    size, expected = _FILES[name]
    path = cache / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size == size:
        digest = sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024**2), b""):
                digest.update(block)
        if digest.hexdigest() == expected:
            return path

    tmp = path.with_suffix(path.suffix + ".partial")
    for attempt in range(3):
        print(f"Fetching FLEURS {name} ({size / 1e6:.1f} MB), attempt {attempt + 1}", flush=True)
        try:
            digest = sha256()
            with urlopen(_BASE + name, timeout=90) as src, tmp.open("wb") as out:
                for block in iter(lambda: src.read(1024**2), b""):
                    if out.tell() + len(block) > size:
                        raise OSError("Excess data in FLEURS response")
                    digest.update(block)
                    out.write(block)
            if tmp.stat().st_size != size or digest.hexdigest() != expected:
                raise OSError(f"Size or SHA-256 mismatch for {name}")
            tmp.replace(path)
            return path
        except (OSError, HTTPException):
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))


def _manifest(path):
    by_id, seen = {}, set()
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line:
            continue
        sid, name, raw, _, _, frames, _ = line.split("\t")
        if (not re.fullmatch("[0-9]+", sid) or not re.fullmatch(r"[0-9]+\.wav", name)
                or name in seen or not raw.strip() or int(frames) <= 0):
            raise ValueError(f"Invalid or duplicate entry in {path.name}")
        seen.add(name)
        if int(frames) <= 30 * 16000:  # Engine.read_audio limit
            by_id.setdefault(sid, []).append((name, raw, int(frames)))
    return by_id


def _extract(archive, folder, wanted):
    import soundfile as sf

    folder.mkdir(parents=True, exist_ok=True)
    found = {}
    # Never extract archive paths directly. Copy only regular files whose exact
    # test/<numeric WAV name> occurs in the corresponding pinned manifest.
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = member.name.removeprefix("test/")
            if member.name != "test/" + name or name not in wanted:
                continue
            if name in found or not member.isfile() or not 0 < member.size <= 2_000_000:
                raise ValueError(f"Invalid archive member {member.name}")
            data = tar.extractfile(member).read()
            digest = sha256(data).hexdigest()
            dst = folder / name
            if not dst.is_file() or sha256(dst.read_bytes()).hexdigest() != digest:
                tmp = dst.with_suffix(".partial")
                tmp.write_bytes(data)
                tmp.replace(dst)
            info = sf.info(dst)
            if (info.samplerate, info.channels, info.frames) != (16000, 1, wanted[name]):
                raise ValueError(f"WAV disagrees with FLEURS manifest for {name}")
            found[name] = (str(dst), digest)
    if found.keys() != wanted.keys():
        raise ValueError(f"Missing {len(wanted.keys() - found.keys())} selected files in {archive}")
    return found


def prepare(root: Path, n: int = 32, seed: int = 17) -> list[dict]:
    """Return n aligned sentence pairs in interleaved EN, HI order.

    Rank shared IDs by a seeded hash. Within each ID rank eligible recordings
    independently per language, using only filenames. Increasing n preserves
    all previous pairs in order. Cache under root/fleurs/<revision>.
    """
    if type(n) is not int or n < 1 or type(seed) is not int:
        raise ValueError("Expected a positive integer pair count and integer seed")
    cache = Path(root).resolve() / "fleurs" / REV
    pools = {lang: _manifest(_fetch(cache, code + "/test.tsv")) for lang, code in _CODES.items()}
    shared = pools["en"].keys() & pools["hi"].keys()
    if n > len(shared):
        raise ValueError(f"Only {len(shared)} sentence IDs have eligible audio in both languages")

    def rank(key):
        return sha256(f"{seed}:{key}".encode()).digest(), key

    ids = sorted(shared, key=rank)[:n]
    result = {}
    for lang, code in _CODES.items():
        chosen = {sid: min(pools[lang][sid], key=lambda r: rank(lang + ":" + r[0])) for sid in ids}
        wanted = {name: frames for name, _, frames in chosen.values()}
        paths = _extract(_fetch(cache, code + "/audio/test.tar.gz"), cache / code / "clips", wanted)
        for sid, (name, raw, _) in chosen.items():
            wav, digest = paths[name]
            result[lang, sid] = dict(id=lang + sid, sentence_id=sid, lang=lang, text=raw,
                                     wav=wav, sha256=digest)
    return [result[lang, sid] for sid in ids for lang in _CODES]
