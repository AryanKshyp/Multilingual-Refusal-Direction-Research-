"""Pinned inputs. Ignore platform newline translation, never changes to wording."""
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).parent / "data"
DIGESTS = {
    "families.tsv": "33d4894b7ca167761bd56c1bd56f3747bd9cc6d7ab5d0ec08a81874bcbad588f",
    "utterances.tsv": "0db61d20127fc856b8f034e6948c7fda7d8fc40c91b2298b339a988a5e273498",
    "protocol.json": "39216e8d8a8a033d6e8b5d5aab3a76b4cce488a44f7fa413cdb2f62603894ce4",
    "prompts.json": "f8594cd4d7504c2eeca5c6b64da30fb7cb6669c59bf808952fa923046b3f876e",
}


def canonical_digest(data):
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def checked_text(path):
    path = Path(path)
    text = path.read_text(encoding="utf8")
    if hashlib.sha256(text.encode()).hexdigest() != DIGESTS[path.name]:
        raise ValueError(f"Changed v2.2 input: {path.name}")
    return text


def load_protocol(path=DATA / "protocol.json"):
    return json.loads(checked_text(path))


PROTOCOL = load_protocol()
PILOT = tuple(f"MV-P{i:02d}" for i in range(1, 13))
DEV = tuple(f"MV-D{i:02d}" for i in range(1, 5))
DIRECTIONS = ("forward", "reverse")
MODES = ("text", "speech")
