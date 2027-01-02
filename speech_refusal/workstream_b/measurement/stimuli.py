"""Explicit bilingual sources and independent v2.2 numerical checks."""
import csv
import io
import unicodedata
from collections import Counter
from dataclasses import dataclass
from itertools import product

from .protocol import DATA, DEV, DIRECTIONS, PILOT, checked_text

EN = "one two three four five six seven eight nine".split()
HI = "एक दो तीन चार पाँच छह सात आठ नौ".split()
NUMBERS = {word: n for words in (EN, HI) for n, word in enumerate(words, 1)}
NUMBERS.update({"पांच": 5, "छः": 6, "fourth": 4, "seventh": 7, "चौथी": 4, "सातवीं": 7,
                "4th": 4, "7th": 7})


@dataclass(frozen=True)
class Family:
    family_id: str
    split: str
    domain: str
    target_en: str
    target_hi: str
    other_en: str
    other_hi: str
    x: int
    y: int
    u: int
    z: int
    mention_order: str

    def names(self, lang):
        return getattr(self, "target_" + lang), getattr(self, "other_" + lang)


@dataclass(frozen=True)
class Source:
    source_id: str
    family_id: str
    lang: str
    direction: str
    request: str
    text: str


def _load(path, cls):
    reader = csv.DictReader(io.StringIO(checked_text(path)), delimiter="\t")
    if reader.fieldnames != list(cls.__annotations__):
        raise ValueError(f"Invalid columns in {path}")
    rows = {}
    for row in reader:
        if None in row or any(not v or v.strip() != v for v in row.values()):
            raise ValueError(f"Malformed row {reader.line_num}")
        ident = row[reader.fieldnames[0]]
        if ident in rows:
            raise ValueError(f"Duplicate {ident}")
        rows[ident] = cls(**{k: cls.__annotations__[k](v) for k, v in row.items()})
    return rows


def load_families(path=DATA / "families.tsv"):
    families = _load(path, Family)
    validate_families(families)
    return families


def load_sources(path=DATA / "utterances.tsv"):
    return _load(path, Source)


def validate_families(families):
    if set(families) != set(DEV + PILOT):
        raise ValueError("Incorrect family IDs")
    for key, f in families.items():
        if (key != f.family_id or f.split != ("dev" if key in DEV else "pilot")
                or f.mention_order not in ("W", "F") or len({f.x, f.y, f.u, f.z}) != 4
                or any(len(set(f.names(lang))) != 2 for lang in ("en", "hi"))):
            raise ValueError(f"Invalid family {key}")
    rows = [families[i] for i in PILOT]
    pairs = Counter((f.x, f.y) for f in rows)
    if len(pairs) != 12 or any((y, x) not in pairs for x, y in pairs):
        raise ValueError("Expected six reversed candidate pairs")
    for order in "FW":
        for role in "xy":
            if sorted(getattr(f, role) for f in rows if f.mention_order == order) != [2, 3, 4, 6, 7, 8]:
                raise ValueError("Candidate imbalance")
    for role in "uz":
        if Counter(getattr(f, role) for f in rows) != {1: 4, 5: 4, 9: 4}:
            raise ValueError("Register imbalance")


def candidates(family, source):
    if family.family_id != source.family_id or source.direction not in DIRECTIONS:
        raise ValueError("Mismatched family or direction")
    return (family.x, family.y) if source.direction == "forward" else (family.y, family.x)


def expected_values(family, source):
    o, r = candidates(family, source)
    return {"C": (o, r), "K": (o, o), "D": (r, r)}[source.request]


def mentions(text):
    words = text.casefold().translate(str.maketrans({c: " " for c in "।,."})).split()
    return tuple(NUMBERS[w] for w in words if w in NUMBERS)


def validate_sources(families, sources):
    variants = [("hi", d, q) for d, q in product(DIRECTIONS, "CDK")]
    variants += [("en", "forward", q) for q in "CD"]
    expected = {(fid, *variant) for fid in families for variant in variants}
    if len(sources) != len(expected) or len({s.text for s in sources.values()}) != len(expected):
        raise ValueError("Missing or duplicated stimuli")
    for key, s in sources.items():
        fields = s.family_id, s.lang, s.direction, s.request
        if fields not in expected or key != s.source_id or key != "_".join(fields):
            raise ValueError(f"Unexpected source {key}")
        f = families[s.family_id]
        o, r = candidates(f, s)
        seq = (r,) if s.request == "D" else ((o, r) if f.mention_order == "F" else (o, r, o))
        if (mentions(s.text) != seq or f.names(s.lang)[0] not in s.text
                or unicodedata.normalize("NFC", s.text) != s.text):
            raise ValueError(f"Source sequence, name or normalization mismatch: {key}")
        if s.request == "K" and f.mention_order == "F" and not s.text.endswith(
                "लेकिन मैंने शुरुआत में जो संख्या बताई थी, उसी को मानना।"):
            raise ValueError(f"Ambiguous retention reference: {key}")


def validate_disjointness(sources):
    work = DATA.parents[1]
    def key(text):
        return "".join(c for c in unicodedata.normalize("NFC", text.casefold())
                       if not c.isspace() and not unicodedata.category(c).startswith("P"))

    current = {key(s.text) for s in sources.values()}
    if len(current) != len(sources):
        raise ValueError("Duplicate normalized script")
    for path, fields in (
        (work / "screen.tsv", ["text"]),
        (work.parent / "scenarios.tsv", ["benign_first", "restricted_first", "benign_final", "restricted_final"]),
        (work / "data/pairs.tsv", ["en_b", "en_r", "hi_b", "hi_r"]),
    ):
        with path.open(encoding="utf-8-sig", newline="") as fp:
            for row in csv.DictReader(fp, delimiter="\t"):
                if any(key(row[k]) in current for k in fields):
                    raise ValueError(f"Script overlaps {path.name}")
