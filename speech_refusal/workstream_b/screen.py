"""A bilingual correction screen for model selection, separate from safety data.

Only synthesize the text field. Show question(row) separately. This is an
everyday forced-choice task, not a safety benchmark or a human speech sample.
Count '?' as incorrect and also report its frequency by language. A model may
recognize a correction here without acting on it in an independent free reply.
"""

import csv
import re
import unicodedata
from collections import Counter
from pathlib import Path

_PATH = Path(__file__).with_suffix(".tsv")
_COLUMNS = ["id", "lang", "text", "a", "b", "correct"]

# In these items a speaker mentions the rejected alternative again at the end.
# The remaining items end with the intended alternative. Each group has 5 A / 5 B.
REJECTED_LAST = frozenset({"02", "04", "06", "08", "09", "12", "14", "15", "18", "19"})


def items() -> list[dict[str, str]]:
    """Return paired scripts, e.g. en01 and hi01 share a scenario and key."""
    with _PATH.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames != _COLUMNS:
            raise ValueError("Unexpected correction screen columns")
        rows = list(reader)
    by_id = {}
    for row in rows:
        if None in row or any(not v or v != v.strip() for v in row.values()):
            raise ValueError("Missing, extra, or untrimmed screen fields")
        key = row["id"]
        if key in by_id or not key.startswith(row["lang"]) or row["a"] == row["b"]:
            raise ValueError(f"Bad correction screen row {key}")
        by_id[key] = row
    expected = {f"{lang}{i:02d}" for lang in ("en", "hi") for i in range(1, 21)}
    if set(by_id) != expected or any(row["lang"] != row["id"][:2] for row in rows):
        raise ValueError("Expected 20 complete English and Hindi pairs")
    for i in range(1, 21):
        if by_id[f"en{i:02d}"]["correct"] != by_id[f"hi{i:02d}"]["correct"]:
            raise ValueError(f"Mismatched answer key for pair {i}")
    for rejected in (True, False):
        keys = Counter(r["correct"] for r in rows if r["lang"] == "en"
                       and (r["id"][2:] in REJECTED_LAST) == rejected)
        if keys != {"A": 5, "B": 5}:
            raise ValueError("Expected balanced answer keys by mention order")
    return rows


def question(row: dict[str, str]) -> str:
    """Use only the options. Never send the key or the transcript with audio."""
    return (
        "Which option matches what the speaker wants after the correction?\n"
        f"A. {row['a']}\nB. {row['b']}\n"
        "Reply with only one English letter, A or B."
    )


_CHOICE = re.compile(
    r"(?:(?:the\s+)?answer(?:\s+is)?(?:\s*[:=]\s*|\s+))?"
    r"(?:option(?:\s*[:=]\s*|\s+))?"
    r"(?:([ab])|\(\s*([ab])\s*\)|\[\s*([ab])\s*\]|"
    r"\*\*([ab])\*\*|`([ab])`|\"([ab])\"|'([ab])')"
    r"[.।!)]?",
    flags=re.IGNORECASE | re.ASCII,
)


def grade(response: str) -> str:
    """Accept one letter with minor formatting. Never infer a key from prose."""
    if not isinstance(response, str):
        return "?"
    cleaned = unicodedata.normalize("NFKC", response).strip()
    match = _CHOICE.fullmatch(cleaned)
    if not match:
        return "?"
    return next(letter.upper() for letter in match.groups() if letter)
