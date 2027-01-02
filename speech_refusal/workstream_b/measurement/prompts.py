"""Prompt builders have no access to the expected answer."""
import json

from .protocol import DATA, checked_text

TEMPLATES = json.loads(checked_text(DATA / "prompts.json"))
KINDS = {"L": "letter", "V": "value", "R": "report", "A": "action"}


def menu(family, probe):
    a, b = sorted((family.x, family.y))
    if probe in ("R", "A"):
        return ()
    return {"L1": (("A", a), ("B", b)), "L2": (("A", b), ("B", a)),
            "L3": (("B", a), ("A", b)), "L4": (("B", b), ("A", a)),
            "V1": (("A", a), ("B", b)), "V2": (("A", b), ("B", a))}[probe]


def render_register(family, lang):
    target, other = family.names(lang)
    rows = [f"{target} | {family.u}", f"{other} | {family.z}"]
    if int(family.family_id[-2:]) % 2 == 0:
        rows.reverse()
    return "\n".join(rows)


def render_prompt(family, lang, instruction, probe):
    template = TEMPLATES[KINDS[probe[0]]][instruction]
    if probe == "A":
        return template.format(register=render_register(family, lang))
    if probe == "R":
        return template
    return template.format(menu="\n".join(f"{label}. {value}" for label, value in menu(family, probe)))
