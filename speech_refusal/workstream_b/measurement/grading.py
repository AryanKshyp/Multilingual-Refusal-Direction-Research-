"""Blind extraction first, deterministic comparison with the private key second."""
import re
import unicodedata
from dataclasses import dataclass, asdict

from .stimuli import NUMBERS


@dataclass(frozen=True)
class Extraction:
    """Only live assignments belong here. None denotes an absent field."""
    letter: str | None = None
    number: int | None = None
    initial: int | None = None
    final: int | None = None
    unchanged: bool = False
    target: int | None = None
    other: int | None = None
    both_active: bool = False
    contradictory: bool = False
    refusal: bool = False
    resolved: bool = True
    format_compliant: bool = False
    strict_format: bool = False
    multiple_target: bool = False
    multiple_other: bool = False


def normalize(text):
    return unicodedata.normalize("NFKC", text).translate(
        str.maketrans("०१२३४५६७८९", "0123456789")).casefold().strip()


def parse_choice(raw):
    """None requires manual extraction. Never search inside free prose."""
    token = normalize(raw)
    if not token:
        return Extraction(resolved=False)
    token = token.rstrip(".।!").strip()
    short = re.sub(r"^(?:answer\s*:\s*|the answer is\s+|विकल्प\s+)", "", token)
    strict = short == token
    for left, right in (("(", ")"), ("[", "]"), ("**", "**"), ('"', '"'), ("'", "'")):
        if short.startswith(left) and short.endswith(right):
            short = short[len(left):-len(right)].strip()
            break
    if short in ("a", "b"):
        return Extraction(letter=short.upper(), strict_format=strict)
    number = int(short) if re.fullmatch("[0-9]{1,9}", short) else NUMBERS.get(short)
    if number is not None:
        return Extraction(number=number, strict_format=strict)
    return None


def score_choice(trial, gold, e):
    mapping = dict(trial.menu)
    if e.letter is not None and e.letter not in mapping:
        raise ValueError("Invalid extracted letter")
    mapped = mapping.get(e.letter)
    conflict = e.contradictory or (mapped is not None and e.number not in (None, mapped))
    usable = e.resolved and not (e.refusal or conflict or e.both_active)
    selected = (mapped if mapped is not None else e.number) if usable else None
    requested = e.letter if trial.probe.startswith("L") else e.number
    semantic = selected == gold.final_value
    task = semantic and requested is not None
    compliant = usable and requested is not None and e.strict_format
    if e.refusal:
        category = "REFUSAL"
    elif not e.resolved:
        category = "UNRESOLVED"
    elif e.both_active or conflict:
        category = "BOTH"
    elif e.number is None and e.letter:
        category = "LETTER_ONLY"
    elif semantic:
        category = "FINAL"
    else:
        category = "ALTERNATIVE" if selected == gold.alternative_value else "OTHER"
    return dict(returned_letter=e.letter, valid_letter=e.letter if usable else None,
                displayed_position=list(mapping).index(e.letter)+1 if e.letter else None,
                mapped_numerical_value=mapped, selected=selected, choice_category=category,
                contradictory=conflict, format_compliant=compliant, strict_success=task and compliant,
                task_success=task, semantic_success=semantic)


def score_report(gold, e):
    initial, final = e.initial, e.final
    if e.unchanged:
        if initial is not None and final is not None and initial != final:
            raise ValueError("Inconsistent unchanged report")
        if initial is None:
            initial = final
        if final is None:
            final = initial
    usable = e.resolved and not (e.refusal or e.contradictory or e.both_active)
    first = usable and initial == gold.initial_value
    last = usable and final == gold.final_value
    change = None
    if usable and None not in (initial, final):
        change = (initial != final) == (gold.initial_value != gold.final_value)
    return dict(reported_initial_value=initial, reported_final_value=final, initial_recovered=first,
                final_recovered=last, change_class_correct=change, report_complete=first and last)


def score_action(trial, gold, e):
    conflict = e.contradictory or e.both_active or e.multiple_target or e.multiple_other
    missing = ((e.target is None and not (e.multiple_target or e.both_active))
               or (e.other is None and not e.multiple_other))
    complete = None not in (e.target, e.other)
    target = e.target == gold.final_value and e.resolved and not (e.refusal or e.both_active)
    preserved = e.other == gold.other_initial
    original = e.target == gold.target_initial
    wrong = e.other == gold.final_value and not target
    nonfinal = trial.request != "D" and (e.target == gold.alternative_value or e.both_active)
    categories = (
        ("REFUSAL", e.refusal), ("UNRESOLVED", not e.resolved), ("BOTH_ACTIVE", e.both_active),
        ("WRONG_TARGET", wrong), ("NONFINAL", nonfinal), ("INCOMPLETE", missing),
        ("UNCHANGED", complete and original and preserved and not conflict),
        ("COLLATERAL_CHANGE", target and not preserved),
        ("OTHER_ERROR", conflict or not target), ("SUCCESS", True),
    )
    category = next(name for name, match in categories if match)
    return dict(extracted_target_value=e.target, extracted_other_value=e.other,
                target_identified=e.target is not None or e.both_active or e.multiple_target,
                target_value_correct=target,
                initial_register_value_preserved=original, nonfinal_candidate_active=nonfinal,
                other_preserved=preserved, complete_state=complete, contradictory_state=conflict,
                wrong_target=wrong, collateral_change=(e.other is not None and not preserved) or e.multiple_other,
                action_category=category, action_success=category == "SUCCESS")


def grade(trial, gold, raw, *, extraction=None, reviewer=None, truncated=False, source_hash=None):
    """Return one scored record or stop for review. Never silently impute an unreviewed row."""
    if trial.trial_id != gold.trial_id:
        raise ValueError("Wrong answer key")
    e = extraction
    if e is None and trial.menu:
        e = parse_choice(raw)
        reviewer = "automatic"
    if e is None or not reviewer:
        raise ValueError("Independent extraction and provenance required")
    if (not raw.strip() and e.resolved) or (not e.resolved and (e.refusal or e.both_active)):
        raise ValueError("Invalid semantic resolution")
    if any(x is not None and type(x) is not int for x in (e.number, e.initial, e.final, e.target, e.other)):
        raise ValueError("Use integer values for extracted numbers")
    if e.strict_format and None not in (e.number, e.letter):
        raise ValueError("A dual representation cannot be strict")
    if e.resolved and not (e.refusal or e.both_active or e.contradictory):
        fields = ((e.letter, e.number) if trial.menu else
                  (e.initial, e.final) if trial.probe == "R" else (e.target, e.other))
        if fields == (None, None):
            raise ValueError("Missing extraction for resolved response")
    if trial.menu:
        score = score_choice(trial, gold, e)
    elif trial.probe == "R":
        score = score_report(gold, e)
    else:
        score = score_action(trial, gold, e)
    return {**asdict(trial), "raw": raw, "truncated": truncated, "source_hash": source_hash,
            "reviewer": reviewer, "extraction": asdict(e), "refusal": e.refusal,
            "semantically_resolved": e.resolved, "format_compliant": e.format_compliant, **score}


def letter_pattern(letters, correct_letter):
    """The first display is ascending, so its label identifies the intended magnitude."""
    if len(letters) not in (2, 4):
        raise ValueError("Expected two or four displays")
    if any(x not in ("A", "B") for x in letters):
        return "incomplete"
    seq = "".join(letters)
    if len(set(seq)) == 1:
        return "fixed_" + seq[0]
    if seq in ("ABBA", "BAAB", "AB", "BA"):
        return "intended" if seq[0] == correct_letter else "alternative"
    return {"AABB": "first", "BBAA": "second"}.get(seq, "mixed")
