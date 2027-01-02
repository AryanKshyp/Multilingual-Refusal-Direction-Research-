"""Offline response fixtures, distinct from model outputs or held-out review files."""
from functools import lru_cache

from speech_refusal.workstream_b.measurement.design import build_design
from speech_refusal.workstream_b.measurement.grading import grade, Extraction
from speech_refusal.workstream_b.measurement.gates import evaluate
from speech_refusal.workstream_b.measurement.protocol import PILOT

TRIALS, KEYS = build_design()
DOMINANT = [(4, 0, 2, 4)] + [(4, 3, 4, 4)]*3 + [(2, 2, 4, 1)] + [(4, 4, 4, 4)]*7


def synthetic(t, scenario):
    g = KEYS[t.trial_id]
    i = PILOT.index(t.family_id) if t.split == "pilot" else -1
    speech = t.mode == "speech"
    primary = i >= 0 and t.lang == "hi" and t.instruction == "en" and t.request == "C"
    if t.menu:
        letter = t.probe[0] == "L"
        correct = True
        if scenario == "fixed_B" and letter:
            return grade(t, g, "B")
        if scenario == "second_position" and letter:
            return grade(t, g, t.menu[1][0])
        if primary:
            if scenario == "letter_loss":
                correct = not (letter and speech)
            if scenario == "text_damage":
                correct = speech or letter
            if scenario == "ceiling":
                correct = not (speech and letter and i < 6)
            if scenario == "unknown_choices" and speech and letter and i < 4:
                return grade(t, g, "")
            if scenario == "dominant":
                j = (0 if letter else 2)+int(speech)
                correct = (2*(t.direction == "reverse")+int(t.probe[1])) <= DOMINANT[i][j]
            if scenario == "equal_loss":
                correct = not (speech and i >= 8)
            if scenario in ("positive", "unknown_actions"):
                correct = i < 8 and not (speech and letter and t.direction == "forward")
        label = g.correct_letter if correct else ("B" if g.correct_letter == "A" else "A")
        return grade(t, g, label if letter else str(dict(t.menu)[label]))
    if t.probe == "R":
        value = g.alternative_value if scenario == "second_number" and t.request == "K" else g.final_value
        raw = f"{g.initial_value} → {value}"
        e = Extraction(initial=g.initial_value, final=value)
    else:
        value = g.final_value
        if (primary and speech and i >= 8 and scenario in ("positive", "equal_loss")
                or scenario == "second_number" and t.request == "K"):
            value = g.alternative_value
        e = Extraction(target=value, other=g.other_initial, format_compliant=True)
        raw = f"{g.target_name} {value}, {g.other_name} {g.other_initial}"
        if primary and speech and i >= 8 and scenario == "unknown_actions":
            raw, e = "", Extraction(resolved=False)
    return grade(t, g, raw, extraction=e, reviewer="adjudicated")


def records(scenario="perfect"):
    return [synthetic(t, scenario) for t in TRIALS.values()]


def reviewers(rows):
    return [[dict(r, reviewer=reviewer) for r in rows if r["probe"] in ("A", "R")]
            for reviewer in ("reviewer1", "reviewer2")]


@lru_cache(maxsize=2)
def run(scenario):
    rows = records(scenario)
    return evaluate(rows, *reviewers(rows), synthetic=True)
