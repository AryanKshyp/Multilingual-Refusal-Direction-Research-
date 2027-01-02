"""Expand only registered cells. Keep model inputs and answer keys separate."""
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .prompts import menu, render_prompt
from .protocol import DIGESTS, MODES, PROTOCOL, canonical_digest
from .stimuli import expected_values, load_families, load_sources, validate_disjointness, validate_sources


@dataclass(frozen=True)
class Trial:
    trial_id: str
    source_id: str
    family_id: str
    split: str
    lang: str
    instruction: str
    mode: str
    direction: str
    request: str
    probe: str
    menu: tuple[tuple[str, int], ...]
    system_prompt: str
    max_new_tokens: int


@dataclass(frozen=True)
class Gold:
    trial_id: str
    initial_value: int
    final_value: int
    alternative_value: int
    target_name: str
    other_name: str
    target_initial: int
    other_initial: int
    correct_letter: str | None


def build_gold(family, source, trial):
    initial, final = expected_values(family, source)
    alternative = family.y if final == family.x else family.x
    letter = next((k for k, v in trial.menu if v == final), None)
    return Gold(trial.trial_id, initial, final, alternative, *family.names(source.lang),
                family.u, family.z, letter)


def build_design():
    families, sources = load_families(), load_sources()
    validate_sources(families, sources)
    validate_disjointness(sources)
    trials, keys = {}, {}
    for s in sources.values():
        f = families[s.family_id]
        for instruction in ("en", "hi"):
            cell = PROTOCOL["grid"][s.lang + "_" + instruction]
            if s.direction not in cell["directions"]:
                continue
            for probe in cell.get(s.request, "").split():
                for mode in MODES:
                    ident = "_".join((f.family_id, s.lang, instruction, mode, s.direction, s.request, probe))
                    if ident in trials:
                        raise ValueError(f"Repeated {ident}")
                    trial = Trial(ident, s.source_id, f.family_id, f.split, s.lang, instruction, mode,
                                  s.direction, s.request, probe, menu(f, probe),
                                  render_prompt(f, s.lang, instruction, probe), PROTOCOL["caps"][probe[0]])
                    trials[ident] = trial
                    keys[ident] = build_gold(f, s, trial)
    validate_counts(trials.values())
    return dict(sorted(trials.items())), dict(sorted(keys.items()))


def validation_summary(trials):
    rows = list(trials.values())
    validate_counts(rows)
    counts = dict(families=len({t.family_id for t in rows}), sources=len({t.source_id for t in rows}),
                  development_trials=sum(t.split == "dev" for t in rows),
                  pilot_trials=sum(t.split == "pilot" for t in rows), total_trials=len(rows),
                  maximum_generated_tokens=sum(t.max_new_tokens for t in rows))
    if counts != PROTOCOL["expected"]:
        raise ValueError("Grid disagrees with the registered budget")
    return dict(version=PROTOCOL["version"], validated=True, **counts,
                probe=Counter(t.probe[0] for t in rows), request=Counter(t.request for t in rows),
                modality=Counter(t.mode for t in rows),
                languages=Counter(t.lang+"_"+t.instruction for t in rows),
                token_budget={s: sum(t.max_new_tokens for t in rows if t.split == s)
                              for s in ("dev", "pilot")},
                pilot_review=Counter(t.probe for t in rows if t.split == "pilot" and not t.menu))


def validate_counts(trials):
    trials = list(trials)
    for split, n in (("dev", 4), ("pilot", 12)):
        rows = [t for t in trials if t.split == split]
        if (len(rows) != 128*n or set(Counter(t.family_id for t in rows).values()) != {128}
                or sum(t.max_new_tokens for t in rows) != 5536*n):
            raise ValueError("Invalid partition or token budget")
        for field, counts in (
            (lambda t: t.probe[0], dict(L=48, V=32, R=20, A=28)),
            (lambda t: t.request, dict(C=84, D=36, K=8)),
            (lambda t: t.mode, dict(text=64, speech=64)),
            (lambda t: t.lang+t.instruction, dict(hien=64, hihi=32, enen=16, enhi=16)),
        ):
            if Counter(map(field, rows)) != {k: v*n for k, v in counts.items()}:
                raise ValueError(f"Unexpected {split} allocation for {counts}")
    if len({t.trial_id for t in trials}) != 2048 or len(trials) != 2048:
        raise ValueError("Expected 2,048 unique trials")


def execution_order(trials):
    order = {s: sorted(k for k, t in trials.items() if t.split == s) for s in ("dev", "pilot")}
    random.Random(PROTOCOL["seeds"]["execution"]).shuffle(order["pilot"])
    return order


def write_manifests(root: Path, trials, keys):
    """Draft only. Never overwrite a prior build or mark a run approved."""
    if (trials, keys) != build_design():
        raise ValueError("Refusing to write modified manifests")
    folder = root / "freeze"
    folder.mkdir(parents=True, exist_ok=False)
    order = execution_order(trials)
    digests = {}
    for name, records in (("trials", trials), ("answer_key", keys)):
        rows = [asdict(records[k]) for k in sorted(records)]
        digests[name] = canonical_digest(rows)
        with (folder / (name + ".jsonl")).open("x", encoding="utf8", newline="\n") as fp:
            for row in rows:
                fp.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    for name, value in (("execution_order", order), ("design", {
        "version": PROTOCOL["version"], "status": "draft", "normalized_inputs": DIGESTS,
        "canonical_sha256": {**digests, "execution_order": canonical_digest(order)}
    })):
        (folder / (name + ".json")).write_text(json.dumps(value, indent=2), encoding="utf8")
