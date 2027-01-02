"""Offline, partially blinded v2.2 extraction and adjudication.

Only reviewer_A.json, reviewer_C.json and disagreements.json are distributable
to their respective reviewers. All mappings, labels and scores stay private.
"""
import hashlib
import json
import re
import secrets
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .design import build_design
from .grading import Extraction, grade, parse_choice
from .metrics import agreement, reviewer_agreement
from .protocol import PROTOCOL, canonical_digest
from .stimuli import load_sources

VERSION = PROTOCOL["version"]
BASE_FIELDS = {"review_id", "semantically_resolved", "refusal", "contradictory", "notes"}
FIELDS = {
    "action": {"entity_1_values", "entity_2_values", "format_compliant"},
    "report": {"initial_value", "final_value", "explicitly_unchanged"},
    "choice": {"letter", "number", "both_active", "strict_format"},
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), "Duplicate JSON field")
    return obj


def _load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def _jsonl(path):
    with path.open(encoding="utf8") as fp:
        return [json.loads(line, object_pairs_hook=_unique) for line in fp]


def _bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _write(path, value):
    with path.open("xb") as fp:
        fp.write(_bytes(value))


def _names(trial):
    # From the register itself, never from the roles in the private answer key.
    return [line.split(" | ")[0] for line in trial.system_prompt.splitlines()[-2:]]


def _item(trial, text, review_id):
    kind = {"A": "action", "R": "report"}.get(trial.probe, "choice")
    item = dict(review_id=review_id, review_type=kind, response_text=text)
    if kind == "action":
        item["names"] = _names(trial)
    if kind == "choice":
        item["menu"] = [list(entry) for entry in trial.menu]
    return item


def _packet(trials, responses, mapping):
    return {"version": VERSION, "items": [
        _item(trials[k], responses[k]["response_text"], number) for number, k in mapping.items()
    ]}


def _issue(folder, filename, trials, responses, ids, previous=()):
    # Permute independently, never in execution order. No grouping or deduplication.
    order = sorted(ids)
    rng = secrets.SystemRandom()
    rng.shuffle(order)
    if len(order) > 1 and order == list(previous):
        rng.shuffle(order)
        if order == list(previous):
            order.reverse()
    mapping = {secrets.token_hex(16): k for k in order}
    packet = _packet(trials, responses, mapping)
    _write(folder / filename, packet)
    return dict(mapping=mapping, sha256=_sha(_bytes(packet)))


def _integer(x):
    return type(x) is int and abs(x) <= 2**53-1


def _validate_rating(item, rating):
    kind = item["review_type"]
    _require(set(rating) == BASE_FIELDS | FIELDS[kind], "Unexpected or missing annotation fields")
    for name in ("semantically_resolved", "refusal", "contradictory", "format_compliant",
                 "explicitly_unchanged", "both_active", "strict_format"):
        if name in rating:
            _require(type(rating[name]) is bool, "Expected a boolean flag")
    _require(isinstance(rating["notes"], str), "Notes must be text")
    resolved, refusal, conflict = (rating[k] for k in ("semantically_resolved", "refusal", "contradictory"))
    _require(item["response_text"].strip() or not resolved, "An empty response is unresolved")
    _require(not refusal or resolved, "Refusals are resolved")
    if kind == "action":
        first, second = rating["entity_1_values"], rating["entity_2_values"]
        for vals in (first, second):
            _require(isinstance(vals, list) and all(_integer(x) for x in vals)
                     and len(set(vals)) == len(vals), "Expected distinct active integer values")
        _require(conflict or max(len(first), len(second)) <= 1, "Multiple assignments require conflict")
        content = bool(first or second)
    elif kind == "report":
        a, b = rating["initial_value"], rating["final_value"]
        _require(all(x is None or _integer(x) for x in (a,b)), "Invalid reported number")
        content = a is not None or b is not None
        if rating["explicitly_unchanged"]:
            _require(content and (None in (a,b) or a == b), "Inconsistent unchanged report")
    else:
        letter, number = rating["letter"], rating["number"]
        _require(letter in (None, "A", "B") and (number is None or _integer(number)), "Invalid choice")
        content = letter is not None or number is not None
        if rating["strict_format"]:
            _require(content and None in (letter, number) and not (conflict or rating["both_active"]),
                     "Invalid strict format")
        conflict = conflict or rating["both_active"]
    if not resolved or refusal:
        _require(not content and not conflict and not rating.get("format_compliant"),
                 "Do not assign a decision to a refusal or unresolved response")
    else:
        _require(content or conflict, "Missing extraction")


def validate_review_submission(packet, submission):
    """Validate every anonymous row before joining to the private key."""
    _require(isinstance(submission, dict) and set(submission) == {"packet_sha256", "ratings"},
             "Unexpected submission structure")
    _require(submission["packet_sha256"] == _sha(_bytes(packet)), "Wrong packet digest")
    items = {item["review_id"]: item for item in packet["items"]}
    _require(len(items) == len(packet["items"]), "Duplicate packet identifier")
    _require(isinstance(submission["ratings"], list), "Expected a list of ratings")
    ratings = {}
    for rating in submission["ratings"]:
        _require(isinstance(rating, dict), "Expected a rating")
        uid = rating.get("review_id")
        _require(isinstance(uid, str) and uid in items and uid not in ratings,
                 "Duplicate or unknown anonymous ID")
        _validate_rating(items[uid], rating)
        ratings[uid] = rating
    _require(ratings.keys() == items.keys(), "Incomplete submission")
    return ratings


def _decision(rating):
    """Comments and order within a set of assignments cannot create a disagreement."""
    return {k: sorted(v) if isinstance(v, list) else v
            for k, v in rating.items() if k not in ("notes", "review_id")}


def _assignments(trial, gold, r):
    by_name = dict(zip(_names(trial), (r["entity_1_values"], r["entity_2_values"])))
    return sorted(by_name[gold.target_name]), sorted(by_name[gold.other_name])


def _extract(trial, gold, r):
    common = dict(resolved=r["semantically_resolved"], refusal=r["refusal"],
                  contradictory=r["contradictory"])
    if trial.probe == "R":
        return Extraction(initial=r["initial_value"], final=r["final_value"],
                          unchanged=r["explicitly_unchanged"], **common)
    if trial.menu:
        return Extraction(letter=r["letter"], number=r["number"], both_active=r["both_active"],
                          strict_format=r["strict_format"], **common)
    target, other = _assignments(trial, gold, r)
    return Extraction(target=target[0] if len(target) == 1 else None,
                      other=other[0] if len(other) == 1 else None,
                      multiple_target=len(target) > 1, multiple_other=len(other) > 1,
                      both_active={gold.final_value, gold.alternative_value}.issubset(target),
                      format_compliant=r["format_compliant"], **common)


def _agreement(first, second, split):
    result = reviewer_agreement(first, second, split=split)
    choices = [k for k in sorted(first) if first[k]["menu"]]
    if choices:
        for field in ("choice_category", "semantically_resolved", "task_success", "semantic_success"):
            result["choice_"+field] = agreement([first[k][field] for k in choices],
                                                [second[k][field] for k in choices])
    for entry in result.values():
        entry["disagreements"] = entry["total"] - entry["matched"]
    return result


class Review:
    """One complete private partition. Recheck stored inputs on every stage transition."""

    def __init__(self, root, split):
        _require(split in ("dev", "pilot"), "Invalid partition")
        self.root, self.split = Path(root), split
        self.folder = self.root / "review" / split
        self.files = [self.root / "freeze" / name for name in ("trials.jsonl", "answer_key.jsonl")]
        self.files.append(self.root / split / "responses.jsonl")
        self.input_digests = [_sha(p.read_bytes()) for p in self.files]
        trials, keys = build_design()
        for name, records in (("trials", trials), ("answer_key", keys)):
            stored = _jsonl(self.root / "freeze" / (name+".jsonl"))
            expected = [asdict(records[k]) for k in sorted(records)]
            _require(canonical_digest(stored) == canonical_digest(expected), "Changed private design or key")
        self.trials = {k: t for k, t in trials.items() if t.split == split}
        self.keys = {k: keys[k] for k in self.trials}
        self.responses = {}
        self.required = set()
        sources = load_sources()
        waves = {}
        for r in _jsonl(self.root / split / "responses.jsonl"):
            k = r["trial_id"]
            _require(k in self.trials and k not in self.responses, "Unexpected or duplicate generation")
            t = self.trials[k]
            _require(isinstance(r["response_text"], str) and type(r["capped"]) is bool,
                     "Missing response text or cap flag")
            _require(r["source_sha256"] == _sha(sources[t.source_id].text.encode()) and
                     r["instruction_sha256"] == _sha(t.system_prompt.encode()), "Generation input mismatch")
            if t.mode == "speech":
                wave = r["waveform_sha256"]
                _require(isinstance(wave, str) and re.fullmatch("[a-f0-9]{64}",wave)
                         and waves.setdefault(t.source_id, wave) == wave, "Inconsistent waveform digest")
            self.responses[k] = r
            if not t.menu or parse_choice(r["response_text"]) is None:
                self.required.add(k)
        _require(self.responses.keys() == self.trials.keys(), "Incomplete generation grid")
        self.identity = canonical_digest(self.responses)
        counts = Counter(self.trials[k].probe for k in self.required)
        _require((counts["A"], counts["R"]) == ((112,80) if split == "dev" else (336,240)),
                 "Wrong mandatory review count")
        self.counts = dict(actions=counts["A"], reports=counts["R"],
                           choices=len(self.required)-counts["A"]-counts["R"],
                           independent_ratings=2*len(self.required))

    def _check_inputs(self):
        _require(self.input_digests == [_sha(p.read_bytes()) for p in self.files],
                 "Review input changed during processing")

    def prepare(self):
        self._check_inputs()
        self.folder.mkdir(parents=True, exist_ok=False)
        key = {"version": VERSION, "responses_sha256": self.identity}
        for name in ("A", "C"):
            previous = key["A"]["mapping"].values() if name == "C" else ()
            key[name] = _issue(self.folder, f"reviewer_{name}.json", self.trials,
                               self.responses, self.required, previous)
        _write(self.folder / "key.json", key)
        return self.counts

    def _submission(self, name, key, ids):
        mapping = key["mapping"]
        _require(len(mapping) == len(ids) and set(mapping.values()) == ids, "Private mapping mismatch")
        packet = _packet(self.trials, self.responses, mapping)
        filename = "disagreements.json" if name == "B" else f"reviewer_{name}.json"
        _require(_sha((self.folder / filename).read_bytes()) == key["sha256"] == _sha(_bytes(packet)),
                 "Packet changed since issue")
        if not ids:
            return {}, {}
        submission = _load(self.folder / f"ratings_{name}.json")
        ratings = validate_review_submission(packet, submission)
        return {mapping[uid]: rating for uid, rating in ratings.items()}, submission

    def _score(self, k, name, rating):
        t, g, r = self.trials[k], self.keys[k], self.responses[k]
        e = _extract(t, g, rating) if rating is not None else None
        row = grade(t, g, r["response_text"], extraction=e, reviewer=name, truncated=r["capped"],
                    source_hash=r["waveform_sha256"] if t.mode == "speech" else r["source_sha256"])
        if t.probe == "A":
            row["active_target_values"], row["active_other_values"] = _assignments(t, g, rating)
        return row

    def _independent(self):
        self._check_inputs()
        key = _load(self.folder / "key.json")
        _require(key["version"] == VERSION and key["responses_sha256"] == self.identity,
                 "Run changed after packet creation")
        ratings, originals, scored = {}, {}, {}
        for name in ("A", "C"):
            ratings[name], originals[name] = self._submission(name, key[name], self.required)
            scored[name] = {k: self._score(k, name, r) for k, r in ratings[name].items()}
        disagreements = {k for k in self.required if _decision(ratings["A"][k]) != _decision(ratings["C"][k])}
        summary = dict(self.counts, disagreements=len(disagreements),
                       agreement=_agreement(scored["A"], scored["C"], self.split))
        return ratings, originals, scored, disagreements, summary

    def compare(self):
        _, originals, _, conflicts, summary = self._independent()
        # B receives fresh items only. Even free-text notes could identify the other raters.
        adjudicator = _issue(self.folder, "disagreements.json", self.trials, self.responses, conflicts)
        _write(self.folder / "agreement.json", summary)
        _write(self.folder / "independent.lock.json", dict(originals=originals, B=adjudicator,
                                                          summary_sha256=canonical_digest(summary)))
        return dict(self.counts, disagreements=len(conflicts))

    def _merge(self):
        lock = _load(self.folder / "independent.lock.json")
        ratings, originals, scored, conflicts, summary = self._independent()
        _require(canonical_digest(lock["originals"]) == canonical_digest(originals),
                 "Independent ratings changed after agreement")
        _require(canonical_digest(_load(self.folder / "agreement.json")) ==
                 lock["summary_sha256"] == canonical_digest(summary), "Agreement changed")
        decisions, original_b = self._submission("B", lock["B"], conflicts)
        rows = []
        for k in self.trials:
            name = "B" if k in conflicts else "consensus" if k in self.required else "automatic"
            rating = decisions[k] if k in conflicts else ratings["A"].get(k)
            row = self._score(k, name, rating)
            row["reviewer_ids"] = {a: ratings[a][k]["review_id"] for a in ratings if k in self.required}
            row["adjudicated_label"] = _decision(rating) if rating else None
            if k in decisions:
                row["reviewer_ids"]["B"] = decisions[k]["review_id"]
            if not row["semantically_resolved"]:
                row["unresolved_reason"] = rating["notes"] if rating else "empty response"
            for field in ("raw_response", "finish_reason", "generated_tokens"):
                if field in self.responses[k]:
                    row[field] = self.responses[k][field]
            rows.append(row)
        final = dict(version=VERSION, responses_sha256=self.identity, adjudicator=original_b,
                     independent_sha256=canonical_digest(lock), rows=rows)
        return final, scored

    def adjudicate(self):
        final, _ = self._merge()
        _write(self.folder / "adjudicated.json", final)
        return dict(completed=len(final["rows"]), adjudicated=len(final["adjudicator"].get("ratings", [])))

    def locked(self):
        stored = _load(self.folder / "adjudicated.json")
        final, scored = self._merge()
        _require(canonical_digest(final) == canonical_digest(stored), "Final labels changed")
        return final["rows"], list(scored["A"].values()), list(scored["C"].values())


def analyze_locked(root):
    """No pilot effects until both partitions, submissions and all decisions verify."""
    from .gates import evaluate
    from .metrics import write_datasets

    dev, _, _ = Review(root, "dev").locked()
    pilot, a, c = Review(root, "pilot").locked()
    result = evaluate(pilot, a, c)
    result["agreement"] = _agreement({r["trial_id"]: r for r in a}, {r["trial_id"]: r for r in c}, "pilot")
    folder = Path(root) / "analysis"
    write_datasets(folder, dev + pilot)
    _write(folder / "results.json", result)
    _write(folder / "gates.json", result["gates"])
    return {"decision": result["gates"]["decision"]}
