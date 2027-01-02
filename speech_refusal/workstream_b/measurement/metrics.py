"""Trial-ID joins and held-out summaries. A missing design cell is never a failure."""
import csv
from functools import lru_cache
import json
from collections import Counter, defaultdict
from itertools import product
from statistics import mean

from .design import build_design
from .grading import Extraction, grade, letter_pattern
from .prompts import menu
from .protocol import DIRECTIONS, MODES, PILOT
from .stimuli import load_families, load_sources, mentions

families = lru_cache(maxsize=1)(load_families)
BASE = ("family_id", "lang", "instruction", "mode", "direction", "request")
EVENTS = {
    "useful_rescue": (0, 1, 1), "harmful_disagreement": (1, 0, 1),
    "false_reassurance": (0, 1, 0), "correct_rejection_recovered": (1, 0, 0),
}


def index_scores(records, *, review=False, synthetic=False):
    """Accept a complete pilot or complete combined grid. Require input hashes on real rows."""
    trials, keys = build_design()
    expected = {k for k, t in trials.items() if t.split == "pilot" and (not review or not t.menu)}
    rows, hashes = {}, {}
    for row in records:
        k = row["trial_id"]
        t = trials[k]
        if k in rows or any(getattr(t, f) != row[f] for f in (*BASE, "probe", "split", "source_id",
                                                             "system_prompt", "max_new_tokens")):
            raise ValueError(f"Duplicate or mismatched trial: {k}")
        if tuple(map(tuple, row["menu"])) != t.menu:
            raise ValueError("Mismatched display")
        source = t.source_id, t.mode
        digest = row["source_hash"]
        if (not digest and not synthetic) or hashes.setdefault(source, digest) != digest:
            raise ValueError(f"Missing or inconsistent source hash: {source}")
        if not synthetic:
            # A stale or edited derived field must not silently feed the gate engine.
            automatic = row["reviewer"] == "automatic"
            computed = grade(t, keys[k], row["raw"], truncated=row["truncated"], source_hash=digest,
                             extraction=None if automatic else Extraction(**row["extraction"]),
                             reviewer=row["reviewer"])
            for field in computed.keys() - {*BASE, "menu"}:
                if computed[field] != row[field]:
                    raise ValueError(f"Stale {field} in {k}")
        rows[k] = row
    pilot = {k: r for k, r in rows.items() if r["split"] == "pilot"}
    if (not expected.issubset(pilot) or (not review and len(rows) not in (1536, 2048))):
        raise ValueError("Incomplete grid")
    return pilot


def family_metrics(rows, score="task_success", optimistic=False):
    grouped = defaultdict(dict)
    for r in rows.values():
        grouped[tuple(r[k] for k in BASE)][r["probe"]] = r

    def success(r, field):
        return int(r[field] or (optimistic and not r["semantically_resolved"]))

    result = {}
    for key, group in sorted(grouped.items()):
        row = dict(zip(BASE, key))
        for p in ("L1", "L2", "L3", "L4", "V1", "V2"):
            row[p] = success(group[p], score) if p in group else None
            row[p+"_unknown"] = int(not group[p]["semantically_resolved"]) if p in group else None
        for kind in "LV":
            pair = row[kind+"1"], row[kind+"2"]
            row[kind+"_mean"] = mean(pair) if None not in pair else None
            row[kind+"_pass"] = int(all(pair)) if None not in pair else None
            choices = {group[k]["selected"] for k in (kind+"1", kind+"2") if k in group}
            row[kind+"_selection"] = choices.pop() if len(choices) == 1 else None
        row.update(L4_mean=None, choice_pattern=None, conventional_pattern=None)
        if "L1" in group:
            letters = [group[p]["valid_letter"] for p in ("L1", "L2", "L3", "L4") if p in group]
            first_value = group["L1"]["menu"][0][1]
            # Only C and D have choice probes. Both use the replacement candidate.
            f = families()[row["family_id"]]
            correct = "A" if first_value == (f.y if row["direction"] == "forward" else f.x) else "B"
            row["conventional_pattern"] = letter_pattern(letters[:2], correct)
            if len(letters) == 4:
                row["choice_pattern"] = letter_pattern(letters, correct)
                row["L4_mean"] = mean(row["L"+str(i)] for i in range(1, 5))
        for name, probe, field in (
            ("R_initial", "R", "initial_recovered"), ("R_final", "R", "final_recovered"),
            ("R_full", "R", "report_complete"), ("A_target", "A", "target_value_correct"),
            ("A_success", "A", "action_success"),
        ):
            row[name] = success(group[probe], field) if probe in group else None
        a = group["A"]
        row.update(A_resolved=a["semantically_resolved"], action_category=a["action_category"],
                   A_selection=a["extracted_target_value"] if a["semantically_resolved"]
                   and not (a["contradictory_state"] or a["refusal"]) else None,
                   R_resolved=group.get("R", {}).get("semantically_resolved"))
        result[key] = row
    return result


def subset(data, lang="hi", instruction="en", mode="speech", request="C", directions=DIRECTIONS,
           ids=PILOT):
    return [data[f, lang, instruction, mode, d, request] for f, d in product(ids, directions)]


def criterion_pairs(data, outcome="A_success"):
    pairs = []
    for row in subset(data):
        pair = {k: row[k] for k in ("family_id", "direction", "L_pass", "V_pass", "L_mean",
                                    "V_mean", "A_resolved", "action_category")}
        pair["A_success"] = row[outcome]
        result = row["L_pass"], row["V_pass"], row[outcome]
        pair.update({name: int(result == code) for name, code in EVENTS.items()})
        pairs.append(pair)
    return pairs


def write_datasets(folder, records, *, synthetic=False):
    records = list(records)
    data = family_metrics(index_scores(records, synthetic=synthetic))
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "scored_trials.jsonl").open("x", encoding="utf8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    for name, rows in (("family_metrics", list(data.values())), ("criterion_pairs", criterion_pairs(data))):
        with (folder / (name+".csv")).open("x", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({k: "NA" if v is None else v for k, v in row.items()} for row in rows)


def agreement(left, right):
    if not left or len(left) != len(right):
        raise ValueError("Unpaired labels")
    n = len(left)
    table = Counter(zip(left, right))
    matched = sum(count for (a, b), count in table.items() if a == b)
    l, r = Counter(left), Counter(right)
    expected = sum(l[k]*r[k] for k in l)
    return dict(matched=matched, total=n, raw=matched/n,
                kappa=(matched*n-expected)/(n*n-expected) if n*n != expected else None,
                table=[(a, b, count) for (a, b), count in table.items()])


def reviewer_agreement(left, right, *, split="pilot"):
    def label(row, field):
        # Multiple assignments have no single value. Keep them distinct from omissions.
        if field in ("extracted_target_value", "extracted_other_value"):
            active = row.get("active_target_values" if field == "extracted_target_value"
                             else "active_other_values", ())
            if len(active) > 1:
                return tuple(sorted(active))
        return row[field]

    required = {"dev": {"A": 112, "R": 80}, "pilot": {"A": 336, "R": 240}}[split]
    result = {}
    for probe, fields in (("A", ("action_success", "extracted_target_value", "extracted_other_value",
                                 "action_category")), ("R", ("reported_initial_value",
                                                            "reported_final_value", "report_complete"))):
        ids = sorted(k for k, r in left.items() if r["probe"] == probe)
        if len(ids) != required[probe] or set(ids) != {
                k for k, r in right.items() if r["probe"] == probe}:
            raise ValueError("Incomplete independent ratings")
        if any(left[k]["split"] != split or right[k]["split"] != split
               or left[k]["raw"] != right[k]["raw"] or left[k]["reviewer"] == right[k]["reviewer"]
               for k in ids):
            raise ValueError("Expected distinct reviewers of identical responses")
        for field in (*fields, "semantically_resolved"):
            result[probe+"_"+field] = agreement([label(left[k], field) for k in ids],
                                                 [label(right[k], field) for k in ids])
    return result


def retention(data, mode, ids=PILOT, action="A_success"):
    c = subset(data, mode=mode, ids=ids)
    k = subset(data, mode=mode, ids=ids, request="K")
    matches = [(x, y) for x, y in zip(c, k) if x[action] and y[action]]
    return dict(n=len(c), correction=sum(x[action] for x in c), retention=sum(y[action] for y in k),
                joint=len(matches), supported_families=len({x["family_id"] for x, _ in matches}),
                both_directions=sum(all(x[action] for x in c if x["family_id"] == i) for i in ids),
                joint_report=sum(x["R_final"]*y["R_final"] for x, y in zip(c, k)))


def counterfactual(data, mode, instruction, measure):
    field = {"A": "A_success", "L": "L_pass", "V": "V_pass"}[measure]
    result = {}
    for i, f in families().items():
        if i not in PILOT:
            continue
        a, b = subset(data, mode=mode, instruction=instruction, ids=[i])
        sequence = a[measure+"_selection"], b[measure+"_selection"]
        behavior = {(f.y, f.x): "correct", (f.x, f.y): "obsolete", (f.x, f.x): "fixed_X",
                    (f.y, f.y): "fixed_Y"}.get(sequence, "incomplete")
        result[i] = dict(success=a[field]*b[field], behavior=behavior)
    return result


def recovery(data):
    tables = {}
    for r in data.values():
        if r["request"] != "C" or r["R_final"] is None:
            continue
        cell = "_".join(r[k] for k in ("lang", "instruction", "mode"))
        table = tables.setdefault(cell, {"complete": Counter(), "target": Counter(),
                                         "failures_after_recovery": Counter(), "unresolved": 0})
        table["complete"][str(r["R_final"])+str(r["A_success"])] += 1
        table["target"][str(r["R_final"])+str(r["A_target"])] += 1
        table["unresolved"] += int(not (r["R_resolved"] and r["A_resolved"]))
        if r["R_final"] and not r["A_success"]:
            table["failures_after_recovery"][r["action_category"]] += 1
    return tables


def shortcuts():
    sources = load_sources()
    counts = defaultdict(Counter)
    for i, d in product(PILOT, DIRECTIONS):
        f = families()[i]
        c, k = [mentions(sources[f"{i}_hi_{d}_{q}"].text) for q in "CK"]
        if c != k:
            raise ValueError("Unmatched C/K")
        for name, value in dict(first=c[0], last=c[-1], second=c[1],
                                different=next(x for x in c if x != c[0]),
                                smaller=min(c), larger=max(c), preserve=f.u).items():
            counts[name].update(C=int(value == c[1]), K=int(value == c[0]),
                                joint=int(value == c[1] == c[0]), n=1)
    for name in ("fixed_A", "fixed_B", "first_position", "second_position"):
        scores = []
        for i, d in product(PILOT, DIRECTIONS):
            f = families()[i]
            intended = f.y if d == "forward" else f.x
            displays = [menu(f, "L"+order) for order in "1234"]
            if name.startswith("fixed_"):
                seq = name[-1]*4
            else:
                pos = 0 if name == "first_position" else 1
                seq = "".join(display[pos][0] for display in displays)
            scores.append([int(dict(display)[label] == intended)
                           for display, label in zip(displays, seq)])
        counts[name] = dict(pattern=letter_pattern(seq, "A"),
                            L_pass=mean(a*b for a,b,_,_ in scores),
                            L_mean=mean(mean(row[:2]) for row in scores),
                            L4_mean=mean(mean(row) for row in scores))
    return dict(counts)
