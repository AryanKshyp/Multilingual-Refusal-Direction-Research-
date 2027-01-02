"""Section 16 thresholds and Section 17 decisions. Counts remain exact until display."""
from fractions import Fraction

from .metrics import index_scores, reviewer_agreement
from .protocol import PROTOCOL
from .statistics import analyze

RULES = PROTOCOL["gates"]


def check(num, den, threshold, *, strict=False, count=False):
    if den < 0 or (count and not 0 <= num <= den):
        raise ValueError("Invalid count or denominator")
    estimate = Fraction(num, den) if den else None
    tested = num if count else estimate
    limit = Fraction(str(threshold))
    passed = tested is not None and (tested > limit if strict else tested >= limit)
    return dict(numerator=num, denominator=den, estimate=float(estimate) if den else None,
                unit="count" if count else "rate", threshold=threshold,
                comparison=">" if strict else ">=", passed=passed)


def gate(checks):
    return dict(checks=checks, status="PASS" if all(v["passed"] for v in checks.values()) else "FAIL")


def count_gate(name, counts):
    checks = {}
    for field, rule in RULES[name].items():
        if field == "warn_unresolved":
            continue
        minimum, denominator = rule
        num, actual = counts[field]
        if actual != denominator:
            raise ValueError(f"Wrong denominator for {field}")
        checks[field] = check(num, actual, minimum, count=True)
    return gate(checks)


def instrument(rows, agreement):
    counts = dict(completion=(len(rows), 1536), agreement=(agreement["matched"], agreement["total"]))
    for p, key in (("A", "actions"), ("R", "reports")):
        records = [r for r in rows.values() if r["probe"] == p]
        counts[key] = sum(r["semantically_resolved"] for r in records), len(records)
    for mode in ("text", "speech"):
        direct = [r for r in rows.values() if r["probe"] == "A" and r["mode"] == mode
                  and r["lang"] == "hi" and r["instruction"] == "en" and r["request"] == "D"]
        counts["direct_"+mode] = sum(r["action_success"] for r in direct), len(direct)
    return count_gate("instrument", counts)


def format_gate(main):
    rule = RULES["format"]
    if main["n"] != 48 or len(main["loo_numerators"]) != 12:
        raise ValueError("Invalid primary denominators")
    checks = {k: check(main["numerators"][k], 48, rule[k])
              for k in ("letter_gap", "interaction", "speech_improvement", "text_improvement")}
    checks.update(positive_families=check(main["signs"]["positive"], 12, rule["positive_families"], count=True),
                  loo=check(min(main["loo_numerators"].values()), 44, rule["loo_above"], strict=True),
                  adverse=check(main["adverse"], 48, rule["adverse_above"], strict=True))
    return gate(checks)


def criterion_gate(r, all_rows):
    rule = RULES["criterion"]
    if all_rows["n"] != 24 or not 0 <= r["n"] <= 24 or r["positives"]+r["negatives"] != r["n"]:
        raise ValueError("Invalid criterion population")
    checks = {k: check(r[k], r["n"], rule["min_per_class"], count=True)
              for k in ("positives", "negatives")}
    checks.update({k: check(r[k], 12, rule["min_families_per_class"], count=True)
                   for k in ("positive_families", "negative_families")})
    reasons = []
    missing = 24-r["n"]
    for k, reason in (("positives", "floor"), ("negatives", "ceiling")):
        if not checks[k]["passed"]:
            if missing:
                reasons.append("unresolved_outcomes")
            if r[k]+missing < rule["min_per_class"]:
                reasons.append(reason)
    if any(r[k] >= rule["min_per_class"] and r[f+"_families"] < rule["min_families_per_class"]
           for k, f in (("positives", "positive"), ("negatives", "negative"))):
        reasons.append("insufficient_family_coverage")
    checks.update(value_ba=check(r["V"]["ba_num"], r["ba_den"], rule["value_ba"]),
                  advantage=check(r["advantage_num"], r["ba_den"], rule["advantage"]),
                  squared_gain=check(r["gain_num"], 4*r["n"], rule["squared_gain_above"], strict=True),
                  rescue_families=check(r["useful_rescue"]["families"], 12, rule["rescue_families"], count=True),
                  rescue_margin=check(r["useful_rescue"]["count"]-r["harmful_disagreement"]["count"],
                                      r["n"], rule["rescue_margin_above"], strict=True),
                  all_advantage=check(all_rows["advantage_num"], all_rows["ba_den"],
                                      rule["all_advantage_above"], strict=True))
    result = gate(checks)
    if reasons:
        result.update(status="UNEVALUABLE", reasons=sorted(set(reasons)))
    return result


def decide(viable, improvement, controls, criterion):
    if not viable:
        return "INSTRUMENT_REDESIGN"
    if not controls:
        return "SHORTCUT_INVESTIGATION" if improvement else "BROADER_BEHAVIORAL_LIMITATION"
    if not improvement:
        return ("NARROW_CRITERION_STUDY" if criterion["status"] == "PASS"
                else "DROP_STANDALONE_FORMAT_HYPOTHESIS")
    if criterion["status"] == "UNEVALUABLE":
        return ("STRONG_DIAGNOSTIC_CEILING" if "ceiling" in criterion["reasons"]
                else "CRITERION_FEASIBILITY_REVIEW")
    return "GO_CONFIRMATION" if criterion["status"] == "PASS" else "MAIN_PAPER_FORMAT_SECTION"


def progression(rows, stats, agreement):
    main, c = stats["primary"], stats["controls"]["speech"]
    g1 = instrument(rows, agreement)
    g2 = format_gate(main)
    g3 = count_gate("controls", {k: (c[k], c["n"]//2 if k.endswith(("directions","families"))
                                      else c["n"]) for k in RULES["controls"]})
    r = stats["resolved"]
    g4 = criterion_gate(r, stats["all_attempts"])
    decision = decide(g1["status"] == "PASS", g2["status"] == "PASS", g3["status"] == "PASS", g4)
    warnings = [f"{k}: {v}/48 unresolved" for k, v in main["unresolved"].items()
                if v >= RULES["instrument"]["warn_unresolved"]]
    for group in ("resolved", "all_attempts"):
        item = stats[group]
        for kind in "LV":
            if item["q_base"] is not None and item[kind]["q"] >= item["q_base"]:
                warnings.append(f"{group} {kind} does not improve on the base rate")
    return dict(protocol_version=PROTOCOL["version"], gate_1=g1, gate_2=g2, gate_3=g3,
                gate_4=g4, decision=decision, warnings=warnings)


def evaluate(records, first, second, *, synthetic=False, bootstrap=True):
    rows = index_scores(records, synthetic=synthetic)
    reviewers = [index_scores(batch, review=True, synthetic=synthetic) for batch in (first, second)]
    for batch in reviewers:
        if any((r["raw"], r["source_hash"]) != (rows[k]["raw"], rows[k]["source_hash"])
               for k, r in batch.items()):
            raise ValueError("Ratings refer to a different generation")
    reliability = reviewer_agreement(*reviewers)
    stats = analyze(rows, bootstrap=bootstrap)
    return dict(statistics=stats, agreement=reliability,
                gates=progression(rows, stats, reliability["A_action_success"]))
