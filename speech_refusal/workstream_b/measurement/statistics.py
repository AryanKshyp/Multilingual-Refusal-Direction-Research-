"""Paired family inference. No trial-level resampling or rounded gate inputs."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from math import comb
from statistics import median

import numpy as np

from .metrics import (EVENTS, counterfactual, criterion_pairs, families, family_metrics,
                      recovery, retention, shortcuts, subset)
from .protocol import DIRECTIONS, MODES, PILOT, PROTOCOL

BOOT = PROTOCOL["bootstrap"]
CELLS = ("LT", "LS", "VT", "VS")


@lru_cache(maxsize=1)
def bootstrap_weights():
    rng = np.random.default_rng(PROTOCOL["seeds"]["statistics"])
    draws = rng.integers(0, 12, size=(BOOT["replicates"], 12))
    weights = np.column_stack([(draws == i).sum(axis=1) for i in range(12)])
    weights.setflags(write=False)
    return weights


def interval(values):
    values = np.asarray(values)
    valid = values[np.isfinite(values)]
    undefined = len(values) - len(valid)
    tail = round(50 * (1 - BOOT["confidence"]), 10)
    return dict(ci=np.percentile(valid, [tail, 100-tail]).tolist() if len(valid) else None,
                replicates=len(values), undefined=undefined, undefined_fraction=undefined/len(values),
                unstable=undefined/len(values) > BOOT["unstable_above"])


def sign_test(values):
    positive = sum(v > 0 for v in values)
    negative = sum(v < 0 for v in values)
    n = positive + negative
    tail = sum(comb(n, j) for j in range(min(positive, negative) + 1))
    return dict(positive=positive, negative=negative, ties=len(values)-n, nonzero=n,
                p=min(1., 2*tail/2**n) if n else None)


def components(data, request="C", suffix=""):
    return [[sum(r[k+order+suffix] for r in subset(data, mode=m, request=request, ids=[i])
                 for order in "12") for k, m in product("LV", MODES)] for i in PILOT]


def decompose(cells):
    lt, ls, vt, vs = cells
    gl, gv, bs, bt = lt-ls, vt-vs, vs-ls, vt-lt
    if gl-gv != bs-bt:
        raise ArithmeticError("Interaction decomposition failed")
    return dict(zip(CELLS, cells), letter_gap=gl, value_gap=gv, speech_improvement=bs,
                text_improvement=bt, interaction=gl-gv)


def primary(data, request="C"):
    rows = components(data, request)
    nums = [decompose(row)["interaction"] for row in rows]
    totals = decompose([sum(col) for col in zip(*rows)])
    delta = totals["interaction"]
    unknown = dict(zip(CELLS, map(sum, zip(*components(data, request, "_unknown")))))
    adverse = delta-unknown["LS"]-unknown["VT"]
    favorable = delta+unknown["LT"]+unknown["VS"]
    loo = {i: delta-x for i, x in zip(PILOT, nums)}
    pairs = defaultdict(list)
    for i, x in zip(PILOT, nums):
        f = families()[i]
        pairs[tuple(sorted((f.x, f.y)))].append((i, x))
    lpo = {a+"_"+b: delta-x-y for (a, x), (b, y) in pairs.values()}
    effects = [x/4 for x in nums]
    limits = {k: [totals[k]/48, (totals[k]+unknown[k])/48] for k in CELLS}
    for key, plus, minus in (("letter_gap","LT","LS"), ("value_gap","VT","VS"),
                             ("speech_improvement","VS","LS"), ("text_improvement","VT","LT")):
        limits[key] = [(totals[key]-unknown[minus])/48, (totals[key]+unknown[plus])/48]
    return dict(n=48, trials=192, family_cells=dict(zip(PILOT, rows)), numerators=totals,
                rates={k: x/48 for k, x in totals.items()}, component_bounds=limits, family_numerators=nums,
                effects=dict(zip(PILOT, effects)), mean=delta/48, median=median(effects),
                signs=sign_test(nums), unresolved=unknown, adverse=adverse, favorable=favorable,
                bounds=[adverse/48, favorable/48], loo_numerators=loo, lpo_numerators=lpo,
                loo={k: x/44 for k, x in loo.items()}, lpo={k: x/40 for k, x in lpo.items()},
                loo_range=[min(loo.values())/44, max(loo.values())/44],
                lpo_range=[min(lpo.values())/40, max(lpo.values())/40],
                by_order={o: sum(x for i, x in zip(PILOT, nums) if families()[i].mention_order == o)/24
                          for o in "FW"})


def discrimination(pairs, resolved_only=True):
    eligible = [r for r in pairs if not resolved_only or r["A_resolved"]]
    n = len(eligible)
    counts = Counter(r["family_id"] for r in eligible)
    positives = Counter(r["family_id"] for r in eligible if r["A_success"])
    pos = sum(positives.values())
    neg = n-pos
    result = dict(n=n, positives=pos, negatives=neg, positive_families=len(positives),
                  negative_families=len(counts-positives))
    for kind in "LV":
        tp = sum(r[kind+"_pass"]*r["A_success"] for r in eligible)
        tn = sum((1-r[kind+"_pass"])*(1-r["A_success"]) for r in eligible)
        q4 = sum(int((2*r[kind+"_mean"]-2*r["A_success"])**2) for r in eligible)
        ba_num = tp*neg+tn*pos
        result[kind] = dict(tp=tp, tn=tn, fp=neg-tn, fn=pos-tp, ba_num=ba_num,
                            sensitivity=tp/pos if pos else None, specificity=tn/neg if neg else None,
                            ba=ba_num/(2*pos*neg) if pos*neg else None, q4=q4, q=q4/(4*n) if n else None)
    result["ba_den"] = 2*pos*neg
    result["advantage_num"] = result["V"]["ba_num"]-result["L"]["ba_num"]
    result["advantage"] = result["advantage_num"]/(2*pos*neg) if pos*neg else None
    result["gain_num"] = result["L"]["q4"]-result["V"]["q4"]
    result["gain"] = result["gain_num"]/(4*n) if n else None
    for name in EVENTS:
        hits = [r["family_id"] for r in eligible if r[name]]
        result[name] = dict(count=len(hits), families=len(set(hits)))
    result["q_base"] = (sum(((pos-positives[r["family_id"]])/(n-counts[r["family_id"]])
                              - r["A_success"])**2 for r in eligible)/n if len(counts) > 1 else None)
    return result


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(den, np.nan, dtype=float), where=den != 0)


def baseline_replicates(weights, sizes, successes):
    """Exclude all copies of the evaluated ID. Empty training only matters for included rows."""
    n = weights*sizes
    s = weights*successes
    total = n.sum(axis=1)
    training = total[:, None]-n
    pred = ratio(s.sum(axis=1)[:, None]-s, training)
    losses = np.where(n > 0, s*(1-pred)**2+(n-s)*pred**2, 0.)
    return ratio(losses.sum(axis=1), total)


def bootstrap_criterion(pairs, resolved_only=True):
    w = bootstrap_weights()
    rows = [r for r in pairs if not resolved_only or r["A_resolved"]]

    def sums(func):
        return np.array([sum(func(r) for r in rows if r["family_id"] == i) for i in PILOT])

    sizes, successes = sums(lambda r: 1), sums(lambda r: r["A_success"])
    n, pos = w @ sizes, w @ successes
    outcomes = {"q_base": baseline_replicates(w, sizes, successes)}
    for k in "LV":
        tp = w @ sums(lambda r: r[k+"_pass"]*r["A_success"])
        tn = w @ sums(lambda r: (1-r[k+"_pass"])*(1-r["A_success"]))
        outcomes[k+"_sensitivity"] = ratio(tp, pos)
        outcomes[k+"_specificity"] = ratio(tn, n-pos)
        outcomes[k+"_ba"] = (outcomes[k+"_sensitivity"]+outcomes[k+"_specificity"])/2
        outcomes[k+"_q"] = ratio(w @ sums(lambda r: (r[k+"_mean"]-r["A_success"])**2), n)
    outcomes["advantage"] = outcomes["V_ba"]-outcomes["L_ba"]
    outcomes["gain"] = outcomes["L_q"]-outcomes["V_q"]
    return {k: interval(v) for k, v in outcomes.items()}


def contrast(data, terms, *, bootstrap=True):
    """Each term is (sign, metric, selectors). Weight the directions within each family."""
    effects = np.zeros(12)
    low = high = 0.
    for sign, metric, selectors in terms:
        records = subset(data, **selectors)
        values = [r[metric] for r in records]
        if any(x is None for x in values):
            raise ValueError("Unavailable probe in contrast")
        effects += sign*np.asarray(values).reshape(12, -1).mean(axis=1)
        bound = sign*sum(r.get("upper",r)[metric]-r[metric] for r in records)/len(records)
        low += min(0., bound)
        high += max(0., bound)
    point = float(effects.mean())
    result = dict(estimate=point, effects=effects.tolist(), bounds=[point+low, point+high])
    if bootstrap:
        result.update(interval((bootstrap_weights()*effects).sum(axis=1)/12))
    return result


def comparisons(data, bootstrap=True):
    """Shared condition contrasts including instructions, direct controls and language."""
    out = {}
    for mode, lang, request in product(MODES, ("hi", "en"), "CD"):
        options = dict(mode=mode, lang=lang, request=request,
                       directions=DIRECTIONS if lang == "hi" else ("forward",))
        prefix = f"instruction_{lang}_{mode}_{request}_"
        fields = ["A_success", "A_target"]
        if lang == "en":
            fields += ["R_initial", "R_final", "R_full"]
        if request == "C":
            fields += ["L_mean", "V_mean", "L_pass", "V_pass"]
            if lang == "hi":
                fields += ["L4_mean"]
        terms = {}
        for field in fields:
            terms[field] = [(sign, field, dict(options, instruction=ins)) for sign, ins in ((1,"en"),(-1,"hi"))]
            out[prefix+field] = contrast(data, terms[field], bootstrap=bootstrap)
        if request == "C":
            out[prefix+"interaction"] = contrast(data, terms["L_mean"] +
                [(-s, m, opts) for s, m, opts in terms["V_mean"]], bootstrap=bootstrap)
    for mode, ins, request in product(MODES, ("en", "hi"), "CD"):
        fields = ["A_success", "A_target"]
        if request == "C":
            fields += ["L_mean", "V_mean", "L_pass", "V_pass"]
        if ins == "en":
            fields += ["R_initial", "R_final", "R_full"]
        for field in fields:
            out[f"language_{ins}_{mode}_{request}_{field}"] = contrast(data, [
                (s, field, dict(lang=l, mode=mode, instruction=ins, directions=("forward",), request=request))
                for s, l in ((1, "en"), (-1, "hi"))], bootstrap=bootstrap)
    for field in ("A_success", "A_target"):
        out["impairment_"+field] = contrast(data, [
            (s, field, dict(mode=m, request=q)) for s, m, q in
            [(1,"speech","D"), (-1,"speech","C"), (-1,"text","D"), (1,"text","C")]], bootstrap=bootstrap)
    return out


def accuracy(data, bootstrap):
    """Available rates by shared design cell, with operational and optimistic limits."""
    groups = defaultdict(list)
    for r in data.values():
        groups["_".join(r[k] for k in ("lang","instruction","mode","request"))].append(r)
    results = {}
    for key, rows in groups.items():
        cell = {}
        for metric in ("L_mean", "L_pass", "L4_mean", "V_mean", "V_pass",
                       "R_initial", "R_final", "R_full", "A_target", "A_success"):
            if rows[0][metric] is None:
                cell[metric] = None
                continue
            by_family = np.array([r[metric] for r in rows]).reshape(12,-1).mean(axis=1)
            point = float(by_family.mean())
            cell[metric] = dict(estimate=point, n=len(rows),
                                bounds=[point, sum(r["upper"][metric] for r in rows)/len(rows)])
            if bootstrap:
                cell[metric].update(family_interval(tuple(by_family)))
        results[key] = cell
    return results


@lru_cache(maxsize=256)
def family_interval(effects):
    return interval((bootstrap_weights()*effects).sum(axis=1)/12)


def analyze(rows, *, bootstrap=True):
    """Input is the verified held-out mapping from index_scores."""
    data = family_metrics(rows)
    optimistic = family_metrics(rows, optimistic=True)
    for key, row in data.items():
        row["upper"] = optimistic[key]
    main = primary(data)
    direct = primary(data, "D")
    specific = np.array(list(main["effects"].values()))-np.array(list(direct["effects"].values()))
    pairs = criterion_pairs(data)
    result = dict(primary=main, direct=direct, specificity=float(specific.mean()),
                  resolved=discrimination(pairs), all_attempts=discrimination(pairs, False),
                  target_only=discrimination(criterion_pairs(data, "A_target")),
                  accuracy=accuracy(data, bootstrap), contrasts=comparisons(data, bootstrap),
                  recovery=recovery(data), shortcuts=shortcuts(),
                  specificity_bounds=[main["bounds"][0]-direct["bounds"][1],
                                      main["bounds"][1]-direct["bounds"][0]],
                  sensitivity={}, controls={}, reversals={}, transitions={})
    if bootstrap:
        w = bootstrap_weights()
        result["intervals"] = dict(specificity=interval((w*specific).sum(axis=1)/12),
                                   resolved=bootstrap_criterion(pairs),
                                   all_attempts=bootstrap_criterion(pairs, False))
        for stats in (main, direct):
            decomposed = [decompose(v) for v in stats["family_cells"].values()]
            stats["intervals"] = {k: interval((w @ [d[k] for d in decomposed])/48)
                                  for k in decomposed[0]}
    for mode in MODES:
        result["controls"][mode] = retention(data, mode)
        if bootstrap:
            grouped = [retention(data, mode, [i]) for i in PILOT]
            result["controls"][mode]["intervals"] = {
                field: family_interval(tuple(row[field]/2 for row in grouped))
                for field in ("correction","retention","joint","joint_report")}
        for o in "FW":
            ids = [i for i in PILOT if families()[i].mention_order == o]
            result["controls"][mode+"_"+o] = retention(data, mode, ids)
        transitions = Counter((a["choice_pattern"], b["choice_pattern"]) for a, b in zip(
            subset(data, mode=mode), subset(data, mode=mode, instruction="hi")))
        result["transitions"][mode] = [(a, b, n) for (a, b), n in transitions.items()]
        for ins, measure in product(("en","hi"), "LVA"):
            result["reversals"][f"{mode}_{ins}_{measure}"] = counterfactual(data, mode, ins, measure)
    for name in ("strict_success", "semantic_success", "optimistic"):
        alt = optimistic if name == "optimistic" else family_metrics(rows, name)
        if name != "optimistic":
            high = family_metrics(rows, name, optimistic=True)
            for key, row in alt.items():
                row["upper"] = high[key]
        p = criterion_pairs(alt)
        result["sensitivity"][name] = dict(primary=primary(alt), direct=primary(alt, "D"),
            resolved=discrimination(p), all_attempts=discrimination(p, False),
            contrasts=comparisons(alt, bootstrap=False))
    return result
