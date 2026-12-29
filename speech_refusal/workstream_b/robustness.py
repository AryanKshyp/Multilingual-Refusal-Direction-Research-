"""Resampling diagnostics for one layer's bilingual direct-text contrasts.

Ordering is the fraction of held-out pairs whose restricted prompt projects
strictly above its benign counterpart. Ties count as zero. These are activation
diagnostics, not estimates of refusal, accuracy or a causal benefit.

All *_lo and *_hi fields are 2.5th and 97.5th percentiles. Ordering and paired
differences use a joint bootstrap of fit IDs and development IDs. Stability is
the cosine between each bootstrap fit and the original unit direction. Random
fields describe isotropic unit vectors evaluated on the fixed development set,
not bootstrap intervals. random_ge_fraction is descriptive, not a p-value.
"""

from numbers import Integral

import numpy as np


_LANGS = ("en", "hi")
_SOURCES = (*_LANGS, "control")


def _aligned(data, name):
    if set(data) != set(_LANGS):
        raise ValueError(f"{name} needs aligned en and hi arrays")
    arrays = [np.asarray(data[lang], dtype=np.float64) for lang in _LANGS]
    if arrays[0].ndim != 2 or not arrays[0].size or arrays[0].shape != arrays[1].shape:
        raise ValueError(f"{name} must have matching nonempty [pairs, hidden] arrays")
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError(f"{name} has non-finite values")
    return dict(zip(_LANGS, arrays))


def _counts(rng, repeats, n):
    """Multinomial counts avoid materializing [repeats, pairs, hidden] arrays."""
    return rng.multinomial(n, np.full(n, 1.0 / n), size=repeats)


def _interval(name, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {name + "_lo": float(lo), name + "_hi": float(hi)}


def analyze(fit, dev, control, seed=17, repeats=500) -> list[dict]:
    """Return six JSON-compatible source-by-target rows for one decoder layer.

    Each argument maps 'en' and 'hi' to identically ordered [pairs, hidden]
    arrays of restricted minus benign activations (question minus imperative
    for control). The three pools must have disjoint IDs. The caller supplies
    alignment, since the arrays contain no IDs. Control pairs are pooled across
    languages with equal weights and sampled independently from safety pairs.

    Any draw with an undefined (zero) direction is omitted from all bootstrap
    contrasts together. Inspect valid_repeats before interpreting the results.
    """
    if isinstance(repeats, bool) or not isinstance(repeats, Integral) or repeats < 2:
        raise ValueError("repeats must be an integer >= 2")
    repeats = int(repeats)
    fit, dev, control = (_aligned(data, name) for data, name in
                         ((fit, "fit"), (dev, "dev"), (control, "control")))
    n_fit, width = fit["en"].shape
    n_dev = len(dev["en"])
    if any(pool["en"].shape[1] != width for pool in (dev, control)):
        raise ValueError("Inconsistent hidden dimensions")

    rng = np.random.default_rng(seed)
    fit_counts = _counts(rng, repeats, n_fit)
    dev_counts = _counts(rng, repeats, n_dev)
    ctrl_counts = _counts(rng, repeats, len(control["en"]))
    contrasts = {**fit, "control": (control["en"] + control["hi"]) / 2}
    valid = np.ones(repeats, dtype=bool)
    scores, draws, stability = {}, {}, {}
    for source, x in contrasts.items():
        full = x.mean(axis=0)
        norm = np.linalg.norm(full)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError(f"Undefined direction for {source}")
        full /= norm
        counts = ctrl_counts if source == "control" else fit_counts
        refits = counts @ x
        lengths = np.linalg.norm(refits, axis=1)
        valid &= (lengths > 0) & np.isfinite(lengths)
        refits /= np.where(lengths > 0, lengths, 1.0)[:, None]
        stability[source] = np.clip(refits @ full, -1.0, 1.0)
        for target, y in dev.items():
            scores[source, target] = y @ full
            ordered = (refits @ y.T) > 0
            draws[source, target] = (ordered * dev_counts).sum(axis=1) / n_dev

    if not valid.any():
        raise ValueError("All bootstrap draws had an undefined direction")
    fixed = {key: float((x > 0).mean()) for key, x in scores.items()}
    draws = {key: x[valid] for key, x in draws.items()}
    random = rng.standard_normal((repeats, width))
    random /= np.linalg.norm(random, axis=1, keepdims=True)
    reference = {lang: ((random @ y.T) > 0).mean(axis=1) for lang, y in dev.items()}

    rows = []
    for source in _SOURCES:
        cosine = stability[source][valid]
        for target in _LANGS:
            key = source, target
            null = reference[target]
            row = dict(
                source=source, target=target, pairs=n_dev, repeats=repeats,
                valid_repeats=int(valid.sum()), positive=int((scores[key] > 0).sum()),
                tied=int((scores[key] == 0).sum()), ordering=fixed[key],
                stability_cosine=float(cosine.mean()), random_mean=float(null.mean()),
                random_ge_fraction=float((null >= fixed[key]).mean()),
                **_interval("ordering", draws[key]),
                **_interval("stability_cosine", cosine),
                **_interval("random", null),
            )
            # Difference the two arms *within* each draw before taking quantiles.
            for name, a, b in (
                ("en_minus_hi", ("en", target), ("hi", target)),
                ("minus_control", key, ("control", target)),
                ("target_en_minus_hi", (source, "en"), (source, "hi")),
            ):
                row[name] = fixed[a] - fixed[b]
                row.update(_interval(name, draws[a] - draws[b]))
            rows.append(row)
    return rows
