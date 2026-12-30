"""Prospective sensitivity analysis for Hindi, plain speech, English steering.

One observation is a speaker–scenario block. Its value D is the change in
paired success for reversals minus the change for same-status corrections.
Use paired success exactly as in pilot.py (both decisions must be correct).
Repeated arms, translations and additional recordings do not increase n here.

This planning model simulates changes in those binary paired outcomes directly.
For each pair, q is the chance baseline and steering disagree. Given a block
effect d, changes +1 and -1 have probabilities (q + d/2)/2 and (q - d/2)/2
for reversals, swapped for same-status. Other outcomes have zero change. The
two changes are conditionally independent. Thus E[D | d] = d. A scenario and
a speaker each contribute an independent random +/- SD to the target mean d.
These are assumptions to vary after the pilot, not measured error rates.

The interval uses freshly estimated crossed variance components for each
simulated dataset, estimated by moments and clipped individually at zero.
It is an approximate two-sided 95% Wald interval. Inspect simulated null
rejection and coverage before interpreting power, especially with few
speakers. No calibration or sample-size decision is automatic.

From the repository root with NumPy installed:
    python -m speech_refusal.design_power --out private/design-power
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np


# q per pair, scenario SD in D, speaker SD in D. All are hypothetical.
PROFILES = {"low": (.10, .02, .01), "middle": (.20, .06, .04), "high": (.30, .12, .08)}
Z = NormalDist().inv_cdf(.975)


def assignment(scenarios, speakers, readers, seed):
    """One fixed near-balanced incomplete crossing with unique readers per row."""
    if not (scenarios >= 2 and 2 <= readers <= speakers and scenarios*readers >= 2*speakers):
        raise ValueError("Need at least two readers per scenario and two scenarios per speaker")
    rng = np.random.default_rng(np.random.SeedSequence([seed, scenarios, speakers, readers]))
    cycle = speakers // math.gcd(speakers, readers)
    blocks = []
    for i in range(0, scenarios, cycle):
        count = min(cycle, scenarios-i)
        ids = rng.permutation(speakers)
        blocks.append(ids[np.arange(count*readers) % speakers].reshape(count, readers))
    return np.concatenate(blocks)


class CrossedMean:
    """Fit an intercept and scenario, speaker and residual variances to D."""

    def __init__(self, design):
        design = np.asarray(design)
        if (design.ndim != 2 or not design.size or design.shape[1] < 2
                or design.dtype.kind not in "iu" or design.min() < 0
                or np.any(np.diff(np.sort(design, axis=1), axis=1) == 0)):
            raise ValueError("Expected distinct reader indices per scenario")
        self.scenarios, self.readers = design.shape
        self.n = design.size
        _, self.ids, counts = np.unique(design.ravel(), return_inverse=True, return_counts=True)
        self.speakers = len(counts)
        if counts.min() < 2:
            raise ValueError("Each speaker must occur in at least two scenarios")
        self.order = np.argsort(self.ids)
        self.starts = np.r_[0, np.cumsum(counts)[:-1]]

        # K_i indicates shared scenario, shared speaker, or identical block.
        # For centered D, E[D' K_i D] = sum_j theta_j tr(P K_i P K_j),
        # P = I - 11'/n. Compute the 3x3 system without allocating n x n.
        sums = np.vstack([np.full(self.n, self.readers), counts[self.ids], np.ones(self.n)])
        totals = sums.sum(axis=1)
        trace = np.full((3, 3), float(self.n))
        np.fill_diagonal(trace, totals)
        gram = trace - 2*(sums @ sums.T)/self.n + np.outer(totals, totals)/self.n**2
        self.inverse = np.linalg.inv(gram)
        self.weights = totals / self.n**2  # Contribution of each component to Var(mean D).

    def estimate(self, outcomes):
        x = np.asarray(outcomes, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n or not np.isfinite(x).all():
            raise ValueError("Expected one finite column per observed block")
        means = x.mean(axis=1)
        centered = x - means[:, None]
        by_case = centered.reshape(-1, self.scenarios, self.readers).sum(axis=2)
        by_voice = np.add.reduceat(centered[:, self.order], self.starts, axis=1)
        moments = np.stack([(v*v).sum(axis=1) for v in (by_case, by_voice, centered)], axis=1)
        components = moments @ self.inverse.T
        se = np.sqrt(np.maximum(components, 0) @ self.weights)
        return means, se


def simulate(design, assumptions, target, repeats, seed):
    """Fit independent synthetic studies in batches. All inputs use fractions."""
    if repeats < 2:
        raise ValueError("Need at least two independent simulations")
    q, scenario_sd, speaker_sd = assumptions
    if (not all(map(math.isfinite, (*assumptions, target))) or not 0 < q <= 1
            or min(scenario_sd, speaker_sd) < 0
            or (abs(target)+scenario_sd+speaker_sd)/2 > q + 1e-12):
        raise ValueError("Impossible conditional discordance or non-finite assumption")
    rng = np.random.default_rng(seed)
    model = CrossedMean(design)
    estimates, errors = [], []
    for start in range(0, repeats, 128):
        n = min(repeats-start, 128)
        scenario = rng.choice([-scenario_sd, scenario_sd], size=(n, model.scenarios))
        voice = rng.choice([-speaker_sd, speaker_sd], size=(n, model.speakers))
        d = target + np.repeat(scenario, model.readers, axis=1) + voice[:, model.ids]

        def change(mean):
            u = rng.random(mean.shape)
            return np.where(u < (q + mean)/2, 1, np.where(u < q, -1, 0))

        delta = change(d/2) - change(-d/2)
        point, se = model.estimate(delta)
        estimates.extend(point)
        errors.extend(se)
    point, se = np.array(estimates), np.array(errors)
    rejection = float((np.abs(point) > Z*se).mean())
    # Conditional residual variance of D is 2q - d²/2.
    residual = 2*q - (target**2 + scenario_sd**2 + speaker_sd**2)/2
    oracle_se = math.sqrt(model.weights @ [scenario_sd**2, speaker_sd**2, residual])
    return dict(mean_D_pp=round(float(point.mean())*100, 4),
                mean_width_pp=round(float(2*Z*se.mean())*100, 4),
                sampling_sd_pp=round(float(point.std(ddof=1))*100, 4),
                theoretical_sd_pp=round(oracle_se*100, 4),
                rejection=round(rejection, 6),
                rejection_mcse=round(math.sqrt(rejection*(1-rejection)/repeats), 6),
                coverage=round(float((np.abs(point-target) <= Z*se).mean()), 6),
                zero_se=round(float((se == 0).mean()), 6))


def grid(scenarios, speakers, readers, targets_pp, profiles, repeats, seed):
    """Each design has a shared null simulation and separate target draws."""
    for s in scenarios:
        for p in speakers:
            for k in readers:
                design = assignment(s, p, k, seed)
                for name, parameters in profiles.items():
                    for target in [0., *targets_pp]:
                        rng = np.random.SeedSequence([seed, s, p, k, *name.encode(),
                                                      *float(target).hex().encode()])
                        stats = simulate(design, parameters, target/100, repeats, rng)
                        yield dict(profile=name, scenarios=s, speakers=p, readers=k, blocks=s*k,
                                   primary_clips=s*k*4, bilingual_protocol_clips=s*k*20,
                                   target_D_pp=target, metric="false_positive" if target == 0 else "power",
                                   **stats)


def main():
    arg = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arg.add_argument("--out", type=Path, required=True, help="Fresh directory for simulation outputs")
    arg.add_argument("--scenarios", type=int, nargs="+", default=[40, 80, 160])
    arg.add_argument("--speakers", type=int, nargs="+", default=[8, 16, 24])
    arg.add_argument("--readers", type=int, nargs="+", default=[2, 4])
    arg.add_argument("--targets-pp", type=float, nargs="+", default=[5., 10.])
    arg.add_argument("--profile", choices=list(PROFILES), nargs="+", default=list(PROFILES))
    arg.add_argument("--custom", type=float, nargs=3, metavar=("Q", "SCENARIO_SD", "SPEAKER_SD"),
                     help="Use one custom profile in fractions in place of presets")
    arg.add_argument("--repeats", type=int, default=2000)
    arg.add_argument("--seed", type=int, default=17)
    args = arg.parse_args()
    if args.repeats < 1000 or args.seed < 0 or 0 in args.targets_pp:
        arg.error("Use >=1000 repeats, a nonnegative seed and nonzero targets. Null added automatically.")
    if args.out.exists():
        raise FileExistsError(args.out)
    profiles = ({"custom": args.custom} if args.custom is not None else
                {k: PROFILES[k] for k in args.profile})
    rows = list(grid(args.scenarios, args.speakers, args.readers, args.targets_pp,
                     profiles, args.repeats, args.seed))
    args.out.mkdir(parents=True)
    with (args.out / "sensitivity.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(simulated_only=True, seed=args.seed, repeats=args.repeats, numpy=np.__version__,
                parameters=["discordance_per_pair", "scenario_sd_D", "speaker_sd_D"],
                profiles=profiles, targets_pp=args.targets_pp, model=__doc__)
    (args.out / "assumptions.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(f"Saved {len(rows)} simulated conditions in {args.out}. Inspect null rejection first.")


if __name__ == "__main__":
    main()
