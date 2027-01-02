# Language-switching analysis proposal

[Study status and budget](language-switching.md) · [Materials and condition codes](language-switching-stimuli.md)

These draft criteria record the v2.3 design review. They have not been registered or applied. B is the mean paired correctness rate for a condition, giving CHANGE and KEEP equal weight. A host or matrix language is the language of the surrounding request. All effects reported in pp are percentage-point differences.

## Revised scoring

Score both option orders together. Accept only the required single option letter after stripping whitespace.

For each option pair, use the following response classes.

| Class | Meaning |
|---|---|
| X | Consistently selected the anchor |
| Y | Consistently selected the alternative |
| AA | Selected A in both orders |
| BB | Selected B in both orders |
| Invalid | At least one malformed or capped response |

Score a complete trial with the following rule.

$$
a=
\begin{cases}
1 & \text{CHANGE and Y}\\
1 & \text{KEEP and X}\\
0 & \text{otherwise}
\end{cases}
$$

All unresolved trials remain in the denominator.

### Additional transition statistic

For a switched condition $s$ and its monolingual counterpart $m$, use the following statistic.

$$
w(s,m)=
\begin{cases}
+1 & \text{consistent wrong}\rightarrow\text{consistent correct}\\
-1 & \text{consistent correct}\rightarrow\text{consistent wrong}\\
0 & \text{otherwise}
\end{cases}
$$

Average over all paired observations, including unresolved cases as zero.

This isolates content changes without allowing greater compliance with the answer format to masquerade directly as improved content selection.

Report the full transition matrix as well.

| Baseline → switched | Correct | Wrong | Same letter | Invalid |
|---|---:|---:|---:|---:|
| Correct | | | | |
| Wrong | | | | |
| Same letter | | | | |
| Invalid | | | | |

---

## Revised estimands

For condition $c$, let $B_c$ be the mean both-order accuracy over 12 families, two languages and two operations.

Each condition has 48 observations before clustering.

### Primary estimand

### Placement interaction

$$
\boxed{
H=(B_{LC}-B_{L0})-(B_{EC}-B_{E0})
}
$$

This becomes the single primary endpoint.

The hypothesis is

$$
H>0
$$

The comparison asks whether switching the same deliberation expression is more useful after a reported preference than before that preference.

The switched early and late conditions contain exactly the same audio components and total inserted silence, presented in different orders.

### Supporting estimands

| Estimand | Definition | Interpretation |
|---|---|---|
| $U$ | $B_{LC}-B_{L0}$ | Late switch benefit |
| $E$ | $B_{EC}-B_{E0}$ | Early switch benefit |
| $A$ | $B_{AC}-B_{A0}$ | Attention switch benefit |
| $T$ | $U-A$ | Deliberation-specific advantage |
| $R$ | $B_{RC}-B_{R0}$ | Switch effect with longer pause |
| $P$ | $B_{R0}-B_{L0}$ | Monolingual pause effect |
| $Z$ | $R-U$ | Switch-by-pause interaction |
| $H_{\text{text}}$ | Complete-text placement interaction | Text comparison |

Calculate $H$ separately for CHANGE and KEEP.

$$
H=\frac{H_{\text{CHANGE}}+H_{\text{KEEP}}}{2}
$$

Also calculate operation-specific $U$.

### Content-transition interaction

Let $W(s,m)$ denote the mean of the transition statistic defined above.

$$
H_W=W(LC,L0)-W(EC,E0)
$$

A positive $H_W$ indicates a net movement toward correct content selections that is greater for late switching.

### Expectation interaction

Score each audio prefix by the paired response.

| Response | Score |
|---|---:|
| Consistent anchor | 0 |
| Consistent alternative | 1 |
| Same letter | 0.5 |
| Invalid | 0.5 |

Let $q_c$ be the mean prefix score.

$$
\boxed{
G=(q_{LC}-q_{L0})-(q_{AC}-q_{A0})
}
$$

Calculate the direct late prediction shift separately.

$$
G_L=q_{LC}-q_{L0}
$$

Include these checks in the report.

- Consistent anchor-to-alternative transitions.
- Consistent alternative-to-anchor transitions.
- Fully resolved four-condition estimates.
- First-token order-averaged margins where technically valid.

The 0.5 assignment treats unresolved predictions as uninformative. A supporting transition analysis is mandatory because different unresolved rates can still affect this measure.

---

## Transcription and recovery

Annotate these elements separately.

1. Menu option 1.
2. Menu option 2.
3. Previously stated anchor.
4. Final operation.
5. Deliberation or attention expression surface recovery.
6. Expression language.
7. Conditional phrase recovery.

A transcript counts as full semantic recovery when both offered choices, the anchor and the operation are correctly recoverable.

Capped and empty transcripts count as failures for full recovery.

### Critical improvement

Require the principal recovery sensitivity analysis to use the **same jointly recovered observations across all four primary conditions**.

For each family-language-operation observation, include it only when L0, LC, E0 and EC all have full semantic recovery.

Recalculate $H$ on this shared subset, preserving equal weight for CHANGE and KEEP.

Use the following minimum coverage.

- 12/24 jointly recovered CHANGE observations.
- 12/24 jointly recovered KEEP observations.
- Four distinct families per operation.
- Representation from both matrix languages.

An effect remaining positive in this subset is useful evidence against a straightforward transcription explanation.

However, conditioning on recovery can introduce selection bias. The matched subset remains a sensitivity analysis. It cannot establish what information the model recovered during the choice task.

Report WER and CER separately, including language-specific scores and mixed-language normalization rules.

---

## Uncertainty estimation

For each scenario family $f$, calculate its primary contribution.

$$
h_f=
\frac14
\sum_{\ell,o}
\left[
a_{LC,f\ell o}-a_{L0,f\ell o}
-a_{EC,f\ell o}+a_{E0,f\ell o}
\right]
$$

Average across families.

$$
H=\frac1{12}\sum_{f=1}^{12}h_f
$$

Report the following uncertainty checks.

- 10,000 paired family bootstrap replicates.
- Seed 20270118.
- A 95% percentile interval.
- Complete preservation of all observations within resampled families.
- Twelve leave-one-family-out estimates.
- Counts of positive, zero and negative family effects.

Do not bootstrap individual answer orders, languages or audio files independently.

The bootstrap interval is descriptive given the small number of families. Do not require its exclusion of zero for a pilot continuation decision.

Do not report a confirmatory discovery claim based on this pilot.

---

## Revised go/no-go criteria

Evaluate the four proposed gates in order.

All comparisons use unrounded quantities.

## Gate A — Measurement validity

Apply these checks to L0, LC, E0 and EC separately.

| Criterion | Threshold | Equivalent count |
|---|---:|---:|
| Invalid paired responses | ≤10% | ≤4/48 |
| Same-letter responses | ≤35% | ≤16/48 |
| Anchor recovery | ≥75% | ≥36/48 |
| Operation recovery | ≥75% | ≥36/48 |
| Full semantic recovery | ≥60% | ≥29/48 |

Apply these additional requirements.

- L0 and E0 overall accuracy between 35% and 90%, inclusive.
- Each L0 and E0 operation accuracy at least 25%.
- Each matrix language's baseline accuracy between 25% and 95%.
- No unresolved stimulus-integrity failures.

For A0 and AC, apply the same response and recovery quality requirements before interpreting the attention contrast.

For R0 and RC, apply the response-quality requirements.

For text, apply response-quality requirements across the four conditions. Permit text ceiling performance, but classify the text interaction as ceiling-limited where appropriate.

**Failure of primary audio validity prevents a speech continuation verdict.**

---

## Gate B — Primary placement effect

### Beneficial direction

All criteria below must hold.

| Criterion | Threshold |
|---|---:|
| Placement interaction $H$ | ≥10 pp |
| Late improvement $U$ | ≥10 pp |
| Late CHANGE improvement | ≥10 pp |
| Late KEEP improvement | ≥−5 pp |
| Content-transition interaction $H_W$ | >0 |
| Positive family effects | ≥5/12 |
| Positive versus negative families | Positive > negative |
| Minimum leave-one-family-out $H$ | >0 |
| Host-language placement effects | Both >0 |
| Varied-wording placement effect | >0 |
| Direct-wording placement effect | ≥0 |
| Jointly recovered placement effect | >0 with required coverage |

Require at least two distinct families showing consistent wrong-to-correct changes on late CHANGE trials.

The separate $U$ requirement prevents a large interaction driven entirely by deterioration in EC.

### Harmful direction

Use the mirrored placement and late-effect requirements

- $H\le-10$ pp.
- $U\le-10$ pp.
- Late CHANGE effect at most −10 pp.
- $H_W<0$.
- At least five negative families.
- More negative than positive families.
- Every leave-one-out estimate negative.
- Both matrix-language interactions negative.
- Negative varied-wording interaction.
- Nonpositive direct-wording interaction.
- Negative jointly recovered interaction with adequate coverage.
- At least two families showing consistent correct-to-wrong changes on late CHANGE trials.

A harmful result can justify confirmation of placement-dependent interference, without a repair-benefit claim.

---

## Gate C — Specificity and pause sensitivity

For a beneficial result, apply these thresholds.

| Criterion | Threshold |
|---|---:|
| Deliberation over attention advantage $T$ | ≥5 pp |
| Long-pause switch effect $R$ | >0 |
| Monolingual pause benefit $P$ | $P<U$ |
| Clean-text placement interaction | ≥−10 pp when interpretable |
| Both deliberation templates | Positive primary interaction in each |

For a harmful result, reverse the directional inequalities where applicable.

A failure of the attention or pause comparison does not erase the observed placement effect. It changes the interpretation and prevents calling it a specific deliberation-related benefit.

Record the complete pause interaction $Z$, even when it does not affect the verdict.

---

## Gate D — Anticipatory expectation

Check each threshold.

| Criterion | Threshold |
|---|---:|
| Prefix expectation interaction $G$ | ≥10 pp |
| Deliberation prediction shift $G_L$ | ≥5 pp |
| Each prefix condition unresolved | ≤40%, at most 9/24 |
| Fully resolved four-condition observations | ≥12/24 |
| Complete-case expectation interaction | >0 |
| Net consistent anchor-to-alternative movement for LC versus L0 | >0 |
| Matrix-language interactions | Both ≥0 |
| Positive family effects | ≥4/12 |
| Minimum leave-one-family-out $G$ | >0 |
| First-token margin interaction | >0 if eligible |

Additionally, require at least two distinct families in which a consistent LC-versus-L0 prediction change toward the alternative co-occurs with a late CHANGE correction in the same family-language block.

This last condition addresses part of the original counterexample, where expectation and final accuracy could arise in wholly different examples.

It remains descriptive evidence of co-occurrence. It does not establish mediation.

## Proposed decision order

Apply decisions in the following order.

| Outcome | Required evidence | Action |
|---|---|---|
| **INVALID** | Stimulus integrity failure or Gate A failure | Revise measurement or use text fallback |
| **GO — EXPECTATION AND BENEFIT** | A, beneficial B, C and D pass | Confirm on fresh families |
| **GO — PLACEMENT BENEFIT** | A, beneficial B and C pass, D fails or is unavailable | Confirm the placement effect with a narrower claim |
| **GO — INTERFERENCE** | A, harmful B and mirrored C pass | Confirm placement-dependent interference |
| **REVISE — GENERIC ATTENTION OR PAUSE** | B passes, C fails | Redesign acoustic or attention controls |
| **REVISE — EXPECTATION ONLY** | D passes, B fails | Investigate prediction bias separately |
| **REVISE — DIRECTIONAL** | Pooled B fails, one host interaction has magnitude ≥20 pp | Treat as an exploratory language-specific observation |
| **NO-GO** | Valid measurement with no qualifying effect or diagnostic pattern | Drop the extension in its current form |

For a failed speech qualification, evaluate the already allocated 384 complete text calls.

A text-only result can justify a separate text study when the complete-text placement interaction is at least 12.5 percentage points in magnitude, the late effect has matching direction and magnitude at least 10 points, and family robustness is satisfied.

Do not redirect unused speech calls into additional experiments after observing the outcome.

The 1,632 figure is the full qualifying pilot budget. A failed qualification can end the study below that ceiling.
