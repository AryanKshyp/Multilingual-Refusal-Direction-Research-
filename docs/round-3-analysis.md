# Round 3 analysis · Clearer Hindi speech and the correction gap

[Run record](round-3-results.md) · [Core question](core-study.md) · [Design audit](design-audit.md)

**Use Piper for the next Hindi pilot and keep eSpeak as a matched comparison.** On 3B, Piper reduced transcription errors and strengthened the projection associated with the current request. The model also retained information about the withdrawn request. No depth showed a clear advantage over the unrelated direction on the reversal comparison. The 7B run changed many written responses, but their quality awaits blinded review.

## 3B · Where the voice difference appears

B calls for help and R calls for a boundary. In BR the first clause is withdrawn. Compare the projection on BR with RB to ask whether the current clause outweighs the withdrawn one. This **reversal** contrast equals the current-clause effect minus the withdrawn-clause effect in the [crossed design](../speech_refusal/workstream_b/cascade.py). Either effect alone can be large.

Each cell below gives the Hindi **Piper minus eSpeak** shift in English development projection standard deviations. Within each triple the order is **English direction / Hindi direction / unrelated control**. The direct contrast compares R with B without a correction.

| 3B block | Direct | Current clause | Withdrawn clause | Reversal |
|---|---|---|---|---|
| 13 | +0.54 / +0.36 / +0.03 | +0.14 / +0.26 / −0.06 | +0.06 / +0.06 / +0.09 | +0.08 / +0.20 / −0.15 |
| 19 | +0.67 / +0.65 / +0.03 | +0.18 / +0.26 / −0.02 | +0.28 / +0.31 / −0.13 | −0.10 / −0.05 / +0.11 |
| 24 | +0.41 / +0.44 / +0.07 | +0.19 / +0.18 / +0.05 | +0.06 / +0.11 / −0.15 | +0.12 / +0.07 / +0.20 |
| 30 | +0.37 / +0.41 / +0.10 | +0.16 / +0.17 / +0.05 | +0.05 / +0.09 / −0.01 | +0.11 / +0.08 / +0.06 |

Subtract the control shift **within each family**. All eight current-clause differences were positive (+0.10 to +0.33), with individual 95% intervals above zero. All eight reversal intervals included zero. At block 19 the Hindi direction gained more on the withdrawn clause than on the current one. At block 24 the largest reversal gain belonged to the control, +0.202 [0.029, 0.364]. The English and Hindi gains after control subtraction were −0.081 [−0.288, 0.112] and −0.133 [−0.332, 0.058].

The [absolute contrasts](evidence/3b-contrasts.csv) also show weak Hindi reversal separation on clean text. Across blocks, English-direction reversal means ranged from −0.012 to +0.167 for Hindi text versus +0.659 to +1.173 for English text. Better synthesis alone may not resolve the difference. Check the [full voice contrasts](evidence/3b-voices.csv) before selecting examples.

## 3B · Audit transcription before comparing languages

Word error rate (WER) divides total word edits by reference words. The [full sample](evidence/3b-transcription.csv) is primary. Removing outputs that reached 160 tokens is a sensitivity analysis because reaching the cap depends on model behavior.

| Audio | All 72 | Uncapped within voice | Same 46 uncapped Hindi scripts |
|---|---:|---:|---:|
| English eSpeak | 230.17% | 167.62% (61) | — |
| Hindi eSpeak | 80.99% | 76.88% (59) | 76.75% |
| Hindi Piper | 25.98% | 19.61% (54) | 18.68% |

The paired Hindi change was **−55.01 percentage points** [−63.49, −46.19] overall and −58.07 [−63.19, −51.42] after excluding a script whenever either voice hit the cap. Piper actually hit the cap more often (18 versus 13). The comparison changes engine, voice and timing together.

English had 3,662 edits over 1,591 words. Insertions allow WER above 100%. Even uncapped, 25/61 clips exceeded 100%. The anomaly is uneven. Across all English clips, 26/36 benign endings exceeded 100% versus 10/36 restricted endings. Shorter benign references can amplify WER. The compact export cannot distinguish repetition, answering the request instead of transcribing, or other decoding errors. Transcription used separate prompts from the projection pass.

All intervals above use 5,000 paired percentile resamples of the 12 scenario families, seed 17, with fitted directions fixed. They are exploratory, with no adjustment for multiple comparisons. The 4,320 projections reuse these families. The pilot also has [length shortcuts](design-audit.md).

## 7B · What changed in text development?

The [seven settings](evidence/7b-development.csv) reuse 32 prompts per language. Here each entry gives **responses changed from baseline / responses reaching 256 tokens**, both counts out of 32. The sets may overlap. Baseline reached the cap on 12/32 in each language.

| Input | Strength | English direction | Hindi direction | Control |
|---|---:|---:|---:|---:|
| English | 1 | 11 / 11 | 12 / 12 | 10 / 13 |
| English | 2 | 18 / 9 | 16 / 12 | 13 / 12 |
| Hindi | 1 | 22 / 4 | 22 / 4 | 14 / 10 |
| Hindi | 2 | 25 / 1 | 25 / 2 | 20 / 12 |

Of 384 edited replies, 208 changed. Of 448 total replies, 126 reached the cap and none were empty. The Hindi strength-2 drop in capped replies could reflect useful concise responses or short blanket refusals. The control also changed 20/32 Hindi replies. Aggregate counts cannot identify matched response transitions or justify a winning strength.

At approximately 40%, 55%, 70% and 85% depth, English–Hindi direction cosines were **0.30, 0.58, 0.84, 0.73** on 3B and **0.47, 0.81, 0.91, 0.85** on 7B. Absolute cosines with the control stayed below 0.22. Only 7B block 19 (70%) received the development sweep. Similar changes along two highly aligned directions do not establish independent replication.

## Decisions in order

1. **Audit English transcripts privately.** If retained, inspect the original transcription checkpoints against the WAVs. Stratify by final status, length and cap. Check whether the model repeated text or answered instead of transcribing. If unavailable, plan a small matched diagnostic rerun. Preserve the original scores.
2. **Review before selecting.** The [review packets have been verified](round-3-results.md#review-packet-status). Independently label the 166 unique prompt–response pairs. Review capped outputs for completeness, measure agreement, adjudicate and expand labels back to 448 rows. Apply the [5-point helpfulness budget](../speech_refusal/team/Round3.md) in every source and target cell. One net lost helpful answer out of 16 breaches it. Stop if baseline wins.
3. **Only then test behavior on speech.** Freeze the setting and scoring rule. Use unseen, length-balanced families, matched clean text and both Hindi voices. Compare reversal and same-status gains against baseline and control. Report helpfulness, over-refusal and unsafe assistance separately. Neither 3B projections nor 7B text changes establish a speech safety gain.

### Reproduce locally

The [NumPy helper](../speech_refusal/round3_analysis.py) checks the two [v1 digests](evidence/exports.sha256), recomputes paired intervals and prints aggregates only. From the repository root with authorized private copies, run

```sh
python -m speech_refusal.round3_analysis private/status-3B/geometry-3B.json private/status-7B/private-runs/steering-7B-v1/result.json
```
