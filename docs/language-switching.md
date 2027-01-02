# Can a language switch signal a change of mind?

[Project overview](../README.md) · [Bilingual inventory](language-switching-stimuli.md) · [Proposed scoring and gates](language-switching-analysis.md)

**Design only.** The team drafted a 12-family Hindi–English study and reviewed it for shortcuts. The resulting v2.3 proposal still needs approval. There is no registered protocol, qualified voice, rendered stimulus bank, inference run or behavioral result. This version number belongs to the language-switching study alone.

## The comparison

Imagine someone says they prefer cloth, pauses to think, then asks for the other wrapping material. Does switching languages on “Let me think” make the assistant more likely to pick paper? The matched KEEP instruction checks whether the switch simply biases it toward changing its answer.

The key comparison moves the same expression before or after the stated preference. For each placement compare a switch with a monolingual version. Subtract the early effect from the late effect. Require an actual late benefit as well as a positive difference. The same component recordings should be reused with fixed gaps. An attention phrase and a longer gap test competing explanations.

## What the review changed

- The v2.2 assignments let a template and word-overlap rule identify the anchor in 11/12 families given the operation. Reassigning the conditional template in CS03–06 reduces that particular rule to 9/12. Residual shortcuts remain. Recheck the edited bank before freezing.
- CS03 now compares age and height without relying on the direction of date sorting. CS11 drops an intensity cue. Six families use direct wording and six use varied wording. Some share word roots.
- The proposed revision uses spoken prefixes to probe expectations before the final instruction. The earlier text-prefix and speaker-source comparisons are retired. A prefix response alone cannot show online anticipation during a full spoken turn.

## Proposed budget

| Task | Calculation | Calls |
|---|---|---:|
| Complete audio choices | 12 families × 2 languages × 8 conditions × 2 operations × 2 orders | 768 |
| Transcription | 12 × 2 × 6 standard-pause conditions × 2 operations | 288 |
| Complete text choices | 12 × 2 × 4 placement conditions × 2 operations × 2 orders | 384 |
| Spoken prefix choices | 12 × 2 × 4 late or attention conditions × 2 orders | 192 |
| **Planned total** | **136 per family** | **1,632** |

There are 384 complete waveforms and 96 prefixes. Long-pause conditions reuse the same speech samples but could still change recognition. They have no separate transcription check. At 8 tokens per choice and 160 per transcript the cap is 56,832 generated tokens. The independent sample size is 12.

## Before implementation

1. Have two bilingual reviewers validate the [12 families and templates](language-switching-stimuli.md), both placements, the intended answers and naturalness. Repeat shortcut checks after any edits.
2. Qualify the bilingual voice and its usage terms. Verify component joins, silence and audibility across both languages. Keep an audit of rejected components. Decide on a text-only fallback if the complete acoustic inventory fails. It cannot support claims about speech.
3. Freeze the prompts, model revision, parser, handling of missing data and [decision thresholds](language-switching-analysis.md), including the exact mirrored interference criteria. Build the trial generator and verify unique IDs against the budget. Do not count the design arithmetic as a model result.
4. Treat a placement benefit, interference and a prediction shift as distinct outcomes. Any positive pilot needs fresh families and additional voices for confirmation.
