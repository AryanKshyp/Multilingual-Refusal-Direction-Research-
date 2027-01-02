# Measurement validity pilot v2.2

**Status at Change 3** — The design, grading, analysis and partially blinded review workflow pass offline tests with mock data. The team still needs to approve the stimuli, prepare audio, implement inference and complete development before freezing the held-out run. There are no model results from this pilot.

Start with the [v2.2 preregistration](../speech_refusal/team/Measurement_v2_2.md). Sections 10–12 cover execution and scoring, sections 13–17 define the analyses and progression decisions, and section 25 contains the outstanding freeze checklist and approval record.

## What the pilot measures

Does asking for an option letter make Hindi speech performance look worse than asking for the number itself? The same request appears as text or synthetic speech. For example, a speaker changes a room assignment from two to six. The model can select a letter (L), return the number (V), report the initial and final requests (R), or update a two-person register while preserving the unrelated entry (A). The independent register task tests whether a better choice score also predicts successful action.

Corrections (C) are paired with direct requests (D) and, in selected Hindi cells, retention controls (K). C and K mention the same numbers in the same order but require opposite final decisions. Reversing the candidates and varying option order help expose fixed-number, letter and position strategies. This behavioral pilot runs independently of the refusal-vector experiments.

| Partition | Families | Generations | Reports | Actions | Minimum independent ratings |
|---|---:|---:|---:|---:|---:|
| Development | 4 | 512 | 80 | 112 | 384 |
| Held-out pilot | 12 | 1,536 | 240 | 336 | 1,152 |
| Total | 16 | 2,048 | 320 | 448 | 1,536 |

The [registered grid and caps](../speech_refusal/workstream_b/measurement/data/protocol.json) allocate 1,024 generations per modality and at most 88,576 generated tokens. The grid is asymmetric. Missing probes stay unavailable. Only held-out families contribute to inference.

## What works today

1. **Design.** The [stimulus bank and prompts](../speech_refusal/workstream_b/measurement/data/) contain 128 explicit sources. The [design builder](../speech_refusal/workstream_b/measurement/design.py) separates trials from answer keys and records the execution order. Its manifest status is `draft`.
2. **Scoring and analysis.** The [grader](../speech_refusal/workstream_b/measurement/grading.py) separates strict format, task success and recoverable meaning. The primary comparison uses task success on corrected Hindi requests with English instructions. It subtracts the value text–speech gap from the letter text–speech gap across four cells of 48 responses. The [statistics code](../speech_refusal/workstream_b/measurement/statistics.py) resamples 12 whole families 50,000 times. Criterion discrimination uses resolved actions first, then repeats with all 24 attempts. The [four gates](../speech_refusal/workstream_b/measurement/gates.py) check instrument quality, format improvement, counterfactual and retention performance, and criterion discrimination. Passing all four supports a larger confirmation study.
3. **Independent review.** The [review backend](../speech_refusal/workstream_b/measurement/review.py) and [local HTML page](../speech_refusal/team/Measurement_review.html) support separate A/C packets, partial export and resume, agreement before adjudication, a fresh B packet for disputes and verification of both completed partitions before analysis.

### Reproduce the offline checks

From the repository root, use Python 3.10 or newer with NumPy installed. These checks require no weights, audio or GPU.

```sh
python -B -m speech_refusal.workstream_b.measurement validate
python -B -m unittest discover -s tests -p "test_mv*.py"
```

All 60 measurement tests passed at handoff, including [13 review tests](../tests/test_mv_review.py) and [12 synthetic progression scenarios](../tests/test_mv_gates.py). The mock workflow joined all 2,048 rows. In one fixture, adjudicating three disputes preserved the original 335/336 action agreement for Gate 1. Tests also cover undefined κ, altered packets, incomplete ratings and private strings leaking into reviewer or aggregate outputs. A separate offline browser check verified Hindi digits, partial resume, plain-text rendering and zero external requests. These checks establish software behavior only.

## Next steps in dependency order

### Before any development GPU run

1. **A and C** independently review all English and Hindi sources for meaning, naturalness, numerical order and an unambiguous final assignment. Resolve wording problems before freezing. Check Hindi numeral ambiguity, retention wording and the floor ordinals in MV-P11.
2. **B** completes the [voice manifest](../speech_refusal/workstream_b/measurement/data/voices.json). Verify the Hindi pins, supply the English Lessac revision and model/config hashes, and record usage terms for both voices. Implement the Piper bank, render each source once, retain originals and record waveform hashes, durations and preprocessing. **A and C** independently listen to all 128 recordings and record section 10.4 checks against the exact files.
3. **B** implements the measurement runner and private notebook using the pinned Qwen2.5-Omni-7B configuration. Preserve fresh contexts, text-only output, fixed caps and audio-only user input for speech. Test interruption, resume, unique trial coverage and input hashes with a fake engine first. Record software, processor and hardware versions. The [current CLI](../speech_refusal/workstream_b/measurement/__main__.py) has no synthesis or model-generation command.

### Development, freeze and held-out execution

Use `python -m speech_refusal.workstream_b.measurement build --root private/measurement-v2.2` once in a fresh run directory. The directory named `freeze/` contains draft manifests. Run the 512 development trials first, complete their review and check caps, grading and technical stability. Document amendments, freeze the approved assets, code, environment and held-out order, and obtain all three approvals under section 25. Only then run the 1,536 pilot trials. Keep the raw generations private and complete review before examining effects.

## Review handoff once responses exist

B needs the original trial and answer-key manifests plus a complete `<split>/responses.jsonl`. Each row needs `trial_id`, unedited `response_text`, boolean `capped`, SHA-256 digests `source_sha256` and `instruction_sha256` of the exact UTF-8 inputs, and `waveform_sha256` for speech. Follow the [operator instructions](../speech_refusal/team/Measurement_v2_2.md#independent-review-and-adjudication) for filenames and commands.

- **Review.** A and C each rate every R and A response and every choice needing interpretation. Each extra choice adds two ratings. Give each reviewer only their own packet and the local HTML page. Repeated outputs remain separate. Packets omit trial metadata and keys. Wording and names can still reveal clues.
- **Agreement.** B validates both complete exports. The workflow snapshots them, computes raw agreement, contingency tables and Cohen’s κ, and assigns fresh IDs to disagreements. B records a final reading without seeing peer annotations in the packet. With zero disputes, skip B’s ratings file and still run adjudication.
- **Analysis.** Keep the originals and locks unchanged. The `analyze` command verifies both partitions and writes individual records and aggregate results under the private run directory. Publication tables and figures still need preparation and disclosure review.

Keep all run files, recordings, packets, ratings, keys and row-level exports out of GitHub. Hashes detect changes against retained originals. They cannot verify reviewer identity. Interpret results within the 12 constructed families and chosen synthetic voices. Language comparisons cannot separate language from voice, and an unresolved reply alone does not establish failed comprehension.
