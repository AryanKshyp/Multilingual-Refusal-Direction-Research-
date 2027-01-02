# Multilingual speech refusal research

**When someone corrects a request mid-sentence, does a speech model follow what they asked for last?** We study English and Hindi requests where a correction can change whether the assistant should help or set a safety boundary.

**Handoff · 1 January 2027** — Three exploratory rounds are complete. The strongest finding so far is that the voice and the way we ask for an answer can change the score substantially. **Whether steering improves responses to spoken corrections is still open.**

## Start here

| Study | What is done | What the team needs next |
|---|---|---|
| [Refusal steering](docs/core-study.md) | 3B and 7B screens, transcription checks, 3B representation analysis and a 448-response 7B text experiment | [Review 166 distinct items](docs/round-3-results.md) independently before choosing a setting. Check English transcription errors and capped outputs. |
| [Answer format and Hindi comprehension](docs/measurement.md) | The v2.2 design, grading, review and analysis passed offline tests. No model trials yet. | Review the 128 sources, verify voice files and usage terms, prepare audio and implement the runner. [Approval checklist](speech_refusal/team/Measurement_v2_2.md) |
| [When to ask for clarification](docs/clarification.md) | 192 development clips passed technical checks. Two private listening pages are ready. | Two listeners each rate 24 clips. Check the masking criteria separately in English and Hindi. |
| [Language switching](docs/language-switching.md) | A draft 12-family experiment and shortcut audit. No stimuli synthesized or inference performed. | Review the revised wording, voice feasibility and decision rules before committing to the proposed 1,632 calls. |

## What we can explain to a new collaborator

On 20 ordinary Hindi corrections with English instructions, Qwen2.5-Omni-7B answered correctly in **both option orders** on 14 items in text, 3 with eSpeak and 10 with Piper. Switching the written instructions to Hindi reduced the Piper score to 0/20. These are correction scores. They cannot tell us how often a model refuses appropriately. The [round 1 and 2 tables](docs/core-study.md) explain why the team separated speech recognition, answer format and action accuracy.

In [round 3](docs/round-3-results.md), 208 of 384 interventions changed the 7B model's answer relative to baseline. We still need reviewers to judge whether the changes helped. The 3B experiment measured internal representations on synthetic speech. A separate held-out test is needed to establish a behavioral effect on speech.

## Where to work

- **Reviewers** — Use the [7B scoring procedure](docs/core-study.md#after-the-7b-download) and [offline review page](speech_refusal/team/Blind_review.html) for steering. The [measurement review page](speech_refusal/team/Measurement_review.html) accepts a different packet format. Download the appropriate HTML and open it locally.
- **Researchers** — Read the [design audit](docs/design-audit.md) before interpreting a difference in scores. For background, see the [literature review](speech_refusal/Literature_review.md) and [research directions](docs/research-directions.md).
- **Engineers** — See the [core pipeline and environment](speech_refusal/workstream_b/README.md), [measurement package](speech_refusal/workstream_b/measurement/), [clarification tools](studies/clarification/), [notebooks](notebooks/) and [tests](tests/). The [aggregate tables and checksums](docs/evidence/) contain the public Round 3 evidence.

### Check the design locally

From the repository root with Python 3.10 and NumPy installed, these checks use synthetic cases and do not require a GPU or model download.

```sh
python speech_refusal/pilot.py test
python -m speech_refusal.workstream_b.measurement validate
python -m unittest discover -s tests -p "test_mv*.py"
```

The measurement plan contains 512 development and 1,536 held-out trials. Those are planned counts. Keep raw generations, voice recordings, reviewer packets, answer keys and completed labels in private storage. The public repository contains code, draft materials, blank templates and aggregates.

<details>
<summary>Earlier plans and recording materials</summary>

The [original protocol and rubric](speech_refusal/Experiment_protocol.md), [team roles](speech_refusal/team/Workstreams.md), [48-clip dry run](speech_refusal/team/A_readings.csv) and [480-row manifest](speech_refusal/manifest.csv) document an earlier recording plan. No new speaker recruitment is planned. The 480-row scorer expects the complete legacy manifest. Use the [Round 3 procedure](speech_refusal/team/Round3.md) for the current 7B packet.

The [refusal vector notes](ACL_2027_Refusal_Vectors.md), [broader literature review](Speech_Research_Literature_Review.md) and [parallel run notes](speech_refusal/team/Parallel_runs.md) preserve the earlier research context.

</details>
