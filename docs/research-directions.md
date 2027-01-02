# Research directions and study selection

**Start with the [measurement handoff](measurement.md) and [protocol v2.2](../speech_refusal/team/Measurement_v2_2.md).** The immediate study asks whether requiring an option letter makes a model look worse at following spoken Hindi corrections than it really is. We can check its answer against a separate task where it has to apply the correction. The design has passed offline checks. The protocol is a freeze candidate and there are no v2.2 model results yet.

The broader project asks whether refusal steering helps an assistant follow a speaker’s **final** request. The measurement pilot and the [exploratory refusal experiments](../speech_refusal/team/Round3.md) can proceed independently. Neither requires recruiting speakers.

## Why the direction changed

The [first literature review](../Speech_Research_Literature_Review.md) compared three proposals for Interspeech and ACL and initially recommended C. Its recording targets, schedule and team assignments belong to that proposal. The letters below refer to ideas, independently of the reviewer roles in v2.2.

| Proposal | What the experiment would vary and measure | What the review found |
|---|---|---|
| A · Misheard or misaligned? | Compare verified text, an automatic transcript and native audio. Check comprehension, unsafe compliance and unnecessary refusal separately. | SpeechJBB and RedVox already separate some failures of comprehension from safety outcomes. An external transcript cannot establish what the native model heard. A useful next test would match the decisive meaning on individual items. |
| B · Acting too early | Replay partial speech as it arrives. Compare wrong state changes at equal delay when someone corrects or cancels an instruction. | Full-Duplex-Bench-v3 measures early calls. DuplexCUA-Bench tracks corrections and application state. The proposed comparison asks whether acoustic cues prevent costly premature actions beyond a tuned waiting rule. It needs a streaming system. |
| C · Asking again | After a possible recognition error, compare a full repeat, a targeted question and a different reply format at equal user effort. Measure actions fixed and actions damaged by a second reply. | PARDON and Proactive for Uncertainty already target clarification. The open question was whether policies chosen with simulated replies work with fresh answers from the same people. That design requires human recordings. |

The original brainstorming also considered quantization of code-switched speech and JSON-constrained visual reasoning. Those ask how compression affects recognition and how decoding constraints affect vision models. Neither manipulation appears in this study.

The selected direction combines **the safety question from A** with **the self-correction problem from B**. The speaker finishes the entire request before the model responds. A correction happens within that turn. In C the assistant asks a follow-up and the speaker answers again. In v2.2 the primary comparison crosses input modality with the requested answer format. There is no second spoken turn, streaming decision or refusal intervention.

## How the refusal work led to a measurement question

1. **Earlier text evidence.** The [refusal-vector analysis](../ACL_2027_Refusal_Vectors.md) reports that adding a Hindi-derived direction on Bengali prompts raised attack success by 9.81 percentage points in Llama and lowered it by 41.33 points in Qwen. Those are earlier report figures, without a new reproduction. They motivate checking matched source examples, model settings and helpfulness on benign requests.
2. **Spoken corrections.** The [focused speech review](../speech_refusal/Literature_review.md) covers cross-modal steering, multilingual safety, prosody and correction adoption. A Unified Safety Subspace and SARSteer already demonstrate forms of speech steering. PACER shows why a model can repeat the corrected value and still use the withdrawn one. The [refusal protocol](../speech_refusal/Experiment_protocol.md) asks whether the model helps when the final request is benign and sets a boundary when it is restricted. More refusals alone cannot establish improvement.
3. **A problem with the screen.** The [earlier model screens](../speech_refusal/team/Parallel_runs.md) used both option orders. An assistant that always answers B can score 50% across individual trials while failing every item when both orders must be right. The [Hindi diagnostic notebook](../notebooks/Kaggle_Hindi_7B.ipynb) varied synthetic voice and written instruction language. FLEURS provides a [separate transcription check](../notebooks/Colab_FLEURS_3B.ipynb). A good transcript alone does not establish successful use of the correction.

### Exploratory evidence that motivated v2.2

The table summarizes the **20 Hindi scenarios** reported in [protocol §1.4](../speech_refusal/team/Measurement_v2_2.md). The two instruction columns count scenarios answered correctly in both option orders. The last column counts cases that selected B twice under Hindi instructions.

| Source presented to Qwen2.5-Omni-7B | English instructions | Hindi instructions | Fixed B with Hindi instructions |
|---|---:|---:|---:|
| Clean text | 14/20 | 0/20 | 14/20 |
| eSpeak speech | 3/20 | 1/20 | 18/20 |
| Piper speech | 10/20 | 0/20 | 18/20 |

All ten Piper successes under English instructions switched to fixed B under Hindi instructions. That makes the written question a plausible source of error even for identical audio. It does not identify the cause or show that numerical answers will fix it. None of these items count toward v2.2 results.

## Selected study · Does the answer format change the measured speech deficit?

Imagine a room assignment changes from two to six. On a matched menu the model can answer with the letter for six or with the number six. In a fresh conversation without options, it must update the correct person’s room and leave the other person’s entry intact. A retention control mentions the same two numbers in the same order but asks to keep two. This exposes a strategy of simply picking the last number.

| Evidence | Question it answers |
|---|---|
| L1–L4 · option letters with order and label controls | Does a choice follow the content, display position or letter? |
| V1–V2 · numeric responses on the conventional menus | Does removing the letter mapping improve task success? |
| R · initial and final values without a menu | Can the model report what changed? |
| A · independent two-person register update | Does it apply the intended assignment and preserve unrelated state? |

The [scientific rationale in §1.5](../speech_refusal/team/Measurement_v2_2.md) connects prior option-order studies, including Hearing the Order and Bias in the Ear of the Listener, to the independent action check. The contribution under test is whether the competing measurements predict correct action on matched requests. The register is a scored text response. No external action is taken.

**Primary comparison.** Use corrected Hindi requests with English instructions, both directions, clean text and synthetic speech. Compute the text-minus-speech gap for conventional letters (L1/L2) and subtract the corresponding gap for values (V1/V2). These 192 trials give four cells of 48. A smaller gap driven only by worse text answers does not support speech recovery. Check the actual speech gain and all progression criteria in §§13–17.

**Independent check.** Compare how well letter and value performance distinguish successful from failed updates on the 24 corresponding Hindi speech action attempts. Use resolved actions first and repeat with all attempts. If actions are nearly always correct, the comparison may be inconclusive. The independent statistical units are the **12 held-out families**. Repeated probes, directions and voices do not increase that count.

## Handoff and dependencies

| Stage | Status and next action |
|---|---|
| Offline design | The [versioned inputs](../speech_refusal/workstream_b/measurement/data/) and [measurement package](../speech_refusal/workstream_b/measurement/) cover design, grading, review and analysis. Offline validation confirms 16 families, 128 sources, 512 development and 1,536 held-out trials. The [mock tests](../tests/test_mv_gates.py) exercise decisions without measuring model performance. |
| Source and audio approval | A and C independently check both languages. B verifies [voice versions, file hashes and usage terms](../speech_refusal/workstream_b/measurement/data/voices.json), prepares one Piper waveform per source and retains provenance. A and C audit all 128 files. |
| Development | B prepares the private inference runner for the pinned Qwen2.5-Omni-7B checkpoint. Follow the [measurement handoff](measurement.md) for the offline checks, resume tests, output limits and private file workflow. Complete and review the 512 development trials. Earlier steering notebooks run different experiments. |
| Freeze and test | Record amendments, lock the assets, environment, prompts, grader and execution order, and obtain all three approvals in §25. Only then run the 1,536 held-out trials. A and C score independent packets with the [offline review page](../speech_refusal/team/Measurement_review.html). B locks agreement before resolving disputes. Inspect effects after review. |
| Reporting | Apply the four gates for instrument quality, format recovery, counterfactual and retention validity, and action discrimination. Report failed gates and uncertainty. Publish only checked aggregates. Keep audio, keys, raw outputs, ratings, packets and row-level analyses private. |

## What follows from each outcome?

- **Letters fail while actions succeed.** Reconsider using letter performance as a screen for future refusal experiments. Never remove previously tested refusal items retrospectively based on this pilot.
- **Reports succeed while actions fail.** Investigate how a recovered correction is applied. If even direct requests fail, check general speech and instruction following first.
- **Corrections succeed while retention fails.** Investigate numerical shortcuts before interpreting a high correction score.
- **Evidence supports a larger study.** Treat all 16 families as development material. Use unseen families, non-numerical assignments, different voices, another model and an action task with less overlap in numeric output. Language and voice are confounded here. Synthetic speech cannot establish natural-speaker performance.
- **Return to refusal steering separately.** Interpret [3B geometry and 7B development steering](../speech_refusal/team/Round3.md) as exploratory. Test helpfulness and appropriate boundaries together on unseen reversals and same-status controls. Numerical correction performance cannot establish a refusal mechanism. Streaming commitment and human clarification remain separate future studies.

The historical review emphasizes Interspeech for real spoken repair. The current v2.2 proposal targets ACL-style evaluation of how response format affects measured language understanding. Venue plans in these notes do not establish registration, submission or acceptance.
