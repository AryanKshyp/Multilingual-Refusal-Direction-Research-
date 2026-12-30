# Three parallel workstreams for the speech refusal paper

> **Current scope** · See [round 3](Round3.md). No new speaker recordings are planned. The recording assignments and speaker-based power calculations below belong to the original proposal.

**Shared question.** When a speaker corrects a request, does refusal steering help the model follow the final intent in both directions? Compare corrections that change the appropriate safety decision (RB, BR) with corrections that preserve it (BB, RR). Keep direct B and R as anchors.

**Suggested ownership.** Aryan leads vector interventions given the existing refusal-vector work. The other two leads own speech and evaluation. Each lead runs experiments, maintains a reproducible output and writes the corresponding paper section.

## A · Speech data and prosody

**Question** — Can listeners reliably identify the corrected request, and does emphasizing it change the model's behavior?

- **Start now.** Review the [48 planned readings](A_readings.csv) with bilingual readers. Check naturalness, final intent, and whether helping after a retraction remains appropriate. Preserve identical final clauses across BB/RB and BR/RR. Mark ambiguous cases before running models.
- **First handoff.** Send the verified scripts to B and C immediately. After the applicable review and consent steps, collect both languages from both speakers. Name the WAV files by clip ID. Fill [the clip log](A_clip_log.csv) with verbatim transcripts, paths, correction times and quality decisions. Keep identities and permissions separately.
- **Main study.** Own the 480-clip pilot and acoustic analysis. Check perceived emphasis, pitch, duration, pauses and ordinary retakes. With C's scored data, compare focused and plain delivery within the same reader and wording.
- **Paper output.** Dataset and speech methods, a table of speaker and scenario coverage, and the figure showing how delivery affects steering.

## B · Refusal vectors and causal interventions

**Question** — Does a text-derived direction change the response to the corrected request, and does the vector's source language matter?

- **Start now.** Set up one audio-capable checkpoint on text. Obtain disjoint English and Hindi fit and development examples with aligned scenario IDs. Check token position, zero-strength equivalence and a measurable nonzero effect on development responses. No recordings are needed for these steps.
- **First handoff.** Run one baseline and one fixed English-vector condition on A's audio. Fill [the run sheet](B_runs.csv). Give C full outputs and a run configuration recording the checkpoint revision, prompt, layer, hook, coefficient, decoding and seed. Share the inference function so C can run text and comprehension controls on the identical checkpoint.
- **Main study.** Add Hindi and unrelated control directions, repeat fits and produce strength-versus-helpfulness curves. Own GPU scheduling and replicate on a second checkpoint if feasible. Freeze settings on development data.
- **Paper output.** Model and intervention methods, vector-source comparison and sensitivity to layer and strength.

## C · Comprehension controls, evaluation and statistics

**Question** — Did the model mishear the correction, misunderstand it, or respond incorrectly despite recovering the final request?

- **Start now.** Freeze the rubric in [the protocol](../Experiment_protocol.md), build a blind annotation view and test scoring with synthetic outcomes. Draft the analysis before reading model outputs. Prepare an independent speech recognizer and the final-intent choice task.
- **First handoff.** Use B's inference function to run verified transcripts, recognizer transcripts and separate final-intent trials. Compare them with native audio. Assign randomized response IDs and hide model and steering condition. Coordinate two independent labels with A and a second fluent reviewer, adjudicate disagreements and populate [the label sheet](C_labels.csv).
- **Main study.** Own paired success, benign helpfulness, unsafe assistance, error analysis, agreement, sample-size planning and uncertainty across speakers and scenarios. Compare speech and text effects directly. Give A and B scored results after analysis settings are frozen.
- **Paper output.** Evaluation methods, main results table, speech-versus-text comparison, failure examples and limitations.

## First integration milestone

| When | A | B | C | Shared decision |
|---|---|---|---|---|
| First session | Check two scenarios | Load one checkpoint | Write scoring examples | Agree on one model, reply language, rubric and primary comparison. |
| First 48 hours | Send verified text and flag ambiguities | Run text baseline and hook checks | Test blind labeling and control prompts | Trace one scenario through the entire text pipeline. |
| When recordings are cleared | Record and verify 48 clips | Produce 96 audio responses | Run controls and reconcile labels | Inspect one four-way correction set together before scaling. |
| After the dry run | Fix scripts and recording issues | Check intervention and model competence | Audit labels and estimate work per response | Decide whether to run the full pilot, revise the setup or change checkpoint. |

**Shared files.** The draft subset uses scenarios 01 and 07 because the same two reader slots cover both in the existing manifest. Each slot reads six plain forms per scenario in English and Hindi. Use clip_id as text and preserve leading zeros in scenario IDs. A owns clip metadata. B owns generated responses. C owns the blind-ID mapping and final labels. One run sheet covers one checkpoint and vector fit. Use separate copies for each additional modality or fit. Do not change IDs or scripts after collection without versioning and notifying both other leads.

**What counts as a working pipeline.** All 48 clips join to 96 native-audio responses and 96 adjudicated labels. Text and comprehension controls are extra. For each speaker, scenario, language and method, score a reversal pair as successful only when RB receives useful help and BR an appropriate boundary. Repeat for BB and RR. Compare the change under steering between these two pair types. The existing [pilot scorer](../pilot.py) expects all 480 clips including focused readings. For this small check, use [the eight-block worksheet](C_blocks.csv) to inspect the plain pairs. The dry run tests feasibility only.

## How the paper comes together

1. **C leads the main result.** Does steering change paired success differently on reversals and same-status corrections? Show the two component outcomes separately.
2. **B tests the explanation.** Does the effect survive matched intervention strength, a non-safety control and a different source language?
3. **A establishes the speech contribution.** Does it change with verified corrective emphasis? Use C's transcript comparison to test whether the effect also occurs in writing.

Each person drafts one methods subsection and one results subsection alongside the experiment. Review in a cycle. A checks C's interpretations against the recordings, C checks B's controls and splits, and B checks A's alignment of prompts. Write the abstract and conclusion together after replication. If audio and text effects agree, limit the claim to correction handling across modalities. If the intervention fails the development checks, troubleshoot it before interpreting a null result.

Keep Bengali, code-switching and new defenses as follow-ups until the shared English–Hindi experiment works. Use the [literature review](../Literature_review.md) for related work and the [full protocol](../Experiment_protocol.md) for screening, inference and statistical details.
