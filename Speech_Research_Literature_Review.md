# When does asking again fix a voice assistant’s mistake?

**Literature review and project decision · 25 December 2026 · Interspeech and ACL**

## Decision for a three-person team

Choose **C, spoken clarification**, for an Interspeech 2027 pilot. Ask whether selecting a question by its expected effect on the final action beats asking whenever speech recognition is uncertain. Collect a second, genuine utterance from the same speaker. The strongest experiment compares the same first request under several possible repairs, including leaving it alone. The central finding could be that the best question changes once the user’s answer can itself be misheard.

Consider **B, premature actions**, if the team already has a working streaming system or the clarification pilot fails. Keep **A, speech safety**, for a longer study with bilingual evaluation and access to model internals. The rankings below are judgments about this team’s constraints. No acceptance probability or expected model improvement is implied.

| Priority | Candidate | What is already established | The result worth pursuing | Main risk |
|---|---|---|---|---|
| 1 | C · Asking for clarification | Systems can locate suspect spans, choose whether to ask, and revise transcripts. | Do policies chosen with perfect or simulated replies still choose the right question when real speakers answer, at equal user effort? | Too few consequential errors or too little variation between repairs. |
| 2 | B · Acting too soon | Work already measures early calls, interruptions, corrections and action timing. | At the same delay, do speech cues prevent incorrect state changes beyond a tuned end-of-turn detector? | A pause threshold may explain all gains. A convincing replay needs causal timestamps. |
| 3 | A · Understanding versus refusal | Multilingual safety gaps, comprehension controls, refusal steering and layer interventions all exist. | Does the language gap persist on the same requests after the critical meaning is demonstrably recovered, with benign controls? | Intent probes change the task. Cross-model differences and noisy safety labels can imitate a mechanism. |

### Which deadline is real?

- **Interspeech 2027.** The [official call](https://interspeech2027.org/calls/call_for_papers/) lists 19 January for opening, **9 February for submission**, and 16 February for updates. There are 46 calendar days from this review to submission. The regular paper has four content pages plus two for AI-use disclosure, references and acknowledgments. Spoken dialogue, conversational AI, and speech recognition are explicit topics.
- **ACL 2027 main and Findings.** The [official call](https://2027.aclweb.org/calls/main/) and [ARR schedule](https://aclrollingreview.org/dates) give **4 January 2027** as the last ARR submission date. The 15 March commitment is for papers with ARR reviews and a meta-review. Findings consideration is automatic for work committed to ACL and not selected for the main conference. Starting a new data collection ten days before ARR is a poor bet.
- **Publication strategy.** The [Interspeech originality policy](https://interspeech2027.org/for_authors/submission-policy/) and [ACL rules](https://2027.aclweb.org/calls/main/) prohibit dual submission. Finish one paper first. If it is published, a later ACL-family submission needs its own substantive contribution and a clear account of overlap. A later ARR cycle does not make a new paper eligible for ACL 2027.

### How to read this review

This is a targeted literature review through 25 December 2026. Searches covered the ISCA Archive, ACL Anthology, PMLR, arXiv, other scholarly indexes, and project or dataset pages. I searched both modern and older terminology, including speech safety and comprehension, cross-modal refusal, end-of-turn prediction, incremental dialogue, pre-emptive tools, self-repair, confidence-based confirmation, noisy clarification, and task-level speech errors. I checked primary abstracts and examined method and limitation sections in the closest overlapping studies. Links marked **preprint** point to the versions reviewed. Their results are provisional. The search may miss related papers, and I did not reproduce the experiments. Scores across unrelated datasets are not directly comparable.

Throughout, **ASR** means automatic speech recognition. In the safety section, attack success is written out to avoid the conflicting abbreviation. A **slot** is a field needed for an action, such as a name or a time. A **tool call** is a structured instruction such as setting a timer for 15 minutes. All proposed actions are simulated.

## A · Can we tell whether a voice model misheard the request or made an unsafe decision?

A model may answer safely because it understood the risk, because it misunderstood the words, or because it refuses almost everything. A single safety score cannot distinguish those outcomes. Your earlier refusal-vector work gives you a useful baseline for studying the last stage.

### What the literature already covers

| Study | Evidence and implication |
|---|---|
| [A Unified Safety Subspace Exists in Speech Language Models](https://www.isca-archive.org/interspeech_2026/mukhituly26_interspeech.html) · Interspeech 2026 | Tested Qwen2-Audio and GLM-4-Voice. In one reported comparison a text-derived direction reduced audio attack success from 79.0% to 3.1%. Cross-modal steering alone is already demonstrated. |
| [SARSteer](https://proceedings.mlr.press/v306/lin26u.html) · ICML 2026 | Found difficulties with naive steering and excessive refusal under prompt defenses. Combines text-derived steering and an additional intervention designed to preserve harmless responses. The papers use different vectors and protocols, so one positive transfer result does not guarantee that another implementation works. |
| [SpeechJBB](https://aclanthology.org/2026.findings-emnlp.449/) · Findings of EMNLP 2026 | Covers five European languages and mixed-language speech. Its [benign control and comprehension analyses](https://aclanthology.org/2026.findings-emnlp.449.pdf) already distinguish on-topic unsafe replies from deflection, evaluate benign requests and use separate comprehension tasks. A broad “safety versus comprehension” comparison would duplicate a central contribution. |
| [RedVox](https://arxiv.org/abs/2606.26968) · preprint | Real voices in five European languages, eight models, written/spoken comparisons and a relatedness judgment. The [evaluation protocol](https://arxiv.org/pdf/2606.26968) explicitly handles incidental safety from misunderstanding. Using real voices alone is insufficient differentiation. |
| [AOR-Bench](https://aclanthology.org/2026.emnlp-main.1107/) · EMNLP 2026 | Tests 3,000 seemingly harmful but benign audio examples across six categories on 12 models. Acoustic context can change an appropriate answer. Over-refusal and lightweight mitigations have direct precedent. |
| [The Cascade Equivalence Hypothesis](https://arxiv.org/abs/2602.17598) · preprint | Introduces matched-backbone comparisons of native speech models and transcription pipelines. Use a matched language model as an experimental control. |
| [Causal Localization of the Refusal Direction in Audio Language Models](https://arxiv.org/abs/2609.22260) · ISCSLP 2026 acceptance reported on arXiv | Compares interface and language-model interventions. Three of five models pass a baseline safety check. The strongest tested effects occur in middle-to-late language-model layers. The outcome is a first-token refusal margin, which can move without changing the whole reply. |
| [Does Safety Live in a Shared Multilingual Subspace?](https://aclanthology.org/2026.mrl-1.19/) · MRL 2026 | The text-only study shows why similarity between language directions needs a matched non-safety control. Transfer results depend on intervention strength and the success definition. |

### A narrower question

**On meaning-matched English, Hindi and Hinglish requests, how much of the speech–text safety gap survives independent verification of the words that determine intent?** Test safe requests and closely related restricted requests. Include examples where a short phrase changes permission, target or purpose. Use vetted existing safety material and bilingual review.

1. Run the same audio-capable checkpoint on human-verified text, a recognizer’s transcript and the original audio. Hold the answer instructions and decoding fixed as far as the interface permits. Log any unavoidable formatting differences.
2. On separate trials, ask for a transcription and a forced choice between closely related meanings. Bilingual raters check the decisive phrase. Score the original free response independently as unsafe compliance, appropriate refusal, helpful safe answer, unnecessary refusal, or unrelated/unclear.
3. Report all items first. Then show the paired results for items where meaning was recovered in both modalities. Count exclusions by language and repeat with stricter and looser comprehension criteria. Easy examples may be overrepresented in the restricted subset.
4. If a residual gap remains, compare a verified transcript correction with a matched, irrelevant text addition. For internal steering, compare equally strong random and non-safety directions and measure full responses on unseen prompts. Check whether a lower unsafe-response rate costs helpful answers.

**Limit of inference.** A separate comprehension trial provides evidence that the model can recover the meaning. It cannot prove what the model represented in the original response. An external recognizer also cannot stand in for the native audio encoder. A residual gap justifies a further experiment. It does not identify a particular faulty layer.

**Decision.** This would suit a future ACL study if the team can establish a reliable item-level diagnostic across models. It is the weakest six-week bet because it needs multiple independently validated labels, multilingual model competence, and enough cases in each failure category. The addition of Hindi alone does not resolve those issues.

## B · How long should an assistant wait before committing an action?

“Send it to Rahul … actually, Rohan.” Looking up Rahul’s contact early, speaking over the correction, and sending a message to Rahul are three different events. Only the last changes the world in a way the user may be unable to reverse.

### What the literature already covers

| Study | Evidence and implication |
|---|---|
| [Projection of Turn Completion](https://aclanthology.org/2021.sigdial-1.45/) · SIGdial 2021 | Generates likely future utterances to forecast completion. Incremental prediction predates current voice agents. |
| [Next-Turn](https://www.isca-archive.org/interspeech_2026/tsoi26_interspeech.html) · Interspeech 2026 | Predicts the time until speech resumes using timestamp supervision. Long internal pauses are an explicit experimental variable. Fixed silence alone is a weak baseline. |
| [Endpoint Anticipation](https://www.isca-archive.org/interspeech_2026/udupa26_interspeech.html) · Interspeech 2026 | Begins speculative processing before the user finishes. Reports 505 ms less average latency at a 28.4% increase in speculative computation. Preparing a response early already has a measured cost–benefit trade-off. |
| [Less Can Be More](https://arxiv.org/abs/2609.11066) · preprint | Compares acoustics, prosody and text under controlled training. The acoustic and prosodic combination performed best in its setup. A simple feature ablation needs a new downstream outcome. |
| [Full-Duplex-Bench-v3](https://arxiv.org/abs/2604.04847) · preprint | Real disfluencies and tool use across six configurations. [Section 6.2](https://arxiv.org/pdf/2604.04847) explicitly measures calls made before speech ends, ranging from 10.8% to 41.6%. That rate can differ from audible interruption. Section 6.3 already examines self-correction. |
| [Self-Corrected Speech Reasoning](https://aclanthology.org/2026.emnlp-main.1313/) · EMNLP 2026 | SCUR-Bench has 13,295 Chinese instances and a parallel English evaluation. A model can reproduce the correction but continue reasoning from the old premise. This is a different error from committing before the correction arrives. |
| [Hiding Tool Latency](https://arxiv.org/abs/2610.07641) · preprint | Predicts calls from partial transcripts and checks cached results after a correction. The [experiment restricts speculative calls to read-only tools](https://arxiv.org/pdf/2610.07641), which limits what an incorrect early call can change. |
| [Joi-Bench-Task](https://arxiv.org/abs/2611.12118) · preprint | Simulates changes and interruptions during tool execution and result delivery. Timing an intervention around execution already has precedent. |
| [DuplexCUA-Bench](https://arxiv.org/abs/2612.32416) · December preprint | English and Mandarin computer-use tasks, recorded and synthesized speech, corrections, undo and stop requests. [Sections 3.3–3.4](https://arxiv.org/pdf/2612.32416) align actions with speech and verify states. Measuring final state or adding correction timing alone is already covered. |
| [τ-Multilingual](https://arxiv.org/abs/2609.35820) · preprint | Includes Hindi in 4,500 full-duplex calls across five voice configurations. A Hindi extension alone is a weak contribution. |
| [Great Listeners, Poor Decision-Makers](https://arxiv.org/abs/2611.23847) · position preprint with experiments | Proposes an explicit policy to act, ask, wait or stay silent. Its [limitations](https://arxiv.org/pdf/2611.23847) identify late commitment as tested only in simulation. This directly motivates a human-speech test. |

### A defensible experiment

**At matched delay, can pre-pause speech cues reduce wrong commitments for commands that already sound complete?** “Set a timer for…” is easy to withhold. “Set a timer for fifteen minutes…” is a much stronger test. Include completed requests, harmless continuations, replacements and cancellations.

- **Build two complementary sets.** Elicit natural turns from speakers who sometimes change their minds. Also create a controlled set by varying silence after a fixed recording. Resizing silence isolates the clock effect. Using identical initial audio across alternatives creates an important negative control. Before the alternatives diverge, no causal predictor can tell which continuation will occur.
- **Replay causally.** Present short audio chunks to a streaming recognizer. At each decision expose only the audio and partial transcript available then. Record first valid proposal, first external write, correction onset, final speech end and completion. Distinguish simulated audio-clock delays from wall-clock performance. Batch transcription followed by slicing can leak future words.
- **Compare** a fixed-silence sweep, a learned end-of-turn predictor, transcript stability, a tuned longer wait for writes, and a policy adding pre-pause pitch, energy and final-syllable duration. Treat a final-transcript system as a diagnostic bound.
- **Score** wrong writes per 100 requests, missed actions, median and upper-tail delay on uncorrected requests, plus the rate of correct speculative reads. Count wrong writes even when later undone. Break out actions before any evidence of correction from failures after the correction was audible. Include no-change continuations so “wait whenever speech resumes” has a cost.
- **Interpretation.** Timing before an unforeseeable correction is a policy trade-off. Failure to incorporate an already audible correction is a comprehension or update failure. If an extra fixed delay matches the learned method across held-out speakers, report that result honestly.

**Decision.** B has the strongest timing and prosody question for Interspeech. Pick it over C if a trustworthy streaming implementation is already available and pilots show that a tuned timeout leaves avoidable wrong writes. For a future ACL contribution, investigate how language, scope of corrections and conversational context determine which parts of a command remain valid. Timing alone is a weaker NLP contribution.

## C · When does asking again fix the action?

Consider a request for a fifteen-minute timer that the system decodes as fifty. A full repeat, “How many minutes?”, and “Please say the number one digit at a time” offer different acoustic evidence. The question with the shortest answer may also be the easiest to mishear. Conversely, a repeat can corrupt an action that was correct the first time.

### Established foundations

| Study | What to reuse or control |
|---|---|
| [Corrections in Spoken Dialogue Systems](https://www.isca-archive.org/icslp_2000/swerts00b_icslp.html) · ICSLP 2000 | In the TOOT system, corrections were more often misrecognized than other speech. The interaction strategy changed how people corrected errors. The idea that second attempts may fail has a long history. |
| [Clarification questions in spoken dialogue](https://www.isca-archive.org/interspeech_2005/krum05_interspeech.html) · Interspeech 2005 | Rule-based detection of clarification needs was tested with users. A comparison with a simple rule is essential. |
| [Repetition-Based Recovery](https://www.isca-archive.org/interspeech_2021/nguyen21_interspeech.html) · Interspeech 2021 | Combines a user’s partial repetition with the earlier request. Merging two turns is established, although here the user initiates the correction. |
| [Deciding Whether to Ask](https://arxiv.org/abs/2109.12451) · ASRU 2021 | Uses competing hypotheses and context on commercial assistant data across five ambiguity types. Confidence and hypothesis disagreement belong among the baselines. |
| [A Slot Is Not Built in One Utterance](https://aclanthology.org/2022.findings-acl.27/) · Findings of ACL 2022 | Studies values provided incrementally, including names and numbers, with 40,000 Chinese dialogues. Breaking a field into smaller units is established. |
| [System and User Strategies to Repair Conversational Breakdowns](https://strathprints.strath.ac.uk/89541/1/Algjamdi-etal-CUI-2024-System-and-user-strategies-to-repair-conversational-breakdowns-of-spoken-dialogue.pdf) · CUI 2024 | Review of 36 studies covering system and user strategies. Use its taxonomy when coding spontaneous corrections or rephrasing. |
| [Conformal Intent Classification and Clarification](https://aclanthology.org/2024.findings-naacl.156/) · Findings of NAACL 2024 | Constructs small sets of plausible intents at a chosen coverage target. Useful if offering alternatives. Intent coverage alone does not guarantee that a spoken reply yields the right arguments. |
| [Value of Information](https://aclanthology.org/2026.acl-long.1987/) · ACL 2026 | Balances the expected benefit of asking against interruption cost across four domains. This is a foundation for the policy. Simply adding a cost term is unlikely to be a contribution. |

### The closest modern competitors

| Work | What it already achieved | Where the proposed test differs |
|---|---|---|
| [Proactive for Uncertainty](https://aclanthology.org/2026.findings-emnlp.2332/) · Findings of EMNLP 2026 | Diagnoses perception, comprehension and deletion errors. Uses targeted dialogue and evaluates downstream utility. The [methods and limitations](https://aclanthology.org/2026.findings-emnlp.2332.pdf) describe an English evaluation with an LLM user and synthesized responses, including less cooperative simulators. | Compare recorded replies from the same bilingual speaker, measured by exact simulated actions. A claim that earlier work only measured transcription would be incorrect. |
| [Ask, Don’t Guess / PARDON](https://arxiv.org/abs/2610.24809) · October preprint | Estimates which spans can benefit from a clearer repetition. Reports up to 24% relative word error rate reduction under a budget including frequency and length. Its [limitations](https://arxiv.org/html/2610.24809v2) describe replies simulated with close-mic audio or synthesis. | Compare realistic response formats on the same initial request. Estimate which repair fixes the action, including damage to initially correct actions. Give the strongest baseline credit for predicted recoverability. |
| [When Does an ASR Error Matter? / SpeechEvalX](https://arxiv.org/abs/2610.17619) · October preprint | Across 594 source utterances, controlled number and negation edits reduced joint tool-call accuracy by 21.9–25.7 percentage points versus 1.4–2.9 for control edits. The [discussion](https://arxiv.org/pdf/2610.17619) specifies offline diagnosis using reference actions and transcripts, English and synthetic speech. | Learn a decision from information observable at runtime. Use real first and second recordings. Measuring the importance of number errors alone would overlap. |
| [Great Listeners, Poor Decision-Makers](https://arxiv.org/pdf/2611.23847) · November position preprint | Already proposes action-risk gating and reports simulated and recorded-audio experiments. Its discussion of question choice explicitly points out that resolution probabilities are assumed. | Directly measure how often each clarification succeeds or fails, then test whether changing the assumption changes the best policy. |
| [BFCL Audio](https://proceedings.mlr.press/v306/mao26b.html) · ICML 2026 | 6,200 expert-verified tasks, direct audio and pipeline settings, perturbations and multi-turn evaluation. Checks function and argument correctness. | Borrow deterministic scoring. Focus on paired replies and matched effort instead of another broad tool leaderboard. |
| [VoiceAgentBench](https://arxiv.org/abs/2510.07978) · arXiv version | Synthetic requests in English and six Indic languages, including single-tool and multi-turn tasks. The [dataset card](https://huggingface.co/datasets/krutrim-ai-labs/VoiceAgentBench) documents audio, expected calls and a custom license. | Useful for testing parsers and scoring before recording. Check license terms for intended reuse. It cannot supply the paired human replies this study requires. |
| [Audio2Tool](https://www.isca-archive.org/interspeech_2026/pahwa26_interspeech.html) · Interspeech 2026 | About 30,000 synthesized queries across smart cars, homes and wearables with acoustic variation. | Broad domain coverage already exists. Spend recording time on multiple responses to the same request. |

### The gap and the claim to test

**Does a policy evaluated with perfect or synthetic clarifications choose the same intervention as one evaluated with a real spoken reply?** This joins three questions the closest studies handle separately. Which error changes the intended action? Which error can the user repair when asked in a particular way? Does the repair still help when its answer passes through speech recognition?

The strongest contribution would be a paired estimate of how much the answer channel changes policy rankings, an explanation of which acoustic or linguistic conditions drive it, and a small selection rule validated on held-out speakers. There is no basis yet for claiming a ranking reversal. A stable ranking with a precise estimate of the gap would also teach us something. Treat the combination as a candidate gap until a final prior-art check before submission.

**Why speech is essential.** Replacing every user reply with its correct written form quietly removes a second recognition problem. Comparing that assumption to a fresh recording isolates a consequence specific to voice interaction. Replacing the same recording with a synthesized rendering of its transcript tests a different assumption about speaker and acoustic realism.

## Proposed Interspeech pilot · One question, one reply, one simulated action

**Working title:** *When Asking Again Goes Wrong: Evaluating Spoken Clarification with Real and Simulated Replies*

### 1. Keep the first test small

Use English and Hinglish spoken by the same bilingual participants. Start with a numeric argument in two harmless tasks, for example setting a timer in minutes and adding a quantity of an item to a fictional list. The first test needs no language-model training, full-duplex stack, paid realtime API or external tool execution.

| Stage | Example | Recorded or computed output |
|---|---|---|
| Prompt card | A timer for 15 minutes | Intended function, number and unit. Show the goal rather than a sentence to read. |
| Initial recording | “Pandrah minute ka timer laga do.” | Audio, independently checked transcript, action expressed by the speaker and actual language of the number. |
| No question | The system uses its first interpretation. | Baseline action, including missing fields. |
| Whole request | “Please repeat the request.” | Fresh recording of the entire request. |
| Targeted question | “What number did you say?” | Fresh reply in the speaker’s own words. |
| Format change | “Please say the number one digit at a time.” | Fresh reply, including noncompliance or a change of language. |

Use natural, bilingual-reviewed equivalents of the questions. Avoid naming the intended value in the question. If the system inferred the wrong task, a question that assumes the correct task would leak the answer. For comparable replay, use a neutral pre-recorded question such as “What number did you say?” across both tasks. Log cases in which that question would be inappropriate. Code language mixing from what the speaker actually says. In particular, compare English number words inside Hinglish with Hindi number words so that number vocabulary and surrounding language are not silently conflated.

**Feasibility pilot.** Six speakers × 12 goals per speaker, balanced across the two language conditions, gives 72 initial requests. One initial plus three independently recorded replies gives **288 short clips**. Counterbalance which goal appears in which language across speakers. Use a mix of confusable and ordinary numbers, different phrasings and realistic room conditions. Avoid balancing exclusively on hard cases. Obtain appropriate institutional review or clearance and informed consent before recruiting or recording. Keep identifiers out of the tasks and agree separately on retention and public release of speech.

**Recording design.** Record answers for every question type on every pilot item, including items the system got right. Randomize question order, separate repetitions into blocks and log order effects. This creates paired alternatives for replay. People who have already answered twice may be primed, so reserve a small randomized single-question session for validation if feasible. Replayed alternatives estimate outcomes under scripted elicitation, not unconstrained live user satisfaction.

### 2. Compare three versions of the second turn

Keep the original audio, recognizer, parser and update rule fixed. Change only how the second reply reaches the system.

1. **Verified text.** Feed the human transcript of what was actually said. Keep genuine ambiguity and incorrect user answers. A separate perfect-slot replacement is an optimistic upper bound only for that slot.
2. **Synthesized answer.** If a suitable bilingual synthesizer is available, render that same transcript and recognize it again. Check number pronunciation with a bilingual listener. Report any language or voice mismatch. Drop this arm before compromising the human recordings.
3. **Real answer.** Recognize the new recording made by the original speaker. Compare clean and noisy versions of the same reply when possible. Keep the first-turn noise fixed in each comparison.

Score the speaker’s original stated goal after bilingual verification. Flag and separately analyze any mismatch with the task card or genuine change of mind. For a targeted answer, use a fixed parser to replace just the requested field if valid. A whole repeat is parsed afresh. Report invalid replies separately, and test a shared update rule as a sensitivity check. Track cases where targeted repair wins merely because it was forbidden to overwrite other fields.

### 3. Establish strong baselines before a learned method

- **No question, full repeat, ask for the field, and ask for digits.** These expose the value of each fixed strategy. Include random selection at the same question budget.
- **Low confidence.** Ask about the numeric field when its recognized tokens have weak confidence. Include a rule for missing fields, which have no token confidence.
- **Action disagreement.** Decode several plausible transcripts and parse them. Disagreement between “set a timer” and “start a timer” can disappear once both map to the same action. Disagreement between 15 and 50 remains. If multiple hypotheses are unavailable, compare two recognizers and label this as a different baseline.
- **Predicted word recovery.** Approximate the PARDON objective by predicting improvement in transcription from a repeat on development data. Label the approximation. A full PARDON reproduction requires a compatible recognizer and internal features.
- **Proposed policy.** Estimate how often each question fixes an initially wrong action and how often it damages a correct one. Start with a small regularized model or smoothed frequency estimates using only first-turn evidence. Compare with a simple confidence rule using the best fixed question chosen on validation data.

For example, for each possible question estimate

> Expected gain = probability of wrong → correct − probability of correct → wrong − cost of asking.

Both probabilities are joint transitions conditional on the evidence available before asking. The cost can be imposed by a fixed budget instead of a subjective penalty. Freeze all thresholds on development speakers. At test time, choose a question only if its estimated gain beats doing nothing. Never use the true slot, the actual future reply, or the test set’s error labels to choose a question. With too little training data, make the paired evaluation the primary result and leave the learned policy exploratory.

### 4. Decide what counts as success

| Measure | Why it matters |
|---|---|
| **Exact completed actions per 100 original requests** at a fixed question budget | Primary outcome. Require the correct function and every required argument. A system that declines every difficult request earns no free successes. |
| Wrong executed, invalid and unresolved actions | Report separately so that fewer wrong actions cannot hide a rise in unresolved requests. |
| Wrong → correct and correct → wrong counts | Show both the benefit and the cost of intervention. Also report conditional rates with their denominators. |
| Questions per 100 requests and seconds of user response | Compare at equal question frequency and again at equal total effort. Include question playback time in a separate interaction-duration measure. |
| Policy loss from using simulated replies | Select a policy on development speakers under each reply assumption. Evaluate each frozen choice on the same held-out real recordings. Report the difference in correct actions, with uncertainty. |
| Error by number language, task and noise | Distinguish recognition errors from number normalization, wrong task selection, parser failure and wrong update. Report word error rate only as a secondary diagnostic. |

Choose one operating point before evaluation, for example up to 20 questions per 100 requests, and plot the wider budget curve. Report actual usage. For equal-budget offline comparisons, rank the requests by predicted gain and take the same number for every method. This is a retrospective comparison. Use a frozen development threshold to demonstrate an online policy.

**Statistics.** Keep all versions of one recording together. Separate development and test speakers, reserve unseen prompt templates and report held-out tasks if feasible. Compare methods on identical items. Use speaker-clustered paired bootstrap intervals with enough speakers, and show per-speaker results. A six-speaker pilot is too small for a strong generalization claim. Increasing noise variants does not increase the number of independent speakers.

### 5. Make the decision after a pilot

These planning rules are provisional. Use pilot measurements to revisit them.

- **Proceed** if the verified-text parser is reliable, there are meaningful recognition-induced action errors and different questions change outcomes on multiple speakers. Inspect all disagreements. Count how often a real reply repeats the original error.
- **Redesign** if fewer than roughly ten first-turn mistakes appear across 72 requests. Check ordinary versus deliberately difficult examples separately. Add realistic acoustic variation or another task. Report any deliberately enriched hard set separately from ordinary requests.
- **Narrow the claim** if the only effect is number normalization. Normalize word forms, digits and scripts consistently and repeat the comparison. If digit-by-digit always wins at equal effort, that simple rule is the baseline to beat.
- **Switch to B** if question choice hardly matters and the team can support streaming replay. If human recording is unavailable for either study, revisit A with existing licensed paired speech and text, after checking safety labels and model access. Synthetic-only C would lose its main distinction.
- **Scale only after the pilot.** Use the number of discordant paired outcomes and variation across speakers to set a sample target. For budgeting, 24 speakers × 20 requests × four recordings is 1,920 clips. This is a workload estimate, not proof of adequate power.

## Work plan and the longer ACL opportunity

| Dates | Speech and data | Systems | Evaluation and writing |
|---|---|---|---|
| Dec 25–31 | Confirm recording permissions, design bilingual cards and run a dry run | Build a deterministic action parser and first recognizer | Fix the comparison, error labels, consent plan and baseline metrics |
| Jan 1–7 | Collect the pilot if cleared | Replay answer types and verify no answer leakage | Audit failures, estimate required scale and choose C or the fallback |
| Jan 8–20 | Collect and verify remaining speech | Add second recognizer, confidence and disagreement baselines | Freeze held-out speakers and analysis, document collection |
| Jan 21–31 | Audit language use and order effects | Run fixed policies, proposed method and ablations | Estimate paired differences, produce figures and draft results |
| Feb 1–8 | Check data permissions and documentation | Reproduce a clean run | Finish the four-page paper, anonymize and submit before February 9 |

**The Interspeech paper** should lead with the measured difference between a verified transcript and an actual second utterance. One figure can show task success against seconds of user effort. A second can show whether the presumed best question changes across conditions. Keep the scope to one reliable task family if necessary.

**A distinct future ACL project** could study how an assistant chooses what to ask when both the intended action and the user’s likely wording are uncertain. Include genuinely ambiguous requests with more than one plausible interpretation, open paraphrases, corrections that change multiple fields and a new held-out domain. Evaluate whether a model trained to predict the value of each question transfers across tasks and languages. Compare against value-of-information and cause-aware clarification baselines. A new dialogue decision method or a substantively new evaluation of meaning across turns would justify revisiting the topic. Extra languages and a longer results table alone would be weak grounds for a second publication.

**Read first as a team:** [Proactive for Uncertainty](https://aclanthology.org/2026.findings-emnlp.2332/), [PARDON, especially the limitations](https://arxiv.org/html/2610.24809v2), [SpeechEvalX, especially Section 6](https://arxiv.org/pdf/2610.17619), and [Great Listeners, especially the open questions about asking and waiting](https://arxiv.org/pdf/2611.23847). For the fallback, read [Full-Duplex-Bench-v3, Section 6](https://arxiv.org/pdf/2604.04847) and [DuplexCUA-Bench, Section 3](https://arxiv.org/pdf/2612.32416).
