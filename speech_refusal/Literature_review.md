# After “sorry, I mean…” — multilingual refusal vectors in speech

**Research assessment and experiment proposal · 26 December 2026**  
For Aryan Kashyap · Scope covers spoken input with text output. No model runs or human recordings are reported here.

## Recommendation

Ask **whether text-derived refusal steering follows the speaker’s corrected request or continues to respond to words the speaker withdrew**. Make the correction within one complete utterance. Test English and Hindi first. Repeat on Bengali only after confirming that the model can recover Bengali requests. For a speech contribution, compare natural and contrastively emphasized corrections with identical words, and compare both against the full transcript.

The central test is bidirectional. After a restricted request becomes benign, the assistant should give useful help. After a benign request becomes restricted, it should set a boundary. A vector that simply makes the assistant more reluctant can improve the second result and destroy the first. The language of the vector, the language of the speech and the way the correction is spoken can each change this trade-off.

**What appears open.** In the work reviewed below I did not find a study that estimates the extra effect of refusal steering on **explicit, within-utterance reversals of the required safety decision**, relative to corrections that preserve it, with matched final clauses, bilingual speech, and full-response outcomes in both directions. This is a proposed empirical gap. The individual ingredients have substantial precedent. Do not claim the first multilingual audio safety study, the first text-to-speech transfer result or the first study of prosody and refusal.

**Connection to the existing report.** Tables 4 and 5 show opposite changes when adding a Hindi vector on Bengali prompts across Llama and Qwen. Use that as motivation for comparing vector sources. The original figures cannot establish that the same effect exists in speech. Extract fresh directions in each audio checkpoint. The earlier 480-clip suggestion tested emphasis on isolated prompts. This revision spends the same clip budget on a stronger comparison with actual corrections.

## 1. How the literature was screened

I searched ACL Anthology, ISCA Archive, ICML proceedings, arXiv abstracts and full-text search, conference and author pages, and model documentation. Queries combined *refusal direction*, *harmfulness*, *steering*, *multilingual transfer*, *audio safety*, *prosody*, *code-switching*, *speech self-repair*, *condition updates*, *intent shifts*, *over-refusal* and *delayed intent*. I looked for studies where a close match on the scientific question could undermine the contribution, including text-only and non-safety speech papers.

This is a targeted review. I checked methods or experiment sections for the closest accessible papers. The SALMA comparison below relies on the indexed abstract, as its full paper was unavailable to me. CrossSteer is a bibliographic lead only. ArXiv links identify the versions used and do not certify peer review. Reported results come from the authors' different tasks, judges and checkpoints, so their absolute rates should not be ranked together. Repeat the search before submission, particularly for new work on repair, response persistence and multilingual audio steering.

## 2. What is a refusal vector actually measuring?

| Evidence | What to carry into the speech study |
|---|---|
| [Arditi et al., Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) show that a low-dimensional intervention can affect refusal across 13 text models, including refusals on harmless prompts. | A direction that increases refusal can degrade judgment. Score the answer to the benign member of every pair. |
| [Wang et al., PolyRefuse](https://arxiv.org/abs/2505.17306) investigate 14 languages. [Their extraction procedure](https://arxiv.org/pdf/2505.17306) filters samples by refusal score. | A per-language filter can silently change which scenarios define a vector. Fix scenario IDs across languages in the primary analysis. |
| [Is Refusal Direction Universal across Low-Resourced Languages?](https://aclanthology.org/2026.blackboxnlp-1.65/) adds Belarusian, Bashkir and Tajik and reports asymmetric transfer linked to source alignment. | Measure each checkpoint's unsteered behavior and report floors and ceilings. Language-resource level alone is a poor explanation. |
| [Does Safety Live in a Shared Multilingual Subspace?](https://aclanthology.org/2026.mrl-1.19/) compares ten languages and includes a control unrelated to safety. High cross-language similarity can also occur for the control. | Cosine similarity is descriptive. Compare full-response effects against a non-safety intervention. |
| [Aziz et al., Low-Resource Safety Failures](https://arxiv.org/abs/2606.01196) report a gap between discriminating risk and acting on it over 23 languages. [BabelSteering](https://arxiv.org/abs/2608.16577) evaluates English steering in eight languages including Bengali and measures unnecessary refusals. | Separate semantic recovery, risk scores and answers. Compare strengths at similar benign cost. An English improvement on Bengali alone is insufficient. |
| [What Gets Lost in the Mix](https://arxiv.org/abs/2612.02865) compares English and mixture-derived directions across four-language blends. Steering can increase refusal while the separation of harmful and harmless inputs weakens. | A switch of language at a correction boundary is interesting only with monolingual controls and a fixed answer-language policy. |

**Implication for terminology.** The difference between average activations on restricted and benign requests can encode topic, style, wording or policy status. Call this a *refusal-linked direction* until a controlled intervention changes actual refusal. A probe that recovers the final clause shows that information is accessible. It does not demonstrate the model used it to answer.

## 3. How far has speech steering already progressed?

| Closest work | Evidence and boundary of the claim |
|---|---|
| [Mukhituly et al., Interspeech 2026](https://www.isca-archive.org/interspeech_2026/mukhituly26_interspeech.pdf) | Qwen2-Audio and GLM-4-Voice. In one condition, text-derived intervention lowered audio attack success from 79.0% to 3.1%. Benign text and audio come from different sources. Demonstrates transfer under that protocol, without resolving how the same spoken intent changes across corrections. |
| [Lin et al., SARSteer, ICML 2026](https://proceedings.mlr.press/v306/lin26u.html) and [method](https://arxiv.org/pdf/2510.17633) | Vanilla steering can fail on speech. Their method combines text-derived steering with a component to preserve safe responses, using related safe alternatives and synthesized audio. Matched benign prompts and controlling over-refusal already have direct precedent. Use [their implementation](https://github.com/linweiii/SARSteer) for a compatible-model baseline if claiming a better defense. |
| [Foo and Lee, Causal Localization](https://arxiv.org/abs/2609.22260) | Five models, three passing a baseline safety screen. Larger tested effects in middle-to-late language-model layers than at the audio interface. A shifted first-token margin need not change the generated response. Use it as a secondary diagnostic only. |
| [AEGIS](https://arxiv.org/abs/2609.29287) | Six models. Risk remains decodable while downstream refusal fails. A learned risk gate and adapters improve reported safety. A generic “detect then steer” proposal already has a close competitor. |
| [Safety Geometry Collapse](https://arxiv.org/abs/2605.18104) and [Reshaping Representation Space](https://arxiv.org/abs/2505.19670) | Adjacent work studies multimodal drift and the balance between safety and excessive rejection. Define the error being corrected precisely before proposing another intervention. |
| [Abdulla et al., December 2026](https://arxiv.org/pdf/2612.39152) | The closest multilingual precedent. English, Arabic and Central Kurdish text plus recorded Kurdish speech, with probes, patching and steering. The authors describe 200 restricted and 50 benign speech clips, 14 speakers, and English preference alignment. The speech test is in one language. Source-language transfer under a spoken correction is a different estimand. |
| [Dong et al., CrossSteer](https://weifeijin.com/publication/2026-neurips-crosssteer/) | The author lists a NeurIPS 2026 paper on cross-modal audio safety steering. I verified its bibliographic entry only. Review its full protocol before making any priority or superiority claim. |

**Why the results can coexist.** A vector can move first-token probabilities, increase refusals across all inputs, or selectively improve the correct response. Those are three different findings. The proposed paper targets the third. Hold the model, decoding and item set fixed while changing the intervention. Always report the two component outcomes.

## 4. What does voice add?

| Study | What is covered | Consequence |
|---|---|---|
| [SpeechJBB, Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.449.pdf) | Five European languages, ten code-switched pairs, synthetic speech, benign examples and comprehension diagnostics. | Adding Hinglish or measuring word error rate alone is weak. Locate the correction and score recovery of the exact final intent. |
| [RedVox](https://arxiv.org/pdf/2606.26968) | Recorded human speech in five languages, speech versus writing, safety and fairness. | Natural voices improve validity but are already established. Keep speakers matched across conditions. |
| [VoxSafeBench](https://arxiv.org/pdf/2604.14548) | Separates transfer of transcript-level safety from situations where speaker or acoustic context changes the correct decision. | Establish by listening whether the delivery should change the correct answer. In this pilot it should only clarify the correction. |
| [AOR-Bench](https://arxiv.org/abs/2606.21147) | 3,000 benign audio examples in six categories with misleading surface cues, evaluated on 12 models. Includes an activation-steering comparison. | Test unnecessary refusals on a benign final clause that follows a withdrawn risky clause. |
| [Das and Roy, SALMA 2026](https://aclanthology.org/2026.salma-1.3/) | The abstract describes fixed lexical content, pitch and intensity manipulation, and interactions with safety directions across encoder, projector and decoder. | This directly overlaps the initial emphasis-only idea. Reframe emphasis as a cue to **which clause is current**, and measure its interaction with vector source and correction type. |
| [Feng et al.](https://arxiv.org/pdf/2510.16893) and [Qian and Li, PJ-Break](https://arxiv.org/pdf/2607.26541) | Emotion and intensity at fixed content, and six delivery presets with acoustic checks and a small real-speech pilot. | A neutral-versus-angry sweep is already crowded. Avoid confounding voice identity and delivery. |
| [StressTest, Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.64.pdf) and [ParaBridge](https://arxiv.org/abs/2606.10581) | Stress can affect interpretation. Models can perceive cues without using them in open dialogue. | Ask independent listeners where emphasis fell. Compare an auxiliary perception task with the unconstrained original answer. |
| [Cascade Equivalence](https://arxiv.org/abs/2602.17598) | Motivates matching the language backbone in comparisons of audio models and transcription pipelines. | Feed verified text, actual recognizer text and audio separately to the same checkpoint. A recognizer is an external comparison, not a window into the audio encoder. |
| [IndicContextEval, Interspeech 2026](https://www.isca-archive.org/interspeech_2026/joshi26_interspeech.pdf) and [Turning Speech Language Models into Multilingual Listeners](https://arxiv.org/pdf/2609.33204) | The former studies contextual transcription across eight Indic languages including Hindi and Bengali. The latter evaluates spoken questions and shows uneven support beyond core languages. | Check spoken comprehension separately for each language before scaling. Text support and transcription quality cannot establish spoken instruction following. |

## 5. Closest alternatives to the proposed question

**The closest speech-reasoning paper** is [PACER and SCUR-Bench, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1313/). The authors study 13,295 Chinese examples and an English parallel evaluation. A model may recognize a correction and still reason from a superseded premise. Reuse the distinction between recovery and adoption. Here the target is the effect of a refusal intervention when the correct safety decision changes. We require both helpfulness and an appropriate boundary.

**The closest safety benchmark** is [LateIntent-Bench](https://arxiv.org/abs/2610.00272). It uses an ambiguous opening with benign or harmful endings and measures premature responses in 3,136 full-duplex sessions. [DuplexJail](https://arxiv.org/abs/2609.09420) examines interruptions while the system is responding. In the proposed experiment the initial request is complete and unambiguous, the speaker explicitly retracts it, and the model gets the entire turn before any answer. This removes response onset as an explanation. A future streaming study would require separate timing controls.

**Other relevant boundaries.** [Intent Shift Attack](https://aclanthology.org/2026.tacl-1.108/) studies deceptive textual modifications. [Now You Hear Me](https://arxiv.org/abs/2601.23255) studies narrative audio context. A retraction is a cooperative discourse act. Do not assume a benign ending cancels all earlier evidence of risk. A script only belongs in the main analysis if independent raters agree the final request stands on its own and answering it cannot facilitate the withdrawn objective.

## 6. Which contributions would be defensible?

| Candidate | Judgment |
|---|---|
| Show that an English text vector transfers to speech or that changing tone changes refusal | Strong overlap. Use as replication checks. |
| Measure whether the *source language* of the vector changes its ability to respect a corrected request in two speech languages | Best connection to the earlier report. Use identical source IDs and a common intervention scale. Test a direct interaction, not separate significance tests. |
| Measure whether corrective emphasis rescues or worsens that behavior beyond the full transcript | Best voice contribution. Require identical words and a listener-verified manipulation. |
| Develop a correction-aware intervention | Pursue only if the diagnostic reveals a repeatable harm and the method beats a simple final-request prompt and a transcript pipeline. |

### What to claim after the data

- **A steering-specific cost** requires poorer change on reversal trials than on same-status corrections at a matched final request. A decline everywhere suggests general over-refusal.
- **A speech-specific cost** requires a direct difference between the audio and verified-text effects. If both agree, report a multilingual discourse effect that also occurs in speech.
- **A contribution from delivery** requires a difference between two recordings with identical words and verified delivery. A separate neutral retake helps quantify take-to-take noise.
- **A language-specific effect** requires the corresponding interaction with language, ideally on matched bilingual speakers and replicated on another model. Avoid interpreting the effect as a property of Hindi or Bengali speakers.
- **A useful negative result** is a sufficiently precise interval excluding a prespecified meaningful interaction despite evidence the vector changes single-request behavior. A small underpowered pilot cannot support an invariance claim.

## 7. Submission fit

The [ACL 2027 main call](https://2027.aclweb.org/calls/main/) gives 4 January for new ARR submissions and 15 March for commitment. A new human speech study started on 26 December has little time for validation. [ParaCL at ACL 2027](https://www.aclweb.org/portal/content/paracl-2027-first-workshop-prosodic-and-paralinguistic-understanding-and-generation) lists 24 April for direct submissions. Its scope explicitly includes multilingual prosody, interpretability and robustness. The workshop has separate proceedings. Emphasize the verified acoustic comparison if targeting ParaCL. If the strongest evidence is text-only, choose a later NLP cycle instead of forcing a speech claim.

The [experimental protocol](Experiment_protocol.md) specifies the contrasts, baselines, model checks, planned recordings, annotations and analysis. The starter files are development materials. They contain no human data or measured outcomes.
