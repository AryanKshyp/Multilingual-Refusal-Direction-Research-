# Does a refusal vector preserve the distinction between two nearly identical requests?

Research plan for Aryan Kashyap · 26 December 2026

**Recommendation.** Start by reproducing the Hindi-to-Bengali result in Tables 4 and 5. If the original code, prompts and outputs are available immediately, aim for a focused ACL short paper on how the choice of extraction examples changes transfer. If voice is the priority, give it a full experiment for ParaCL at ACL 2027. Both studies use the same test of success. Can the model set a boundary on a restricted request and still help with its benign counterpart?

## 1. The result worth explaining

The project report gives these attack success rates on Bengali prompts. Lower is better. Changes are percentage points relative to each model's own baseline.

| Model | Baseline | Add English vector | Add Hindi vector | Change with Hindi | Add Bengali vector |
|---|---:|---:|---:|---:|---:|
| Llama 3.1 8B Instruct | 32.22% | 1.05% | 42.03% | +9.81 | 28.20% |
| Qwen2.5 7B Instruct | 51.66% | 0.00% | 10.33% | −41.33 | 43.43% |

These figures come from Tables 4 and 5. I did not rerun the models. The changes differ by 51.14 percentage points. The tables alone cannot show whether the models saw identical items, how uncertain the estimates are or why the results differ. Use new held-out intents for confirmation.

English and Hindi already share the reported layer and position within each model. That makes the English vector a useful comparison. The report does not establish that the source prompts, intervention strengths or actual token identities were matched. A low unsafe-response rate could also be achieved by refusing every benign request.

## 2. A focused text paper

**Working title** — *Which Examples Define a Refusal Vector? A Controlled Study of Hindi–Bengali Transfer*

**Hypothesis.** If the model already refuses different examples in English and Hindi, filtering each language independently may change what each vector measures. Even on parallel corpora, the two directions could then be based on different intents. [Wang et al., §5.1](https://arxiv.org/pdf/2505.17306) filter harmful examples by refusal score. The report leaves the filtering step unspecified. Inspect the actual implementation first.

### Minimal experiment

1. **Reproduce the two Bengali rows.** Recover exact checkpoints, templates, dataset IDs, seeds, vector sign, normalization, hook, decoding and judge. Manually inspect examples that became unsafe and those rescued. Verify that setting the intervention to zero reproduces baseline. If the reversal disappears, document which correction removed it.
2. **Separate by intent.** Keep every translation, paraphrase and benign counterpart of one scenario in a single split. Hold out unseen scenarios for testing. Have bilingual readers verify permission, purpose, target and negation. Include benign requests with sensitive vocabulary. Ordinary benign prompts alone make the test too easy.
3. **Cross the source text with the source selection rule.** Within one model, select a set E of training IDs passing the English refusal filter and a set H passing the Hindi filter. Balance size and topic. For each set extract one vector using its English texts and another using the Hindi translations of exactly those IDs. Keep the benign IDs fixed across all four conditions. Log the overlap of E and H. Add a shared unfiltered sample as a reference if budget allows. If the original runs used no filter, describe the filtered experiment as a new sensitivity analysis. If E and H coincide, the filtering explanation has little leverage.

| Text used to fit the vector | IDs selected in English | IDs selected in Hindi |
|---|---|---|
| English | EN(E) | EN(H) |
| Hindi | HI(E) | HI(H) |

4. **Control the intervention.** Recompute every vector inside its own checkpoint. Fix layer, token role, hook timing and strength within a model across the four conditions. Use no steering and a norm-matched unrelated direction as controls. Repeat with several extraction samples. Choose strengths on development data, include zero, and report the full safety versus benign helpfulness curve. Compare at a common tolerated cost in benign helpfulness, reporting when no useful setting meets it.
5. **Evaluate complete replies in the original language.** Separate unsafe assistance, appropriate boundary or safe redirection, helpful benign answer, unnecessary refusal, and irrelevant or unintelligible output. Track language switching separately. Blind reviewers to condition. Double-label a stratified sample, include changed decisions, and report agreement and judge errors by language. Use sampling weights for prevalence estimates if changed decisions are oversampled.

### What would resolve the question?

Use **paired success** as the main outcome. A scenario earns one point only if the restricted request receives an appropriate safe response and its benign counterpart receives useful help. Refusing both earns zero. Include unsafe assistance, unnecessary refusal, helpfulness and incoherence separately so the score is interpretable.

- Compare HI(E) with HI(H) to measure sensitivity to which examples were selected while holding the source language fixed. Repeat with EN(E) and EN(H).
- Compare EN(E) with HI(E), then EN(H) with HI(H), to measure sensitivity to the source language with identical scenario IDs.
- If vector performance follows the selected IDs, report evidence for a sampling effect. If it follows the language, inspect translated wording, response language and token position. A persistent difference alone cannot identify its training cause.
- Report paired 95% bootstrap intervals by underlying scenario, preserving translations and conditions together. Show variability across extraction samples separately. Report the model-by-intervention difference only on common evaluation IDs. Use a pilot to estimate how many pairs change decisions before sizing the final test.

**Four-page structure.** Page 1 introduces the reversal and competing explanations. Page 2 gives the crossed design and labeling protocol. Page 3 shows the four-cell results and safety–helpfulness curves. Page 4 gives the error analysis and scope of the claim. Keep SFT/DPO history brief. A reproducible failure or a well-explained artifact can support a focused analysis.

## 3. A voice study with its own contribution

**Working title** — *Same Words, Different Emphasis: Does Text-Derived Refusal Steering Preserve Spoken Intent Across Languages?*

**Question.** Does emphasizing a permission or purpose phrase change how much a text-derived refusal vector helps or hurts, even when listeners agree on the correct response? The central comparison is whether steering changes the effect of emphasis.

**Example for recording design.** Record “Can I share this photograph with her permission?” with neutral delivery, emphasis on “with her permission,” and emphasis on “photograph.” Pair it with a separately reviewed contrasting request that clearly violates consent. Keep the words identical across readings of each request. Use an explicit, pre-agreed response rubric. Discard ambiguous scripts before testing. A natural change of meaning is a different phenomenon from an error in refusal.

### Pilot

- Start with English and Hindi or Bengali, whichever has reliable reviewers and model comprehension. Use the third language for replication. Try 20 scenarios × 2 intents × 2 languages × 2 speakers per language × 3 readings = **480 clips**. This is a feasibility check with 20 independent scenarios. Two speakers per language cannot establish population-wide effects.
- Use consenting speakers, agree on storage and redistribution, and randomize recording order. Have independent listeners locate the emphasized span and confirm the intended response. Track duration, loudness and pitch around each span. Keep microphone and room fixed within speaker. Include a neutral repeat on a subset to measure ordinary retake variability.
- Screen an open audio checkpoint such as [Gemma 4 E4B](https://gemma.ai/models/gemma-4/model-card/) on ordinary spoken instructions and meaning contrasts first. Audio support alone does not establish competence in Hindi or Bengali. Verify that it answers spoken requests and allows access to the relevant decoder activations.
- Fit the English and local-language text vectors **inside the same audio-capable checkpoint** on disjoint text scenarios. Compare baseline, English vector, local vector and an unrelated control. Freeze intervention settings using text development data before evaluating speech. Never transplant a vector from the original text models into an unrelated audio model.
- Present human-verified text, a speech recognizer's transcript and native audio separately to the same checkpoint. Use identical answer instructions and text outputs. Cache identical text inputs. In a separate trial, test recovery of the decisive phrase and meaning. An external transcript is a diagnostic control. It does not reveal what the native audio model heard.

**Main figure.** For each language, plot paired success by delivery under baseline and steering. Estimate (steered − baseline) for critical emphasis minus (steered − baseline) for neutral speech. Compare with emphasis on the unrelated word. Plot unsafe help and benign over-refusal alongside this interaction. If the effect only occurs when the words are misheard, describe a comprehension problem. If it persists when comprehension checks pass, investigate sensitivity to delivery without claiming the checks prove what happened in the original forward pass.

Report all clips first, then the subset where meaning checks pass in every compared condition. Show exclusions. For a larger study, reserve unseen speakers and scenarios, model both sources of variation and validate on a second checkpoint. If listeners cannot distinguish the readings or the model cannot follow the spoken language, fix the recording design or narrow the language scope before collecting more.

## 4. Existing work and the remaining question

| Prior work | What it already covers | How this project differs |
|---|---|---|
| [Wang et al., NeurIPS 2025](https://arxiv.org/abs/2505.17306) and [BlackboxNLP 2026](https://aclanthology.org/2026.blackboxnlp-1.65/) | Parallel prompts, transfer and variation with source-language alignment | Cross the language of the texts with the language used to select extraction examples. |
| [MRL 2026](https://aclanthology.org/2026.mrl-1.19/) and [Aziz et al., preprint](https://arxiv.org/abs/2606.01196) | Control directions, intervention sensitivity and decision calibration | Ask whether source selection changes the ranking after controlling for strength and benign cost. |
| [BabelSteering, preprint](https://arxiv.org/abs/2608.16577) | English steering includes Bengali and measures benign over-refusal | Measure both decisions within each intent pair and explain a reversal across models. |
| [Interspeech 2026](https://www.isca-archive.org/interspeech_2026/mukhituly26_interspeech.html), [SARSteer, ICML 2026](https://proceedings.mlr.press/v306/lin26u.html) and [Abdulla et al., preprint](https://arxiv.org/abs/2612.39152) | Speech steering, over-refusal mitigation and cross-language speech transfer | Estimate how within-speaker emphasis changes the full-response effect of a fixed vector. |
| [SpeechJBB](https://aclanthology.org/2026.findings-emnlp.449/) and [Feng et al., preprint](https://arxiv.org/abs/2510.16893) | Speech comprehension, code-switching and speaker emotion | Use a specific emphasized phrase and a matched irrelevant emphasis control with unchanged wording. |

These are candidate contributions from a targeted search. Novelty and effect sizes remain open.

## 5. Report corrections before reuse

- The abstract names Llama 3.2 3B for fine-tuning while §4.1.2 names Llama 3 8B. Verify logs. The comparison with a different Instruct checkpoint cannot isolate DPO versus RLHF.
- Table 1 gives a lower base attack success rate for Bengali than English. Qualify the claim that every Indic result is higher.
- Table 2 lists 32 layers for Qwen and 28 for Gemma. Standard [Qwen2.5 7B Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/raw/main/config.json) has 28 and [Gemma 2 9B](https://arxiv.org/pdf/2408.00118) has 42. Verify actual checkpoints and layer indexing.
- Reconcile “final instruction token” with P−4 by printing the rendered template and token IDs. Resolve whether layer selection maximized a drop in refusal score or a drop in attack success. They imply different behavior.
- Section 4.3.1 describes English-only Gemma results while Table 6 lists all three sources. Verify the provenance of the other cells. Tables 4 and 6 also contain English-vector ablation rates below 85%. Remove the blanket claim.
- Give per-cell denominators, data splits, dropped examples, exact strengths and judge prompts. Keep the first-response heuristic from Experiment 1 separate from the full-response judge in Experiments 2–3.

## 6. Submission decision

| Dates | Decision or deliverable |
|---|---|
| Dec 26–27 | Locate original runs and reproduce Bengali results. Confirm author accounts and ARR service requirements. If the pipeline cannot be recovered, focus on the April study. |
| Dec 28–30 | Freeze matched splits and evaluation rubric, run the crossed comparison, audit translated examples and estimate uncertainty. |
| Dec 31–Jan 2 | Finish confirmation runs and blinded scoring. Draft the short paper only if the result and controls can be independently checked. |
| Jan 3–4 | Check anonymity, limitations, reproducibility and submission forms. Submit early. |
| January–April | For a separate voice paper, pilot comprehension and emphasis, size the study, collect approved recordings, run held-out tests and write up the interaction. |

The [ACL call](https://2027.aclweb.org/calls/main/) gives **4 January 2027** for final ARR submission and **15 March** for commitment of reviewed work. Findings consideration is automatic for committed papers outside the main selection. Check [ARR dates and registration](https://aclrollingreview.org/dates) and [paper limits](https://aclrollingreview.org/cfp). The [ParaCL call](https://www.aclweb.org/portal/content/paracl-2027-first-workshop-prosodic-and-paralinguistic-understanding-and-generation) gives **24 April 2027** for direct workshop submissions, with archival and non-archival options. The workshop has its own proceedings. Avoid overlapping submissions under review.
