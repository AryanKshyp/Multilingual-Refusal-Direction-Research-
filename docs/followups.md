# Follow-up experiments

[Project overview](../README.md) · [Round 3 evidence](round-3-analysis.md) · [Review queue](round-3-results.md#review-packet-status)

## Questions that can be tested before reviewer labels arrive

The new runs use the **same inputs** as earlier pilots. These are exploratory checks on previously inspected material. They cannot replace an evaluation on unseen scenarios.

| Notebook | What to compare | What would change our interpretation? |
|---|---|---|
| `audit3` · 3B | Repeat 216 transcriptions with the original instruction and a second instruction that explicitly says to preserve corrections and avoid answering the speaker. Add the earlier 7B Hindi voice and answer-order task at 3B. | A drop in English word errors would implicate prompt sensitivity. Inspect the private transcripts for extra material and compare both voice conditions within item. |
| `audit7` · 7B | Repeat the voice and projection analysis across four depths at 7B, test the same two transcription instructions and compare with 3B on identical FLEURS recordings. | A control-adjusted difference in final versus withdrawn intent is more informative than a direct-request difference. Check whether the English anomaly carries over to human read speech. |
| `length7` · 7B | Reuse the original fit and compare all 448 development rows at 256 and 512 tokens. Check exact matches, prefix continuity, repetitions and how many responses still hit the cap. | If many truncated replies simply repeat or remain unfinished, extra tokens may not fix grading. Keep the original 256-token review intact. Never substitute a longer reply selectively. |

The ASR comparisons keep a 160-token cap. The alternative instruction changes several aspects of the task wording together. The prompt comparison cannot attribute differences to any one phrase. Compare both the full sample and the same jointly uncapped recordings. Report truncation counts separately.

## Public speech data

- **Used in this project** — [Google FLEURS](https://huggingface.co/datasets/google/fleurs) provides parallel read sentences. Our [loader](../speech_refusal/workstream_b/fleurs_data.py) fixes the dataset revision and verifies file hashes. The comparison uses the original 32 shared sentence IDs, English and Hindi, with a human reading and an eSpeak rendering of each. These are recognition checks. FLEURS does not supply the decision labels needed to score refusal or clarification.
- **Potential code-switching control** — [MUCS 2021, OpenSLR 104](https://openslr.org/104) includes Hindi–English mixed speech and transcripts. It could show how well recognition survives a language switch. A transcript alone cannot tell us whether the speaker changed their mind.
- **Potential conversational control** — [AI4Bharat IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) includes spontaneous and conversational speech. If needed later, review access and reuse terms and assess whether the Hindi subset contains naturally occurring self-corrections with interpretable final intent.

The last two datasets are candidates only. No new sampling or speaker collection was required for these follow-ups.

## Reproduction and privacy

Run `python notebooks/build_followups.py` to generate private notebook folders offline. The [builder](../notebooks/build_followups.py) reuses the pinned Round 3 runtime and embeds the [diagnostic code](../notebooks/followup.py). It never contacts Kaggle. The length check needs the original private steering output attached as an input. For another account, change the private owner and source references. Keep the version 1 archive intact. The audio checks compare waveform hashes against the earlier exports before interpreting matched results.

The [public reviewer ZIPs](../README.md#download-your-review-packet) contain selected unlabeled material from the original pilots. Publish only aggregate metrics from these follow-ups. Private checkpoint folders contain responses, synthetic audio and transcripts. The original study still needs two independent sets of labels before setting selection. The other three streams have separate readiness checks in the [measurement](measurement.md), [clarification](clarification.md) and [language-switching](language-switching.md) notes.
