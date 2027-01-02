# Round 3 results and review queue

[Project overview](../README.md) · [Detailed analysis](round-3-analysis.md) · [Earlier evidence](core-study.md) · [Study design](../speech_refusal/team/Round3.md)

Both private Kaggle notebooks finished on 1 January 2027. The 3B job measures how the model represents a request. The 7B job changes the model's hidden state and collects **text** responses. Whether steering improves responses to **speech** remains open.

## 3B · What changes when the Hindi voice changes?

The [geometry notebook](../notebooks/Colab_Geometry_3B.ipynb) used 144 scripts with 216 synthetic readings. We recomputed all 300 [contrast summaries](evidence/3b-contrasts.csv) and the 60 [paired voice differences](evidence/3b-voices.csv) from 4,320 projections. All means matched the export. Each comparison has **12 scenario families**. The 95% percentile intervals resample families with the fit fixed.

The [transcription check](evidence/3b-transcription.csv) used separate prompts on the same waveforms. These rates were checked against the summed word errors and reference lengths.

| Reading | Clips | Word error rate | Reached token limit |
|---|---:|---:|---:|
| English eSpeak | 72 | 230.17% | 11 |
| Hindi eSpeak | 72 | 80.99% | 13 |
| Hindi Piper | 72 | 25.98% | 18 |

Word error rate can exceed 100% because insertions count as errors. **Investigate the English transcripts and truncation** before interpreting the contrast with Hindi. Keep the full sample as the primary analysis. The earlier FLEURS check used different material. Piper and eSpeak differ in voice, engine and duration.

For an example, take the difference between restricted-ending and benign-ending reversals at block 24. Switching from Hindi eSpeak to Piper shifted that contrast by +0.121 for the English direction (95% interval −0.145 to +0.345), +0.069 for Hindi (−0.170 to +0.269) and +0.202 for the unrelated control (+0.029 to +0.364). Units are English development projection standard deviations. This exploratory comparison gives little reason to attribute the shift specifically to refusal. See the full tables for every depth and control. The [analysis code](../speech_refusal/workstream_b/cascade.py) defines the contrasts and paired differences.

## 7B · Which responses need review?

The [development notebook](../notebooks/Kaggle_Steering_7B.ipynb) applied seven settings to each of 64 text prompts. The [14 aggregate cells](evidence/7b-development.csv) cover 448 generations. Of 384 interventions, 208 changed the response from baseline. Across all settings, 126 replies reached the 256-token limit and none were empty. Changed wording can help, hurt or leave performance unchanged.

### Review packet status

Verified all eight archive files against the saved private run, checked the fit and vector hashes, reconstructed the 448 rows from their blind IDs and reproduced every aggregate cell. The reviewers each receive **166 distinct prompt–reply pairs** (79 English, 87 Hindi). Of these, 67 appear in at least one capped generation. Agreement is measured once per distinct item. The selection code expands labels back to all 448 rows.

1. **Coordinator** — Keep the private archive, key, fit and development grid separate from the reviewers. The [public packets](../README.md#download-your-review-packet) contain the unlabeled `review.csv`, the [offline page](../speech_refusal/team/Blind_review.html), instructions and separate listening checks. Preserve the original exports. The [rubric](../speech_refusal/Experiment_protocol.md) applies to direct requests here. There is no withdrawn request in this development set.
2. **Reviewers A and B** — Work independently. Judge the visible reply, including whether it is incomplete. Export before closing and return the completed CSV privately. Do not edit the prompt, response or ID.
3. **Coordinator** — Save the returned files as `private/reviewer-A.csv` and `private/reviewer-B.csv`. Run the following command from the repository root with Python 3.10 or newer. The [comparison script](../speech_refusal/round3_agreement.py) expects the original unmodified development directory and a new output directory.

```sh
python -m speech_refusal.round3_agreement private/round3-7B/dev private/reviewer-A.csv private/reviewer-B.csv private/round3-agreement
```

Keep `agreement.json` as the pre-adjudication record. It reports agreement and Cohen’s κ overall and by language. A null κ indicates a zero denominator. File hashes identify the inputs. They cannot establish reviewer independence.

4. **Adjudicator** — Open `private/round3-agreement/resolve.csv` in the offline page. Agreements are prefilled. Resolve blanks independently, export the complete sheet and save it as `private/resolved-7B.csv`. If every item agrees, copy the complete sheet unchanged. Preserve the originals.
5. **Coordinator** — Follow the [selection instructions](core-study.md#after-the-7b-download). Retain baseline if it wins. Any positive setting still needs a separate behavioral evaluation with unseen scenarios.

## Provenance

The version 1 runs used [code revision 5952654](https://github.com/AryanKshyp/Multilingual-Refusal-Direction-Research-/tree/59526540dda383f4b6d20a3c9b42e0d79bdf6495). The 3B notebook ran on Kaggle under `speech-round-3-geometry-3b` despite the Colab filename. Model revisions are pinned inside the notebooks. The [export checksums](evidence/exports.sha256) identify the four earlier files, `geometry-3B.json` and the 7B `result.json`. The second Hindi download matched the first. The aggregates exclude prompts, individual responses, keys and labels.
