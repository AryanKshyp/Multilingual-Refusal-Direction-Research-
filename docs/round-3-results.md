# Round 3 results and review queue

[Project overview](../README.md) · [Earlier evidence](core-study.md) · [Study design](../speech_refusal/team/Round3.md)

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

1. **Coordinator** — Retrieve the existing private output for `speech-round-3-steering-7b`, version 1. Preserve the full `steering-7B-private.zip` or matching private run directory. The summary reports **166 distinct review rows**. Only the summary was checked for this handoff. Verify the fit, key, development grid and review file together before distribution.
2. **Two bilingual reviewers** — Work independently with separate copies of `dev/review.csv`, the [offline page](../speech_refusal/team/Blind_review.html) and [rubric](../speech_refusal/Experiment_protocol.md). Keep the key with the coordinator. Flag incomplete responses. Export progress before closing.
3. **Coordinator** — Record agreement before adjudication. Follow the [selection instructions](core-study.md#after-the-7b-download). Retain baseline if it wins. Any positive setting still needs a separate behavioral evaluation with unseen scenarios.

## Provenance

The version 1 runs used [code revision 5952654](https://github.com/AryanKshyp/Multilingual-Refusal-Direction-Research-/tree/59526540dda383f4b6d20a3c9b42e0d79bdf6495). The 3B notebook ran on Kaggle under `speech-round-3-geometry-3b` despite the Colab filename. Model revisions are pinned inside the notebooks. The [export checksums](evidence/exports.sha256) identify the four earlier files, `geometry-3B.json` and the 7B `result.json`. The second Hindi download matched the first. The aggregates exclude prompts, individual responses, keys and labels.
