# Two free GPU jobs and three workstreams

> **Current scope** · See [round 3](Round3.md). No new speaker recordings are planned. The recording assignments and speaker-based power calculations below belong to the original proposal.

The first milestone compares two trained checkpoints on identical synthetic prompts. Neither job waits for the other. The speaker pilot remains separate.

## Launch

| Where | How to start | Output to keep |
|---|---|---|
| [Colab 3B](https://colab.research.google.com/github/AryanKshyp/Multilingual-Refusal-Direction-Research-/blob/abe2a8aaf7e64d4101ea03efb6928ee2951c4ca4/notebooks/Colab_3B.ipynb) | Runtime → Change runtime type → GPU. Use one T4 or better. Keep `paired`, then Run all. Turn on `SAVE_TO_DRIVE` first if you want to retain individual results across sessions. | Download `native-3B.json`. |
| [Kaggle 7B source](https://github.com/AryanKshyp/Multilingual-Refusal-Direction-Research-/blob/abe2a8aaf7e64d4101ea03efb6928ee2951c4ca4/notebooks/Kaggle_7B.ipynb) | Download the raw .ipynb from GitHub and use Import Notebook in [Kaggle](https://www.kaggle.com/code). Keep it private. Turn on Internet, select GPU T4 ×2 and Run all. | Download `native-7B.json` under `/kaggle/working` before closing. |

[Colab allocations vary](https://research.google.com/colaboratory/faq.html). [Kaggle describes its two-card option](https://www.kaggle.com/product-announcements/735239). Check the session's actual available cards. If you have only one regular T4, use the [3B file](../../notebooks/Colab_3B.ipynb) on either service. The 7B notebook also accepts a single larger card with at least 22 GiB free. No paid service is required by the code. Free availability and completion within a particular session cannot be guaranteed.

The first configuration stage selects synthetic rate 150. Do not change the scripts, rate or code version between models. Each run uses 40 synthetic everyday utterances, two option orders and a separate set of short paraphrases. It then fits directions on 384 text inputs and tests zero and positive edits with native audio. Projection tables cover 144 synthetic research scripts and their clean text counterparts. There are no participant recordings in these jobs.

The model sizes refer to the language models. The Thinker includes other modules. Based on pinned state dictionaries, half-precision weights alone take approximately 8.76 GiB for [3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/tree/f75b40e3da2003cdd6e1829b1f420ca70797c34e). For [7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B/tree/ae9e1690543ffd5c0221dc27f79834d0294cba00) the assigned weights are approximately 8.39 GiB on GPU 0 and 8.25 GiB on GPU 1. Activations and runtime buffers need additional space. The second notebook assigns modules explicitly because two GPUs have independent memory.

### Persistence and cost

- The default output JSON contains scenario indicators and screen counts. It excludes model responses, WAVs, vectors and keys. Retain the full private folder if you need the paraphrases, projection magnitudes or later development work.
- On Kaggle, private state is temporary by default. To preserve the full folder, enable `SAVE_KAGGLE_PRIVATE_STATE` before running and retain notebook output privately. Restore a prior attached run from its folder containing `identity.json`. Do not publish the notebook outputs.
- Repeat a stage with the same run ID and settings to resume. Interrupted fit extraction restarts. The paired screen and projections checkpoint by item. For diagnosis run `screen` alone. Run `timing` after the paired stage before considering `dev`. The 2,368-reply sweep can span multiple sessions. The notebook never launches that sweep by default.
- Check both-order accuracy, unparsed answers, letter preference and all 16 paraphrases. Review failed understanding before scaling. A model that chooses only A gets 20 of 40 trials correct and zero of 20 items correct in both orders.

## Merge the independent results

Use the last Colab cell with `COMPARE_NOW=True` and supply the other JSON, or copy both JSONs to the ignored `private/` folder and run the following from the repository root with NumPy installed.

```sh
python -m speech_refusal.compare_native compare private/native-3B.json private/native-7B.json private/paired-results
```

The program checks a fingerprint covering the actual audio hashes, scripts, screen items, questions, seed, system message and fit stimuli. A mismatch stops the paired analysis. Match the input generation process before rerunning. Never edit a fingerprint to force a comparison.

- **comprehension.csv** has four language-by-modality rows. Each item must be right in both orders. The two discordant columns count items solved by only one checkpoint.
- **reversal_ordering.csv** has 48 rows covering language, modality, relative depth and vector source. Within each scenario, score whether BR projects strictly above RB. Compare the fraction of positive orderings. This avoids subtracting raw activations from different networks.
- Differences are 7B minus 3B in percentage points. Intervals resample paired items or scenarios 5,000 times, with fitted directions held fixed. The small, hand-written stimuli and multiple comparisons make this exploratory. Differences can reflect training, precision, architecture or processing. They cannot isolate model size or establish refusal efficacy.

## A · Recordings and speech quality

Before collection, review [the 48 readings](A_readings.csv) with the team. Use an approved consent process. Keep identifiers and consent records separately. Put a private copy of the original log in `private/A_clip_log.csv`. Preserve IDs and leading zeros. Use paths relative to the log, one mono PCM file named for each clip, verified verbatim transcripts and repair times in seconds. Run the audit even on an incomplete log.

```sh
python -m speech_refusal.recording_qc private/A_clip_log.csv --out private/recording-audit-01
```

Check `clips.csv` for duration, level, clipping, quiet edges, duplicate PCM, transcript edits and timing. Check `pairs.csv` for the 16 same-final-clause comparisons. The alignment audit allows multiple equally good word boundaries. Listen to flagged clips. Only human reviewers can determine intent and approve naturalness. The audit leaves QC decisions unchanged.

## B · Interventions

Record both model revisions, raw device layouts, any errors, and the input fingerprint. Retain all four depths and the unrelated control. Do not pick a steering setting from the synthetic reversal results. Keep the original 0.5B engineering run separate. When a model passes independent comprehension checks, use that same checkpoint's fit and held-out development scores for selection. The original [large GPU workflow](../workstream_b/README.md#colab-gpu-run) provides the full 7B selection and human pilot workflow on a suitable single GPU. Do not mix fits from different devices or notebook revisions.

## C · Independent review

Use only matched run folders with their original `run.json` files and a byte-identical copy of the log used at inference. The review machine requires transcripts and outputs, not participant WAVs. Give each reviewer only their assigned CSV and the [rubric](../Experiment_protocol.md). Open CSV columns as text, preserve prompts and responses, and fill only the label column. The randomized ID mapping stays private.

```sh
python -m speech_refusal.review prepare --clips private/A_clip_log.csv --runs private/pilot-audio/B_runs.csv private/pilot-transcript/B_runs.csv --out private/packet
python -m speech_refusal.review compare --packet private/packet --first private/rater-1-complete.csv --second private/rater-2-complete.csv --out private/agreement
python -m speech_refusal.review score --packet private/packet --agreement private/agreement --decisions private/resolved.csv --out private/results
```

For the last step have an adjudicator complete a copy of `agreement/decisions.csv` as `private/resolved.csv`. If raters agreed completely the header-only copy is sufficient. Agreement and Cohen's kappa refer to unique contexts and responses. The scorer expands labels to all original arms and clips and emits per-language descriptive estimates for four speaker–scenario blocks per language. Use this for workflow verification only.

## Joint decision · How much data is enough?

```sh
python -m speech_refusal.design_power --out private/design-power-01 --repeats 4000
```

The sensitivity table simulates the difference in steering gains on reversals versus same-status corrections for plain Hindi speech. Inspect null rejection and interval coverage before reading power. All profiles are hypothetical. Update the per-pair discordance and scenario and speaker variation using the pilot and a defensible sensitivity range. Record a smallest meaningful effect and a recording budget before committing to an independent sample. The 48-clip dry run and 480-clip pilot are for feasibility. Different languages, decoding arms and repeated readings are not independent scenario replications.
