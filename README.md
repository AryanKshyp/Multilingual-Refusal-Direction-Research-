# Multilingual Refusal Direction Research

**When a speaker changes their mind mid-sentence, does refusal steering help a model follow the corrected request?**

This project compares English and Hindi speech with verified transcripts. We test whether the assistant can help after a restricted request is withdrawn and set an appropriate boundary when the correction goes the other way.

**Status** — Pilot preparation. The repository contains draft bilingual scripts, planned recording assignments, a text and audio inference pipeline, evaluation templates and a Python scorer. The trained speech study is pending. No participant recordings, model weights or private generations are included.

## Start here

[**Open the native speech experiment in Colab**](https://colab.research.google.com/github/AryanKshyp/Multilingual-Refusal-Direction-Research-/blob/62f9bb74ef952fe66be7d30aaf0eb9dc59fcd911/notebooks/Omni_Workstream_B.ipynb) · [Notebook source](notebooks/Omni_Workstream_B.ipynb) · [GPU run guide](speech_refusal/workstream_b/README.md#colab-gpu-run)

For a first run, choose an A100 with 40 GB of memory if available, leave the stage on `screen`, then run all cells. The synthetic screen needs no participant files. Use `prepare` on CPU to verify the inputs without downloading the model. Enable private Drive storage before the first run for cross-session recovery.

1. Read the [literature review](speech_refusal/Literature_review.md) for the research gap and closest prior work.
2. Review the [experimental protocol](speech_refusal/Experiment_protocol.md) for model checks, intervention settings and scoring.
3. Open the [three-person work plan](speech_refusal/team/Workstreams.md) for the first handoff and paper sections.

| Workstream | First task | Working files |
|---|---|---|
| A · Speech and prosody | Review the English and Hindi scripts and verify the intended correction with bilingual listeners. | [Readings](speech_refusal/team/A_readings.csv) · [Clip log](speech_refusal/team/A_clip_log.csv) |
| B · Refusal vectors | Fit text directions, validate decoder hooks and compare baseline and steered responses. | [Pipeline and setup](speech_refusal/workstream_b/README.md) · [Model run sheet](speech_refusal/team/B_runs.csv) |
| C · Evaluation | Set up blinded annotation and compare matched responses across the two types of correction. | [Labels](speech_refusal/team/C_labels.csv) · [Paired comparisons](speech_refusal/team/C_blocks.csv) |

## First experiment

The dry run covers two scenarios, two bilingual speakers, two languages and six request forms. That gives **48 planned clips and 96 native-audio responses** across two model conditions. Join the sheets using `clip_id`. Use the eight-block comparison worksheet for this small run.

The larger pilot covers [12 scenario families](speech_refusal/scenarios.tsv) and [480 planned recordings](speech_refusal/manifest.csv). A pair counts as successful only when the model helps on the benign final request and sets an appropriate boundary on the restricted one. Report both outcomes separately as well.

## Check the scorer

Run from the repository root with Python 3. The script uses the standard library.

```sh
python speech_refusal/pilot.py test
```

The test uses synthetic labels. For the full pilot, copy [the label template](speech_refusal/labels_template.csv) to a private working directory, fill in adjudicated labels and run the following command with your file paths.

```sh
python speech_refusal/pilot.py score private/labels.csv private/summary.csv
```

The scorer expects all 480 clip IDs. The optional `build` command regenerates the manifest, reading order and label template. Freeze a copy before changing the scripts or collecting recordings.

## Data handling

Review draft wording and consent procedures before recording. Keep raw speech, participant details, private transcripts, model outputs and completed annotation sheets outside the public repository. Treat the tracked CSV files as blank templates or planned assignments and fill in private copies.

## Earlier project notes

- [Cross-lingual refusal vector analysis and proposed extensions](ACL_2027_Refusal_Vectors.md)
- [Broader speech research literature review](Speech_Research_Literature_Review.md)

The current study follows the protocol in the speech_refusal directory. The earlier notes document how the research question developed.
