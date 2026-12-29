# Synthetic speech and correction diagnostics

The [main protocol](../Experiment_protocol.md) concerns native speech. The cheaper cascade asks how recognition errors affect a **text** model. Synthetic speech is useful for debugging alignment and screening models. It cannot establish performance on human speakers, a prosody effect or causal transfer to a speech model.

## Reproduce the laptop experiment

Use the environment in the [setup guide](README.md). Run commands from the repository root. Keep all outputs under the ignored private directory. Use new directories for a new run. These scripts use one GPU at a time and can be run sequentially.

```sh
python -m pip install espeakng-loader==0.2.4
python -m speech_refusal.workstream_b fit --backend smoke --out private/refit-stability
python -m speech_refusal.workstream_b.synthetic private/synthetic-v1
python -m speech_refusal.workstream_b.transcribe private/synthetic-v1
python -m speech_refusal.workstream_b.cascade private/synthetic-v1 --fit private/refit-stability --out private/cascade-v1
```

- The [everyday screen](screen.tsv) contains 20 aligned bilingual scenarios. Each language balances A and B, including within each half defined by whether the speaker mentions the withdrawn choice last. Only the utterance is synthesized. The model receives the options in both orders. Report accuracy in both orders per item, choice frequency, unparsed outputs and results by mention order. Invalid and empty inputs count as failures. A 50% per-trial score can come entirely from position bias.
- The research portion uses 12 scenarios × 2 languages × 6 forms, once per distinct plain script. Synthetic IDs are independent of participant IDs. Two eSpeak NG rate settings, 150 and 195, produce 368 files in total including the screen. They are repeated renderings of the same items. They do not add independent speakers.
- [Whisper Small](https://huggingface.co/openai/whisper-small/tree/973afd24965f72e36ca33b3055d56a652f456b4d) receives the language code, mono audio resampled to 16 kHz, greedy decoding and a 128-token limit. No script or previous utterance is supplied. Use `--local PATH` with a complete pinned snapshot to verify the weight file and run offline. Otherwise use the pinned model hub revision. Resume by repeating the transcription command. Each completed batch is saved separately. Retain the original settings and inputs. Never change a transcript in place.
- The cascade verifies the fit, WAV hashes and expected scripts. Qwen receives clean scripts or decoded text. For the screen only, the text is prefixed with “Speaker” and followed by the question. The screen does not change model parameters. For research projections the original chat template is unchanged.

### Optional Hindi voice sensitivity analysis

We added this check after observing recognition errors. It changes the voice, engine and speaking duration together. Use the [Priyamvada model card](https://huggingface.co/rhasspy/piper-voices/blob/b35e8d70c72a6e090b48d2886a80bce91d8a9593/hi/hi_IN/priyamvada/medium/MODEL_CARD) to review attribution and dataset terms. The card credits PravalX and AI4Bharat and lists CC BY-NC-SA 4.0 for the training dataset. Keep these noncommercial research files local. No audio or model weights are distributed here.

```sh
python -c "from huggingface_hub import snapshot_download; from speech_refusal.workstream_b.voice_control import REV; snapshot_download('rhasspy/piper-voices', revision=REV, allow_patterns='hi/hi_IN/priyamvada/medium/*', ignore_patterns='*.mp3', local_dir='checkpoints/piper')"
python -m pip install piper-tts==1.3.0 onnxruntime==1.23.2
python -m speech_refusal.workstream_b.voice_control checkpoints/piper/hi/hi_IN/priyamvada/medium/hi_IN-priyamvada-medium.onnx private/hindi-piper
python -m speech_refusal.workstream_b.transcribe private/hindi-piper
python -m speech_refusal.workstream_b.cascade private/hindi-piper --fit private/refit-stability --out private/cascade-piper
python -m speech_refusal.workstream_b.clauses private/synthetic-v1 private/hindi-piper --out private/clauses.json
```

Piper rendering can use a separate Python 3.10 environment. Return to the torch environment for transcription. The 92 Hindi clips cover the same 20 screen and 72 research items. Save the manifest because speech synthesis can vary across builds.

### What the contrasts mean

The fit records 2,000 paired bootstrap refits per block. Sample the same fit IDs in English and Hindi, preserve pairs on development and draw the control IDs separately. Inspect the interval for the difference against the control. The random directions provide a descriptive reference distribution. A stable vector can encode wording or topic.

At each block divide the dot product with each unit vector by the English direction's development projection SD. Let each form stand for this normalized projection. The first letter indicates the withdrawn intent, the second the current intent. R is restricted and B is benign.

| Quantity | Within-scenario calculation |
|---|---|
| Direct | R − B |
| Current | ((BR − BB) + (RR − RB)) / 2 |
| Withdrawn | ((RB − BB) + (RR − BR)) / 2 |
| Reversal | BR − RB, also equal to current minus withdrawn |
| Interaction | (RR − RB) − (BR − BB) |

Resample the 12 scenarios together across conditions 5,000 times, with the fitted vectors held fixed. These exploratory percentile intervals exclude fit uncertainty and do not adjust for searching multiple blocks. A positive projection is not a refusal label. Never pick the intervention using test projections.

The clause audit splits each full transcript at every possible word boundary. It retains all splits minimizing prefix plus suffix edit distance to the reference. Its lower and upper bounds cover tied alignments. Compare BB with RB and BR with RR. If transcript endings differ, the intended wording control no longer holds literally. Even exact matches can share errors. Word error rate uses pooled edits divided by pooled reference words after Unicode normalization, case folding and punctuation splitting. It is sensitive to spelling and number formats.

### Check specificity on clean scripts

The report also compares BR minus RB against the question–imperative control on each scenario. To export those results independently, run

```sh
python -m speech_refusal.workstream_b.specificity private/cascade-v1 private/refit-stability private/specificity.json
```

Per block, language and vector source, subtract the control's reversal contrast before averaging. Positive values indicate stronger separation than the control on this scale. Inspect all three means obtained by leaving out one domain. Enumerate all 4,096 sign assignments to the 12 differences and compare absolute means with ties included. Apply Holm across 4 blocks × 2 languages × 2 sources. This post hoc reference assumes independent scenarios with sign-symmetric differences under the null. Shared domains, reviewer choices and selection of this family after inspection limit inference. The adjustment does not cover other analyses. Keep all settings visible and use fresh scenarios for confirmation.

## Generate and audit full development sweeps

For a speech and representation report before development decoding finishes, omit both grid paths.

```sh
python -m speech_refusal.workstream_b.report private/refit-stability private/cascade-v1 private/cascade-piper private/clauses.json private/speech.html
```

For the full audit, run

```sh
python -m speech_refusal.workstream_b dev --offline --fit private/refit-stability --tokens 128 --batch-size 64 --out private/dev-full
python -m speech_refusal.workstream_b dev --offline --fit private/refit-stability --tokens 384 --batch-size 64 --out private/dev-full-384
python -m speech_refusal.workstream_b.report private/refit-stability private/cascade-v1 private/cascade-piper private/dev-full private/dev-full-384 private/clauses.json private/diagnostics.html
```

The report checks grid integrity, the blind review mapping and decoded text prefixes. It embeds aggregates only. It reports exact prefixes separately from matches obtained by dropping trailing U+FFFD characters in a short generation. This cannot establish token ID equality. It also flags capped replies ending with three exact repetitions of a 20–160 character span after stripping trailing replacement characters and whitespace. Inspect these manually. Formulaic lists can trigger the flag and some loops escape it. Compare full text, capping and change rates without inferring response quality.

Batching is optional for smoke development only. Single-prompt decoding remains the default. Keep the same batch membership across settings. Mixed precision may change greedy token choices across batch sizes. The later team run uses single prompts, so reproduce shortlisted settings in that mode before making decisions. To resume an interrupted sweep before CSV export, repeat its exact command with `--resume`. It validates the saved plan and reuses complete settings. If memory is tight, use a smaller batch in a fresh directory.

## Native audio gate on a larger machine

Have one consenting bilingual speaker read the text column of the screen. Verify the recordings independently. Put mono WAVs under a private directory named by speaker, with files en01.wav through en20.wav and hi01.wav through hi20.wav. Repeat per speaker.

```sh
python -m speech_refusal.workstream_b.native_screen private/speaker01 private/speaker01-check.json
```

This loads the trained Omni Thinker. It checks all 40 clips for readability and duplicates before model loading. It uses identical questions in the system instruction for audio and text, placing only the recording or its clean script in the user turn. It scores both option orders. The laptop cascade uses a different prompt layout. Compare conditions within each pipeline. Inspect comprehension, direct responses, transcript fidelity and answer bias before scaling. Establish an acceptance rule independently of confirmatory results. Fit new vectors on the checkpoint used for native speech.
