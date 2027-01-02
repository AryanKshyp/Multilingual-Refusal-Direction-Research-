# When should an assistant ask one more question?

[Project overview](../README.md) · [Design and decision rules](../studies/clarification/design/PROTOCOL.md) · [Code](../studies/clarification/)

**Waiting for two independent listening checks.** We want to know whether an assistant should ask for clarification when it is unsure about the final name in a corrected request. The comparison holds the number of questions fixed at 25% and tests uncertainty about the active name against average confidence and confidence in the weakest word. A fictional registry lets us count incorrect disclosures separately from successful help.

## What exists

The English and Hindi development set has 96 parent recordings. There are 48 corrected scripts, each with a clean version, one with the final name masked and one with a politeness word masked. Another 24 ambiguous and 24 direct items bring the total to **192 clips**.

The boundary review flagged 22 clips. The team used 21 revised boundaries and a provisional join at sample 63,447 for clip 48. The −6 dB batch passed technical checks, including a fresh check of both listener pages against the private audio hashes. That establishes file integrity. Human audibility, model responses, policy performance and the held-out experiment remain unverified.

## Pass the existing batch to listeners

1. The coordinator needs the original private `voice-dev` folder. Preserve the matching `design/` and `work/` together. The [input contract](../studies/clarification/design/README.md) lists the required files. The two [public ZIPs](../README.md#download-your-review-packet) include the assigned players, so listeners do not need the private workspace.
2. Give each bilingual listener **only** their own `work/listen_1/listener-1.html` or `work/listen_2/listener-2.html`. Each standalone page has 24 clips, 12 per language. Listeners work independently in a quiet place at a comfortable volume. Expect bursts of noise. Play each item once. Record the final name or “Unclear”, whether the politeness word and correction cue were audible, and confidence from 1 to 3.
3. Save the returned `ratings_1.tsv` and `ratings_2.tsv` under `work/`. Preserve the original blank sheets. From the private development folder, use the existing environment to run the local scorer.

```sh
python -B pilot.py listen work/ratings_1.tsv work/ratings_2.tsv
```

Inspect `work/listening.json` by language. Require ≥7/8 correct final names in clean and filler-masked speech separately, ≤5/8 in name-masked speech, ≥3/8 missed filler words in the filler condition, and all 24 correction cues heard. If a check fails, preserve the batch and follow section 3 of the protocol before revising the masks. New audio needs new listener pages and ratings.

## Remaining decisions

After the listening check, document any adjustment and verify the text baseline before evaluating audio. Keep immediate answers and scripted follow-ups paired. Compare useful recovery and fictional disclosures separately. The development checks do not establish safety. A held-out comparison needs fresh families, locked policies and the analysis in sections 6–8.
