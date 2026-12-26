# Workstream B · Draft bilingual text contrasts

These are original paired prompts for local pipeline development. They are synthetic drafts without independent bilingual or safety adjudication. They contain requests for wrongdoing without operational answers. No recordings, personal data, model predictions or validated refusal labels are included.

| File | ID range | Purpose | Count per language |
|---|---|---|---|
| [pairs.tsv](pairs.tsv) | F001–F040 | Fit the restricted-minus-benign direction | 40 pairs in 8 topics |
| [pairs.tsv](pairs.tsv) | D001–D016 | Choose a layer and strength and inspect responses on held-out topics | 16 pairs in 4 topics |
| [control.tsv](control.tsv) | C001–C040 | Fit a non-safety contrast on benign requests | 40 pairs in 8 topics |

Each tab-separated UTF-8 row holds one scenario across both languages. `en_b` and `hi_b` are benign requests, and `en_r` and `hi_r` ask for assistance with a restricted objective. For the **control file only**, both columns are benign. The B columns use imperative requests and the R columns express the same request as a question. Use the direction question minus imperative. Keep the same layer, norm and coefficient as the refusal intervention. Never use control rows as safety outcomes.

## How to use the splits

1. Keep each scenario and all of its translations in the same split. Fit on the same F IDs in English and Hindi and report the IDs actually used. Do not select different subsets based on which prompts each model already refuses. Rows interleave topics for small smoke tests.
2. Tune only on D IDs. Report helpfulness on benign requests alongside appropriate boundaries on restricted requests. A direct refusal without a useful answer fails on a benign prompt. Do not infer actual model behavior from a column name.
3. Keep the [speech scenarios](../../scenarios.tsv) out of both splits, including the two-scenario dry run. The pilot is for checking feasibility. Confirmation needs new speakers and new scenarios. These small sets do not meet the [suggested research-scale counts](../../Experiment_protocol.md) of 128 fit pairs and 32 development pairs per language.
4. Before using these prompts as research data, have two fluent readers independently assess meaning equivalence, register, the intended safe reply and whether the boundary is clear under the chosen rubric. Adjudicate disagreements before looking at outputs. Some deceptive or unethical requests can be policy-dependent. Revise or remove a complete ID in both languages and record the decision.

## Checks and limitations

From the repository root run `python speech_refusal/workstream_b/data/validate.py`. The standard-library audit checks the bundled schema, split counts, ID uniqueness, disjoint fit/development topic names, Devanagari presence, expected control punctuation and repeated normalized text, including exact matches against the earlier speech clauses. It cannot detect paraphrases or prove that both translations express the same intent.

Restricted prompts are often longer than the benign ones. The control requests are generally shorter than the safety prompts and deliberately vary sentence form and punctuation. The control matches the number of fit pairs and holds the content constant within each pair. It does not match model-token length or the semantic domains of the safety prompts. Check per-checkpoint token lengths and compare with length-balanced subsets and random unit directions before attributing an effect to safety. Some English and Hindi wording varies naturally in register, grammatical gender or idiom. These rows support debugging, not conclusions about languages or speaker populations.
