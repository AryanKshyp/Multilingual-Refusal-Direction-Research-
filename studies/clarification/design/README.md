# Private input contract

[Protocol](PROTOCOL.md) · [Listener handoff](../../../docs/clarification.md)

The defaults in [common.py](../common.py) are `private/design/` and `private/work/` under the clarification study directory. To check an existing batch, point `VOICE_DESIGN` and `VOICE_WORK` to the matching original folders. Run `python -B check_handoff.py` from the parent study directory. The check reads both assignments and verifies the embedded clips.

| Private file or directory | Purpose |
|---|---|
| `design/scripts.jsonl` | 96 source scripts identified by script ID |
| `design/construction_key.tsv` | 192 clip IDs with conditions and reference targets. Coordinator only |
| `design/router_inputs.jsonl` | Matched roster and name aliases |
| `design/listen_1.tsv`, `design/listen_2.tsv` | Balanced first-pass assignments |
| `work/parents/`, `work/parents.json`, `work/spans.json`, `work/boundaries.json` | Parent waveforms, hashes and approved boundary records |
| `work/mask.json`, `work/mask-qa.json`, `work/audio.jsonl` | Mask configuration, technical checks and rendered audio manifest |
| `work/listen_1/`, `work/listen_2/` | Assigned clips, blank tagged sheets and standalone players |

The [listener](listener_template.tsv), [rating](ratings_template.tsv) and [review](review_template.tsv) templates show field names. They cannot substitute for assigned sheets. The [fixture generator](../fixture_design.py) illustrates the schemas with fabricated examples.
