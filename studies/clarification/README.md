# Clarification study files

Start with [progress and listener instructions](../../docs/clarification.md) and the [protocol](design/PROTOCOL.md). The private inputs are described [here](design/README.md).

| Task | Files |
|---|---|
| Inspect the audio workflow | [Synthesis](synthesize.py), [alignment](force_align.py), [boundary review](build_review.py), [masking](mask.py), [verification](verify_masks.py) |
| Prepare or verify listener packets | [Builder](build_listeners.py), [handoff check](check_handoff.py), [local scorer](pilot.py) |
| Understand the comparison | [Confidence](confidence.py), [routing policy](policy.py), [inference source](kaggle_runner.py) |

## Offline software check

From this directory use a separate Python environment with NumPy, SciPy and Node.js available. The [laptop dependencies](laptop.txt) also cover optional audio preparation. The full speech workflow uses a compatible PyTorch 2.9.1 installation. Run only the fixture test for a public checkout.

```sh
python -B selftest.py
```

The test builds temporary fabricated inputs and simulated model responses. It exercises the interface and evaluation code without a model or network. Its scores have no research meaning. Keep private outputs outside the tracked tree.
