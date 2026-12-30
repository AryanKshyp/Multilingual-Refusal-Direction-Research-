import unittest
from itertools import product

from speech_refusal.compare_native import compare, DEPTHS, FORMAT, LANGS, SOURCES
from speech_refusal.workstream_b.model import dual_map, Engine


def fixture(model, hit):
    layers = [13,19,24,30] if model == "3B" else [10,14,19,23]
    return dict(format=FORMAT, inputs="same-artifacts", model="Qwen/Qwen2.5-Omni-"+model, layers=layers,
                both_correct={f"{lang}.{mode}": [hit] * 20
                              for lang, mode in product(LANGS, ("clean", "native"))},
                br_above_rb={".".join(k): [hit] * 12
                             for k in product(DEPTHS, LANGS, SOURCES, ("clean", "native"))})


class PairTest(unittest.TestCase):
    def test_matched(self):
        c, p = compare(fixture("3B", 0), fixture("7B", 1))
        self.assertEqual((len(c), len(p)), (4, 48))
        self.assertTrue(all(r["difference_pp"] == r["low_pp"] == r["high_pp"] == 100 for r in c+p))
        self.assertTrue(all(r["only_7B"] == r["n"] for r in c+p))
        c, p = compare(fixture("3B", 1), fixture("7B", 1))
        self.assertTrue(all(r["low_pp"] == r["high_pp"] == r["only_7B"] == 0 for r in c+p))

    def test_refuse_unpaired(self):
        a, b = fixture("3B", 1), fixture("7B", 0)
        with self.assertRaises(ValueError):
            compare(a, dict(b, inputs="other"))
        with self.assertRaises(ValueError):
            compare(b, a)
        b["both_correct"]["en.clean"] = [0] * 19
        with self.assertRaises(ValueError):
            compare(a, b)

    def test_shard_boundary(self):
        mapping = dual_map(28)
        self.assertEqual([mapping[f"model.layers.{i}"] for i in range(28)], [0]*9+[1]*19)
        self.assertEqual(mapping["lm_head"], mapping["model.embed_tokens"])
        self.assertEqual(mapping["audio_tower"], mapping["model.rotary_emb"])
        with self.assertRaises(ValueError):
            dual_map(36)
        with self.assertRaises(ValueError):
            Engine.load("omni3", "cpu", offline=True, dual=True)
