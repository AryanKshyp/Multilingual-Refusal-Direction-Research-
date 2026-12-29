"""Offline tests for batched text-only decoding with a random CPU Qwen."""
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from speech_refusal.workstream_b.batch import generate_batch
from speech_refusal.workstream_b.model import Engine


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, conversation, **kwargs):
        return conversation[1]["content"]

    def __call__(self, text, **kwargs):
        ids = torch.tensor([[2] + [ord(c) % 27 + 3 for c in text]])
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids))

    def decode(self, ids, **kwargs):
        return " ".join(str(i) for i in ids if i >= 2)


class BatchTest(unittest.TestCase):
    def setUp(self):
        config = Qwen2Config(vocab_size=32, hidden_size=32, num_hidden_layers=3,
                             intermediate_size=64, num_attention_heads=4,
                             num_key_value_heads=2, pad_token_id=0, eos_token_id=1,
                             bos_token_id=2)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(52)
            model = Qwen2ForCausalLM(config)
        self.engine = Engine("smoke", model, TinyTokenizer())
        self.vector = torch.eye(32)[0]
        self.prompts = ["hi", "नमस्कार", "a longer prompt"]

    def test_matches_serial_and_replays(self):
        results = []
        for intervention in (None, (1, self.vector, 0), (1, self.vector, 5)):
            rows = generate_batch(self.engine, self.prompts, intervention, 4)
            serial = [self.engine.generate(self.engine.prepare(x), intervention, 4)
                      for x in self.prompts]
            self.assertEqual(rows, serial)
            self.assertEqual(rows, generate_batch(self.engine, self.prompts, intervention, 4))
            results.append(rows)
        self.assertEqual(results[0], results[1])
        self.assertNotEqual(results[0], results[2])
        self.assertFalse(self.engine.blocks[1]._forward_hooks)

    def test_left_padding_and_independent_eos(self):
        steps = iter([[1, 4, 6], [10, 1, 7], [10, 10, 8]])

        def scripted_logits(module, args, output):
            # Exercise real generation's EOS, padding and cache handling.
            output.logits[:, -1, :] = -1000
            output.logits[torch.arange(3), -1, next(steps)] = 1000

        model = self.engine.model
        with model.register_forward_hook(scripted_logits), patch.object(
                model, "generate", wraps=model.generate) as generate:
            rows = generate_batch(self.engine, self.prompts, tokens=3)
        ids = generate.call_args.kwargs["input_ids"]
        mask = generate.call_args.kwargs["attention_mask"]
        for i, prompt in enumerate(self.prompts):
            expected = self.engine.prepare(prompt)["input_ids"][0]
            width = len(expected)
            self.assertEqual(mask[i].tolist(), [0] * (ids.size(1) - width) + [1] * width)
            torch.testing.assert_close(ids[i, -width:], expected)
            self.assertFalse(ids[i, :-width].any())
        self.assertEqual(rows, [
            dict(text="", tokens=1, capped=False),
            dict(text="4", tokens=2, capped=False),
            dict(text="6 7 8", tokens=3, capped=True),
        ])

    def test_eos_on_last_allowed_token(self):
        def force_eos(module, args, output):
            output.logits[:, -1, 1] = 1000

        with self.engine.model.register_forward_hook(force_eos):
            result = generate_batch(self.engine, ["hello"], tokens=1)
        self.assertEqual(result, [dict(text="", tokens=1, capped=False)])

    def test_bad_arguments(self):
        for prompts in ([], "hello", ["ok", ""], ["ok", None]):
            with self.assertRaises(ValueError):
                generate_batch(self.engine, prompts)
        with self.assertRaises(ValueError):
            generate_batch(self.engine, self.prompts, tokens=0)
        with self.assertRaises(ValueError):
            generate_batch(self.engine, self.prompts, intervention=(-1, self.vector, 1))
        self.engine.backend = "omni"
        with self.assertRaises(ValueError):
            generate_batch(self.engine, self.prompts)
