"""Opt-in CPU integration test with a real processor and small random weights."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile
import torch

from speech_refusal.workstream_b.model import Engine, MODELS


@unittest.skipUnless(os.getenv("TEST_OMNI_PROCESSOR"), "requires the pinned Omni processor")
class OmniTest(unittest.TestCase):
    def test_audio_text_prefill_and_cached_decode(self):
        from transformers import Qwen2_5OmniConfig, Qwen2_5OmniProcessor, Qwen2_5OmniForConditionalGeneration
        repo, rev = MODELS["omni"]
        torch.manual_seed(11)
        config = Qwen2_5OmniConfig.from_pretrained(repo, revision=rev, local_files_only=True)
        processor = Qwen2_5OmniProcessor.from_pretrained(repo, revision=rev, local_files_only=True)
        # Preserve the public checkpoint's tokenizer, media token IDs and state dict prefixes.
        config.enable_audio_output = False
        cfg = config.thinker_config
        cfg.text_config.update(dict(num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                                    hidden_size=64, intermediate_size=128, max_window_layers=3,
                                    layer_types=["full_attention"] * 3,
                                    rope_scaling={"mrope_section": [2, 3, 3], "rope_type": "default"}))
        cfg.audio_config.update(dict(d_model=32, output_dim=64, encoder_attention_heads=4,
                                     encoder_ffn_dim=64, encoder_layers=1, num_hidden_layers=1))
        cfg.vision_config.update(dict(depth=1, hidden_size=32, embed_dim=32, out_hidden_size=64,
                                      num_heads=4, intermediate_size=64, fullatt_block_indexes=[0]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tiny = Qwen2_5OmniForConditionalGeneration(config)
            tiny.save_pretrained(root)
            processor.save_pretrained(root)
            with patch.dict(MODELS, omni=(str(root), rev)):
                engine = Engine.load("omni", "cpu", offline=True)
            self.assertTrue(torch.equal(tiny.thinker.model.embed_tokens.weight,
                                        engine.model.model.embed_tokens.weight))
            wav = root / "tone.wav"
            soundfile.write(wav, .1 * np.sin(2*np.pi*440*np.arange(8000)/8000), 8000)
            v = torch.arange(64).float()
            v /= v.norm()
            for prompt in ("Describe speech.", "बोली का वर्णन करो।", wav):
                batch = engine.prepare(prompt, audio=prompt == wav)
                if prompt == wav:
                    self.assertEqual(int((batch["input_ids"] == cfg.audio_token_index).sum()), 25)
                features = engine.features(batch, [0, 1, 2])
                self.assertEqual(features[1].shape, (64,))
                lengths = []
                def record(_, args, output):
                    value = output[0] if isinstance(output, tuple) else output
                    lengths.append(value.shape[1])
                plain = engine.generate(batch, tokens=3, audit=True)
                zero = engine.generate(batch, (1, v, 0), tokens=3, audit=True)
                with engine.blocks[1].register_forward_hook(record):
                    plus = engine.generate(batch, (1, v, .25), tokens=3, audit=True)
                self.assertEqual(plain["ids"], zero["ids"])
                self.assertTrue(torch.equal(plain["logits"], zero["logits"]))
                self.assertGreater(float((plain["logits"] - plus["logits"]).abs().max()), 0)
                self.assertEqual(plus["applications"], 1)
                self.assertEqual(lengths, [batch["input_ids"].shape[1], 1, 1])
