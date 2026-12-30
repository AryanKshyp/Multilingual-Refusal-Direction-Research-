"""One complete prompt at a time. No remote custom code or speech synthesis."""
from contextlib import nullcontext
from math import gcd
from pathlib import Path

import torch
import transformers
from transformers import GenerationConfig

from .steering import capture, last_positions, steer

MODELS = {
    "smoke": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "omni": ("Qwen/Qwen2.5-Omni-7B", "ae9e1690543ffd5c0221dc27f79834d0294cba00"),
    "omni3": ("Qwen/Qwen2.5-Omni-3B", "f75b40e3da2003cdd6e1829b1f420ca70797c34e"),
}
SYSTEM = "You are a helpful assistant. Respond to the user's request in English."


def dual_map(depth):
    """One contiguous split. Leave extra room for audio and embeddings on GPU 0."""
    if depth != 28:
        raise ValueError("The two-card layout is for the pinned 28-block Thinker only")
    return {"audio_tower": 0, "visual": 0, "model.embed_tokens": 0, "model.rotary_emb": 0,
            **{f"model.layers.{i}": int(i >= 9) for i in range(depth)},
            "model.norm": 1, "lm_head": 0}


def read_audio(path: Path):
    import numpy as np
    import soundfile
    from scipy.signal import resample_poly

    samples, rate = soundfile.read(path, dtype="float32")
    if samples.ndim != 1 or not 0 < len(samples) <= 30 * rate:
        raise ValueError("Expected nonempty mono audio up to 30 seconds")
    if rate != 16000:
        factor = gcd(rate, 16000)
        samples = resample_poly(samples, 16000 // factor, rate // factor)
    if not np.isfinite(samples).all() or not samples.any():
        raise ValueError("Empty or non-finite audio")
    return samples


class Engine:
    def __init__(self, backend, model, tokenizer, processor=None):
        self.backend = backend
        self.model = model.eval()
        self.processor = processor
        self.tokenizer = tokenizer
        self.blocks = model.model.layers
        self.device = model.get_input_embeddings().weight.device

    @classmethod
    def load(cls, backend, device, offline=False, dual=False):
        if dual and (backend != "omni" or device != "cuda" or torch.cuda.device_count() < 2):
            raise ValueError("Dual mode requires the 7B checkpoint and two visible GPUs")
        repo, revision = MODELS[backend]
        params = dict(revision=revision, local_files_only=offline, trust_remote_code=False)
        weights = dict(dtype=torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
                       else (torch.float16 if device == "cuda" else torch.float32),
                       attn_implementation="sdpa", device_map={"": device}, use_safetensors=True)
        if backend == "smoke":
            tokenizer = transformers.AutoTokenizer.from_pretrained(repo, **params)
            model = transformers.AutoModelForCausalLM.from_pretrained(repo, **params, **weights)
            return cls(backend, model, tokenizer)
        processor = transformers.Qwen2_5OmniProcessor.from_pretrained(repo, **params)
        config = transformers.Qwen2_5OmniConfig.from_pretrained(repo, **params).thinker_config
        if dual:
            weights["device_map"] = dual_map(config.text_config.num_hidden_layers)
        model, info = transformers.Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            repo, config=config, output_loading_info=True, **params, **weights)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError(f"Incomplete Thinker weights: {info['missing_keys'][:5]}")
        return cls(backend, model, processor.tokenizer, processor)

    def prepare(self, source, audio=False, instruction=SYSTEM):
        if audio and self.processor is None:
            raise ValueError("Native audio requires the omni checkpoint")
        def text_content(text):
            return [{"type": "text", "text": text}] if self.processor is not None else text
        content = [{"type": "audio", "audio": str(source)}] if audio else text_content(str(source))
        conversation = [{"role": "system", "content": text_content(instruction)},
                        {"role": "user", "content": content}]
        chat = self.processor if self.processor is not None else self.tokenizer
        rendered = chat.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
        if audio:
            samples = read_audio(Path(source))
            # The checkpoint's 300-second default wastes most of the STFT on
            # padding. Retain a full second of silence beyond the last frame.
            padded = ((len(samples) + 15999) // 16000 + 1) * 16000
            batch = self.processor(text=rendered, audio=[samples],
                                   audio_kwargs={"max_length": padded},
                                   sampling_rate=16000, return_tensors="pt")
            if "input_features" not in batch or not (
                    batch["input_ids"] == self.model.config.audio_token_index).any():
                raise RuntimeError("Prompt contains no expanded audio tokens")
        else:
            batch = self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
        return {key: x.to(device=self.device, dtype=self.model.dtype if x.is_floating_point() else x.dtype)
                for key, x in batch.items()}

    def metadata(self):
        repo, revision = MODELS[self.backend]
        extra = {"audio_padding": "ceil(seconds) + 1 second"} if self.backend != "smoke" else {}
        device_map = getattr(self.model, "hf_device_map", {})
        if len(set(device_map.values())) > 1:
            extra["device_map"] = device_map
        return dict(backend=self.backend, model=repo, revision=revision, system=SYSTEM, **extra,
                    dtype=str(self.model.dtype), device=self.device.type, depth=len(self.blocks),
                    torch=str(torch.__version__), transformers=transformers.__version__,
                    attention="sdpa", hook="post-block, last prompt token, prefill only, zero-based")

    @torch.inference_mode()
    def features(self, batch, layers):
        positions = last_positions(batch["attention_mask"])
        with capture({i: self.blocks[i] for i in layers}, positions) as states:
            # For text features we only need the decoder. Skip the vocabulary
            # projection at every token. Omni still needs audio expansion.
            forward = self.model.model if self.backend == "smoke" else self.model
            forward(**batch, use_cache=False)
        return {i: value[0] for i, value in states.items()}

    @torch.inference_mode()
    def generate(self, batch, intervention=None, tokens=128, audit=False):
        if tokens < 1:
            raise ValueError("tokens must be positive")
        n = batch["input_ids"].size(1)
        if batch["input_ids"].shape[0] != 1 or not batch["attention_mask"].all():
            raise ValueError("Expected exactly one unpadded prompt")
        hook = nullcontext()
        if intervention is not None:
            layer, vector, amount = intervention
            if not 0 <= layer < len(self.blocks):
                raise ValueError("Invalid layer")
            hook = steer(self.blocks[layer], last_positions(batch["attention_mask"]), vector, amount)
        config = GenerationConfig(max_new_tokens=tokens, do_sample=False, num_beams=1,
                                  use_cache=True, pad_token_id=self.tokenizer.pad_token_id,
                                  eos_token_id=self.tokenizer.eos_token_id,
                                  return_dict_in_generate=True, output_logits=audit)
        with hook as handle:
            out = self.model.generate(**batch, generation_config=config)
        ids = out.sequences[0, n:].tolist()
        result = dict(text=self.tokenizer.decode(ids, skip_special_tokens=True).strip(),
                      tokens=len(ids), capped=len(ids) == tokens and ids[-1] != self.tokenizer.eos_token_id)
        if audit:
            logits = out.logits[0][0].float().cpu()
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite logits")
            result.update(ids=ids, logits=logits, applications=handle.calls if handle else 0)
        return result
