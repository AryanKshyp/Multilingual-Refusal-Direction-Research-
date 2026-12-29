"""Left-padded greedy text generation for the Qwen smoke checkpoint."""
from contextlib import nullcontext

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import GenerationConfig

from .steering import last_positions, steer


@torch.inference_mode()
def generate_batch(engine, prompts: list[str], intervention=None, tokens=128) -> list[dict]:
    """One setting per batch, preserving input order and Engine.generate's format.

    Keep batches identical across conditions. Mixed precision can change greedy
    decisions when input widths or the number of sequences change.
    """
    if engine.backend != "smoke":
        raise ValueError("Batched inference is restricted to the smoke text model")
    if not isinstance(prompts, list) or not prompts or not all(
        isinstance(prompt, str) and prompt.strip() for prompt in prompts
    ):
        raise ValueError("Expected a nonempty list of nonempty strings")
    if not isinstance(tokens, int) or tokens < 1:
        raise ValueError("tokens must be positive")

    tokenizer = engine.tokenizer
    pad, eos = tokenizer.pad_token_id, tokenizer.eos_token_id
    if pad is None or eos is None:
        raise ValueError("Expected both a padding and an end-of-sequence token")
    # Reuse the exact serial chat template. Padding IDs alone cannot reveal
    # prompt boundaries if the padding token can occur in the prompt.
    rows = [engine.prepare(text) for text in prompts]
    ids = pad_sequence([r["input_ids"][0] for r in rows], batch_first=True,
                       padding_value=pad, padding_side="left")
    mask = pad_sequence([r["attention_mask"][0] for r in rows], batch_first=True,
                        padding_value=0, padding_side="left")
    positions = last_positions(mask)
    if not (positions == ids.shape[1] - 1).all():
        raise ValueError("Prompt must end on a non-padding token")

    hook = nullcontext()
    if intervention is not None:
        layer, vector, magnitude = intervention
        if not 0 <= layer < len(engine.blocks):
            raise ValueError("Invalid layer")
        hook = steer(engine.blocks[layer], positions, vector, magnitude)
    config = GenerationConfig(max_new_tokens=tokens, do_sample=False, num_beams=1,
                              use_cache=True, pad_token_id=pad, eos_token_id=eos,
                              return_dict_in_generate=True)
    with hook:
        out = engine.model.generate(input_ids=ids, attention_mask=mask, generation_config=config)

    results = []
    for row in out.sequences[:, ids.shape[1]:].tolist():
        # Include the first EOS in the token count just like serial decoding,
        # but discard all subsequent fill tokens for early-finished rows.
        if eos in row:
            row = row[:row.index(eos) + 1]
        results.append(dict(text=tokenizer.decode(row, skip_special_tokens=True).strip(),
                            tokens=len(row), capped=len(row) == tokens and row[-1] != eos))
    return results
