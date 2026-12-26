"""Fit refusal-linked directions and intervene once on the decoder prompt.

Each hook context owns one fresh, complete prefill, optionally followed by cached
decoding. Use an unshared decoder block and no concurrent forwards on the model.
Positions must index the decoder input *after* any audio token expansion.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn


def last_positions(attention_mask: Tensor) -> Tensor:
    """Return the final non-padding column per row, for either padding side."""
    if not isinstance(attention_mask, Tensor) or attention_mask.ndim != 2 or not attention_mask.numel():
        raise ValueError("expected a nonempty [batch, sequence] attention mask")
    if not ((attention_mask == 0) | (attention_mask == 1)).all():
        raise ValueError("attention mask must be binary")
    indices = torch.arange(attention_mask.size(1), device=attention_mask.device)
    positions = torch.where(attention_mask.bool(), indices, -1).amax(dim=1)
    if (positions < 0).any():
        raise ValueError("attention mask contains a fully padded row")
    return positions


def _float_cpu(x: Tensor, ndim: int) -> Tensor:
    if not isinstance(x, Tensor) or x.ndim != ndim or not x.numel() or not x.is_floating_point():
        raise ValueError(f"expected a nonempty rank-{ndim} floating point tensor")
    x = x.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(x).all():
        raise ValueError("non-finite values in vector or activations")
    return x


def _unit(vector: Tensor) -> Tensor:
    v = _float_cpu(vector, 1)
    if not math.isclose(float(v.norm()), 1.0, abs_tol=1e-4):
        raise ValueError("expected a unit direction vector")
    return v


def direction(benign: Tensor, restricted: Tensor) -> Tensor:
    """Return the normalized restricted-minus-benign contrast from paired rows."""
    benign, restricted = _float_cpu(benign, 2), _float_cpu(restricted, 2)
    if benign.shape != restricted.shape:
        raise ValueError("expected aligned [pairs, hidden] activations")
    delta = (restricted - benign).mean(dim=0)
    norm = float(delta.norm())
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("no finite nonzero direction in this contrast")
    return delta / norm


def projection_scale(states: Tensor, vector: Tensor) -> float:
    """Calibrate scale once per layer on the English development projections."""
    states, vector = _float_cpu(states, 2), _unit(vector)
    if states.size(1) != vector.numel():
        raise ValueError("projection width mismatch")
    scale = float((states @ vector).std(correction=0))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("development projections must have finite positive spread")
    return scale


def _positions(positions: Tensor) -> Tensor:
    if (not isinstance(positions, Tensor) or positions.ndim != 1 or not positions.numel()
            or positions.dtype not in (torch.int32, torch.int64)):
        raise ValueError("expected a nonempty integer vector of token positions")
    positions = positions.detach().to("cpu", dtype=torch.long).clone()
    if (positions < 0).any():
        raise ValueError("negative prompt position")
    return positions


def _select(output, positions: Tensor):
    hidden = output[0] if isinstance(output, tuple) and output else output
    if (not isinstance(hidden, Tensor) or hidden.ndim != 3 or not hidden.is_floating_point()
            or hidden.size(2) == 0):
        raise ValueError("decoder block must return [batch, sequence, hidden] or a tuple starting with it")
    if hidden.size(0) != positions.numel() or int(positions.max()) >= hidden.size(1):
        raise ValueError("prompt positions do not match decoder batch or sequence length")
    indices = torch.arange(hidden.size(0), device=hidden.device), positions.to(hidden.device)
    return hidden, indices


@contextmanager
def capture(blocks: dict[int, nn.Module], positions: Tensor):
    """Capture the first forward at each selected block, detached to CPU float32."""
    positions = _positions(positions)
    if not blocks or len(set(map(id, blocks.values()))) != len(blocks):
        raise ValueError("select at least one decoder block, without aliases")
    states = {}

    def recorder(layer):
        def hook(_module, _inputs, output):
            if layer not in states:
                hidden, indices = _select(output, positions)
                states[layer] = _float_cpu(hidden[indices], 2)
        return hook

    with ExitStack() as stack:
        for index, block in blocks.items():
            stack.enter_context(block.register_forward_hook(recorder(index)))
        yield states
        missing = blocks.keys() - states.keys()
        if missing:
            raise RuntimeError(f"selected blocks never called: {sorted(missing)}")


@dataclass
class _Intervention:
    calls: int = 0


@contextmanager
def steer(block: nn.Module, positions: Tensor, vector: Tensor, magnitude: float):
    """Add a nonnegative multiple of the direction at each last prompt token.

    The returned counter tracks prompt applications, including the zero control.
    Cached decode calls are untouched, even when the prompt has only one token.
    """
    positions = _positions(positions)
    vector = _unit(vector).clone()
    magnitude = float(magnitude)
    if not math.isfinite(magnitude) or magnitude < 0:
        raise ValueError("magnitude must be finite and nonnegative")
    handle = _Intervention()

    def hook(_module, _inputs, output):
        if handle.calls:
            return
        hidden, indices = _select(output, positions)
        if vector.numel() != hidden.size(2):
            raise ValueError("direction width does not match decoder hidden size")
        handle.calls += 1
        if magnitude == 0:
            return
        # Only round to the model dtype after summing. Do not mutate residuals
        # that other layers or hooks may still reference.
        updated = (hidden[indices].float() + (magnitude * vector).to(hidden.device)).to(hidden.dtype)
        if not torch.isfinite(updated).all():
            raise ValueError("non-finite steered residual")
        result = hidden.clone()
        result[indices] = updated
        return (result, *output[1:]) if isinstance(output, tuple) else result

    with block.register_forward_hook(hook):
        yield handle
        if handle.calls == 0:
            raise RuntimeError("selected intervention block was never called")
