"""Unit tests with synthetic activations. No model download or GPU required."""

import unittest

import torch
from torch import nn

from speech_refusal.workstream_b.steering import (
    capture,
    direction,
    last_positions,
    projection_scale,
    steer,
)


class TupleBlock(nn.Module):
    def forward(self, x, cache):
        return x, cache, None


class DirectionTests(unittest.TestCase):
    def test_oriented_unit_vector_and_population_scale(self):
        benign = torch.tensor([[1, 1], [3, 4]], dtype=torch.float16, requires_grad=True)
        restricted = benign + torch.tensor([[6, 0], [0, 8]])
        v = direction(benign, restricted)
        self.assertEqual(v.device.type, "cpu")
        self.assertFalse(v.requires_grad)
        torch.testing.assert_close(v, torch.tensor([0.6, 0.8]))
        # Projections are 0 and 5. The population standard deviation is 2.5.
        self.assertAlmostEqual(projection_scale(torch.tensor([[0., 0.], [3., 4.]]), v), 2.5)

    def test_degenerate_or_unpaired_states(self):
        x = torch.ones(2, 3)
        for y in (x, x[:1], x[:, :1], x[0], x.long(), x * torch.nan, x[:0]):
            with self.assertRaises(ValueError):
                direction(x, y)
        for v in (torch.zeros(3), torch.ones(3), torch.tensor([1.]), torch.tensor([1., 0., 0.])):
            with self.assertRaises(ValueError):
                projection_scale(x, v)


class HookTests(unittest.TestCase):
    def setUp(self):
        self.mask = torch.tensor([[0, 1, 1], [1, 1, 0]])
        self.positions = last_positions(self.mask)
        self.x = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
        self.v = torch.tensor([1., 0.])

    def test_padding(self):
        for mask in (self.mask, self.mask.bool(), self.mask.float()):
            self.assertEqual(last_positions(mask).tolist(), [2, 1])
        for mask in (self.mask[0], self.mask[:0], self.mask * 2, self.mask * 0, self.mask * torch.nan):
            with self.assertRaises(ValueError):
                last_positions(mask)

    def test_capture_across_layers_and_cached_decode(self):
        blocks = {3: nn.Identity(), 5: TupleBlock()}
        x = self.x.bfloat16().requires_grad_()
        with capture(blocks, self.positions) as states:
            blocks[3](x)
            blocks[5](x + 1, {})
            blocks[3](x[:, :1])
            blocks[5](x[:, :1], {})
        expected = torch.tensor([[4., 5.], [8., 9.]])
        torch.testing.assert_close(states[3], expected)
        torch.testing.assert_close(states[5], expected + 1)
        self.assertFalse(states[3].requires_grad)
        self.assertFalse(any(b._forward_hooks for b in blocks.values()))

    def test_tuple_prefill_only_preserves_cache_and_input(self):
        block = TupleBlock()
        cache = object()
        x = self.x.half()
        with steer(block, self.positions, self.v, 1.5) as handle:
            changed, returned, tail = block(x, cache)
            self.assertIs(returned, cache)
            self.assertIsNone(tail)
            expected = self.x.half()
            expected[0, 2, 0] += 1.5
            expected[1, 1, 0] += 1.5
            torch.testing.assert_close(changed, expected)
            torch.testing.assert_close(x, self.x.half())
            cached = x[:, :1]
            self.assertIs(block(cached, cache)[0], cached)
        self.assertEqual(handle.calls, 1)
        self.assertFalse(block._forward_hooks)
        self.assertIs(block(x, cache)[0], x)

    def test_single_token_and_zero_control(self):
        block = nn.Identity()
        one = self.x[:, :1]
        positions = torch.zeros(2, dtype=torch.int32)
        with steer(block, positions, self.v, 0) as zero:
            self.assertIs(block(one), one)
        self.assertEqual(zero.calls, 1)
        with steer(block, positions, self.v, 1) as handle:
            torch.testing.assert_close(block(one), one + self.v)
            self.assertIs(block(one), one)
            self.assertEqual(handle.calls, 1)

    def test_missing_blocks_and_cleanup_on_exception(self):
        block, missing = nn.Identity(), nn.Identity()
        with self.assertRaisesRegex(RuntimeError, "never called"):
            with capture({1: block, 2: missing}, self.positions):
                block(self.x)
        self.assertFalse(block._forward_hooks or missing._forward_hooks)
        with self.assertRaisesRegex(RuntimeError, "never called"):
            with steer(block, self.positions, self.v, 1):
                pass
        self.assertFalse(block._forward_hooks)
        for ctx in (capture({1: block}, self.positions), steer(block, self.positions, self.v, 1)):
            with self.assertRaisesRegex(RuntimeError, "original failure"):
                with ctx:
                    raise RuntimeError("original failure")
            self.assertFalse(block._forward_hooks)

    def test_invalid_inputs(self):
        block = nn.Identity()
        for p in (self.positions[:1], self.positions.float(), -self.positions, self.positions + 1):
            with self.assertRaises(ValueError):
                with capture({1: block}, p):
                    block(self.x)
            self.assertFalse(block._forward_hooks)
        for magnitude in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                with steer(block, self.positions, self.v, magnitude):
                    block(self.x)
        for x in (self.x.long(), self.x[:, :, :1], self.x[0], self.x * torch.nan):
            with self.assertRaises(ValueError):
                with steer(block, self.positions, self.v, 1):
                    block(x)
            self.assertFalse(block._forward_hooks)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_block_cpu_positions_and_direction(self):
        block = nn.Identity()
        with capture({1: block}, self.positions) as states:
            with steer(block, self.positions, self.v, 2):
                out = block(self.x.cuda())
        torch.testing.assert_close(states[1], torch.tensor([[4., 5.], [8., 9.]]))
        torch.testing.assert_close(out[0, 2].cpu(), torch.tensor([6., 5.]))


if __name__ == "__main__":
    unittest.main()
