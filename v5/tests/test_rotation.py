"""Window-wise electrode augmentation and its private training random stream."""
from unittest.mock import patch

import numpy as np
import pytest
import torch

from semg_fm.pose_transfer.rotation import normalize_roll_probability, roll_windows


CONTEXT = dict(seed=42, epoch=3, rank=0, batch_idx=7, mode="ssl")


def test_probability_is_a_finite_real_in_the_unit_interval():
    for value in (0, 0.25, 1):
        p = normalize_roll_probability(value)
        assert type(p) is float and p == value
    for value in (True, False, None, "0.5", [], -1e-9, 1.00001, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="roll_probability"):
            normalize_roll_probability(value)
        with pytest.raises(ValueError, match="roll_probability"):
            roll_windows(torch.zeros(1, 2, 16), value, **CONTEXT)


def test_zero_probability_returns_original_without_sampling():
    x = torch.arange(16).reshape(1, 1, 16)
    with patch.object(torch, "rand", side_effect=AssertionError("unexpected sampling")):
        assert roll_windows(x, 0, **CONTEXT) is x


def test_whole_window_uses_one_circular_shift_and_preserves_input():
    # Unique samples expose any changes in time order, sign, wraparound or batch.
    x = torch.arange(64 * 16 * 5, dtype=torch.float64).reshape(64, 16, 5).transpose(1, 2)
    original = x.clone()
    y = roll_windows(x, .5, **CONTEXT)
    assert torch.equal(x, original)
    assert y.shape == x.shape and y.dtype == x.dtype
    matches = torch.stack([(y == original.roll(s, -1)).all((1, 2)) for s in (-1, 0, 1)])
    assert matches.sum(0).eq(1).all()
    assert matches.any(1).all()


@pytest.mark.parametrize("p", [.2, .5, 1.])
def test_independent_window_frequencies(p):
    x = torch.arange(16).expand(32768, 1, 16)
    first = roll_windows(x, p, **CONTEXT)[:, 0, 0]
    # Left roll puts channel 1 first, right roll puts channel 15 first.
    rates = [(first == ch).float().mean().item() for ch in (1, 0, 15)]
    assert rates == pytest.approx([p / 2, 1 - p, p / 2], abs=.02)
    if p == 1:
        assert not (first == 0).any()
    adjacent_same = (first[1:] == first[:-1]).float().mean().item()
    assert adjacent_same == pytest.approx((1 - p) ** 2 + p ** 2 / 2, abs=.02)


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_replay_separates_ranks_batches_and_modes_without_advancing_global_rng(device):
    x = torch.arange(16, device=device, dtype=torch.float16).expand(128, 2, 16)
    cpu_rng, numpy_rng = torch.get_rng_state(), np.random.get_state()
    if device == "cuda":
        cuda_rng = torch.cuda.get_rng_state()
    original = roll_windows(x, .5, **CONTEXT)
    assert original.device == x.device and original.dtype == x.dtype
    streams = [original]
    for key, value in dict(seed=43, epoch=4, rank=1, batch_idx=8, mode="pose").items():
        other = roll_windows(x, .5, **{**CONTEXT, key: value})
        assert all(not torch.equal(previous, other) for previous in streams), key
        streams.append(other)
    assert torch.equal(original, roll_windows(x, .5, **CONTEXT))
    assert torch.equal(cpu_rng, torch.get_rng_state())
    np.testing.assert_equal(numpy_rng, np.random.get_state())
    if device == "cuda":
        assert torch.equal(cuda_rng, torch.cuda.get_rng_state())


def test_invalid_shape_or_training_context():
    for shape in ((3, 16), (2, 7, 15), (2, 16, 7), (2, 1, 7, 16)):
        with pytest.raises(ValueError, match="EMG"):
            roll_windows(torch.zeros(shape), .5, **CONTEXT)
    for key, value in dict(seed=True, epoch=-1, rank=1.5, batch_idx=-1, mode="test").items():
        with pytest.raises(ValueError, match=key):
            roll_windows(torch.zeros(1, 2, 16), .5, **{**CONTEXT, key: value})
