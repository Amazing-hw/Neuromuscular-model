"""Training augmentation for the circular array of 16 wrist electrodes."""
from __future__ import annotations

import hashlib
from numbers import Real
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def normalize_roll_probability(value) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError("roll_probability must be a finite number in [0, 1]")
    return float(value)


def roll_windows(emg: torch.Tensor, probability: float, *, seed: int, epoch: int,
                 rank: int, batch_idx: int, mode: str) -> torch.Tensor:
    """Roll each whole window left or right by one electrode with probability p/2 each."""
    import torch  # Comparison reports only need the probability validator.

    p = normalize_roll_probability(probability)
    if not isinstance(emg, torch.Tensor) or emg.ndim != 3 or emg.shape[-1] != 16:
        raise ValueError("expected EMG [B,T,16]")
    if mode not in ("ssl", "pose"):
        raise ValueError("mode must be ssl or pose")
    for name, value in (("seed", seed), ("epoch", epoch), ("rank", rank), ("batch_idx", batch_idx)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if p == 0:
        return emg

    # Stable across restarts, independent of the global mask and dropout streams.
    key = f"{seed}:{epoch}:{rank}:{batch_idx}:{mode}".encode()
    digest = hashlib.blake2b(key, digest_size=8).digest()
    rng = torch.Generator(device=emg.device).manual_seed(int.from_bytes(digest, "little"))
    draw = torch.rand((emg.shape[0], 1, 1), device=emg.device, generator=rng, dtype=torch.float32)
    shift = (draw >= 1 - p / 2).long() - (draw < p / 2).long()
    # Broadcast a single 16-element permutation over time without a host sync.
    source = (torch.arange(16, device=emg.device) - shift) % 16
    return emg.gather(-1, source.expand_as(emg))
