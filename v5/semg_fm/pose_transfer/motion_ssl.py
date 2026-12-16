"""Signal-only prediction of changes in per-electrode EMG envelopes."""
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def normalize_horizons(horizons):
    """Return an unambiguous checkpoint order for the linear heads."""
    if (not isinstance(horizons, Sequence) or isinstance(horizons, (str, bytes, bytearray))
            or not horizons or any(type(h) is not int or h < 1 for h in horizons)
            or len(set(horizons)) != len(horizons)):
        raise ValueError("motion horizons must be a nonempty sequence of distinct positive integers")
    return tuple(sorted(horizons))


class MotionForecast(nn.Module):
    """Predict from causal tokens and return one auxiliary loss per window.

    At anchor t and horizon h, compare the mean log envelopes of patches
    [t+1, t+h] and [t-h+1, t]. Each electrode needs its full past visible.
    The clean future is used only in the detached target.
    """

    def __init__(self, d_model, horizons):
        super().__init__()
        if type(d_model) is not int or d_model < 1:
            raise ValueError("d_model must be a positive integer")
        self.horizons = normalize_horizons(horizons)
        self.heads = nn.ModuleList(nn.Linear(d_model, 16) for _ in self.horizons)

    def forward(self, z, x, student_mask, patch_samples):
        if type(patch_samples) is not int or patch_samples < 1:
            raise ValueError("patch_samples must be a positive integer")
        if z.ndim != 3 or z.shape[-1] != self.heads[0].in_features:
            raise ValueError("expected causal tokens [B,N,d_model]")
        batch, steps, _ = z.shape
        if steps < 2 * self.horizons[-1]:
            raise ValueError("each motion horizon needs two complete intervals")
        if x.shape != (batch, steps * patch_samples, 16):
            raise ValueError("EMG [B,N*patch_samples,16] must align with tokens")
        if student_mask is not None and (student_mask.shape != (batch, steps, 16)
                                         or student_mask.dtype != torch.bool):
            raise ValueError("student_mask must be bool [B,N,16]")

        with torch.no_grad():
            patches = x.float().unfold(1, patch_samples, patch_samples)
            log_rms = patches.square().mean(-1).sqrt().log1p()

        losses = []
        for h, head in zip(self.horizons, self.heads):
            means = log_rms.unfold(1, h, 1).mean(-1)
            change = means[:, h:] - means[:, :-h]
            estimate = head(z[:, h - 1:-h]).float()
            error = F.smooth_l1_loss(estimate, change, reduction="none", beta=1.)
            if student_mask is None:
                losses.append(error.mean((1, 2)))
            else:
                hidden = student_mask[:, :-h].unfold(1, h, 1).any(-1)
                # Keep every head in the DDP graph even on a fully masked rank.
                total = error.masked_fill(hidden, 0.).sum((1, 2))
                losses.append(total / (~hidden).sum((1, 2)).clamp_min(1))
        return torch.stack(losses).mean(0)
