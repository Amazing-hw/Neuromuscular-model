"""Causal spectral features for the 2 kHz, 16-electrode canonical stream."""
import math

import torch
from torch import nn
from torch.nn import functional as F


# Width per electrode, before a shared linear projection. The primary pair
# uses identical projection weights and consumes the same initialization RNG.
FRONTENDS = {"waveform": 40, "spectral": 40, "logspec": 40, "triband": 16,
             "mpf_local": 24, "mpf_log": 24}


def input_width(kind, patch_samples):
    if not isinstance(kind, str) or kind not in FRONTENDS:
        raise ValueError(f"invalid input_frontend {kind!r}, expected one of {list(FRONTENDS)}")
    if kind == "waveform":
        return patch_samples
    if patch_samples != 40:
        raise ValueError("spectral input frontends require 40-sample patches at 2 kHz")
    return FRONTENDS[kind]


def _power_filters(wide):
    """Build normalized averages over the 10 Hz bins of a 100 ms frame."""
    hz = torch.arange(101, dtype=torch.float32) * 10
    if wide:
        # Forty equal-width intervals (0,25], ..., (975,1000].
        upper = torch.arange(1, 41) * 25
        weights = ((hz[:, None] > upper - 25) & (hz[:, None] <= upper)).float()
    else:
        def rise(start, stop):
            phase = ((hz - start) / (stop - start)).clamp(0, 1)
            return torch.sin(phase * (math.pi / 2)).square()

        # Cross-fade powers between the three nominal bands. Divide each
        # support into four sub-bands to keep within-band spectral shape.
        a, b = rise(125, 175), rise(275, 325)
        bands = [1 - a, a * (1 - b), b * (1 - rise(420, 450))]
        subbands = []
        for band, (left, right) in zip(bands, [(0, 175), (125, 325), (275, 450)]):
            edges = torch.linspace(left, right, 5)
            for lo, hi in zip(edges, edges[1:]):
                subbands.append(band * ((hz > lo) & (hz <= hi)))
        weights = torch.stack(subbands + bands, dim=1)
        weights[0] = 0  # Exclude DC consistently for band summaries and sub-bands.
    return weights / weights.sum(0)


class SpectralInput(nn.Module):
    """Extract fixed features on device. Caller removes hidden raw samples first."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.width = input_width(kind, 40)
        if kind == "waveform":
            raise ValueError("waveform uses the original patch projection")
        if kind in ("spectral", "triband", "logspec"):
            window = torch.hann_window(200, periodic=False)
            self.register_buffer("window", window / window.norm(), persistent=False)
            self.register_buffer("filters", _power_filters(kind == "logspec"), persistent=False)

    def _band_power(self, x):
        # Window k ends at 40*k+39. Only the start of this H5 segment is padded.
        frames = F.pad(x, (0, 0, 160, 0)).unfold(1, 200, 40)
        tapered = (frames - frames.mean(-1, keepdim=True)) * self.window.float()
        power = torch.fft.rfft(tapered, dim=-1).abs().square()
        features = torch.log1p(power @ self.filters.float())
        if self.kind == "logspec":
            return features
        # A short energy measurement retains recent onsets attenuated by Hann.
        recent = x.unfold(1, 40, 40).square().mean(-1, keepdim=True).sqrt().log1p()
        return torch.cat((features, recent), dim=-1)

    @torch.no_grad()
    def forward(self, emg):
        if emg.ndim != 3 or emg.shape[2] != 16 or not emg.shape[1] or emg.shape[1] % 40:
            raise ValueError("spectral input requires [B,T,16] with whole 40-sample steps")
        # cuFFT cannot safely run a 200-point transform in half precision.
        with torch.autocast(emg.device.type, enabled=False):
            x = emg.float()
            if self.kind in ("triband", "logspec"):
                return self._band_power(x)
            from .mpf import mpf_features
            local = mpf_features(x, matrix_log=self.kind == "mpf_log")
            if self.kind == "spectral":
                return torch.cat((self._band_power(x), local), dim=-1)
            return local
