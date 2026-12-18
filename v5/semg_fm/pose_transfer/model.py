"""Causal, channel-aware encoder and fixed-target masked signal modelling.

No channel rotation invariance is imposed: electrode identity is useful for pose.
One output token becomes available at the END of its non-overlapping patch.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from .spacetime import CausalMultiScale, RingAttention
from .spectral_input import SpectralInput, input_width


def patches(x, patch_samples):
    if x.ndim != 3 or x.shape[-1] != 16 or x.shape[1] % patch_samples:
        raise ValueError('EMG must be [B,T,16], with T divisible by patch_samples')
    return x.reshape(x.shape[0], -1, patch_samples, 16).permute(0, 1, 3, 2)


class _SpectralFusion(nn.Module):
    """Add a gated spectral residual per patch, electrode and feature."""
    def __init__(self, channel_dim):
        super().__init__()
        self.frontend = SpectralInput("spectral")
        self.projection = nn.Linear(self.frontend.width, channel_dim)
        self.gate = nn.Linear(2 * channel_dim, channel_dim)
        nn.init.constant_(self.gate.bias, -2.)  # Start close to the waveform path.

    def forward(self, waveform, emg):
        features = self.frontend(emg).to(self.projection.weight.dtype)
        spectrum = self.projection(features)
        gate = self.gate(torch.cat((waveform, spectrum), dim=-1)).sigmoid()
        return waveform + gate * spectrum


class TransferEncoder(nn.Module):
    def __init__(self, patch_samples=40, channel_dim=16, d_model=256,
                 depth=4, heads=8, dropout=0.1, ring_mixing=False, ring_stride=1,
                 input_frontend="waveform", spectral_fusion=False, ring_attention=False,
                 multiscale=False):
        super().__init__()
        for name, enabled in (("spectral_fusion", spectral_fusion), ("ring_attention", ring_attention),
                              ("multiscale", multiscale)):
            if type(enabled) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if spectral_fusion and (input_frontend != "waveform" or patch_samples != 40):
            raise ValueError("spectral_fusion requires waveform input with 40-sample patches")
        if ring_attention and ring_mixing:
            raise ValueError("ring_attention and ring_mixing are mutually exclusive")
        if patch_samples < 2 or d_model % 2 or d_model % heads:
            raise ValueError('invalid patch size or attention dimensions')
        if type(ring_stride) is not int or ring_stride not in (1, 7):
            raise ValueError('ring_stride must be 1 (local) or 7 (distant)')
        if not ring_mixing and ring_stride != 1:
            raise ValueError('nondefault ring_stride requires ring_mixing')
        self.patch_samples = patch_samples
        width = input_width(input_frontend, patch_samples)
        self.frontend = None if input_frontend == "waveform" else SpectralInput(input_frontend)
        self.patch = nn.Linear(width, channel_dim)
        self.channel_id = nn.Parameter(torch.randn(16, channel_dim) * .02)
        self.mask_token = nn.Parameter(torch.zeros(channel_dim))
        # Dilation chooses electrode-index offsets only; the tap count stays fixed.
        self.ring = (nn.Conv1d(channel_dim, channel_dim, 3, groups=channel_dim, dilation=ring_stride)
                     if ring_mixing else None)
        # Flatten in physical electrode order; averaging would erase identity.
        self.readout = nn.Linear(16 * channel_dim, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4*d_model, dropout,
                                           batch_first=True, norm_first=True, activation='gelu')
        self.temporal = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

        self.spectral_fusion = self.ring_attention = self.multiscale = None
        if spectral_fusion or ring_attention or multiscale:
            # Build after the shared backbone. Independent CPU seeds keep each
            # block identical across ablations without advancing the head RNG.
            with torch.random.fork_rng(devices=[]):
                seeds = torch.empty(3, dtype=torch.int64, device="cpu").random_().tolist()
                if spectral_fusion:
                    torch.random.default_generator.manual_seed(seeds[0])
                    self.spectral_fusion = _SpectralFusion(channel_dim)
                if ring_attention:
                    torch.random.default_generator.manual_seed(seeds[1])
                    self.ring_attention = RingAttention(channel_dim)
                if multiscale:
                    torch.random.default_generator.manual_seed(seeds[2])
                    self.multiscale = CausalMultiScale(d_model)

    def forward(self, emg, mask=None):
        cells = patches(emg, self.patch_samples)
        if mask is not None and (mask.shape != cells.shape[:-1] or mask.dtype != torch.bool):
            raise ValueError('mask must be bool [B,N,16]')
        if mask is not None and (self.frontend is not None or self.spectral_fusion is not None):
            # Redact before overlapping FFTs and neighbouring cross-spectra.
            emg = emg.masked_fill(mask.repeat_interleave(self.patch_samples, 1), 0.)
            cells = patches(emg, self.patch_samples)
        if self.frontend is None:
            x = torch.sign(cells) * torch.log1p(cells.abs())
        else:
            x = self.frontend(emg).to(self.patch.weight.dtype)
        h = self.patch(x)
        if self.spectral_fusion is not None:
            h = self.spectral_fusion(h, emg)
        if mask is not None:
            h = torch.where(mask[..., None], self.mask_token, h)
        if self.ring_attention is not None:
            h = self.ring_attention(h)
        h = h + self.channel_id
        if self.ring is not None:
            b, n, c, d = h.shape
            local = h.reshape(b*n, c, d).transpose(1, 2)
            spacing = self.ring.dilation[0]
            mixed = self.ring(F.pad(local, (spacing, spacing), mode='circular'))
            h = h + F.gelu(mixed).transpose(1, 2).reshape(b, n, c, d)
        h = self.readout(h.flatten(-2))
        if self.multiscale is not None:
            h = self.multiscale(h)
        # Explicit time position breaks the old patch-permutation symmetry.
        n, d = h.shape[1:]
        position = torch.arange(n, device=h.device, dtype=torch.float32)[:, None]
        frequency = torch.exp(torch.arange(0, d, 2, device=h.device) * (-math.log(10000.0) / d))
        pe = torch.stack(((position*frequency).sin(), (position*frequency).cos()), -1).flatten(-2)
        causal = torch.ones(n, n, device=h.device, dtype=torch.bool).triu(1)
        return self.norm(self.temporal(h + pe.to(h.dtype), mask=causal))


class _ZeroDisplacementHead(nn.Linear):
    def reset_parameters(self):
        # Start from stationary motion, keeping the paired direct head's RNG
        # stream for the subsequent optimizer run and dropout masks.
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)


class PoseDecoder(nn.Module):
    """Window-local recurrent regression; never consumes true initial pose."""
    def __init__(self, d_model, output_dim=20, hidden_dim=256, recurrent_precision='legacy_autocast',
                 pose_readout='direct'):
        super().__init__()
        if recurrent_precision not in ('legacy_autocast', 'parameter_dtype'):
            raise ValueError(f'unknown recurrent_precision: {recurrent_precision!r}')
        self.recurrent_precision = recurrent_precision
        self.gru = nn.GRU(d_model, hidden_dim, batch_first=True)
        self.angle = nn.Linear(hidden_dim, output_dim)
        if pose_readout not in ('direct', 'anchored_delta'):
            raise ValueError(f'unknown pose_readout: {pose_readout!r}')
        self.delta = _ZeroDisplacementHead(hidden_dim, output_dim) if pose_readout == 'anchored_delta' else None

    @staticmethod
    def _combine_anchors(angles, deltas):
        """Average recent absolute angles transported to the current patch end."""
        steps = angles.shape[1]
        width = min(8, steps)
        lengths = torch.arange(1, steps + 1, device=angles.device).clamp_max(width)
        offsets = torch.arange(1 - width, 1, device=angles.device)

        # The oldest available anchor uses every subsequent delta; the newest
        # uses none. A delta therefore appears once for each preceding anchor.
        multiplicity = (lengths[:, None] + offsets - 1).clamp_min(0)
        def history(values):
            return F.pad(values.float(), (0, 0, width - 1, 0)).unfold(1, width, 1)
        total = history(angles).sum(-1) + (history(deltas) * multiplicity[None, :, None, :]).sum(-1)
        return total / lengths[None, :, None]

    def forward(self, z, sample_count, patch_samples):
        # Older cuDNN RNN autocast kernels use FP16 even under BF16 autocast.
        if self.recurrent_precision == 'parameter_dtype':
            with torch.autocast(z.device.type, enabled=False):
                h, _ = self.gru(z.to(self.gru.weight_ih_l0.dtype))
        else:
            h, _ = self.gru(z)
        tokens = self.angle(h)
        if self.delta is not None:
            tokens = self._combine_anchors(tokens, self.delta(h))
        clock = torch.arange(sample_count, device=z.device)
        index = torch.div(clock + 1, patch_samples, rounding_mode='floor') - 1
        valid = index >= 0
        # Last available prediction, not interpolation toward a future token.
        return tokens[:, index.clamp(0, tokens.shape[1]-1)], valid


@torch.no_grad()
def signal_targets(emg, patch_samples, spectral_bins=8):
    """Fixed log band-power + log RMS targets; no learnable teacher to collapse."""
    x = patches(emg.float(), patch_samples)
    spectrum = torch.fft.rfft(x, dim=-1).abs().square() / patch_samples
    bands = F.adaptive_avg_pool1d(spectrum.flatten(0, 2).unsqueeze(1), spectral_bins)
    bands = bands.reshape(*x.shape[:-1], spectral_bins)
    rms = x.square().mean(-1, keepdim=True).sqrt()
    return torch.cat((torch.log1p(bands), torch.log1p(rms)), -1)


@torch.no_grad()
def long_signal_targets(emg, kind, spectral_bins):
    """One target per 200-sample nonoverlapping group and per physical electrode."""
    if kind == 'wide100':
        # Same full-Nyquist power pooling and RMS as the patch objective.
        return signal_targets(emg, 200, spectral_bins)
    if kind != 'band100':
        raise ValueError(f'unknown long spectral target: {kind!r}')
    x = patches(emg.float(), 200)
    power = torch.fft.rfft(x, dim=-1).abs().square() / 200
    # On the canonical 2 kHz grid bins are 10 Hz apart. These disjoint
    # intervals are [0,150), [150,300), and [300,450] Hz, including DC.
    low = power[..., :15].mean(-1)
    mid = power[..., 15:30].mean(-1)
    high = power[..., 30:46].mean(-1)
    rms = x.square().mean(-1).sqrt()
    return torch.log1p(torch.stack((low, mid, high, rms), dim=-1))


def spectral_target_layout(kind, patch_samples, sample_count, forecast_horizon=0):
    """Return (complete target groups, student patches per group) at 2 kHz."""
    if kind == 'patch':
        if patch_samples < 2 or sample_count % patch_samples:
            raise ValueError('patch spectral targets require whole encoder patches')
        groups, group_patches = sample_count // patch_samples, 1
    elif kind in ('wide100', 'band100'):
        if patch_samples != 40:
            raise ValueError('100 ms spectral targets require 40-sample student patches at 2 kHz')
        groups, group_patches = sample_count // 200, 5
        if groups < 3:
            raise ValueError('100 ms targets need at least three complete 200-sample groups')
    else:
        raise ValueError(f'unknown spectral target: {kind!r}')
    if groups * group_patches < 2 * forecast_horizon:
        raise ValueError('forecast horizon requires at least two complete H-patch intervals')
    return groups, group_patches


def _legacy_mask(batch, tokens, device, ratio, block_tokens, generator):
    """Preserve the original objective when replaying a legacy SSL run."""
    coarse = torch.rand(batch, math.ceil(tokens/block_tokens), 16, device=device, generator=generator)
    mask = coarse.repeat_interleave(block_tokens, 1)[:, :tokens] < ratio
    starts = torch.randint(16, (batch,), device=device, generator=generator)
    arc = ((torch.arange(16, device=device)[None] - starts[:, None]) % 16) < 3
    mask |= arc[:, None]
    mask[:, 0] = False
    mask[:, 1, 0] = True
    return mask


def _time_ranks(batch, eligible, block_tokens, device, generator):
    """Shuffle contiguous temporal blocks, with a random grid offset per window."""
    width = min(block_tokens, eligible)
    offset = torch.randint(width, (batch, 1), device=device, generator=generator)
    position = torch.arange(eligible, device=device)[None, :]
    blocks = (offset + position) // width
    num_blocks = math.ceil((eligible + width - 1) / width)
    priorities = torch.rand(batch, num_blocks, device=device, generator=generator)
    # Stable ordering keeps cells of each chosen block contiguous when a partial
    # final block is needed to attain the exact budget.
    order = priorities.gather(1, blocks).argsort(dim=1, stable=True)
    return order.argsort(dim=1)


def make_mask(batch, tokens, device, ratio=.5, block_tokens=3, generator=None, *, policy='legacy'):
    """Hide an equal number of electrode-time cells for all structured ablations.

    The budget rounds ratio * tokens to whole time tokens, reserving a visible
    prefix and at least one visible electrode per partial time step. Each mixed
    mask spends roughly half its budget on times with all electrodes hidden.
    """
    if not 0 < ratio < 1 or tokens < 2 or block_tokens < 1 or batch < 1:
        raise ValueError('mask needs a nonempty batch, 0 < ratio < 1, at least two tokens and positive block_tokens')
    if policy == 'legacy':
        return _legacy_mask(batch, tokens, device, ratio, block_tokens, generator)
    if policy not in ('temporal', 'channel', 'mixed'):
        raise ValueError(f'unknown mask policy {policy!r}')
    if tokens < 3:
        raise ValueError('structured mask ablations require at least three tokens including the visible prefix')

    eligible = tokens - 1
    channels = 16
    max_budget = eligible * (channels - 1) // channels
    budget = min(max(1, math.floor(tokens * ratio + .5)), max_budget)
    if policy == 'mixed' and budget == 1:
        # One token-equivalent cannot provide both a full span and an arc.
        full_times = torch.randint(2, (batch, 1), device=device, generator=generator)
    else:
        count = {'temporal': budget, 'channel': 0, 'mixed': budget // 2}[policy]
        full_times = torch.full((batch, 1), count, device=device, dtype=torch.long)

    ranks = _time_ranks(batch, eligible, block_tokens, device, generator)
    temporal = ranks < full_times
    # Divide the rest of the cell budget over the remaining times. Neighboring
    # electrodes in each arc are contiguous even across the 15 -> 0 boundary.
    remaining_cells = channels * (budget - full_times)
    remaining_times = eligible - full_times
    width = remaining_cells // remaining_times
    extra = ranks - full_times < remaining_cells % remaining_times
    arc_width = width + extra.long()
    start = torch.randint(channels, (batch, 1, 1), device=device, generator=generator)
    offset = (torch.arange(channels, device=device) - start) % channels
    selected = temporal[..., None] | (offset < arc_width[..., None])
    prefix = torch.zeros(batch, 1, channels, device=device, dtype=torch.bool)
    return torch.cat((prefix, selected), dim=1)


def masked_signal_loss(prediction, target, mask):
    if prediction.shape != target.shape or mask.shape != target.shape[:-1] or not mask.any():
        raise ValueError('masked loss requires matching shapes and a nonempty mask')
    return F.smooth_l1_loss(prediction.float()[mask], target.float()[mask])
