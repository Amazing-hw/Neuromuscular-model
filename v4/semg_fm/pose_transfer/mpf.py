"""Causal 50 Hz wrist features for 16-channel, 2 kHz sEMG.

The spectral parameters follow Meta's generic-neuromotor-interface wrist
implementation (4fdef8fa6). Left padding, channel-major output and the
lightweight coherence variant are specific to this encoder.
"""
import torch
from torch.nn import functional as F


# Intervals are (low, high] Hz. The first two both include the 31.25 Hz bin.
_BANDS = ((0, 50), (30, 100), (100, 225), (225, 375), (375, 700), (700, 1000))
_BINS = tuple(slice(lo * 64 // 2000 + 1, hi * 64 // 2000 + 1) for lo, hi in _BANDS)


def _band_mean(x):
    """Average the frequency axis of [batch, token, frequency, ...]."""
    return torch.stack([x[:, :, bins].mean(2) for bins in _BINS], dim=2)


def _time_mean(x):
    # A 20-frame window advances four frames per token. Pool each group of
    # four once, then average five groups without any CUDA prefix sums.
    groups = x.unflatten(1, (-1, 4)).mean(2)
    return groups.unfold(1, 5, 1).mean(-1)


def _local_features(spectra):
    power = _time_mean(spectra.abs().square())
    values = [_band_mean(power).log1p()]
    for delta in (1, 2, 3):
        neighbor = spectra.roll(-delta, dims=-1)
        cross = _time_mean(spectra * neighbor.conj())
        denom = power * power.roll(-delta, dims=-1) + 1e-8
        coherence = (cross.abs().square() / denom).clamp_(0, 1)
        values.append(_band_mean(coherence))
    return torch.stack(values, dim=-1)


def _matrix_features(spectra):
    # [batch, token, frequency, channel, 20 frames] is a strided view.
    windows = spectra.unfold(1, 20, 4)
    row = torch.arange(16, device=spectra.device)[:, None]
    col = (row + torch.arange(4, device=spectra.device)) % 16
    chunks = []
    # Bound the temporary all-channel products, including for 5 s batches.
    for block in windows.split(max(1, 512 // windows.size(0)), dim=1):
        cross = (block @ block.mH) / 20
        matrix = _band_mean(cross.abs().square())
        eigenvalues, basis = torch.linalg.eigh(matrix)
        # Singular from padding, masked electrodes or silence. Floor at 1e-6
        # in normalized units and cap the condition number at 1e6.
        floor = eigenvalues[..., -1:].clamp_min(1.) * 1e-6
        logs = torch.maximum(eigenvalues, floor).log()
        log_matrix = (basis * logs.unsqueeze(-2)) @ basis.mT
        chunks.append(log_matrix[..., row, col])
    return torch.cat(chunks, dim=1)


@torch.no_grad()
def mpf_features(emg: torch.Tensor, *, matrix_log: bool = False) -> torch.Tensor:
    """Map [B,T,16] to FP32 [B,T//40,16,24] in band-major order per channel.

    Let S be the 20-frame mean of the complex channel outer product at
    each frequency. Local features are log1p(mean_band S_ii) followed by
    mean_band(|S_ij|² / (S_ii S_jj + 1e-8)) for j = i + 1, 2, 3 modulo 16.
    The matrix variant instead selects circular offsets 0..3 from the
    regularized matrix logarithm of mean_band(|S|²).

    Token n ends at sample 40*n + 39. Its 20 FFTs span 64 + 19*10 = 254
    samples. Pad only on the left and discard any incomplete final token.
    """
    if emg.ndim != 3 or emg.size(-1) != 16:
        raise ValueError('EMG must be [B,T,16]')
    batch, samples, _ = emg.shape
    tokens = samples // 40
    if not batch or not tokens:
        return emg.new_empty((batch, tokens, 16, 24), dtype=torch.float32)
    with torch.autocast(emg.device.type, enabled=False):
        signal = F.pad(emg[:, :tokens * 40].float().transpose(1, 2), (214, 0))
        hann = torch.hann_window(64, periodic=False, device=emg.device, dtype=torch.float32)
        frames = signal.unfold(-1, 64, 10) * hann
        spectra = torch.fft.rfft(frames).div_(torch.linalg.vector_norm(hann))
        spectra = spectra.permute(0, 2, 3, 1)  # batch, frame, frequency, channel
        features = _matrix_features(spectra) if matrix_log else _local_features(spectra)
        return features.transpose(2, 3).flatten(-2)
