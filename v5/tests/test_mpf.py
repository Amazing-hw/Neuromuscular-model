"""Physical frequency bands, token clock and channel order for wrist MPF."""
import numpy as np
import pytest
import torch

from semg_fm.pose_transfer.mpf import mpf_features


def _reference(samples, end, matrix_log):
    """One right-aligned token, computed from scratch in complex128."""
    signal = np.zeros((254, 16))
    history = samples[max(0, end - 254):end]
    signal[-len(history):] = history
    window = np.hanning(64)
    frames = np.stack([signal[i:i + 64] for i in range(0, 191, 10)])
    x = np.fft.rfft(frames * window[None, :, None], axis=1) / np.linalg.norm(window)
    cross = np.einsum('tfc,tfd->fcd', x, x.conj()) / len(frames)
    power = np.diagonal(cross, axis1=-2, axis2=-1).real
    hz = np.fft.rfftfreq(64, d=1 / 2000)
    out = np.empty((16, 6, 4))
    for band, (low, high) in enumerate([(0, 50), (30, 100), (100, 225),
                                         (225, 375), (375, 700), (700, 1000)]):
        use = (hz > low) & (hz <= high)
        square = np.abs(cross[use]) ** 2
        if matrix_log:
            values, vectors = np.linalg.eigh(square.mean(axis=0))
            values = np.maximum(values, 1e-6 * max(1., values.max()))
            matrix = vectors @ np.diag(np.log(values)) @ vectors.T
        for i in range(16):
            for delta in range(4):
                j = (i + delta) % 16
                if matrix_log:
                    value = matrix[i, j]
                elif delta == 0:
                    value = np.log1p(power[use, i].mean())
                else:
                    denom = power[use, i] * power[use, j] + 1e-8
                    value = (square[:, i, j] / denom).mean()
                out[i, band, delta] = value
    return out.reshape(16, 24)


@pytest.mark.parametrize('matrix_log', [False, True])
def test_matches_independent_spectral_reference(matrix_log):
    emg = torch.randn(2, 483, 16, generator=torch.Generator().manual_seed(19))
    actual = mpf_features(emg, matrix_log=matrix_log)
    assert actual.shape == (2, 12, 16, 24)
    for b, token in [(0, 0), (1, 2), (0, 6), (1, 11)]:
        expected = _reference(emg[b].numpy(), 40 * (token + 1), matrix_log)
        # The first left-padded window has only four nonzero STFT frames.
        tol = 2e-3 if matrix_log and token < 3 else 1e-5
        np.testing.assert_allclose(actual[b, token].numpy(), expected, atol=tol, rtol=tol)


@pytest.mark.parametrize('matrix_log', [False, True])
def test_no_lookahead_and_no_memory_beyond_254_samples(matrix_log):
    x = torch.randn(1, 480, 16, generator=torch.Generator().manual_seed(7))
    y = x.clone()
    y[:, 320:] = 100
    y[:, :320 - 254] = -100
    base, changed = mpf_features(torch.cat((x, y)), matrix_log=matrix_log)
    torch.testing.assert_close(base[7], changed[7], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(base[6], changed[6])
    assert not torch.allclose(base[8], changed[8])


@pytest.mark.parametrize('matrix_log', [False, True])
def test_silence_repeated_channels_and_autocast(matrix_log):
    x = torch.zeros(2, 280, 16, dtype=torch.bfloat16)
    # Identical broadband signals should be coherent in every band.
    x[1] = torch.randn(280, 1, generator=torch.Generator().manual_seed(29))
    with torch.autocast('cpu', dtype=torch.bfloat16):
        features = mpf_features(x.requires_grad_(), matrix_log=matrix_log)
    assert features.dtype == torch.float32 and not features.requires_grad
    assert torch.isfinite(features).all()
    torch.testing.assert_close(features, mpf_features(x.float(), matrix_log=matrix_log))
    silent = torch.zeros_like(features[0])
    if matrix_log:
        silent[..., ::4] = np.log(1e-6)
    else:
        coherence = features[1].reshape(7, 16, 6, 4)[..., 1:]
        assert (coherence >= 0).all() and (coherence <= 1).all()
        assert coherence[-1].mean() > .99
    torch.testing.assert_close(features[0], silent)


def test_default_local_path_is_ring_equivariant_and_does_not_need_eigh(monkeypatch):
    monkeypatch.setattr(torch.linalg, 'eigh', lambda *_: pytest.fail('unexpected eigendecomposition'))
    x = torch.randn(1, 120, 16)
    torch.testing.assert_close(mpf_features(x.roll(3, 2)), mpf_features(x).roll(3, 2))
    assert mpf_features(x[:, :39]).shape == (1, 0, 16, 24)
    with pytest.raises(ValueError, match='16'):
        mpf_features(x[:, :, :8])
