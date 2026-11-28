"""Runtime checks on synthetic tensors for transfer training and evaluation."""
from io import BytesIO
from types import SimpleNamespace

import lightning
import pytest
import torch

from semg_fm.pose_transfer.model import PoseDecoder
from semg_fm.pose_transfer.module import TransferModule


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="CUDA bf16 device required",
))])
def test_mixed_precision_keeps_recurrent_state_in_parameter_precision(device):
    torch.manual_seed(123)
    decoder = PoseDecoder(16, 3, hidden_dim=8, recurrent_precision="parameter_dtype").to(device)
    latent = torch.randn(2, 8, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        expected = decoder.gru(latent.float())[0]
    recurrent_states = []
    decoder.gru.register_forward_hook(lambda module, args, out: recurrent_states.append(out[0]))
    with torch.autocast(device, dtype=torch.bfloat16):
        predicted, available = decoder(latent, 64, 8)
    torch.testing.assert_close(recurrent_states[0], expected)
    assert predicted.dtype == torch.bfloat16
    predicted[:, available].float().square().mean().backward()
    assert torch.isfinite(latent.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in decoder.parameters())


def test_legacy_checkpoint_without_precision_policy_keeps_autocast():
    config = dict(patch_samples=8, channel_dim=4, d_model=16, depth=1, heads=2)
    module = TransferModule(config, output_dim=3, hidden_dim=8)
    checkpoint = BytesIO()
    old_hparams = dict(module.hparams)
    del old_hparams["recurrent_precision"]
    torch.save({"hyper_parameters": old_hparams, "state_dict": module.state_dict(),
                "pytorch-lightning_version": lightning.__version__}, checkpoint)
    checkpoint.seek(0)
    decoder = TransferModule.load_from_checkpoint(checkpoint, map_location="cpu").decoder
    z = torch.randn(2, 8, 16, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        states, _ = decoder.gru(z)
        reference = decoder.angle(states)
        predicted, _ = decoder(z, 64, 8)
    torch.testing.assert_close(predicted[:, 7::8], reference)


def test_empty_sanity_validation_does_not_abort_a_fit():
    model = TransferModule(dict(patch_samples=8, channel_dim=4, d_model=16, depth=1, heads=2),
                           output_dim=3, hidden_dim=8)
    model.trainer = SimpleNamespace(sanity_checking=True)
    model.on_validation_epoch_start()
    model.on_validation_epoch_end()
    model.trainer.sanity_checking = False
    with pytest.raises(ValueError, match="no valid"):
        model.on_validation_epoch_end()
