"""Synthetic controls for the electrode-order hypothesis."""
import json

import pytest
import torch

from semg_fm.pose_transfer.model import TransferEncoder
from test_transfer_comparison import run


def encoder(**geometry):
    return TransferEncoder(patch_samples=4, channel_dim=2, d_model=8, depth=1,
                           heads=2, dropout=0, **geometry).eval()


@pytest.mark.parametrize("stride", [1, 7])
def test_impulse_reaches_only_the_two_expected_ring_neighbors(stride):
    model = encoder(ring_mixing=True, ring_stride=stride)
    readout_inputs = []
    with torch.no_grad():
        model.channel_id.zero_()
        model.patch.weight.fill_(1)
        model.patch.bias.zero_()
        model.ring.weight.fill_(1)
        model.ring.bias.zero_()
        hook = model.readout.register_forward_pre_hook(
            lambda _, args: readout_inputs.append(args[0].reshape(2, 2, 16, 2)))
        x = torch.zeros(2, 8, 16)
        x[1, 0, 0] = 1
        model(x)
        hook.remove()
    changed = readout_inputs[0][1].ne(readout_inputs[0][0]).any(-1)
    assert torch.where(changed[0])[0].tolist() == [0, stride, 16 - stride]
    assert not changed[1].any()


def test_geometry_is_parameter_matched_and_stride_one_replays_legacy_weights():
    local = encoder(ring_mixing=True)
    distant = encoder(ring_mixing=True, ring_stride=7)
    explicit = encoder(ring_mixing=True, ring_stride=1)
    explicit.load_state_dict(local.state_dict(), strict=True)
    distant.load_state_dict(local.state_dict(), strict=True)
    def count(model):
        return sum(p.numel() for p in model.parameters())
    assert count(local) == count(distant) == count(encoder()) + 4 * 2
    x = torch.randn(2, 16, 16)
    torch.testing.assert_close(local(x), explicit(x), rtol=0, atol=0)


@pytest.mark.parametrize("stride", [1, 7])
def test_masked_inputs_and_future_patches_cannot_change_prefix_tokens(stride):
    model = encoder(ring_mixing=True, ring_stride=stride)
    x = torch.randn(1, 16, 16)
    mask = torch.zeros(1, 4, 16, dtype=torch.bool)
    mask[:, 1, 0] = True
    altered = x.clone()
    altered[:, 4:8, 0] += 100
    altered[:, 8:] += 100
    torch.testing.assert_close(model(x, mask)[:, :2], model(altered, mask)[:, :2])


@pytest.mark.parametrize(("mix", "stride"), [(False, 7), (True, 0), (True, 8), (True, True)])
def test_invalid_geometry_fails_at_construction(mix, stride):
    with pytest.raises(ValueError, match="ring_stride"):
        encoder(ring_mixing=mix, ring_stride=stride)


def geometry_row(stride, seed=3):
    row = run("D", seed=seed, effects=(0., 0.) if stride == 7 else (2., -1.))
    contract = row["training_contract"]
    for stage in (contract, contract["pretrain_contract"]):
        stage["model"]["ring_mixing"] = True
        if stride != 1:
            stage["model"]["ring_stride"] = stride
    contract["init_encoder"] = f"/{stride}/ssl.ckpt"
    contract["init_encoder_sha256"] = str(stride) * 64
    return row


def compare(tmp_path, *rows):
    from semg_fm.pose_transfer.geometry_comparison import geometry_report
    paths = []
    for i, row in enumerate(rows):
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps(row), encoding="utf8")
        paths.append(path)
    return geometry_report(paths)


def test_geometry_pairs_same_source_and_seed_then_reports_paired_users(tmp_path):
    local, distant = geometry_row(1), geometry_row(7)
    report = compare(tmp_path, distant, local)
    assert "平均收益 -0.7273°" in report
    assert "用户等权收益 0.5000°" in report
    assert report == compare(tmp_path, local, distant)


@pytest.mark.parametrize("mutate", [
    lambda row: row["training_contract"]["pretrain_contract"].update(train_records_sha256="b" * 64),
    lambda row: row["training_contract"]["pretrain_contract"]["experiment"].update(sources="pose"),
    lambda row: row["training_contract"]["pretrain_contract"]["model"].update(ring_stride=1),
    lambda row: row["training_contract"].update(train_window_count=49),
    lambda row: row["training_contract"].update(protocol_version=1),
    lambda row: row["training_contract"]["model"].update(ring_mixing=False),
    lambda row: row.update(evaluation_precision="bf16"),
    lambda row: row["data_coverage"]["test"].update(windows=3),
])
def test_geometry_rejects_mismatched_contracts(tmp_path, mutate):
    local, distant = geometry_row(1), geometry_row(7)
    mutate(distant)
    with pytest.raises(ValueError):
        compare(tmp_path, local, distant)


def test_geometry_requires_one_matching_run_per_seed(tmp_path):
    with pytest.raises(ValueError, match="seed"):
        compare(tmp_path, geometry_row(1, 0), geometry_row(7, 0), geometry_row(7, 1))
    with pytest.raises(ValueError, match="duplicate"):
        compare(tmp_path, geometry_row(1), geometry_row(1), geometry_row(7))
