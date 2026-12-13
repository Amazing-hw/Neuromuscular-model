"""Planning, phase geometry and checkpoint provenance require no training data."""
import hashlib
import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from semg_fm.config import validate_devices, validate_seed
from pose_transfer import _checkpoint_selection, _training_geometry


def test_default_phase_geometry():
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1]/'configs'), version_base='1.3'):
        cfg = compose(config_name='pose_transfer', overrides=['data.root=.'])
    data = OmegaConf.to_container(cfg.data, resolve=True)
    assert cfg.objective.mask_policy == 'mixed'
    for phase, expected in [('pretrain', (1000,500)), ('finetune', (5000,5000)), ('evaluate', (5000,5000))]:
        actual = _training_geometry(data, phase)
        assert (actual['window_ms'], actual['stride_ms']) == expected


def test_best_selection_requires_completed_fit_and_matching_digest(tmp_path):
    path = tmp_path/'checkpoints'/'epoch=7-step=8.ckpt'
    digest = hashlib.sha256(b'example').hexdigest()
    saved = {'global_step': 8, 'hyper_parameters': {'max_steps': 10}}
    assert _checkpoint_selection(path, saved, digest) == ('unknown', None)
    summary = dict(global_step=10, planned_steps=10, best_val_checkpoint=path.name,
                   best_val_checkpoint_sha256=digest)
    summary_path = tmp_path/'fit_summary.json'
    summary_path.write_text(json.dumps(summary))
    assert _checkpoint_selection(path, saved, digest) == ('best_val_mae_deg', 10)
    assert _checkpoint_selection(path, saved, 'changed') == ('unknown', None)
    summary_path.write_text(json.dumps(dict(summary, global_step=9)))
    assert _checkpoint_selection(path, saved, digest) == ('unknown', None)


@pytest.mark.parametrize("seed", [True, -1, 1.2, "4"])
def test_seed_validation_rejects_invalid_values(seed):
    with pytest.raises(ValueError, match="seed"):
        validate_seed(seed)


@pytest.mark.parametrize("seed", [0, 17])
def test_seed_validation_accepts_nonnegative_integers(seed):
    validate_seed(seed)


@pytest.mark.parametrize("devices", ["auto", *range(1, 9)])
def test_devices_validation_accepts_supported_values(devices):
    validate_devices(devices)


@pytest.mark.parametrize("devices", [True, 0, 9, "0", "gpu"])
def test_devices_validation_rejects_invalid_values(devices):
    with pytest.raises(ValueError, match="devices"):
        validate_devices(devices)
