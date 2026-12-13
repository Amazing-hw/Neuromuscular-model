"""Check export coverage and agreement with the independent official FK coordinates."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from evaluate_pose_landmarks import evaluate, load_metric


@pytest.fixture
def official():
    root = os.environ.get('EMG2POSE_OFFICIAL_ROOT')
    if not root:
        pytest.importorskip('emg2pose', reason='install official package or set EMG2POSE_OFFICIAL_ROOT')
    load_metric(root)
    return root


def export(run, angles, valid):
    folder = run / 'predictions' / 'rank-0'
    folder.mkdir(parents=True)
    meta = [dict(path='a', start_sample=i*len(v), end_sample=(i+1)*len(v), generalization='user', subject_id=str(i))
            for i,v in enumerate(valid)]
    dest = folder / 'batch-000000.npz'
    np.savez(dest, prediction_rad=angles, target_rad=np.zeros_like(angles), valid=valid, metadata=json.dumps(meta))
    (run / 'evaluation.json').write_text(json.dumps(dict(full_test_loader=True, data_coverage={'test': {'windows': len(valid)}},
                                                        valid_angle_count=int(valid.sum())*20)))
    return dest


def test_landmark_fk_identity_masking_and_weighting(official, tmp_path):
    from emg2pose.kinematics import forward_kinematics, load_default_hand_model
    from emg2pose.constants import LANDMARKS, NO_MOVEMENT_LANDMARKS
    angles = np.zeros((2, 121, 20), dtype='float32')
    valid = np.ones((2,121), dtype=bool)
    valid[:,0] = False  # Never select this large, deliberately invalid error.
    valid[1,40:100] = False
    angles[:,0] = 2
    source = export(tmp_path, angles, valid)
    identity = evaluate(tmp_path, official)
    assert identity['landmark_mm'] == 0 and identity['fingertip_mm'] == 0
    assert identity['valid_fk_frames'] == 4
    angles[1,:,0] = .5
    with np.load(source) as shard:
        meta = shard['metadata']
    np.savez(source, prediction_rad=angles, target_rad=np.zeros_like(angles), valid=valid, metadata=meta)
    result = evaluate(tmp_path, official)
    p = torch.zeros(1,20,1); p[:,0] = .5
    # The generic skeleton has millimetre rest coordinates, including a roughly
    # hand-length distance from the wrist to the middle fingertip.
    hand = load_default_hand_model()
    span = torch.linalg.norm(hand.landmark_rest_positions[2] - hand.landmark_rest_positions[5])
    assert 100 < span < 300
    distance = torch.linalg.norm(forward_kinematics(p) - forward_kinematics(torch.zeros_like(p)), dim=-1)
    lm = distance[..., [item.index for item in LANDMARKS if item.name not in NO_MOVEMENT_LANDMARKS]].mean().item()
    fingertips = distance[..., [item.index for item in LANDMARKS if 'fingertip' in item.groups]].mean().item()
    assert lm > 0 and fingertips > 0
    assert result['landmark_mm'] == pytest.approx(lm/4, abs=2e-5)
    assert result['fingertip_mm'] == pytest.approx(fingertips/4, abs=2e-5)
    assert result['by_generalization']['user']['subject_macro_landmark_mm'] == pytest.approx(lm/2, abs=2e-5)


def test_reject_duplicate_and_incomplete_exports(official, tmp_path):
    angles = np.zeros((1,41,20),dtype='float32')
    path = export(tmp_path, angles, np.ones((1,41),dtype=bool))
    duplicate = path.with_name('batch-000001.npz')
    duplicate.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match='Duplicate'):
        evaluate(tmp_path, official)
    duplicate.unlink()
    info = tmp_path/'evaluation.json'
    run = json.loads(info.read_text())
    run['data_coverage']['test']['windows'] += 1
    info.write_text(json.dumps(run))
    with pytest.raises(ValueError, match='coverage'):
        evaluate(tmp_path, official)


def test_reject_foreign_checkpoint_with_identical_coverage(official, tmp_path):
    angles = np.zeros((1, 41, 20), dtype='float32')
    path = export(tmp_path, angles, np.ones((1, 41), dtype=bool))
    evaluation_file = tmp_path / 'evaluation.json'
    info = json.loads(evaluation_file.read_text())
    info['checkpoint_sha256'] = 'a' * 64
    evaluation_file.write_text(json.dumps(info))
    with np.load(path) as shard:
        arrays = dict(shard)
    for checksum in ['b' * 64, None]:
        if checksum is not None:
            np.savez(path, **arrays, checkpoint_sha256=checksum)
        else:
            np.savez(path, **arrays)
        with pytest.raises(ValueError, match='checkpoint'):
            evaluate(tmp_path, official)
    np.savez(path, **arrays, checkpoint_sha256=info['checkpoint_sha256'])
    assert evaluate(tmp_path, official)['checkpoint_sha256'] == info['checkpoint_sha256']
