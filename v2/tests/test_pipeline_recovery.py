"""Exercise coordinator restarts separately from Lightning model tests."""
import json

import pytest
import torch
import yaml

from run_pipeline import load_config
from semg_fm.pose_transfer.pipeline_runner import StudyRunner


def runner_at(path):
    config = path / 'config.yaml'
    config.write_text(yaml.safe_dump({
        'output': 'jobs-root', 'data': {'root': 'signals', 'manifest': 'split.csv', 'prepared': 'index.json'},
    }), encoding='utf8')
    cfg = load_config(config)
    manifest = path / 'split.csv'
    index = path / 'index.json'
    manifest.write_text('manifest')
    index.write_text('{}')
    return StudyRunner(cfg, (cfg['data']['root'], manifest, index))


def test_completed_worker_recovered_and_later_mutation_rejected(tmp_path, monkeypatch):
    runner = runner_at(tmp_path)
    calls = []

    def finish(config, path):
        calls.append(path)
        (path / 'run_metadata.json').write_text('{}')
        (path / 'protocol.json').write_text('{}')
        last = path / 'checkpoints' / 'last.ckpt'
        last.parent.mkdir()
        torch.save(dict(state_dict={}, hyper_parameters={}, global_step=3), last)
        (path / 'fit_summary.json').write_text(json.dumps(dict(
            global_step=3, planned_steps=3, ssl_epochs=3, verified_epochs=3)))

    monkeypatch.setattr(runner, '_dispatch', finish)
    path = runner.fit('pretrain', 'D', 0)
    done = path / 'pipeline-complete.json'
    receipt = done.read_bytes()
    done.unlink()  # Power loss after worker exit and before coordinator receipt.
    assert runner.fit('pretrain', 'D', 0) == path
    assert done.read_bytes() == receipt and len(calls) == 1
    (path / 'checkpoints/last.ckpt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='artifacts have changed'):
        runner.fit('pretrain', 'D', 0)
    assert len(calls) == 1


def test_preserve_interrupted_attempt_with_truncated_checkpoint(tmp_path, monkeypatch):
    runner = runner_at(tmp_path)
    attempts = []

    def interrupted(config, path):
        attempts.append(config.get('resume_from'))
        (path / 'run_metadata.json').write_text('{}')
        (path / 'checkpoints').mkdir()
        (path / 'checkpoints/last.ckpt').write_bytes(b'')
        raise RuntimeError('simulated failed worker')

    monkeypatch.setattr(runner, '_dispatch', interrupted)
    for _ in range(2):
        with pytest.raises(RuntimeError, match='simulated failed worker'):
            runner.fit('pretrain', 'C', 7)
    assert attempts == [None, None]
    archives = list((runner.output / 'interrupted').rglob('last.ckpt'))
    assert len(archives) == 1 and archives[0].read_bytes() == b''
