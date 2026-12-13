"""Compatibility coverage for the previous manual study launcher."""
import hashlib
import json

import pytest

import run_pose_study



def arguments(root):
    return ['--data-root', str(root), '--manifest', str(root/'manifest.csv'),
            '--prepared', str(root/'prepared.json'), '--output', str(root/'output'),
            '--devices', '4', '--batch-per-gpu', '16', '--accumulate', '2']


def test_plan_has_three_paired_seeds_and_no_side_effects(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_pose_study.subprocess, 'run', lambda *a, **k: pytest.fail('plan launched a command'))
    root = tmp_path/'no data here'
    run_pose_study.main(arguments(root) + ['--label-fraction', '0.1'])
    commands = capsys.readouterr().out.splitlines()
    assert len(commands) == 24 and not root.exists()
    for stage, count in [('pretrain', 6), ('finetune', 9), ('evaluate', 9)]:
        assert sum(f'action={stage}' in line for line in commands) == count
    assert all('label_fraction=0.1' in line for line in commands if 'action=pretrain' not in line)
    assert all('trainer.devices=4' in line and 'trainer.accumulate_grad_batches=2' in line for line in commands)


def test_runner_rejects_nonrelease_manifest_before_execution(tmp_path, monkeypatch):
    (tmp_path/'prepared.json').write_text('{"split_policy":"manifest_assignments"}')
    monkeypatch.setattr(run_pose_study.subprocess, 'run', lambda *a, **k: pytest.fail('invalid release launched'))
    with pytest.raises(SystemExit):
        run_pose_study.main(arguments(tmp_path) + ['--stage', 'pretrain'])


def test_launcher_binds_evaluation_to_best_digest(tmp_path, monkeypatch):
    run = tmp_path / 'B' / 'seed-0' / 'pose-1'
    run.mkdir(parents=True)
    digest = hashlib.sha256(b'validation winner').hexdigest()
    (run / 'fit_summary.json').write_text(json.dumps(dict(
        global_step=10, planned_steps=10, best_val_checkpoint='epoch=1-step=8.ckpt',
        best_val_checkpoint_sha256=digest)))
    prepared = tmp_path / 'prepared.json'
    prepared.write_text('{"version":3,"split_policy":"official_release","exclude_train_counterparts":true}')
    commands = []
    monkeypatch.setattr(run_pose_study.subprocess, 'run', lambda cmd, **kw: commands.append(cmd))
    run_pose_study.main(['--stage', 'evaluate', '--arms', 'B', '--seeds', '0', '--devices', '1',
                         '--prepared', str(prepared), '--manifest', str(tmp_path/'manifest.csv'),
                         '--data-root', str(tmp_path), '--output', str(tmp_path)])
    assert any(digest in arg for arg in commands[0])


@pytest.mark.parametrize(('version', 'exclude'), [(3, False), (2, True)])
def test_launcher_rejects_legacy_or_inclusive_artifact(tmp_path, monkeypatch, version, exclude):
    prepared = tmp_path / 'prepared.json'
    prepared.write_text(json.dumps(dict(version=version, split_policy='official_release',
                                        exclude_train_counterparts=exclude)))
    monkeypatch.setattr(run_pose_study.subprocess, 'run', lambda *a, **kw: pytest.fail('launched'))
    with pytest.raises(SystemExit):
        run_pose_study.main(['--stage', 'pretrain', '--arms', 'B', '--seeds', '0', '--devices', '1',
                             '--prepared', str(prepared), '--manifest', str(tmp_path/'manifest.csv'),
                             '--data-root', str(tmp_path), '--output', str(tmp_path)])


def test_launcher_reuses_ssl_for_different_pose_readouts(capsys):
    import shlex
    from run_pose_study import main
    args = ["--data-root", "data", "--manifest", "s.csv", "--prepared", "p.json", "--output", "work",
            "--devices", "3", "--seeds", "1", "--arms", "C", "--protocol", "full-pass", "--ssl-epochs", "3",
            "--external-fraction", "0.3", "--ssl-objective", "forecast"]
    def commands(extra):
        main(args + extra)
        return [shlex.split(line) for line in capsys.readouterr().out.splitlines()]
    base = commands([])
    changed = commands(["--pose-readout", "anchored-delta"])
    assert base[0] == changed[0]
    assert "data.external_fraction=0.3" in changed[0] and "+objective.forecast_weight=0.25" in changed[0]
    for idx in (1, 2):
        assert "pose_readout=anchored_delta" in changed[idx]
        assert any("pose-anchored-delta" in arg for arg in changed[idx] if arg.startswith("output_dir="))
    assert next(a for a in base[1] if a.startswith("init_encoder=")) == next(a for a in changed[1] if a.startswith("init_encoder="))


def launcher(tmp_path, *extra):
    return run_pose_study.main(["--arms", "A", "--seeds", "0", "1", "--devices", "1",
                                "--data-root", str(tmp_path), "--manifest", str(tmp_path/"manifest"),
                                "--prepared", str(tmp_path/"prepared"), "--output", str(tmp_path), *extra])


def test_selects_on_paired_mean_and_binds_evaluation(tmp_path, monkeypatch):
    from test_validation_selection import make_fits
    make_fits(tmp_path)
    def select(directory):
        launcher(directory, "--stage", "select", "--candidates", "20000:0.0003", "40000:0.0001")
        return json.loads((directory/"A"/"selection-1.json").read_text())
    selection = select(tmp_path)
    assert selection["selected"] == {"steps": 40000, "learning_rate": .0001}
    assert selection["seeds"] == [0, 1]
    assert select(tmp_path) == selection
    (tmp_path/"prepared").write_text(json.dumps(dict(version=3, split_policy="official_release", exclude_train_counterparts=True)))
    commands = []
    monkeypatch.setattr(run_pose_study.subprocess, "run", lambda cmd, **kw: commands.append(cmd))
    launcher(tmp_path, "--stage", "evaluate", "--use-selection")
    assert len(commands) == 2
    for cmd in commands:
        assert "experiment.finetune_steps=40000" in cmd and "optimizer.learning_rate=0.0001" in cmd
        assert any("test-1-s40000-lr0.0001-selected" in arg for arg in cmd)
    fit = tmp_path/"A"/"seed-1"/"pose-1-s40000-lr0.0001"/"fit_summary.json"
    payload = json.loads(fit.read_text())
    payload["best_val_checkpoint_sha256"] = "0"*64
    fit.write_text(json.dumps(payload))
    commands.clear()
    with pytest.raises((SystemExit, ValueError), match="frozen|changed"):
        launcher(tmp_path, "--stage", "evaluate", "--use-selection")
    assert commands == []
