"""Matrix-level guarantees for the v4 five-source entry point."""
import json
from pathlib import Path

import pytest
import yaml

from run_pipeline import main
from test_pipeline_e2e import _cli, _study_data


SERVER = Path(__file__).resolve().parents[1] / "configs/v4_previous_server.yaml"


def test_server_matrix_uses_distinct_output_and_balanced_jobs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("EMG_WORK", str(tmp_path))
    main(["--config", str(SERVER), "--plan"])
    lines = capsys.readouterr().out.splitlines()
    for name in ("waveform", "spectral"):
        fits = [s for s in lines if "[plan] pretrain " in s and name in Path(s).parts]
        assert len(fits) == 9 and all("wide100" in s for s in fits)
        assert all("results-emg2pose-v4" in s for s in fits)
    assert sum("[plan] evaluate " in s for s in lines) == 48
    assert any("input-effects-labels-1.md" in s for s in lines)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("changes", [
    {"frontends": ["spectral", "spectral"]}, {"frontends": ["mel"]},
    {"frontends": "spectral"}, {"input_target": "invalid"},
    {"optimize": True}, {"tune_steps_lrs": [[20000, .0003]]},
])
def test_reject_confounded_frontend_study(tmp_path, changes, monkeypatch):
    monkeypatch.setenv("EMG_WORK", str(tmp_path))
    config = yaml.safe_load(SERVER.read_text(encoding="utf8"))
    config["study"].update(changes)
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf8")
    with pytest.raises(ValueError):
        main(["--config", str(path), "--plan"])


def test_v4_five_sources_train_freeze_report_and_reuse(tmp_path, emg2pose_h5, qwerty_h5, gni_h5_by_task):
    data = _study_data(tmp_path, {"pose": emg2pose_h5, "typing": qwerty_h5, **gni_h5_by_task}, samples=620)
    cfg = yaml.safe_load(SERVER.read_text(encoding="utf8"))
    cfg.update(output=str(tmp_path / "v4"), data=data)
    cfg["study"].update(seeds=[3], label_fractions=[1.], ssl_epochs=1, pose_steps=2)
    cfg["training"] = {
        "trainer": {"accelerator": "cpu", "devices": 1, "precision": "32-true", "logger": False,
                    "num_sanity_val_steps": 0, "log_every_n_steps": 1},
        "data": {"window_ms": 300, "stride_ms": 300, "eval_window_ms": 300,
                 "batch_size": 2, "num_workers": 0, "batches_per_epoch": 2},
        "model": {"channel_dim": 4, "d_model": 16, "depth": 1, "heads": 2, "dropout": 0.},
        "optimizer": {"warmup_steps": 0}, "hidden_dim": 8}
    file = tmp_path / "settings.yaml"
    file.write_text(yaml.safe_dump(cfg), encoding="utf8")
    _cli(tmp_path, file)
    output = Path(cfg["output"])
    reports = output / "reports"
    frozen = json.loads((reports / "frozen_recipe.json").read_bytes())
    assert {r["input_frontend"] for r in frozen["tests"]} == {"waveform", "spectral"}
    assert len(frozen["tests"]) == len(frozen["validation_fits"]) == 8
    assert "Δ(B-D)" in (reports / "input-effects-labels-1.md").read_text(encoding="utf8")
    checks = main(["--config", str(file), "--check-data"])
    examples = checks["ssl"]["D"]["input_examples"]
    assert len(examples) == 5
    assert all(v == {"waveform": [15, 16, 40], "spectral": [15, 16, 40]} for v in examples.values())
    outputs = [json.loads(p.read_bytes()) for p in output.rglob("evaluation.json")]
    assert len(outputs) == 8 and len({r["data_coverage"]["test"]["window_index_sha256"] for r in outputs}) == 1
    assert {r["training_contract"]["pretrain_contract"]["objective"]["spectral_target"]
            for r in outputs if r["experiment"] != "A"} == {"wide100"}
    def times():
        return {p: p.stat().st_mtime_ns for p in output.rglob("*.ckpt")}
    before = times()
    _cli(tmp_path, file)
    assert before and times() == before
