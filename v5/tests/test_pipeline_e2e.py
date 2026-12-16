"""Run the shipped pipeline from all five raw formats with real CPU optimization."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import h5py
import numpy as np
import pandas as pd
import yaml


REPOSITORY = Path(__file__).resolve().parents[1]
GNI = {"discrete_gesture": "discrete_gestures", "handwriting": "handwriting", "wrist_angle": "wrist"}


def _make_record(template, dest, task, split, seed, samples):
    """Keep the upstream schemas and event tables; provide a complete SSL window."""
    shutil.copyfile(template, dest)
    dataset = {"pose": "emg2pose/timeseries", "typing": "emg2qwerty/timeseries"}.get(task, "data")
    rng = np.random.default_rng(seed)
    with h5py.File(dest, "r+") as file:
        previous = file[dataset]
        old = previous[:]
        attrs = dict(previous.attrs)
        rows = np.resize(old, samples)
        rows["time"] = old["time"][0] + np.arange(len(rows)) / 2000.
        for key in ("emg", "emg_left", "emg_right"):
            if key in rows.dtype.names:
                rows[key] = rng.normal(size=(len(rows), 16))
        if task == "pose":
            # The standalone converter fixture has a small label vector. Exercise
            # the full downstream interface and its twenty joint-angle outputs.
            fields = [(key, (np.float32, (20,)) if key == "joint_angles" else rows.dtype[key])
                      for key in rows.dtype.names]
            expanded = np.empty(len(rows), dtype=fields)
            for key in rows.dtype.names:
                if key != "joint_angles":
                    expanded[key] = rows[key]
            rows = expanded
            rows["joint_angles"] = rng.normal(scale=.1, size=rows["joint_angles"].shape)
            rows["no_ik_failure"] = True
        del file[dataset]
        series = file.create_dataset(dataset, data=rows)
        series.attrs.update(attrs)
        meta = series.attrs if dataset == "data" else series.parent.attrs
        meta.update(subject_id=f"user-{seed}", session_id=dest.stem)
        if task == "pose":
            meta.update(split=split, generalization="user", stage="reach")


def _study_data(base, templates, samples=220):
    refs = base / "references"
    refs.mkdir()
    raw = {}
    for task, template in templates.items():
        directory = base / "raw" / task
        directory.mkdir(parents=True)
        raw[task] = str(directory)
        splits = ["train", "train", "val", "test"] if task == "pose" else ["train", "train"]
        names = []
        for seed, split in enumerate(splits):
            dest = directory / f"{task}-{seed}.h5"
            _make_record(template, dest, task, split, seed, samples)
            names.append(dest.name)
        if task == "pose":
            pd.DataFrame({"filename": names, "split": splits}).to_csv(refs / "pose.csv", index=False)
        elif task == "typing":
            (refs / "typing.yaml").write_text(yaml.safe_dump({
                "dataset": {"train": [{"session": name} for name in names], "val": [], "test": []}
            }), encoding="utf8")
        else:
            pd.DataFrame({"dataset": names, "split": splits, "start": 30., "end": 31.}).to_csv(
                refs / f"{GNI[task]}_corpus.csv", index=False)
    return {"root": str(base / "canonical"), "raw": raw,
            "references": {"pose_metadata": str(refs / "pose.csv"), "typing_config": str(refs / "typing.yaml"),
                           "gni_dir": str(refs)}}


def _cli(tmp_path, config, *extra):
    cmd = [sys.executable, "-B", str(REPOSITORY / "run_pipeline.py"), "--config", str(config), *extra]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONIOENCODING="utf-8")
    result = subprocess.run(cmd, env=env, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf8", errors="replace")
    assert result.returncode == 0, result.stdout[-9000:]


def test_raw_to_matched_study_and_reuse(tmp_path, emg2pose_h5, qwerty_h5, gni_h5_by_task):
    data = _study_data(tmp_path, {"pose": emg2pose_h5, "typing": qwerty_h5, **gni_h5_by_task}, samples=620)
    output = tmp_path / "study output"
    settings = {
        "data": data, "output": str(output),
        "study": {"seeds": [0], "label_fractions": [1., .1], "external_fractions": [.5, 1.],
                  "ssl_epochs": 1, "fixed_compute": True, "fixed_ssl_steps": 2, "optimize": True,
                  "pose_steps": 2, "subset_seed": 0, "tune_steps_lrs": [[2, .0003], [3, .001]]},
        "training": {
            "trainer": {"accelerator": "cpu", "devices": 1, "precision": "32-true", "logger": False,
                        "num_sanity_val_steps": 0, "log_every_n_steps": 1},
            "data": {"window_ms": 300, "stride_ms": 300, "eval_window_ms": 300,
                     "batch_size": 2, "num_workers": 0, "batches_per_epoch": 2},
            "model": {"patch_samples": 40, "channel_dim": 4, "d_model": 16, "depth": 1,
                      "heads": 2, "dropout": 0.},
            "optimizer": {"warmup_steps": 0}, "hidden_dim": 8, "output_dim": 20,
        },
    }
    config = tmp_path / "settings.yaml"
    config.write_text(yaml.safe_dump(settings), encoding="utf8")

    _cli(tmp_path, config, "--plan")
    assert not output.exists() and not Path(data["root"]).exists()
    _cli(tmp_path, config)
    canonical = pd.read_csv(Path(data["root"]) / "manifest.csv")
    assert set(canonical.task_id) == set(data["raw"]) and len(canonical) == 14
    outputs = [json.loads(path.read_text(encoding="utf8")) for path in output.rglob("evaluation.json")]
    assert {(r["experiment"], r["training_contract"]["label_fraction"]) for r in outputs} == {
        (arm, fraction) for arm in "ABCD" for fraction in (1., .1)
    }
    fingerprints = {r["data_coverage"]["test"]["window_index_sha256"] for r in outputs}
    assert len(fingerprints) == 1 and len(next(iter(fingerprints))) == 64
    assert {r["checkpoint_selection"] for r in outputs} == {"best_val_subject_macro_mae_deg"}
    assert {r["valid_angle_count"] for r in outputs} == {(600 - 39) * 20}
    external_runs = [r["training_contract"]["pretrain_contract"] for r in outputs if r["experiment"] == "C"]
    assert {(run["ssl_sampling"], run["ssl_subset"]["external_fraction"]) for run in external_runs} == {
        (sampler, size) for sampler in ("fixed_steps", "full_pass") for size in (.5, 1.)
    }
    assert all("emg2pose/pose" not in run["source_window_counts"] for run in external_runs)
    # The two wrists of a typing session contribute two windows to the same dose.
    assert {(run["ssl_subset"]["external_fraction"], sum(run["source_window_counts"].values()))
            for run in external_runs} == {(.5, 5), (1., 10)}

    reports = output / "reports"
    frozen = json.loads((reports / "frozen_recipe.json").read_text(encoding="utf8"))
    method = frozen["method"]
    choices = [c for c in frozen["validation_fits"] if c["arm"] == "C" and c["labels"] == 1.
               and c["steps"] is None and c["external"] == 1. and not c["fixed"]]
    assert {(c["objective"], c["readout"]) for c in choices} == {
        (objective, "direct") for objective in ("reconstruction", "wide100", "band100")
    }
    winner = next(c for c in choices if (c["objective"], c["readout"]) == (method["objective"], method["readout"]))
    assert winner["val_subject_macro_mae_deg"] == min(c["val_subject_macro_mae_deg"] for c in choices)
    assert winner["val_subject_macro_mae_deg"] == method["mean_val_subject_macro_mae_deg"]
    assert method["selection_arm"] == "C"
    assert method["checkpoint_sha256"]["0"] == winner["sha256"]
    assert {r["checkpoint_sha256"] for r in outputs} <= {c["sha256"] for c in frozen["validation_fits"]}
    assert len(outputs) == len(frozen["tests"])
    assert {(c["arm"], c["labels"]) for c in frozen["tests"] if c["selection_sha"]} == {
        (arm, labels) for arm in "ABCD" for labels in (1., .1)
    }
    index = (reports / "index.md").read_text(encoding="utf8")
    expected_reports = {"validation-spectrum", "scale-C-full-pass", "scale-C-fixed-steps",
                        "ablation-C-patch-vs-wide100", "ablation-C-wide100-vs-band100",
                        "ablation-C-patch-vs-band100", "paired-labels-1", "paired-labels-0.1",
                        "optimized-labels-1", "optimized-labels-0.1"}
    if method["objective"] != "reconstruction":
        expected_reports.update({"optimized-scale-C-full-pass", "optimized-scale-C-fixed-steps"})
        expected_reports.update({"frozen-target-matched-labels-1", "frozen-target-matched-labels-0.1"})
    assert set(frozen["reports"]) | {"validation-spectrum"} == expected_reports
    for name in expected_reports:
        assert f"({name}.md)" in index
        assert "|" in (reports / f"{name}.md").read_text(encoding="utf8")

    def weight_times():
        return {p.relative_to(output): p.stat().st_mtime_ns for p in output.rglob("*.ckpt")}

    before = weight_times()
    assert before and list(output.rglob("pipeline-complete.json"))
    _cli(tmp_path, config)
    assert before == weight_times()
