import json
from copy import deepcopy

import pytest

from compare_pose_transfer import summarize


def run(experiment, seed=3, effects=(2., -1.)):
    trainer = dict(devices=1, accumulate_grad_batches=1, precision="32-true")
    contract = dict(protocol_version=2, model=dict(d_model=4), hidden_dim=4, output_dim=20,
                    window_ms=5000, stride_ms=5000, eval_window_ms=5000, trainer=trainer,
                    optimizer=dict(learning_rate=0.001), source_alpha=0.5, objective=dict(mask_ratio=.5),
                    batch_size=4, train_records_sha256="ab"*32, train_window_count=48, artifact_sha256="ac"*32,
                    seed=seed, steps=10, label_fraction=1., experiment=dict(name=experiment))
    sources = dict(B="pose", C="external", D="all")
    if experiment in sources:
        contract["pretrain_contract"] = dict(deepcopy(contract), experiment=dict(name=experiment, sources=sources[experiment]),
                                             window_ms=1000, steps=30, actual_steps=30)
    groups = {}
    for i, (n, effect) in enumerate(zip([100, 1000], effects)):
        stats = dict(valid_angle_count=n, mae_deg=10.-effect, rmse_deg=10.-effect)
        for key in (f"subject_id:S:{i}", f"generalization_subject:user:S:{i}"):
            groups[key] = stats.copy()
    return dict(artifact_sha256=contract['artifact_sha256'], training_contract=contract, checkpoint_step=8,
                experiment=experiment, checkpoint_selection="best_val_mae_deg", full_test_loader=True,
                completed_fit_steps=10, evaluation_precision="32-true", groups=groups, data_coverage=dict(test=dict(windows=20)),
                mae_deg=10.-sum(e*n for e,n in zip(effects, [100, 1000]))/1100, rmse_deg=12.,
                valid_angle_count=1100, evaluation_window_ms=5000, protocol="regression")


def report(tmp_path, *records):
    paths = []
    for i, row in enumerate(records):
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps(row), encoding="utf-8")
        paths.append(path)
    return summarize(paths)


def test_bootstrap_pairs_subjects_not_frames_and_stratifies(tmp_path):
    b, d = run("B", effects=(0,0)), run("D")
    text = report(tmp_path, b, d)
    assert "用户等权收益 0.5000°" in text
    assert "user" in text and "95% CI" in text
    assert "平均收益 -0.7273°" in text
    assert text == report(tmp_path, d, b)


@pytest.mark.parametrize(("mutation", "message"), [
    (lambda r: r["training_contract"]["pretrain_contract"].update(seed=9), "seed"),
    (lambda r: r["training_contract"]["pretrain_contract"].update(actual_steps=29), "actual_steps"),
    (lambda r: r["training_contract"]["pretrain_contract"].update(optimizer={"learning_rate":0.2}), "pretraining"),
    (lambda r: r["training_contract"].update(train_records_sha256="ff"*32), "train records"),
    (lambda r: r.update(valid_angle_count=1099), "coverage"),
    (lambda r: r["groups"]["generalization_subject:user:S:0"].update(valid_angle_count=99), "coverage"),
    (lambda r: r.update(checkpoint_step=11), "checkpoint_step"),
    (lambda r: r.update(completed_fit_steps=9), "completed_fit_steps"),
    (lambda r: r.update(evaluation_precision="bf16-mixed"), "precision"),
    (lambda r: r["training_contract"]["trainer"].update(limit_val_batches=1), "full validation"),
    (lambda r: r["training_contract"]["trainer"].update(limit_train_batches=1), "protocol"),
    (lambda r: r["training_contract"].pop("pretrain_contract"), "pretrain_contract"),
])
def test_strict_comparison_rejects_mismatched_pairs(tmp_path, mutation, message):
    b, d = run("B"), run("D")
    mutation(d)
    with pytest.raises(ValueError, match=message):
        report(tmp_path, b, d)


def test_same_global_batch_but_different_accumulation_changes_source_draws(tmp_path):
    b, d = run("B"), run("D")
    # Both see 4 examples per update. D draws two independently selected
    # source batches and validates twice as often for a fixed microbatch epoch.
    for contract in (d["training_contract"], d["training_contract"]["pretrain_contract"]):
        contract["batch_size"] = 2
        contract["trainer"]["accumulate_grad_batches"] = 2
    with pytest.raises(ValueError, match="protocol|pretraining"):
        report(tmp_path, b, d)


def test_legacy_rows_marked_and_cannot_mix_versions(tmp_path):
    b = run("B")
    b["training_contract"].pop("protocol_version")
    assert "历史结果" in report(tmp_path, b)
    with pytest.raises(ValueError, match="version"):
        report(tmp_path, b, run("D"))


def test_report_explicit_macro_checkpoint_and_absolute_subgroup_mae(tmp_path):
    b, d = run("B", effects=(0, 0)), run("D")
    for row in (b, d):
        row["checkpoint_selection"] = "best_val_subject_macro_mae_deg"
        row["training_contract"]["validation_monitor"] = "val/subject_macro_mae_deg"
    result = report(tmp_path, b, d)
    assert "|D|user|2|9.5000 ± NA|" in result
    d["training_contract"]["trainer"]["limit_val_batches"] = 1
    with pytest.raises(ValueError, match="full validation"):
        report(tmp_path, b, d)
