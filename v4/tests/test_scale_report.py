"""A scale curve needs different data pools and otherwise paired evaluations."""
import hashlib
import json
import math

import pytest

from semg_fm.pose_transfer.scale_comparison import scale_report
from test_transfer_comparison import run


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def scaled(fraction, seed=0, arm="C", sampling="full_pass"):
    row = run(arm, seed)
    row["mae_deg"] = 15 - fraction
    row["checkpoint_sha256"] = digest(("pose",fraction,seed))
    row["training_contract"]["init_encoder_sha256"] = digest(("ssl",fraction,seed))
    row["data_coverage"]["test"]["window_index_sha256"] = digest("test")
    pre = row["training_contract"]["pretrain_contract"]
    tasks = ["typing", "handwriting", "discrete_gesture", "wrist_angle"]
    if arm == "D":
        tasks.append("pose")
    sources = {}
    for task in tasks:
        n = 10 if task == "pose" else math.ceil(fraction * 10)
        sources["dataset/" + task] = dict(eligible_sessions=10, eligible_windows=100,
                                         selected_sessions=n, selected_windows=10*n, covered_samples=1500*10*n,
                                         eligible_subjects=5, selected_subjects=min(5,n), eligible_covered_samples=150000,
                                         ranked_sessions_sha256=digest((task,10)), selected_sessions_sha256=digest((task,n)))
    pre["ssl_subset"] = dict(policy="nested_external_sessions_v1", subset_seed=0, external_fraction=fraction,
                             normalization="prepared_train_pool", sources=sources)
    pre["source_window_counts"] = {k: s["selected_windows"] for k, s in sources.items()}
    pre["train_window_count"] = sum(pre["source_window_counts"].values())
    pre["train_records_sha256"] = digest(fraction)
    pre["source_alpha"] = 0.
    pre["ssl_sampling"] = sampling
    if sampling == "full_pass":
        updates = math.ceil(pre["train_window_count"]/4)
        pre.update(ssl_epochs=3, verified_epochs=3, steps=updates*3, actual_steps=updates*3,
                   updates_per_epoch=updates, microbatches_per_epoch=updates)
    return row


def compare(tmp_path, rows):
    paths = []
    for i, row in enumerate(rows):
        p = tmp_path / f"{i}.json"
        p.write_text(json.dumps(row), encoding="utf8")
        paths.append(p)
    return scale_report(paths)


@pytest.mark.parametrize("sampling", ["full_pass", "fixed_steps"])
@pytest.mark.parametrize("arm", ["C", "D"])
def test_curve_accepts_only_expected_exposure_differences(tmp_path, sampling, arm):
    rows = [scaled(f, s, arm, sampling) for f in (.1, .3, 1.) for s in range(2)]
    text = compare(tmp_path, rows)
    assert "0.9000°" in text and "固定" in text
    assert "覆盖小时" in text and "0.1" in text and "0.3" in text
    assert compare(tmp_path, rows[::-1]) == text


@pytest.mark.parametrize("change", [
    lambda r: r["data_coverage"]["test"].pop("window_index_sha256"),
    lambda r: r["data_coverage"]["test"].update(window_index_sha256=digest("other")),
    lambda r: r["training_contract"].update(train_records_sha256=digest("other_labels")),
    lambda r: r["training_contract"].update(init_encoder_sha256=digest(("ssl",.1,0))),
    lambda r: r.update(checkpoint_sha256=digest(("pose",.1,0))),
    lambda r: r["training_contract"].update(pose_readout="anchored_delta"),
    lambda r: r["training_contract"]["pretrain_contract"]["objective"].update(mask_ratio=.6),
    lambda r: r["training_contract"]["pretrain_contract"]["ssl_subset"].update(subset_seed=8),
    lambda r: r["training_contract"]["pretrain_contract"]["ssl_subset"]["sources"]["dataset/typing"].update(ranked_sessions_sha256=digest("different_pool")),
    lambda r: r["training_contract"]["pretrain_contract"]["ssl_subset"]["sources"]["dataset/pose"].update(selected_sessions=3),
    lambda r: r["training_contract"]["pretrain_contract"]["ssl_subset"]["sources"]["dataset/typing"].update(covered_samples=1),
    lambda r: r["training_contract"]["pretrain_contract"].update(source_window_counts={}),
])
def test_rejects_changed_control_or_exposure(tmp_path, change):
    rows = [scaled(f, arm="D") for f in (.1, 1.)]
    change(rows[-1])
    with pytest.raises(ValueError):
        compare(tmp_path, rows)


def test_rejects_missing_seed_or_identical_effective_sizes(tmp_path):
    with pytest.raises(ValueError, match="seed"):
        compare(tmp_path, [scaled(.1), scaled(.3), scaled(.3, 1)])
    with pytest.raises(ValueError, match="distinct"):
        compare(tmp_path, [scaled(.01), scaled(.1)])


def test_fixed_steps_requires_source_weights_and_budget_to_be_fixed(tmp_path):
    rows = [scaled(f, sampling="fixed_steps") for f in (.1, 1.)]
    rows[0]["training_contract"]["pretrain_contract"]["source_alpha"] = .5
    with pytest.raises(ValueError, match="alpha"):
        compare(tmp_path, rows)
    rows[0]["training_contract"]["pretrain_contract"].update(source_alpha=0, steps=60, actual_steps=60)
    with pytest.raises(ValueError, match="controls"):
        compare(tmp_path, rows)
