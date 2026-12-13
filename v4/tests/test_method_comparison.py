"""One-factor readout and pretraining objective comparisons."""
import json

import pytest

from test_transfer_comparison import run


def method_row(factor, improved, arm="D", seed=3):
    row = run(arm, seed=seed, effects=(0., 0.) if not improved else (2., -1.))
    contract = row["training_contract"]
    row["checkpoint_sha256"] = ("d" if improved else "c") * 64
    row["data_coverage"]["test"]["window_index_sha256"] = "e" * 64
    if arm in "BCD":
        contract["init_encoder"] = f"/copy-{improved}/last.ckpt"
        contract["init_encoder_sha256"] = ("a" if improved and factor == "forecast" else "b") * 64
    if improved and factor == "forecast":
        for stage in (contract, contract["pretrain_contract"]):
            stage["objective"].update(forecast_weight=.25, forecast_horizon=5)
    if improved and factor == "pose-readout":
        contract["pose_readout"] = "anchored_delta"
        contract["objective"].update(forecast_weight=0., forecast_horizon=5)
    return row


def report(tmp_path, factor, *rows):
    from semg_fm.pose_transfer.method_comparison import method_report
    names = []
    for i, row in enumerate(rows):
        name = tmp_path / f"{i}.json"
        name.write_text(json.dumps(row), encoding="utf8")
        names.append(name)
    return method_report(names, factor)


@pytest.mark.parametrize(("factor", "arm"), [("pose-readout","A"), ("pose-readout","C"), ("forecast","D")])
def test_method_report_pairs_subjects_seed_and_legacy_defaults(tmp_path, factor, arm):
    rows = [method_row(factor, variant, arm) for variant in (False, True)]
    text = report(tmp_path, factor, *rows)
    assert "平均收益 -0.7273°" in text and "用户等权收益 0.5000°" in text
    assert report(tmp_path, factor, *rows[::-1]) == text


@pytest.mark.parametrize(("factor","change"), [
    ("pose-readout", lambda c: c.update(init_encoder_sha256="f"*64)),
    ("pose-readout", lambda c: c.pop("init_encoder_sha256")),
    ("pose-readout", lambda c: c.update(pose_readout="unknown")),
    ("forecast", lambda c: c["pretrain_contract"]["objective"].update(forecast_horizon=6)),
    ("forecast", lambda c: c["pretrain_contract"]["objective"].update(forecast_weight=.5)),
    ("forecast", lambda c: c["objective"].update(forecast_weight=0.)),
    ("forecast", lambda c: c["pretrain_contract"]["objective"].update(mask_ratio=.1)),
    ("forecast", lambda c: c.update(init_encoder_sha256="b"*64)),
    ("forecast", lambda c: c.update(pose_readout="anchored_delta")),
])
def test_rejects_other_method_changes(tmp_path, factor, change):
    base, candidate = (method_row(factor, x) for x in (False, True))
    change(candidate["training_contract"])
    with pytest.raises(ValueError):
        report(tmp_path, factor, base, candidate)


def test_requires_same_seed_set_and_exact_test_index(tmp_path):
    base, new = (method_row("pose-readout", x) for x in (False, True))
    with pytest.raises(ValueError, match="seed"):
        report(tmp_path, "pose-readout", base, new, method_row("pose-readout", False, seed=4))
    new["data_coverage"]["test"]["window_index_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="controls"):
        report(tmp_path, "pose-readout", base, new)


def test_spectral_report_pairs_same_full_c_with_distinct_ssl_weights(tmp_path):
    rows = []
    for name, improved in [('wide100', False), ('band100', True)]:
        row = method_row('forecast', improved, arm='C')
        row['checkpoint_selection'] = 'best_val_subject_macro_mae_deg'
        c = row['training_contract']
        c['validation_monitor'] = 'val/subject_macro_mae_deg'
        pre = c['pretrain_contract']
        pre.update(ssl_sampling='full_pass', ssl_epochs=1, verified_epochs=1, updates_per_epoch=12,
                   steps=12, actual_steps=12, ssl_subset={'external_fraction': 1.},
                   source_window_counts={task:12 for task in ('typing','wrist_angle','handwriting','discrete_gesture')})
        for stage in (c, pre):
            stage['objective'].update(forecast_weight=0., spectral_target=name)
        rows.append(row)
    text = report(tmp_path, 'wide100-vs-band100', *rows)
    assert 'wide100 MAE' in text and 'band100 MAE' in text
    for row in rows:
        row['training_contract']['init_encoder_sha256'] = 'c'*64
    with pytest.raises(ValueError, match='same pretrained checkpoint'):
        report(tmp_path, 'wide100-vs-band100', *rows)

