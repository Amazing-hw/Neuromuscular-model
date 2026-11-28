"""Selection uses only complete, paired validations before the held-out test."""
import hashlib
import json

import pytest

from semg_fm.pose_transfer.validation_selection import _rank_candidates
from compare_pose_transfer import check_runs
from test_transfer_comparison import run


def make_fits(tmp_path):
    for seed in (0, 1):
        for steps, lr, score in [(20000, .0003, 8 + 2*seed), (40000, .0001, 11 - 5*seed)]:
            pose = tmp_path / "A" / f"seed-{seed}" / f"pose-1-s{steps}-lr{lr}"
            pose.mkdir(parents=True)
            c = run("A", seed)["training_contract"]
            c.update(steps=steps, coverage={"val": {"windows": 20}})
            c["optimizer"]["learning_rate"] = lr
            c["experiment"]["finetune_steps"] = steps
            (pose / "protocol.json").write_text(json.dumps(c))
            fit = dict(global_step=steps, planned_steps=steps, best_val_mae_deg=score,
                       best_val_checkpoint="epoch=0-step=100.ckpt",
                       best_val_checkpoint_sha256=hashlib.sha256(str((lr, seed)).encode()).hexdigest())
            (pose / "fit_summary.json").write_text(json.dumps(fit))


def select(tmp_path):
    return _rank_candidates(tmp_path, "A", 1, [0, 1], [(20000, .0003), (40000, .0001)])


def test_selects_on_paired_mean(tmp_path):
    make_fits(tmp_path)
    result = select(tmp_path)
    assert result["selected"] == {"steps": 40000, "learning_rate": .0001}
    assert result["seeds"] == [0, 1] and select(tmp_path) == result


@pytest.mark.parametrize("problem", ["missing", "partial", "coverage", "optimizer", "fit", "nan"])
def test_selection_rejects_incomplete_or_incomparable_candidates(tmp_path, problem):
    make_fits(tmp_path)
    pose = tmp_path/"A"/"seed-1"/"pose-1-s40000-lr0.0001"
    path = pose / ("fit_summary.json" if problem in {"missing","fit","nan"} else "protocol.json")
    data = json.loads(path.read_text())
    if problem == "missing":
        path.unlink()
    else:
        if problem == "partial":
            data["trainer"]["limit_val_batches"] = 1
        elif problem == "coverage":
            data["coverage"]["val"]["windows"] = 19
        elif problem == "optimizer":
            data["optimizer"]["weight_decay"] = 1
        elif problem == "fit":
            data["global_step"] -= 1
        else:
            data["best_val_mae_deg"] = float("nan")
        path.write_text(json.dumps(data))
    with pytest.raises((SystemExit, ValueError, FileNotFoundError)):
        select(tmp_path)
    assert not (tmp_path/"A"/"selection-1.json").exists()


def test_equal_scores_choose_fewer_updates(tmp_path):
    make_fits(tmp_path)
    for fit in tmp_path.glob("A/seed-*/pose-*/fit_summary.json"):
        data = json.loads(fit.read_text())
        data["best_val_mae_deg"] = 9
        fit.write_text(json.dumps(data))
    assert select(tmp_path)["selected"]["steps"] == 20000


def test_macro_checkpoint_ranks_supervised_budgets_by_macro(tmp_path):
    make_fits(tmp_path)
    for path in tmp_path.glob("A/seed-*/pose-*/fit_summary.json"):
        fit = json.loads(path.read_text())
        fit["best_val_subject_macro_mae_deg"] = 7.0 if fit["planned_steps"] == 20000 else 12.0
        fit["validation_monitor"] = "val/subject_macro_mae_deg"
        path.write_text(json.dumps(fit))
        contract_path = path.with_name("protocol.json")
        contract = json.loads(contract_path.read_text())
        contract["validation_monitor"] = fit["validation_monitor"]
        contract_path.write_text(json.dumps(contract))
    record = select(tmp_path)
    assert record["selected"]["steps"] == 20000
    assert record["selection_metric"] == "best_val_subject_macro_mae_deg"
    assert record["candidates"][0]["mean_val_subject_macro_mae_deg"] == 7.
    del fit["best_val_subject_macro_mae_deg"]
    path.write_text(json.dumps(fit))
    with pytest.raises(ValueError, match="validation"):
        select(tmp_path)


def test_validation_budget_must_be_frozen_across_seeds_within_arm():
    rows = [run(a, seed=s) for a in "AD" for s in (0, 1)]
    rows[1]["training_contract"]["optimizer"]["learning_rate"] *= 2
    with pytest.raises(ValueError, match="frozen"):
        check_runs(rows, "validation_selected")
