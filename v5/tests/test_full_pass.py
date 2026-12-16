"""Synthetic coverage and DDP sharding checks for complete SSL epochs."""
import json
from collections import Counter
from itertools import chain
from types import SimpleNamespace

import pytest

from test_pose_transfer import transfer_root
from semg_fm.pose_transfer import data
from semg_fm.reproducibility import manifest_digest


@pytest.mark.parametrize("size,batch,world", [(19, 3, 3), (18, 3, 3), (2, 4, 3), (1, 2, 1)])
def test_full_pass_shards_and_padding(size, batch, world):
    ranks = [data.FullPassBatches(size, batch, seed=23, rank=rank, world_size=world)
             for rank in range(world)]
    steps = (size + batch * world - 1) // (batch * world)
    assert all(len(sampler) == steps for sampler in ranks)
    slots = []
    for shards in zip(*ranks, strict=True):
        assert all(len(shard) == batch for shard in shards)
        slots.extend(chain.from_iterable(shards))
    assert len(slots) == steps * batch * world
    assert sorted(index for index, padding in slots if not padding) == list(range(size))
    assert all(0 <= index < size for index, _ in slots)
    assert all(padding for _, padding in slots[size:])


def test_full_pass_shuffle_is_replayable_by_epoch_and_seed():
    sampler = data.FullPassBatches(41, 3, seed=12, rank=1, world_size=2)
    initial = list(sampler)
    sampler.set_epoch(1)
    new_epoch = list(sampler)
    assert new_epoch != initial
    assert new_epoch == list(data.FullPassBatches(41, 3, seed=12, rank=1, world_size=2, epoch=1))
    assert new_epoch != list(data.FullPassBatches(41, 3, seed=3, rank=1, world_size=2, epoch=1))
    sampler.set_epoch(0)
    assert list(sampler) == initial


def test_full_pass_loader_and_source_counts(canonical_meta_root, tmp_path):
    import pandas as pd

    manifest = canonical_meta_root / "manifest.csv"
    rows = pd.read_csv(manifest, keep_default_na=False).to_dict("records")
    train = []
    counts = Counter()
    for row in rows:
        source = data.source_key(row)
        # Two windows from the first record, three from the others.
        stop = 400 if not train else 600
        counts[source] += stop // 200
        train.append(dict(row, selected_split="train", segments=[[0, stop]], generalization="user",
                          stage="unknown", budget_session=row["session_id"]))
    prepared = tmp_path / "prepared.json"
    prepared.write_text(json.dumps(dict(records=train, scales=dict.fromkeys(counts, 1.),
                                        manifest_sha256=manifest_digest(manifest))), encoding="utf-8")
    config = dict(manifest=manifest, prepared=prepared, root=canonical_meta_root, ssl_sampling="full_pass",
                  batch_size=3, num_workers=0, window_ms=100, stride_ms=100)
    dm = data.TransferDataModule(config, "pretrain", "all", seed=18)
    dm.setup()
    assert dm.summary["source_window_counts"] == dict(counts)
    assert "sampling_probabilities" not in dm.summary
    actual = Counter()
    windows = set()
    # Lightning creates the worker iterator before it advances current_epoch on resume.
    dm.full_pass_start_epoch = 1
    for rank in (0, 1):
        dm.trainer = SimpleNamespace(global_rank=rank, world_size=2, current_epoch=0)
        loader = dm.train_dataloader()
        assert loader.batch_sampler.epoch == 1
        for batch in loader:
            for metadata, weight in zip(batch["metadata"], batch["weight"]):
                if weight.item() == 1.:
                    actual[metadata["source"]] += 1
                    windows.add((metadata["path"], metadata["start_sample"]))
                else:
                    assert weight.item() == 0.
    assert actual == counts
    assert len(windows) == sum(counts.values())


@pytest.mark.parametrize('roll_probability', [0., .5])
def test_checkpoint_restarts_at_next_full_epoch_twice(transfer_root, tmp_path, monkeypatch, roll_probability):
    import shutil
    from pathlib import Path
    import torch
    from pose_transfer import execute
    from semg_fm.pose_transfer.module import TransferModule
    from test_pose_transfer import tiny_config

    cfg = tiny_config(transfer_root, tmp_path / "uninterrupted")
    cfg.ssl_roll_probability = roll_probability
    cfg.action = "prepare"
    execute(cfg)
    cfg.action = "pretrain"
    cfg.data.ssl_sampling = "full_pass"
    cfg.data.batch_size = 8
    cfg.trainer.accumulate_grad_batches = 2
    cfg.ssl_epochs = 3
    cfg.model.dropout = 0.2

    first_step = TransferModule.training_step
    epoch_start = TransferModule.on_train_epoch_start
    order = {}
    captured = {}

    def record_order(self, batch, batch_idx):
        key = Path(self.hparams.run_dir).name, self.current_epoch
        batch_ids = [(m["path"], m["start_sample"], w.item()) for m, w in zip(batch["metadata"], batch["weight"])]
        order.setdefault(key, []).extend(batch_ids)
        return first_step(self, batch, batch_idx)

    def capture(self):
        epoch_start(self)
        run = Path(self.hparams.run_dir)
        if (run.name, self.current_epoch) in {("uninterrupted", 1), ("resume1", 2)}:
            checkpoint = tmp_path / f"after-{self.current_epoch}-epochs.ckpt"
            shutil.copyfile(run / "checkpoints" / "last.ckpt", checkpoint)
            captured[self.current_epoch] = checkpoint

    monkeypatch.setattr(TransferModule, "training_step", record_order)
    monkeypatch.setattr(TransferModule, "on_train_epoch_start", capture)
    uninterrupted = execute(cfg).state_dict()
    for completed in (1, 2):
        name = f"resume{completed}"
        cfg.output_dir = str(tmp_path / name)
        cfg.resume_from = str(captured[completed])
        resumed = execute(cfg).state_dict()
        assert all(torch.equal(resumed[key], weights) for key, weights in uninterrupted.items())
        summary = json.loads((tmp_path / name / "fit_summary.json").read_text())
        assert summary["global_step"] == summary["planned_steps"] == 6
        assert summary["verified_epochs"] == 3
        assert {e for run, e in order if run == name} == set(range(completed, 3))
        for epoch in range(completed, 3):
            assert order[name, epoch] == order["uninterrupted", epoch]


    invalid = tmp_path / "different-rng.ckpt"
    saved = torch.load(captured[1], map_location="cpu", weights_only=False)
    assert saved["hyper_parameters"]["run_contract"].pop("rng_policy") == "torch_epoch_rank_v1"
    torch.save(saved, invalid)
    cfg.resume_from = str(invalid)
    with pytest.raises(ValueError, match="rng_policy"):
        execute(cfg)
