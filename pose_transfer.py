"""Hydra: prepare → multi-source SSL → emg2pose finetune/evaluate.

See POSE_TRANSFER.md for single-stage commands and run_pose_study.py for paired runs.
"""
import hashlib
import json
import os
from pathlib import Path

import hydra
import torch
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import OmegaConf

from semg_fm.config import validate_devices, validate_seed
from semg_fm.pose_transfer.data import prepare, TransferDataModule
from semg_fm.pose_transfer.module import TransferModule
from semg_fm.reproducibility import write_run_metadata


def _training_geometry(data, action):
    data = dict(data)
    if action in ('finetune', 'evaluate') and 'pose_window_ms' in data:
        data['window_ms'] = data['pose_window_ms']
        data['stride_ms'] = data['pose_stride_ms']
    return data


def _record_digest(dataset):
    ids = sorted((str(r['path']), str(r['source_sha256'])) for r in dataset.records)
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_selection(path, saved, digest):
    path = Path(path)
    planned = saved['hyper_parameters']['max_steps']
    if path.name == 'last.ckpt' and saved['global_step'] == planned:
        return 'final_step', planned
    # The callback stored in an intermediate checkpoint cannot tell whether a
    # later validation run beat it. Verify against the completed fit instead.
    summary_path = path.parent.parent / 'fit_summary.json'
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding='utf8'))
        if (summary.get('global_step') == summary.get('planned_steps') == planned
                and summary.get('best_val_checkpoint') == path.name
                and summary.get('best_val_checkpoint_sha256') == digest):
            return 'best_val_mae_deg', planned
    return 'unknown', None


def execute(cfg):
    c = OmegaConf.to_container(cfg, resolve=True)
    c['objective'].setdefault('mask_policy', 'legacy')
    action, data = c['action'], c['data']
    if action not in ('prepare', 'pretrain', 'finetune', 'evaluate'):
        raise ValueError('action must be prepare/pretrain/finetune/evaluate')
    if action == 'prepare':
        return prepare(data['root'], data['manifest'], data['prepared'], data['max_gap_samples'], data['exclude_train_counterparts'])
    validate_seed(c['seed']); validate_devices(c['trainer']['devices'])
    seed_everything(c['seed'], workers=True)
    exp = c['experiment']
    if c['init_encoder'] and c['resume_from']:
        raise ValueError('init_encoder and resume_from are mutually exclusive')
    if action == 'pretrain' and not exp['requires_pretrain']:
        raise ValueError('A/E are supervised controls and do not pretrain')
    if action == 'pretrain' and c['init_encoder']:
        raise ValueError('pretraining starts from random initialization; use resume_from to resume')
    if action == 'finetune':
        if exp['requires_pretrain'] and not (c['init_encoder'] or c['resume_from']):
            raise ValueError('B/C/D finetuning requires init_encoder (SSL) or resume_from (pose)')
        if not exp['requires_pretrain'] and c['init_encoder']:
            raise ValueError('A/E must start from scratch')
    if action == 'evaluate' and c['resume_from']:
        raise ValueError('resume_from applies to training only; evaluation requires a fresh output_dir')
    if action == 'evaluate' and not c['checkpoint']:
        raise ValueError('evaluation requires checkpoint=...')
    data = _training_geometry(data, action)
    for name in ('window_ms', 'eval_window_ms'):
        count = data[name]*2
        if count != int(count) or count % c['model']['patch_samples']:
            raise ValueError(f'{name} must produce a whole number of patches at 2000 Hz')
    dm = TransferDataModule(data, action, exp['sources'], c['seed'], c['label_fraction'])
    dm.setup()
    # DDP re-launches this script. Resolve the timestamped output once in rank 0
    # and inherit it; children may start in a later second and resolve ${now}
    # differently. Explicit output_dir is still preferred for server runs.
    child_rank = int(os.environ.get('LOCAL_RANK', 0)) > 0
    output = Path(os.environ.get('SEMG_TRANSFER_RUN_DIR', c['output_dir']) if child_rank else c['output_dir']).resolve()
    os.environ['SEMG_TRANSFER_RUN_DIR'] = str(output)
    # Keep run files separate: accidentally reusing one run directory is not a resume.
    if (output/'run_metadata.json').exists() and not c['resume_from'] and int(os.environ.get('LOCAL_RANK', 0)) == 0:
        raise ValueError('output_dir already contains a run; choose a fresh directory')
    output.mkdir(parents=True, exist_ok=True)
    options = dict(c['trainer'])
    steps = c['pretrain_steps'] if action == 'pretrain' else exp['finetune_steps']
    contract = dict(protocol_version=2, output_dim=c['output_dim'], experiment=exp, seed=c['seed'], label_fraction=c['label_fraction'],
                    steps=steps, model=c['model'], hidden_dim=c['hidden_dim'],
                    window_ms=data['window_ms'], stride_ms=data['stride_ms'],
                    eval_window_ms=data['eval_window_ms'], batch_size=data['batch_size'],
                    trainer=c['trainer'], artifact_sha256=dm.artifact_hash,
                    batches_per_epoch=data['batches_per_epoch'], source_alpha=data['source_alpha'], optimizer=c['optimizer'], objective=c['objective'],
                    init_encoder=c['init_encoder'])
    if 'train' in dm.datasets:
        contract['train_records_sha256'] = _record_digest(dm.datasets['train'])
        contract['train_window_count'] = len(dm.datasets['train'])
    if action == 'pretrain' and c['objective']['mask_policy'] != 'legacy':
        tokens = int(data['window_ms'] * 2) // c['model']['patch_samples']
        if tokens < 3:
            raise ValueError('structured pretraining masks require at least three tokens')
    options.update(max_steps=steps, max_epochs=-1, use_distributed_sampler=False,
                   default_root_dir=str(output))
    if action == 'evaluate':
        saved = torch.load(c['checkpoint'], map_location='cpu', weights_only=False)
        evaluated_step = int(saved['global_step'])
        evaluated_hash = _file_hash(c['checkpoint'])
        selection, completed_steps = _checkpoint_selection(c['checkpoint'], saved, evaluated_hash)
        if 'study_best_sha256' in c:
            if selection != 'best_val_mae_deg' or c['study_best_sha256'] != evaluated_hash:
                raise ValueError('weights do not match the completed fit\'s best validation checkpoint')
            trained = saved['hyper_parameters']['run_contract']
            if (trained['seed'], trained['label_fraction']) != (c['seed'], c['label_fraction']):
                raise ValueError('validation checkpoint seed or label fraction differs from the requested study run')
        del saved
        module = TransferModule.load_from_checkpoint(c['checkpoint'], map_location='cpu',
                                                    run_dir=str(output), export_predictions=c['export_predictions'])
        module.evaluated_step = evaluated_step
        module.evaluated_sha256 = evaluated_hash
        module.checkpoint_selection = selection
        module.completed_fit_steps = completed_steps
        module.evaluation_precision = str(options.get('precision', '32-true'))
        # Single-checkpoint evaluation takes the training identity from the weights.
        contract['seed'] = module.hparams.run_contract['seed']
        contract['label_fraction'] = module.hparams.run_contract['label_fraction']
        if module.hparams.mode != 'pose' or module.hparams.artifact_hash != dm.artifact_hash:
            raise ValueError('evaluation requires pose checkpoint with the same preprocessing artifact')
        if module.hparams.experiment != exp['name'] or module.hparams.model_config != c['model']:
            raise ValueError('evaluation experiment/model config does not match checkpoint')
    else:
        hp = (torch.load(c['resume_from'], map_location='cpu', weights_only=False)['hyper_parameters']
              if c['resume_from'] else None)
        recurrent_precision = 'legacy_autocast'
        if action == 'finetune':
            # A resumed pose decoder must preserve its original numerical path.
            recurrent_precision = 'parameter_dtype' if hp is None else hp.get('recurrent_precision', 'legacy_autocast')
            if hp is not None and hp['run_contract'].get('recurrent_precision', 'legacy_autocast') != recurrent_precision:
                raise ValueError('resume checkpoint has inconsistent recurrent_precision')
            contract['recurrent_precision'] = recurrent_precision
        module = TransferModule(c['model'], mode='ssl' if action == 'pretrain' else 'pose',
                                output_dim=c['output_dim'], hidden_dim=c['hidden_dim'],
                                max_steps=steps, artifact_hash=dm.artifact_hash, experiment=exp['name'],
                                run_dir=str(output), export_predictions=c['export_predictions'],
                                run_contract=contract, recurrent_precision=recurrent_precision,
                                **c['optimizer'], **c['objective'])
        if action == 'finetune' and c['init_encoder']:
            source = torch.load(c['init_encoder'], map_location='cpu', weights_only=False)
            if source['hyper_parameters']['experiment'] != exp['name']:
                raise ValueError('SSL checkpoint source pool/experiment differs from requested B/C/D')
            pre_contract = dict(source['hyper_parameters']['run_contract'])
            if pre_contract['seed'] != c['seed']:
                raise ValueError('SSL and pose seeds must match in paired B/C/D experiments')
            if source['global_step'] != pre_contract['steps']:
                raise ValueError('use the completed fixed-budget SSL checkpoint')
            pre_contract['actual_steps'] = int(source['global_step'])
            del source
            module.load_encoder(c['init_encoder'])
            module.hparams.run_contract['init_encoder_sha256'] = _file_hash(c['init_encoder'])
            module.hparams.run_contract['pretrain_contract'] = pre_contract
        if c['resume_from']:
            for key in ('mode', 'model_config', 'artifact_hash', 'experiment', 'max_steps'):
                if hp[key] != module.hparams[key]:
                    raise ValueError(f'resume checkpoint mismatch: {key}')
            previous = hp['run_contract']
            old_objective = {'mask_policy': 'legacy', **previous['objective']}
            if action == 'pretrain' and old_objective != contract['objective']:
                raise ValueError('resume checkpoint mismatch: SSL objective')
            for key in ('seed', 'label_fraction', 'window_ms', 'stride_ms', 'batch_size',
                        'optimizer', 'source_alpha', 'eval_window_ms'):
                if previous[key] != contract[key]:
                    raise ValueError(f'resume data contract mismatch: {key}')
            for key in ('train_records_sha256', 'train_window_count', 'batches_per_epoch'):
                if key in previous and previous[key] != contract[key]:
                    raise ValueError(f'resume training set or sampling schedule changed: {key}')
            for key in ('accumulate_grad_batches', 'precision', 'gradient_clip_val', 'gradient_clip_algorithm',
                        'limit_train_batches', 'limit_val_batches', 'val_check_interval', 'check_val_every_n_epoch'):
                old, new = previous['trainer'].get(key), contract['trainer'].get(key)
                # Lightning distinguishes an integer batch count from a fractional limit.
                if type(old) is not type(new) or old != new:
                    raise ValueError(f'resume trainer settings changed: {key}')
            if previous.get('init_encoder') and not previous.get('init_encoder_sha256'):
                # Earlier fits recorded the SSL digest only in their sidecar.
                sidecar = Path(c['resume_from']).parent.parent / 'protocol.json'
                if sidecar.is_file():
                    original = json.loads(sidecar.read_text(encoding='utf8'))
                    if original.get('init_encoder') == previous['init_encoder']:
                        previous['init_encoder_sha256'] = original.get('init_encoder_sha256')
            module.hparams.run_contract = previous
    if action != 'pretrain':
        widths = {r['output_dim'] for ds in dm.datasets.values() for r in ds.records}
        if widths != {module.hparams.output_dim}:
            raise ValueError(f'pose output_dim mismatch: data has {widths}')
    checkpoint = ModelCheckpoint(dirpath=str(output/'checkpoints'), save_last=True,
                                 monitor=None if action == 'pretrain' else 'val/mae_deg',
                                 save_top_k=0 if action == 'pretrain' else 1,
                                 filename='{epoch}-{step}', mode='min')
    options['callbacks'] = [checkpoint]
    trainer = Trainer(**options)
    if trainer.is_global_zero:
        OmegaConf.save(cfg, output/'resolved_config.yaml', resolve=True)
        write_run_metadata(output, manifest_path=data['manifest'], data_config=data,
                           trainer_config=c['trainer'], command=f'pose_transfer:{action}')
        provenance = contract if action == 'evaluate' else module.hparams.run_contract
        protocol = dict(provenance, coverage=dm.summary,
                        evaluated_checkpoint=c['checkpoint'],
                        checkpoint_sha256=evaluated_hash if action == 'evaluate' else None,
                        init_encoder_sha256=provenance.get('init_encoder_sha256'))
        (output/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    if action == 'evaluate':
        return trainer.test(module, datamodule=dm)
    trainer.fit(module, datamodule=dm, ckpt_path=c['resume_from'])
    # Always retain final weights for fixed-step SSL; selection never uses pose test data.
    trainer.save_checkpoint(str(output/'checkpoints'/'last.ckpt'))
    if trainer.is_global_zero:
        best_path = Path(checkpoint.best_model_path).name if checkpoint.best_model_path else None
        fit_summary = dict(global_step=trainer.global_step, planned_steps=steps,
                           best_val_checkpoint=best_path, final_checkpoint='last.ckpt',
                           best_val_checkpoint_sha256=_file_hash(checkpoint.best_model_path) if best_path else None,
                           best_val_mae_deg=float(checkpoint.best_model_score)
                           if checkpoint.best_model_score is not None else None)
        (output/'fit_summary.json').write_text(json.dumps(fit_summary, indent=2), encoding='utf-8')
    return module


@hydra.main(version_base='1.3', config_path='configs', config_name='pose_transfer')
def main(cfg):
    execute(cfg)


if __name__ == '__main__':
    main()
