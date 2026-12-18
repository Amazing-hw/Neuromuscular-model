"""Hydra: prepare → multi-source SSL → emg2pose finetune/evaluate.

See README.md and run_pipeline.py for the multi-source transfer study.
"""
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import hydra
import torch
from lightning import Trainer, seed_everything
from lightning.fabric.plugins.environments import LightningEnvironment
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from omegaconf import OmegaConf

from semg_fm.config import aligned_window_samples, validate_devices, validate_seed
from semg_fm.pose_transfer.data import prepare, TransferDataModule
from semg_fm.pose_transfer.module import TransferModule
from semg_fm.pose_transfer.pose_loss import normalize_pose_loss
from semg_fm.pose_transfer.motion_ssl import normalize_horizons
from semg_fm.pose_transfer.model import spectral_target_layout
from semg_fm.pose_transfer.rotation import normalize_roll_probability
from semg_fm.pose_transfer.validation_selection import CHECKPOINT_METRICS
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


def _window_index_digest(dataset):
    # An entry describes every (record, start, stop) in one continuous segment.
    # Hash the compact index, avoiding one object per 5 s test window.
    digest = hashlib.sha256()
    for i, (row, start, stride) in enumerate(dataset.entries):
        record = dataset.records[row]
        count = int(dataset.offsets[i+1] - dataset.offsets[i])
        item = [record['path'], record['source_sha256'], start, stride, dataset.window, count]
        digest.update((json.dumps(item, separators=(',', ':')) + '\n').encode())
    return digest.hexdigest()


def _full_pass_budget(data, trainer, windows, epochs):
    devices = trainer['devices']
    accumulation = trainer['accumulate_grad_batches']
    if type(devices) is not int or trainer.get('num_nodes', 1) != 1:
        raise ValueError('full-pass SSL requires an explicit single-node device count')
    if type(epochs) is not int or epochs < 1 or type(accumulation) is not int or accumulation < 1:
        raise ValueError('ssl_epochs and accumulate_grad_batches must be positive integers')
    limit = trainer.get('limit_train_batches')
    if limit is not None and not (type(limit) is float and limit == 1.0):
        raise ValueError('full-pass SSL requires the entire train loader')
    microbatches = math.ceil(windows / (devices * data['batch_size']))
    return dict(ssl_epochs=epochs, microbatches_per_epoch=microbatches,
                updates_per_epoch=math.ceil(microbatches / accumulation), planned_world_size=devices)


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_contract(hp):
    """Before roll augmentation both fields were absent, equivalent to zero."""
    contract = hp['run_contract']
    roll = normalize_roll_probability(contract.get('roll_probability', 0.))
    if roll != normalize_roll_probability(hp.get('roll_probability', 0.)):
        raise ValueError('checkpoint has inconsistent roll_probability')
    contract['roll_probability'] = roll
    pre = contract.get('pretrain_contract')
    if pre is not None:
        pre['roll_probability'] = normalize_roll_probability(pre.get('roll_probability', 0.))
    return contract


def _check_ssl_recipe(pre, cfg):
    """Bind a dose or objective requested at transfer to the actual SSL run."""
    data, obj = cfg['data'], cfg['objective']
    if (normalize_roll_probability(pre.get('roll_probability', 0.)) !=
            normalize_roll_probability(cfg.get('ssl_roll_probability', 0.))):
        raise ValueError('SSL checkpoint roll_probability differs from requested study')
    requested = cfg.get('experiment', {})
    recorded = pre.get('experiment', {})
    for field in ('name', 'sources'):
        if field in requested and field in recorded and requested[field] != recorded[field]:
            raise ValueError('SSL checkpoint experiment or source pool differs from requested study')
    if requested.get('name') in ('C', 'D'):
        from semg_fm.pose_transfer.protocol import TASKS
        actual = set(pre.get('external_tasks') or TASKS[1:])
        expected = set(data.get('external_tasks') or TASKS[1:])
        if actual != expected:
            raise ValueError('SSL checkpoint external_tasks differ from requested study')
    saved = pre.get('ssl_subset', {})
    if (saved.get('external_fraction', 1.) != data.get('external_fraction', 1.)
            or saved.get('subset_seed', 0) != data.get('subset_seed', 0)):
        raise ValueError('SSL checkpoint external session fraction or ranking seed differs from study')
    old_obj = pre.get('objective', {})
    if old_obj.get('spectral_target', 'patch') != obj.get('spectral_target', 'patch'):
        raise ValueError('SSL checkpoint spectral target differs from study')
    if (old_obj.get('forecast_weight', 0.) != obj.get('forecast_weight', 0.)
            or (obj.get('forecast_weight', 0.) and old_obj.get('forecast_horizon', 5) != obj.get('forecast_horizon', 5))):
        raise ValueError('SSL checkpoint forecast objective differs from study')
    _check_motion_recipe(old_obj, obj)
    if cfg.get('study_check_fixed_budget') and pre.get('ssl_sampling', 'fixed_steps') == 'fixed_steps':
        if pre['steps'] != cfg['pretrain_steps'] or pre['source_alpha'] != data['source_alpha']:
            raise ValueError('SSL checkpoint fixed-step budget or source probabilities differ from study')


def _check_motion_recipe(old_obj, obj):
    if (old_obj.get('motion_weight', 0.) != obj.get('motion_weight', 0.)
            or (obj.get('motion_weight', 0.) and
                normalize_horizons(old_obj.get('motion_horizons', [1, 5])) !=
                normalize_horizons(obj.get('motion_horizons', [1, 5])))):
        raise ValueError('SSL checkpoint motion objective differs from study')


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
        monitor = summary.get('validation_monitor', 'val/mae_deg')
        trained_monitor = saved['hyper_parameters'].get('run_contract', {}).get('validation_monitor', 'val/mae_deg')
        if (summary.get('global_step') == summary.get('planned_steps') == planned
                and summary.get('best_val_checkpoint') == path.name
                and monitor in CHECKPOINT_METRICS and monitor == trained_monitor
                and summary.get('best_val_checkpoint_sha256') == digest):
            return CHECKPOINT_METRICS[monitor], planned
    return 'unknown', None


class _ValidationScores(Callback):
    """Persist metrics with their weights, including when the best epoch precedes the final epoch."""
    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        names = (*CHECKPOINT_METRICS, 'val/left_mae_deg', 'val/right_mae_deg')
        checkpoint['validation_scores'] = {name: float(trainer.callback_metrics[name])
                                           for name in names if name in trainer.callback_metrics}


def execute(cfg, *, pipeline_worker=False):
    c = OmegaConf.to_container(cfg, resolve=True)
    for field in ('ssl_roll_probability', 'pose_roll_probability'):
        c[field] = normalize_roll_probability(c.get(field, 0.))
    c['objective'].setdefault('mask_policy', 'legacy')
    c['objective'].setdefault('spectral_target', 'patch')
    monitor = c.get('validation_monitor', 'val/mae_deg')
    if monitor not in CHECKPOINT_METRICS:
        raise ValueError(f'unknown validation_monitor: {monitor}')
    action, data = c['action'], c['data']
    if action not in ('prepare', 'pretrain', 'finetune', 'evaluate'):
        raise ValueError('action must be prepare/pretrain/finetune/evaluate')
    if action == 'prepare':
        return prepare(data['root'], data['manifest'], data['prepared'], data['max_gap_samples'],
                       data['exclude_train_counterparts'], gni_clock=data.get('gni_clock', 'auto'))
    validate_seed(c['seed']); validate_devices(c['trainer']['devices'])
    seed_everything(c['seed'], workers=True)
    exp = c['experiment']
    if exp.get('name') == 'C' and exp.get('sources') != 'external':
        raise ValueError('experiment C requires external-only pretraining sources')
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
    patch_samples = c['model']['patch_samples']
    samples = aligned_window_samples('window_ms', data['window_ms'], patch_samples)
    pose_loss = normalize_pose_loss(c.get('pose_loss'))
    if (action == 'finetune' and pose_loss['delta_weight']
            and samples // patch_samples <= max(pose_loss['delta_horizons'])):
        raise ValueError('pose window is too short for the requested delta_horizons')
    aligned_window_samples('eval_window_ms', data['eval_window_ms'], patch_samples)
    if action == 'pretrain':
        objective = c['objective']
        horizon = objective.get('forecast_horizon', 5) if objective.get('forecast_weight', 0.) else 0
        if objective.get('motion_weight', 0.):
            horizon = max(normalize_horizons(objective.get('motion_horizons', [1, 5])))
        groups, _ = spectral_target_layout(objective['spectral_target'], patch_samples, samples, horizon)
        if objective['mask_policy'] != 'legacy' and groups < 3:
            raise ValueError('structured pretraining masks require at least three tokens')
    dm = TransferDataModule(data, action, exp['sources'], c['seed'], c['label_fraction'])
    dm.setup()
    if action == 'evaluate':
        dm.summary['test']['window_index_sha256'] = _window_index_digest(dm.datasets['test'])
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
    policy = data.get('ssl_sampling', 'fixed_steps')
    if policy not in ('fixed_steps', 'full_pass'):
        raise ValueError('data.ssl_sampling must be fixed_steps or full_pass')
    full_pass = action == 'pretrain' and policy == 'full_pass'
    budget = {}
    if full_pass:
        budget = _full_pass_budget(data, options, len(dm.datasets['train']), c['ssl_epochs'])
        steps = budget['updates_per_epoch'] * budget['ssl_epochs']
    contract = dict(protocol_version=2, output_dim=c['output_dim'], experiment=exp, seed=c['seed'], label_fraction=c['label_fraction'],
                    steps=steps, model=c['model'], hidden_dim=c['hidden_dim'],
                    window_ms=data['window_ms'], stride_ms=data['stride_ms'],
                    eval_window_ms=data['eval_window_ms'], batch_size=data['batch_size'],
                    trainer=c['trainer'], artifact_sha256=dm.artifact_hash,
                    batches_per_epoch=data['batches_per_epoch'], source_alpha=data['source_alpha'], optimizer=c['optimizer'], objective=c['objective'],
                    init_encoder=c['init_encoder'],
                    roll_probability=c['ssl_roll_probability' if action == 'pretrain' else 'pose_roll_probability'])
    if 'train' in dm.datasets:
        contract['train_records_sha256'] = _record_digest(dm.datasets['train'])
        contract['train_window_count'] = len(dm.datasets['train'])
    if action != 'pretrain':
        contract['validation_monitor'] = monitor
        contract['pose_loss'] = pose_loss
        contract['label_policy'] = data.get('label_policy', 'sessions')
        contract['label_seed'] = data.get('label_seed')
        if 'label_budget' in dm.summary:
            contract['label_budget'] = dm.summary['label_budget']
    if action == 'pretrain':
        contract['ssl_sampling'] = policy
        if exp['name'] in ('C', 'D') and data.get('external_tasks') is not None:
            contract['external_tasks'] = sorted(data['external_tasks'])
        if 'ssl_subset' in dm.summary:
            contract['ssl_subset'] = dm.summary['ssl_subset']
        contract['source_window_counts'] = dm.summary['source_window_counts']
        if full_pass:
            contract.update(budget, verified_epochs=0,
                            rng_policy='torch_epoch_rank_v1')
    # A positive Trainer.max_steps switches Lightning to iteration-based
    # restart semantics. Let its epoch loop own full-pass restarts and keep
    # the derived step count in the optimizer schedule and completion checks.
    options.update(max_steps=-1 if full_pass else steps, max_epochs=c['ssl_epochs'] if full_pass else -1,
                   use_distributed_sampler=False,
                   default_root_dir=str(output))
    if action == 'evaluate':
        saved = torch.load(c['checkpoint'], map_location='cpu', weights_only=False)
        trained = _checkpoint_contract(saved['hyper_parameters'])
        evaluated_step = int(saved['global_step'])
        evaluated_hash = _file_hash(c['checkpoint'])
        selection, completed_steps = _checkpoint_selection(c['checkpoint'], saved, evaluated_hash)
        frozen_selection = c.get('study_selection_sha256')
        if frozen_selection is not None and (not isinstance(frozen_selection, str)
                or re.fullmatch('[0-9a-f]{64}', frozen_selection) is None or 'study_best_sha256' not in c):
            raise ValueError('selection SHA256 requires a valid digest and verified validation checkpoint')
        if 'study_best_sha256' in c:
            if selection != CHECKPOINT_METRICS[monitor] or c['study_best_sha256'] != evaluated_hash:
                raise ValueError('weights do not match the completed fit\'s best validation checkpoint')
            if trained['roll_probability'] != c['pose_roll_probability']:
                raise ValueError('validation checkpoint pose roll_probability differs from the requested study')
            if (trained['seed'], trained['label_fraction']) != (c['seed'], c['label_fraction']):
                raise ValueError('validation checkpoint seed or label fraction differs from the requested study run')
            if normalize_pose_loss(trained.get('pose_loss')) != pose_loss:
                raise ValueError('validation checkpoint pose loss differs from the requested study')
            if (trained.get('label_policy', 'sessions') != contract['label_policy']
                    or trained.get('label_seed') != contract['label_seed']):
                raise ValueError('validation checkpoint supervised sampling differs from request')
            if trained['steps'] != exp['finetune_steps'] or trained['optimizer'] != c['optimizer']:
                raise ValueError('validation checkpoint supervised optimizer or step limit differs from the requested study')
            if exp['requires_pretrain']:
                pre = trained.get('pretrain_contract', {})
                _check_ssl_recipe(pre, c)
                if pre.get('ssl_sampling', 'fixed_steps') != policy or (
                        policy == 'full_pass' and pre.get('verified_epochs') != c['ssl_epochs']):
                    raise ValueError('validation checkpoint SSL protocol differs from the requested study')
        del saved
        module = TransferModule.load_from_checkpoint(c['checkpoint'], map_location='cpu',
                                                    run_contract=trained,
                                                    run_dir=str(output), export_predictions=c['export_predictions'])
        module.evaluated_step = evaluated_step
        module.evaluated_sha256 = evaluated_hash
        module.evaluated_selection_sha256 = frozen_selection
        module.checkpoint_selection = selection
        module.completed_fit_steps = completed_steps
        module.evaluation_precision = str(options.get('precision', '32-true'))
        # Single-checkpoint evaluation takes the training identity from the weights.
        for field in ('seed', 'label_fraction', 'roll_probability'):
            contract[field] = trained[field]
        if 'pretrain_contract' in trained:
            contract['pretrain_contract'] = trained['pretrain_contract']
        if module.hparams.mode != 'pose' or module.hparams.artifact_hash != dm.artifact_hash:
            raise ValueError('evaluation requires pose checkpoint with the same preprocessing artifact')
        if module.hparams.pose_loss != normalize_pose_loss(module.hparams.run_contract.get('pose_loss')):
            raise ValueError('checkpoint has inconsistent pose loss')
        if module.hparams.pose_loss != pose_loss:
            raise ValueError('evaluation pose loss differs from checkpoint')
        if exp['requires_pretrain']:
            pretrained = module.hparams.run_contract.get('pretrain_contract') or {}
            _check_motion_recipe(pretrained.get('objective', {}), c['objective'])
        if module.hparams.get('pose_readout', 'direct') != c.get('pose_readout', 'direct'):
            raise ValueError('evaluation pose readout differs from checkpoint')
        if module.hparams.experiment != exp['name'] or module.hparams.model_config != c['model']:
            raise ValueError('evaluation experiment/model config does not match checkpoint')
    else:
        hp = None
        if c['resume_from']:
            resumed = torch.load(c['resume_from'], map_location='cpu', weights_only=False)
            hp = resumed['hyper_parameters']
            previous = _checkpoint_contract(hp)
            if previous['roll_probability'] != contract['roll_probability']:
                raise ValueError('resume checkpoint mismatch: roll_probability')
            if action == 'finetune' and previous.get('validation_monitor', 'val/mae_deg') != monitor:
                raise ValueError('resume validation monitor differs from the supervised checkpoint')
            if action == 'pretrain' and previous.get('ssl_sampling', 'fixed_steps') != policy:
                raise ValueError('resume checkpoint mismatch: SSL sampling policy')
            if full_pass:
                if previous.get('rng_policy') != contract['rng_policy']:
                    raise ValueError('full-pass resume rng_policy mismatch')
                for key, value in budget.items():
                    if previous.get(key) != value:
                        raise ValueError(f'full-pass resume budget differs: {key}')
                if ('verified_epochs' not in previous or
                        resumed['global_step'] != previous['verified_epochs'] * budget['updates_per_epoch']):
                    raise ValueError('full-pass resume requires a verified, completed epoch checkpoint')
                dm.full_pass_start_epoch = previous['verified_epochs']
            del resumed
        recurrent_precision = 'legacy_autocast'
        if action == 'finetune':
            # A resumed pose decoder must preserve its original numerical path.
            recurrent_precision = 'parameter_dtype' if hp is None else hp.get('recurrent_precision', 'legacy_autocast')
            if hp is not None and hp['run_contract'].get('recurrent_precision', 'legacy_autocast') != recurrent_precision:
                raise ValueError('resume checkpoint has inconsistent recurrent_precision')
            contract['recurrent_precision'] = recurrent_precision
            contract['pose_readout'] = c.get('pose_readout', 'direct')
        module = TransferModule(c['model'], mode='ssl' if action == 'pretrain' else 'pose',
                                output_dim=c['output_dim'], hidden_dim=c['hidden_dim'],
                                max_steps=steps, artifact_hash=dm.artifact_hash, experiment=exp['name'],
                                run_dir=str(output), export_predictions=c['export_predictions'],
                                run_contract=contract, recurrent_precision=recurrent_precision,
                                roll_probability=contract['roll_probability'],
                                pose_readout=contract.get('pose_readout', 'direct'), pose_loss=contract.get('pose_loss'),
                                **c['optimizer'], **c['objective'])
        if action == 'finetune' and c['init_encoder']:
            source = torch.load(c['init_encoder'], map_location='cpu', weights_only=False)
            if source['hyper_parameters']['experiment'] != exp['name']:
                raise ValueError('SSL checkpoint source pool/experiment differs from requested B/C/D')
            pre_contract = _checkpoint_contract(source['hyper_parameters'])
            _check_ssl_recipe(pre_contract, c)
            if pre_contract['seed'] != c['seed']:
                raise ValueError('SSL and pose seeds must match in paired B/C/D experiments')
            if pre_contract.get('ssl_sampling', 'fixed_steps') != policy:
                raise ValueError('SSL checkpoint sampling policy differs from requested study')
            if policy == 'full_pass' and not (pre_contract.get('verified_epochs') ==
                                              pre_contract.get('ssl_epochs') == c['ssl_epochs']):
                raise ValueError('SSL checkpoint has not completed the requested full epochs')
            if source['global_step'] != pre_contract['steps']:
                raise ValueError('use the completed SSL checkpoint')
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
            if action == 'finetune':
                if (previous.get('label_policy', 'sessions') != contract['label_policy']
                        or previous.get('label_seed') != contract['label_seed']):
                    raise ValueError('resume label sampling policy mismatch')
                if hp.get('pose_readout', 'direct') != contract['pose_readout']:
                    raise ValueError('resume pose readout mismatch')
                if (normalize_pose_loss(previous.get('pose_loss')) != pose_loss
                        or normalize_pose_loss(hp.get('pose_loss')) != pose_loss):
                    raise ValueError('resume pose loss mismatch')
                if exp['requires_pretrain']:
                    _check_ssl_recipe(previous.get('pretrain_contract') or {}, c)
            if action == 'pretrain':
                _check_ssl_recipe(previous, c)
                if 'ssl_subset' in previous and previous['ssl_subset'] != contract.get('ssl_subset'):
                    raise ValueError('resume SSL external session pool mismatch')
            old_objective = {'mask_policy': 'legacy', 'spectral_target': 'patch', **previous['objective']}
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
                                 monitor=None if action == 'pretrain' else monitor,
                                 save_top_k=0 if action == 'pretrain' and not full_pass else 1,
                                 save_on_train_epoch_end=True if full_pass else None,
                                 filename='{epoch}-{step}', mode='min')
    options['callbacks'] = [_ValidationScores(), checkpoint] if action == 'finetune' else [checkpoint]
    alternate = None
    if action == 'finetune' and c.get('save_element_best'):
        if monitor != 'val/subject_macro_mae_deg':
            raise ValueError('save_element_best requires primary validation by subject macro MAE')
        # Keep the diagnostic checkpoint separate. Only the primary selector
        # writes last.ckpt or supplies a weight for the official test pass.
        alternate = ModelCheckpoint(dirpath=str(output/'checkpoints'), monitor='val/mae_deg',
                                    save_last=False, save_top_k=1, mode='min',
                                    filename='element-{epoch}-{step}')
        options['callbacks'].append(alternate)
    if pipeline_worker:
        # The coordinator starts a single worker parent. Even in an allocation
        # with SLURM_NTASKS, Lightning must launch ranks on the visible devices.
        plugins = options.get('plugins') or []
        options['plugins'] = [*(plugins if isinstance(plugins, (list, tuple)) else [plugins]),
                              LightningEnvironment()]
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
    start = time.monotonic()
    trainer.fit(module, datamodule=dm, ckpt_path=c['resume_from'])
    fit_seconds = time.monotonic() - start
    if full_pass and (trainer.global_step != steps or module.hparams.run_contract['verified_epochs'] != c['ssl_epochs']):
        raise ValueError('full-pass SSL finished without completing the configured exposure')
    # Retain final SSL weights. Supervised checkpoint selection uses validation MAE.
    trainer.save_checkpoint(str(output/'checkpoints'/'last.ckpt'))
    if trainer.is_global_zero:
        best_path = Path(checkpoint.best_model_path).name if action == 'finetune' and checkpoint.best_model_path else None
        fit_summary = dict(global_step=trainer.global_step, planned_steps=steps,
                           best_val_checkpoint=best_path, final_checkpoint='last.ckpt',
                           best_val_checkpoint_sha256=_file_hash(checkpoint.best_model_path) if best_path else None,
                           best_val_mae_deg=None)
        if action == 'finetune':
            fit_summary['validation_monitor'] = monitor
        if best_path:
            # Read the selected weights' metrics, not callback_metrics from the final epoch.
            best_scores = torch.load(checkpoint.best_model_path, map_location='cpu',
                                     weights_only=False).get('validation_scores', {})
            best_scores[monitor] = float(checkpoint.best_model_score)
            for name, value in best_scores.items():
                fit_summary['best_' + name.replace('/', '_')] = value
        if alternate is not None:
            path = Path(alternate.best_model_path)
            if not path.is_file():
                raise ValueError('element-weighted validation did not produce a checkpoint')
            scores = torch.load(path, map_location='cpu', weights_only=False)['validation_scores']
            fit_summary['element_best'] = dict(checkpoint=path.name, sha256=_file_hash(path),
                val_mae_deg=scores['val/mae_deg'], val_subject_macro_mae_deg=scores['val/subject_macro_mae_deg'])
        if full_pass:
            fit_summary.update(ssl_epochs=c['ssl_epochs'], verified_epochs=module.hparams.run_contract['verified_epochs'],
                               real_window_presentations=len(dm.datasets['train']) * c['ssl_epochs'])
        fit_summary.update(fit_segment_seconds=fit_seconds, resumed=bool(c['resume_from']))
        if trainer.strategy.root_device.type == 'cuda':
            fit_summary['fit_segment_gpu_hours'] = fit_seconds * trainer.world_size / 3600
        (output/'fit_summary.json').write_text(json.dumps(fit_summary, indent=2), encoding='utf-8')
    return module


@hydra.main(version_base='1.3', config_path='configs', config_name='pose_transfer')
def main(cfg):
    execute(cfg)


if __name__ == '__main__':
    if sys.argv[1:2] in (['--job-config'], ['--pipeline-worker']):
        if len(sys.argv) != 3:
            raise SystemExit(f'usage: pose_transfer.py {sys.argv[1]} pipeline-worker.json')
        cfg = OmegaConf.create(json.loads(Path(sys.argv[2]).read_text(encoding='utf8')))
        execute(cfg, pipeline_worker=sys.argv[1] == '--pipeline-worker')
    else:
        main()
