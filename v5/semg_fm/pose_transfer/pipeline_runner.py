"""Execute and reuse individual jobs in the end-to-end study."""
import gc
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
import subprocess
import sys
import tempfile
from uuid import uuid4

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from semg_fm.config import aligned_window_samples, validate_devices
from .validation_selection import _pose_suffix, _rank_candidates
from .finetuning import pose_schedule, validate_options

ROOT = Path(__file__).resolve().parents[2]


def _read(path):
    return json.loads(path.read_text(encoding='utf8'))


def _write(path, value):
    """Publish configuration, receipts and reports only after a complete write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(value.encode('utf8'))
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _json(value):
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n'


def _short_float(value):
    return str(float(value)).removesuffix('.0')


def _readable_checkpoint(path):
    """A truncated Lightning save cannot resume. Preserve the failed attempt."""
    if not path.is_file():
        return False
    import torch
    try:
        saved = torch.load(path, map_location='cpu', weights_only=False)
    except (EOFError, OSError, RuntimeError, pickle.UnpicklingError):
        return False
    return isinstance(saved, dict) and {'state_dict', 'hyper_parameters', 'global_step'} <= saved.keys()


class StudyRunner:
    def __init__(self, cfg, inputs, *, plan=False):
        self.cfg = cfg
        self.study = cfg['study']
        from .rotation import normalize_roll_probability
        self.ssl_roll = normalize_roll_probability(self.study.get('ssl_roll_probability', 0.))
        self.pose_roll = normalize_roll_probability(self.study.get('pose_roll_probability', 0.))
        self.output = Path(cfg['output'])
        self.root, self.manifest, self.prepared = map(Path, inputs)
        self.plan = plan
        self._hashes = {}
        self.base = {}
        training = cfg['training']
        if not isinstance(training, dict) or training.get('output_dim', 20) != 20:
            raise ValueError('emg2pose training requires a mapping and 20 joint angles')
        if set(training) - {'trainer', 'model', 'optimizer', 'data', 'hidden_dim', 'output_dim', 'objective', 'export_predictions'}:
            raise ValueError('unknown section in training')
        if set(training.get('data', {})) - {'batch_size', 'num_workers', 'batches_per_epoch', 'window_ms', 'stride_ms',
                'pose_window_ms', 'pose_stride_ms', 'eval_window_ms', 'label_seed', 'label_policy', 'external_tasks'}:
            raise ValueError('training.data accepts window and loader settings only')
        if set(training.get('objective', {})) - {'mask_policy', 'mask_ratio', 'spectral_bins', 'block_tokens'}:
            raise ValueError('training.objective accepts shared reconstruction settings only')
        validate_options(training, self.study)
        if type(self.study.get('save_element_best', False)) is not bool:
            raise ValueError('save_element_best must be a boolean')
        self.reuse_root = Path(cfg['reuse_ssl']) if cfg.get('reuse_ssl') else None
        trainer = training['trainer']
        validate_devices(trainer['devices'])
        if type(trainer['devices']) is not int or trainer.get('num_nodes', 1) != 1:
            raise ValueError('use an explicit device count on one node')
        for key in ('limit_train_batches', 'limit_val_batches', 'limit_test_batches'):
            cap = trainer.get(key)
            if cap is not None and not (type(cap) is float and cap == 1.0):
                raise ValueError(f'{key} would truncate study data')
        if any(trainer.get(k) for k in ('fast_dev_run', 'overfit_batches', 'barebones', 'max_time')):
            raise ValueError('use complete training, validation and test loaders')
        if {'max_epochs','max_steps','callbacks','default_root_dir','use_distributed_sampler'} & set(trainer):
            raise ValueError('the pipeline controls stopping, checkpointing and the distributed sampler')
        with initialize_config_dir(version_base='1.3', config_dir=str(ROOT/'configs')):
            for arm in 'ABCD':
                base = compose(config_name='pose_transfer', overrides=[f'transfer_experiment@experiment={arm}'])
                OmegaConf.set_struct(base, False)
                self.base[arm] = OmegaConf.merge(base, training)
        config = self.base['C']
        patch_samples = config.model.patch_samples
        from .spectral_input import input_width
        frontends = self.study.get('frontends', [])
        if not isinstance(frontends, list) or any(not isinstance(name, str) for name in frontends):
            raise ValueError('study.frontends must be a list of input names')
        if len(set(frontends)) != len(frontends):
            raise ValueError('duplicate study.frontends')
        target = self.study.get('input_target', 'patch')
        if target not in ('patch', 'wide100', 'band100') or (not frontends and target != 'patch'):
            raise ValueError('use study.frontends with input_target patch, wide100 or band100')
        if frontends and (self.study['optimize'] or self.study['tune_steps_lrs'] or
                          'input_frontend' in training.get('model', {})):
            raise ValueError('for study.frontends use optimize: false, tune_steps_lrs: [] and omit model.input_frontend')
        self.input_names = frontends or [config.model.get('input_frontend', 'waveform')]
        if self.study.get('spectral_control'):
            self.input_names = [*self.input_names, 'spectral']
        for name in self.input_names:
            input_width(name, patch_samples)
        for flag in ('spectral_fusion', 'ring_attention', 'multiscale'):
            if type(config.model.get(flag, False)) is not bool:
                raise ValueError(f'{flag} must be a boolean')
        if config.model.get('spectral_fusion') and (self.input_names != ['waveform'] or patch_samples != 40):
            raise ValueError('spectral_fusion requires waveform and 40 samples, without a separate spectral_control')
        if config.model.get('ring_attention') and config.model.get('ring_mixing'):
            raise ValueError('ring_attention cannot be combined with ring_mixing')
        ssl_samples = aligned_window_samples('window_ms', config.data.window_ms, patch_samples)
        eval_samples = aligned_window_samples('eval_window_ms', config.data.eval_window_ms, patch_samples)
        pose_samples = aligned_window_samples('pose_window_ms', config.data.pose_window_ms, patch_samples)
        motion_study = self.study.get('motion_study', 'none')
        if motion_study not in ('none', 'joint', 'factorial', 'delta', 'supervised'):
            raise ValueError('motion_study must be none, joint, delta, supervised or factorial')
        if motion_study != 'none':
            from .motion_ssl import normalize_horizons
            if (len(frontends) != 1 or target != 'wide100' or self.study['external_fractions'] != [1.]
                    or self.study['fixed_compute']):
                raise ValueError('v5 requires one frontend, wide100, full external pool and fixed_compute: false')
            for key in ('motion_weight', 'delta_weight'):
                weight = self.study[key]
                if type(weight) not in (float, int) or not math.isfinite(weight) or weight <= 0:
                    raise ValueError(f'v5 requires positive finite {key}')
            horizons = normalize_horizons(self.study['horizons'])
            if (max(horizons) >= min(pose_samples, eval_samples) // patch_samples
                    or 2 * max(horizons) > (ssl_samples // 200) * 5):
                raise ValueError('v5 horizons do not fit the full SSL, pose or evaluation windows')
        if self.study['optimize'] or target != 'patch':
            from .model import spectral_target_layout
            # The C long-window candidates run after the baseline matrix. Check
            # their actual worker geometry before scheduling any training.
            spectral_target_layout('wide100', patch_samples, ssl_samples)
        self.default_lr = float(self.base['A'].optimizer.learning_rate)
        warmup = self.base['A'].optimizer.warmup_steps
        limits = [self.study['pose_steps'], *(c[0] for c in self.study['tune_steps_lrs'])]
        if self.study['fixed_compute']:
            limits.append(self.study['fixed_ssl_steps'])
        if warmup < 0 or min(limits) <= warmup:
            raise ValueError('all fixed update budgets must exceed optimizer.warmup_steps')
        self.global_batch = trainer['devices'] * config.data.batch_size * trainer['accumulate_grad_batches']
        self.schedules = {f: pose_schedule(self.study, config, f) for f in self.study['label_fractions']}
        self.identity = {}
        if not plan:
            code = hashlib.sha256()
            # Only inputs and implementation that affect a training job enter its identity.
            for p in [ROOT/'pose_transfer.py', ROOT/'semg_fm/config.py', ROOT/'semg_fm/data/manifest.py',
                      *(Path(__file__).parent/f'{n}.py' for n in ('data','model','module','protocol','release_ranges',
                                                                'spectral_input','mpf','motion_ssl','pose_loss','rotation','diagnostics','spacetime'))]:
                code.update(p.name.encode() + bytes.fromhex(self.digest(p)))
            self.identity = dict(code=code.hexdigest(), manifest=self.digest(self.manifest), prepared=self.digest(self.prepared))

    def digest(self, path):
        path = Path(path)
        stat = path.stat()
        key = (path, stat.st_mtime_ns, stat.st_size)
        if key not in self._hashes:
            h = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(1 << 20), b''):
                    h.update(block)
            self._hashes[key] = h.hexdigest()
        return self._hashes[key]

    def _base_dir(self, arm, objective, readout, external=1., fixed=False, input_frontend=None):
        protocol = f'fixed-{self.study["fixed_ssl_steps"]}' if fixed else f'full-{self.study["ssl_epochs"]}ep'
        base = self.output/'jobs'/protocol
        if input_frontend is not None:
            if input_frontend not in self.input_names:
                raise ValueError('unregistered input_frontend for this study')
            base /= input_frontend
        if arm != 'A' and objective != 'reconstruction':
            base /= objective
        if external != 1.:
            base /= 'external-' + _short_float(external)
        if readout != 'direct':
            base /= 'anchored-delta'
        return base

    def verify_imports(self):
        """Read all requested SSL receipts before dispatching even the scratch control."""
        objectives = {'joint': ['motion100'], 'factorial': ['wide100', 'motion100'],
                      'delta': ['wide100']}
        mode = self.study.get('motion_study')
        if self.plan or not self.reuse_root or mode not in objectives:
            raise ValueError('SSL verification requires an explicit import root and a v5 SSL mode')
        return [self.fit('pretrain', arm, seed, objective=obj, input_frontend=self.input_names[0])
                for obj in objectives[mode] for arm in 'BCD' for seed in sorted(self.study['seeds'])]

    def import_ssl(self, directory, cfg):
        """Accept only a complete earlier pipeline job with the expected provenance."""
        summary = directory / 'fit_summary.json'
        if not summary.is_file() or not (directory/'pipeline-complete.json').is_file():
            raise ValueError(f'missing completed SSL run at {directory}')
        hashes = _read(directory/'pipeline-complete.json')['artifacts']
        for path in self._artifacts(directory, 'pretrain'):
            if hashes.get(path.relative_to(directory).as_posix()) != self.digest(path):
                raise ValueError(f'changed SSL artifact: {path}')
        saved = _read(directory/'protocol.json')
        from pose_transfer import _check_ssl_recipe
        _check_ssl_recipe(saved, cfg)
        expected = dict(artifact_sha256=self.identity['prepared'], seed=cfg['seed'],
                        model=cfg['model'], ssl_sampling=cfg['data']['ssl_sampling'],
                        window_ms=cfg['data']['window_ms'], stride_ms=cfg['data']['stride_ms'])
        if expected['ssl_sampling'] == 'full_pass':
            expected['ssl_epochs'] = cfg['ssl_epochs']
        for key, value in expected.items():
            if saved.get(key) != value:
                raise ValueError(f'cannot reuse {directory}: SSL {key} differs')
        for key in ('mask_policy', 'mask_ratio', 'block_tokens', 'spectral_bins'):
            if saved['objective'].get(key) != cfg['objective'].get(key):
                raise ValueError(f'cannot reuse SSL with different {key}')
        print(f'[import] {directory}', flush=True)
        return directory

    def _artifacts(self, directory, stage):
        if stage == 'evaluate':
            result = _read(directory/'evaluation.json')
            if (not result['full_test_loader'] or result.get('valid_angle_count', 0) <= 0
                    or result['checkpoint_selection'] != 'best_val_subject_macro_mae_deg'):
                raise ValueError(f'incomplete evaluation at {directory}')
            paths = [directory/'evaluation.json']
            if self.cfg['training'].get('export_predictions', False):
                shards = sorted((directory/'predictions').glob('rank-*/batch-*.npz'))
                if not shards:
                    raise ValueError(f'missing prediction shards at {directory}')
                paths.extend(shards)
            return paths
        summary = _read(directory/'fit_summary.json')
        if not (summary['global_step'] == summary['planned_steps'] > 0):
            raise ValueError(f'incomplete training at {directory}')
        paths = [directory/'fit_summary.json', directory/'protocol.json', directory/'checkpoints/last.ckpt']
        if stage == 'finetune':
            best = summary['best_val_checkpoint']
            if not best or Path(best).name != best:
                raise ValueError(f'invalid validation checkpoint at {directory}')
            checkpoint = directory/'checkpoints'/best
            if self.digest(checkpoint) != summary['best_val_checkpoint_sha256']:
                raise ValueError(f'validation checkpoint digest mismatch at {directory}')
            paths.append(checkpoint)
            if self.study.get('save_element_best'):
                elem = summary['element_best']
                alt = directory/'checkpoints'/elem['checkpoint']
                if Path(elem['checkpoint']).name != elem['checkpoint'] or self.digest(alt) != elem['sha256']:
                    raise ValueError(f'element validation checkpoint digest mismatch at {directory}')
                paths.append(alt)
            if (directory/'validation_curve.jsonl').is_file():
                paths.append(directory/'validation_curve.jsonl')
        elif summary.get('ssl_epochs') != summary.get('verified_epochs'):
            raise ValueError(f'unverified SSL epochs at {directory}')
        return paths

    def _dispatch(self, c, directory):
        if c['trainer']['devices'] == 1 and c['trainer']['accelerator'] == 'cpu':
            from pose_transfer import execute
            execute(OmegaConf.create(c), pipeline_worker=True)
            gc.collect()
        else:
            # Lightning DDP re-executes this worker command. The parent study
            # remains a single coordinator, including on partial GPU allocations.
            # A single-rank wrapper can export LOCAL_RANK=0, which Lightning
            # would otherwise interpret as an already launched DDP worker.
            # Retain the scheduler allocation and CUDA_VISIBLE_DEVICES.
            rank_env = {'LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'WORLD_SIZE', 'RANK',
                        'NODE_RANK', 'GROUP_RANK', 'MASTER_ADDR', 'MASTER_PORT'}
            env = {k: v for k, v in os.environ.items() if k not in rank_env and not k.startswith('TORCHELASTIC_')}
            subprocess.run([sys.executable, str(ROOT/'pose_transfer.py'), '--pipeline-worker',
                            str(directory/'pipeline-worker.json')], cwd=ROOT, env=env, check=True)

    def fit(self, stage, arm, seed, *, labels=1., external=1., objective='reconstruction',
            readout='direct', fixed=False, steps=None, lr=None, selection_sha=None, input_frontend=None, delta=False):
        if arm not in self.base or stage not in ('pretrain','finetune','evaluate'):
            raise ValueError('invalid study job')
        if objective not in ('reconstruction','wide100','band100','forecast','motion100') or readout not in ('direct','anchored_delta'):
            raise ValueError('invalid study recipe')
        if arm == 'A':
            if stage == 'pretrain':
                raise ValueError('scratch has no SSL job')
            objective = 'reconstruction'
        if stage == 'pretrain':
            readout, labels, steps, lr = 'direct', 1., None, None
        schedule = pose_schedule(self.study, self.base[arm], labels, steps, lr)
        steps, lr = schedule['steps'], schedule['optimizer']['learning_rate']
        base = self._base_dir(arm, objective, readout, external, fixed, input_frontend)
        run = base/arm/f'seed-{seed}'
        ssl = self._base_dir(arm, objective, 'direct', external, fixed, input_frontend)/arm/f'seed-{seed}'/'ssl'
        if self.reuse_root and arm != 'A':
            ssl = self.reuse_root / ssl.relative_to(self.output)
        suffix = _pose_suffix(labels, steps, lr) + ('-delta' if delta else '')
        pose = run/f'pose-{suffix}'
        directory = {'pretrain':ssl, 'finetune':pose, 'evaluate':run/(f'test-{suffix}' + ('-selected' if selection_sha else ''))}[stage]
        if self.plan:
            job = 'import-ssl' if stage == 'pretrain' and self.reuse_root else stage
            print(f'[plan] {job} {directory}')
            return directory

        config = OmegaConf.merge(self.base[arm], {
            'action':stage, 'seed':seed, 'label_fraction':labels, 'output_dir':str(directory), 'pose_readout':readout,
            'validation_monitor': 'val/subject_macro_mae_deg',
            # Unrelated downstream settings must not change an SSL job's identity.
            'ssl_roll_probability': self.ssl_roll if arm != 'A' else 0.,
            'pose_roll_probability': self.pose_roll if stage != 'pretrain' else 0.,
            'objective': {'spectral_target': objective if objective in ('wide100','band100') else 'patch'},
            'data':{'root':str(self.root), 'manifest':str(self.manifest), 'prepared':str(self.prepared),
                    'gni_clock':self.cfg['data']['gni_clock'],
                    'ssl_sampling':'fixed_steps' if fixed else 'full_pass',
                    'source_alpha':0. if fixed else .5, 'external_fraction':external, 'subset_seed':self.study['subset_seed']},
            'ssl_epochs':self.study['ssl_epochs'], 'pretrain_steps':self.study['fixed_ssl_steps'],
            'study_check_fixed_budget':fixed, 'experiment':{'finetune_steps':steps},
            'optimizer':{'learning_rate':lr}})
        if stage == 'pretrain':
            config.data.label_seed = None
            config.data.label_policy = 'sessions'
            config.optimizer.encoder_lr_scale = 1.
        else:
            config.save_element_best = self.study.get('save_element_best', False)
            config.data.batches_per_epoch = schedule['batches']
            config.optimizer.update(schedule['optimizer'])
        if arm not in ('C', 'D'):
            config.data.external_tasks = None
        if input_frontend is not None:
            config.model.input_frontend = input_frontend
        if self.study.get('motion_study', 'none') != 'none':
            horizons = sorted(self.study['horizons'])
            if stage != 'pretrain':
                config.pose_loss.delta_weight = self.study['delta_weight'] if delta else 0.
                config.pose_loss.delta_horizons = horizons
            if objective == 'motion100':
                config.objective.spectral_target = 'wide100'
                config.objective.motion_weight = self.study['motion_weight']
                config.objective.motion_horizons = horizons
        elif delta or objective == 'motion100':
            raise ValueError('enable motion_study to schedule v5 objectives')
        if objective == 'forecast':
            config.objective.forecast_weight = .25
            config.objective.forecast_horizon = 5
        c = OmegaConf.to_container(config, resolve=True)
        if stage == 'pretrain' and self.reuse_root:
            return self.import_ssl(directory, c)
        deps = dict(self.identity)
        if stage == 'finetune' and arm != 'A':
            checkpoint = ssl/'checkpoints/last.ckpt'
            c['init_encoder'] = str(checkpoint)
            deps['ssl_checkpoint'] = self.digest(checkpoint)
        if stage == 'evaluate':
            summary = _read(pose/'fit_summary.json')
            checkpoint = pose/'checkpoints'/summary['best_val_checkpoint']
            deps['best_checkpoint'] = self.digest(checkpoint)
            c.update(checkpoint=str(checkpoint), study_best_sha256=summary['best_val_checkpoint_sha256'])
            if selection_sha is not None:
                c['study_selection_sha256'] = selection_sha

        recipe = hashlib.sha256(_json(dict(config=c, dependencies=deps)).encode()).hexdigest()
        intent = directory/'pipeline-job.json'
        done = directory/'pipeline-complete.json'
        if intent.exists() and _read(intent)['recipe_sha256'] != recipe:
            raise ValueError(f'different data, code or configuration at {directory}; choose a new output root')
        if done.exists():
            receipt = _read(done)
            if receipt['recipe_sha256'] != recipe or not intent.is_file():
                raise ValueError(f'job receipt mismatch at {directory}')
            actual = {p.relative_to(directory).as_posix():self.digest(p) for p in self._artifacts(directory, stage)}
            if actual != receipt['artifacts']:
                raise ValueError(f'completed job artifacts have changed: {directory}')
            print(f'[reuse] {directory}', flush=True)
            return directory
        directory.mkdir(parents=True, exist_ok=True)
        if not intent.exists() and any(directory.iterdir()):
            raise ValueError(f'unowned output directory: {directory}')
        last = directory/'checkpoints/last.ckpt'
        if intent.exists() and (directory/'run_metadata.json').exists():
            # A worker can finish just before its coordinator is interrupted.
            # Its terminal summary exists only after the final checkpoint save.
            can_resume = stage != 'evaluate' and _readable_checkpoint(last)
            if can_resume and (directory/'fit_summary.json').is_file():
                try:
                    paths = self._artifacts(directory, stage)
                    recovered = {p.relative_to(directory).as_posix():self.digest(p) for p in paths}
                except (ValueError, OSError, KeyError):
                    pass  # An incomplete terminal summary still needs recovery.
                else:
                    _write(done, _json(dict(recipe_sha256=recipe, artifacts=recovered)))
                    print(f'[recovered] {directory}', flush=True)
                    return directory
            # On pose resume, workers can prefetch from epoch zero before Lightning
            # restores the sampler. Replay this one unfinished fit from its paired
            # initialization. Full-pass SSL already restores at verified boundaries.
            replay_pose = stage == 'finetune' and self.study.get('motion_study', 'none') != 'none'
            if can_resume and not replay_pose:
                c.update(resume_from=str(last), init_encoder=None)
                print(f'[resume] {last}', flush=True)
            else:
                # Keep an incomplete attempt for inspection. The new attempt
                # must not inherit old evaluation shards or stale checkpoints.
                archive = self.output/'interrupted'/uuid4().hex/directory.relative_to(self.output)
                archive.parent.mkdir(parents=True)
                directory.rename(archive)
                directory.mkdir()
        _write(intent, _json(dict(recipe_sha256=recipe)))
        _write(directory/'pipeline-worker.json', _json(c))
        print(f'[run] {stage} {directory}', flush=True)
        self._dispatch(c, directory)
        artifacts = {p.relative_to(directory).as_posix():self.digest(p) for p in self._artifacts(directory, stage)}
        _write(done, _json(dict(recipe_sha256=recipe, artifacts=artifacts)))
        return directory

    def select(self, arm, labels, objective, readout, candidates, seeds):
        if self.plan:
            print(f'[plan] freeze {arm} labels={labels:g} using validation over {candidates}')
            return (*candidates[0], 'planned')
        base = self._base_dir(arm, objective, readout)
        result = _rank_candidates(base, arm, labels, seeds, candidates)
        path = base/arm/f'selection-{labels:g}.json'
        if path.exists() and _read(path) != result:
            raise ValueError(f'validation selection differs from frozen record: {path}')
        if not path.exists():
            _write(path, _json(result))
        winner = result['selected']
        return winner['steps'], winner['learning_rate'], self.digest(path)

    def report(self, name, kind, inputs):
        path = self.output/'reports'/(name if name.endswith('.md') else name + '.md')
        if self.plan:
            print(f'[plan] report {path}')
            return path
        if kind == 'performance':
            from .performance import performance_report
            body = performance_report(inputs)
        elif kind == 'motion-effects':
            from .motion_comparison import motion_report
            body = motion_report(inputs)
        elif kind == 'input-effects':
            from .input_comparison import input_report
            body = input_report(inputs)
        elif kind == 'scale-curve':
            from .scale_comparison import scale_report
            body = scale_report(inputs)
        elif kind == 'rank-methods':
            from .validation_methods import rank_methods
            body = rank_methods(inputs)
        elif kind == 'rank-spectrum':
            from .validation_methods import rank_methods_with_winner
            body, _ = rank_methods_with_winner(inputs, spectrum=True)
        elif kind in ('forecast','pose-readout','patch-vs-wide100','wide100-vs-band100','patch-vs-band100'):
            from .method_comparison import method_report
            body = method_report(inputs, kind)
        else:
            from compare_pose_transfer import summarize
            body = summarize(inputs, kind.replace('-', '_'))
        if not path.exists() or path.read_text(encoding='utf8') != body:
            _write(path, body)
        return path
