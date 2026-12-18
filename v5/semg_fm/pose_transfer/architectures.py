"""Fixed-factor encoder ablations with a validation barrier across all variants."""
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
from pathlib import Path

# Only enabled keys enter the model contract, so base can read legacy SSL models.
VARIANTS = {
    'base': {},
    'fusion': {'spectral_fusion': True},
    'ring': {'ring_attention': True},
    'multi': {'multiscale': True},
    'fusion-ring': {'spectral_fusion': True, 'ring_attention': True},
    'fusion-multi': {'spectral_fusion': True, 'multiscale': True},
    'ring-multi': {'ring_attention': True, 'multiscale': True},
    'all': {'spectral_fusion': True, 'ring_attention': True, 'multiscale': True},
}


def validate_grid(cfg):
    study = cfg['study']
    names = study['architectures']
    if (not isinstance(names, list) or 'base' not in names
            or any(not isinstance(name, str) or name not in VARIANTS for name in names)
            or len(set(names)) != len(names)):
        raise ValueError(f'architectures must include base and use distinct names from {list(VARIANTS)}')
    if (study['frontends'] != ['waveform'] or study['motion_study'] == 'none'
            or study.get('spectral_control')):
        raise ValueError('architecture comparisons require a v5 waveform study with spectral_control: false')
    model = cfg['training'].get('model', {})
    if (model.get('ring_mixing') or model.get('patch_samples', 40) != 40
            or model.keys() & VARIANTS['all'].keys()):
        raise ValueError('architectures require 40-sample patches and no manual structural overrides')
    return [name for name in VARIANTS if name in names]


def _variant_config(cfg, name):
    local = deepcopy(cfg)
    local['study'].pop('architectures')
    local['training'].setdefault('model', {}).update(VARIANTS[name])
    local['output'] = str(Path(cfg['output']) / name)
    if cfg.get('reuse_ssl'):
        local['reuse_ssl'] = str(Path(cfg['reuse_ssl']) / name)
    return local


def describe(base, name, sample=None):
    """Count actual parameters and optionally probe a normalized training window."""
    import torch
    from omegaconf import OmegaConf
    from .model import PoseDecoder, TransferEncoder

    model = OmegaConf.to_container(base.model, resolve=True)
    model.update(input_frontend='waveform', **VARIANTS[name])
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(0)
        encoder = TransferEncoder(**model).eval()
        decoder = PoseDecoder(model['d_model'], base.output_dim, base.hidden_dim).eval()
        size = sum(p.numel() for p in encoder.parameters())
        info = dict(name=name, options=VARIANTS[name], encoder_parameters=size,
                    pose_parameters=size + sum(p.numel() for p in decoder.parameters()))
        if sample is not None:
            x = sample[None]
            steps = x.shape[1] // model['patch_samples']
            z = encoder(x)
            if tuple(z.shape) != (1, steps, model['d_model']):
                raise ValueError(f'unexpected token shape for {name}: {z.shape}')
            y, valid = decoder(z, x.shape[1], model['patch_samples'])
            mask = torch.zeros((1, steps, 16), dtype=torch.bool)
            mask[:, :5, :4] = True
            hidden = encoder(x, mask)
            if not all(torch.isfinite(t).all() for t in (z, y, hidden)):
                raise ValueError(f'non-finite prediction for architecture {name}')
            info.update(tokens=list(z.shape), pose=list(y.shape), available=int(valid.sum()))
    return info


def pairing_digest(runner, fits):
    """Bind variants to identical configured and realized train/validation pools."""
    training = deepcopy(runner.cfg['training'])
    for flag in VARIANTS['all']:
        training['model'].pop(flag, None)
    pools = []
    for (recipe, seed), directory in fits.items():
        protocol = json.loads((directory/'protocol.json').read_bytes())
        pre = protocol.get('pretrain_contract') or {}
        pools.append(dict(
            recipe=recipe.arguments(), seed=seed, train=protocol['train_records_sha256'],
            windows=protocol['train_window_count'], validation=protocol['coverage']['val'],
            ssl=pre.get('train_records_sha256'), ssl_windows=pre.get('source_window_counts'),
            ssl_steps=pre.get('actual_steps'), ssl_optimizer=pre.get('optimizer'),
            ssl_batch=pre.get('batch_size'), ssl_trainer=pre.get('trainer')))
    shared = dict(identity=runner.identity, study=runner.study, training=training, pools=pools)
    return hashlib.sha256(json.dumps(shared, sort_keys=True, allow_nan=False).encode()).hexdigest()


def run_grid(cfg, inputs, *, plan, validation_only):
    """Finish and verify every validation fit before the first test is allowed."""
    from filelock import FileLock
    from .architecture_report import architecture_report
    from .pipeline_runner import StudyRunner, _write
    from .study_workflow import _freeze, run_study

    names = validate_grid(cfg)
    root = Path(cfg['output'])
    runners = {}
    outputs = {}
    reports = root / 'reports'
    with ExitStack() as locks:
        for name in names:
            local = _variant_config(cfg, name)
            runner = StudyRunner(local, inputs, plan=plan)
            runner.architecture = describe(runner.base['A'], name)
            info = runner.architecture
            print(f"[architecture] {name} encoder_parameters={info['encoder_parameters']} "
                  f"pose_parameters={info['pose_parameters']}")
            if not plan:
                runner.output.mkdir(parents=True, exist_ok=True)
                locks.enter_context(FileLock(str(runner.output / '.pipeline.lock'), timeout=0))
            runners[name] = runner
            outputs[name] = runner.output
        if not plan:
            # Protect the parent report against reruns with a smaller/different
            # matrix, even if every individual child directory would be reusable.
            _freeze(reports / 'architecture_plan.json', dict(
                variants=[runner.architecture for runner in runners.values()],
                study=cfg['study'], training=cfg['training'], inputs=runners['base'].identity,
                reuse_ssl=cfg.get('reuse_ssl')))
        # A dry run lists each job once. A real run rechecks the saved receipts
        # on the second pass and dispatches only the outstanding evaluations.
        for runner in runners.values():
            run_study(runner.cfg, runner, validation_only=validation_only or not plan)
        validation = reports / 'architecture_validation.md'
        test = reports / 'architecture_test.md'
        if plan:
            print(f'[plan] compare {validation}')
            if not validation_only:
                print(f'[plan] compare {test}')
            return validation if validation_only else test
        _write(validation, architecture_report(outputs, validation_only=True))
        if validation_only:
            print(f'[validation-only] {validation}')
            return validation
        for runner in runners.values():
            run_study(runner.cfg, runner)
        _write(test, architecture_report(outputs, validation_only=False))
        print(f'[comparison] {test}')
        return test
