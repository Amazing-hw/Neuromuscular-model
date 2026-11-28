"""Run the complete five-source emg2pose study from one configuration file."""
import argparse
from copy import deepcopy
import json
import math
import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def _merge(base, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def load_config(path):
    path = Path(path).resolve()
    defaults = yaml.safe_load((ROOT / 'configs/pipeline.yaml').read_text(encoding='utf8'))
    supplied = yaml.safe_load(path.read_text(encoding='utf8'))
    if not isinstance(supplied, dict) or set(supplied) - set(defaults):
        raise ValueError('configuration must contain only output, data, study, training')
    if not isinstance(supplied.get('data'), dict) or not supplied.get('output') or not supplied['data'].get('root'):
        raise ValueError('set output and data.root in the pipeline YAML')
    for section in ('data', 'study'):
        unknown = set(supplied.get(section, {})) - set(defaults[section])
        if unknown:
            raise ValueError(f'unknown {section} settings: {sorted(unknown)}')
    # The example names frozen inputs. Other YAML files may instead provide raw roots.
    for key in ('manifest', 'prepared', 'raw', 'references'):
        defaults['data'][key] = None
    cfg = _merge(defaults, supplied)

    def absolute(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'invalid path: {value!r}')
        for match in re.finditer(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}', value):
            if not os.environ.get(match.group(1)):
                raise ValueError(f'export {match.group(1)} before using path {value!r}')
        return str((path.parent / Path(os.path.expandvars(value)).expanduser()).resolve())

    cfg['output'] = absolute(cfg['output'])
    data = cfg['data']
    for key in ('root', 'manifest', 'prepared'):
        if data[key] is not None:
            data[key] = absolute(data[key])
    for key in ('raw', 'references'):
        if data[key] is not None:
            if not isinstance(data[key], dict):
                raise ValueError(f'data.{key} must be a mapping of paths')
            data[key] = {k: absolute(v) for k, v in data[key].items()}
    if type(data['allow_subset']) is not bool or data['gni_clock'] not in ('auto', 'raw', 'derive_nominal'):
        raise ValueError('invalid allow_subset or gni_clock')
    study = cfg['study']
    seeds = study['seeds']
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('study.seeds must be distinct nonnegative integers')
    for name in ('label_fractions', 'external_fractions'):
        levels = study[name]
        if (not isinstance(levels, list) or any(type(f) not in (int, float) or not 0 < f <= 1 for f in levels)
                or 1 not in levels or len(set(levels)) != len(levels)):
            raise ValueError(f'{name} must have distinct values in (0,1], including 1')
    for name in ('pose_steps', 'ssl_epochs', 'fixed_ssl_steps', 'subset_seed'):
        if type(study[name]) is not int or study[name] < (0 if name == 'subset_seed' else 1):
            raise ValueError(f'invalid study.{name}')
    if any(type(study[name]) is not bool for name in ('optimize', 'fixed_compute')):
        raise ValueError('optimize and fixed_compute must be booleans')
    grid = study['tune_steps_lrs']
    if not isinstance(grid, list) or any(not isinstance(item, list) or len(item) != 2
            or type(item[0]) is not int or type(item[1]) not in (float, int)
            or item[0] <= 0 or not 0 < item[1] < math.inf for item in grid):
        raise ValueError('tune_steps_lrs must be a list of [positive steps, positive learning rate] pairs')
    if len(set(map(tuple, grid))) != len(grid):
        raise ValueError('duplicate tuning candidates')
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='path to your pipeline YAML')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true', help='show jobs without reading data, training or writing output')
    mode.add_argument('--check-data', action='store_true', help='check existing official split, frozen index and windows on CPU without training')
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    from semg_fm.pose_transfer.pipeline_runner import StudyRunner
    from semg_fm.pose_transfer.pipeline_inputs import prepare_inputs
    from semg_fm.pose_transfer.study_workflow import run_study

    if args.check_data:
        from semg_fm.pose_transfer.pipeline_check import check_data
        root, manifest, prepared = prepare_inputs(cfg, plan=True)
        if not manifest.is_file() or not prepared.is_file():
            raise FileNotFoundError(f'--check-data needs an existing official manifest and prepared index: {manifest}, {prepared}')
        frozen = dict(cfg, data={'root': root, 'manifest': manifest, 'prepared': prepared,
                                  'gni_clock': cfg['data']['gni_clock']})
        inputs = prepare_inputs(frozen)
        report = check_data(StudyRunner(cfg, inputs, plan=True))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report

    def run():
        runner = StudyRunner(cfg, prepare_inputs(cfg, plan=args.plan), plan=args.plan)
        return run_study(cfg, runner)

    if args.plan:
        return run()
    # An sbatch allocation can reserve several GPUs/tasks for a single Python
    # process. Only reject launchers that actually started multiple copies.
    distributed_launch = ('RANK' in os.environ or 'LOCAL_RANK' in os.environ) and int(os.environ.get('WORLD_SIZE', 1)) > 1
    step = os.environ.get('SLURM_STEP_ID', os.environ.get('SLURM_STEPID', ''))
    step_tasks = os.environ.get('SLURM_STEP_NUM_TASKS') or os.environ.get('SLURM_NTASKS', '1')
    if distributed_launch or (step.isdecimal() and int(step_tasks) > 1) or int(os.environ.get('SLURM_PROCID', 0)) > 0:
        raise ValueError('run_pipeline.py needs one coordinator per study; launch Python once and set training.trainer.devices')
    from filelock import FileLock, Timeout
    out = Path(cfg['output'])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    try:
        with FileLock(str(out / '.pipeline.lock'), timeout=0):
            return run()
    except Timeout as exc:
        raise RuntimeError(f'Another process holds a pipeline lock: {exc}') from exc


if __name__ == '__main__':
    main()
