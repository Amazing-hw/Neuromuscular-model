"""Derive a known-user development index from the frozen official training pool."""
import argparse
import json
from pathlib import Path
import tempfile

from run_pipeline import load_config
from semg_fm.pose_transfer.pipeline_inputs import _publish, prepare_inputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='pipeline YAML with official manifest and prepared index')
    parser.add_argument('--output', type=Path, required=True, help='new development JSON, separate from the official index')
    parser.add_argument('--unit', choices=('session', 'stage'), default='session',
                        help='hold out acquisition sessions per user or entire stages across users')
    parser.add_argument('--fraction', type=float, default=.2, help='fraction of eligible groups to hold out')
    parser.add_argument('--seed', type=int, default=0, help='fixed split seed, independent of training seeds')
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if not cfg['data']['manifest'] or not cfg['data']['prepared']:
        raise ValueError('Set data.manifest and data.prepared to the frozen official inputs')
    root, manifest, index = prepare_inputs(cfg, plan=True)
    dest = args.output.resolve()
    if dest in (args.config.resolve(), manifest, index) or dest.suffix.lower() != '.json':
        raise ValueError('Choose a separate JSON file for the development index')
    from semg_fm.pose_transfer.dev_split import build_dev_index
    result = build_dev_index(root, manifest, index, cfg['data']['gni_clock'], unit=args.unit,
                             fraction=args.fraction, seed=args.seed, training_data=cfg['training'].get('data'))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / 'dev.json'
        staged.write_text(json.dumps(result, allow_nan=False, ensure_ascii=False), encoding='utf8')
        _publish(staged, dest)
    print(json.dumps(dict(prepared=str(dest), split_policy=result['split_policy'],
                          split_counts=result['split_counts'], development=result['development']), indent=2))


if __name__ == '__main__':
    main()
