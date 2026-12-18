"""Resolve raw, canonical or pre-indexed inputs for the end-to-end pose pipeline."""
import csv
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
import tempfile


CONVERTERS = {
    'pose': 'convert_emg2pose',
    'typing': 'convert_emg2qwerty',
    'discrete_gesture': 'convert_gni_discrete_gestures',
    'handwriting': 'convert_gni_handwriting',
    'wrist_angle': 'convert_gni_wrist',
}


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _publish(staged, destination):
    """Publish a completed same-filesystem file without replacing a previous run."""
    try:
        os.link(staged, destination)
    except FileExistsError:
        if _sha(staged) != _sha(destination):
            raise ValueError(f'Existing output differs from requested inputs: {destination}. Use a fresh output path.')


def _rows(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def _verify_source(root, task, relative, path, rows):
    # All published wrists from a given acquisition must name the same raw bytes.
    if len(rows) != (2 if task == 'typing' else 1) or (
            task == 'typing' and {r['side'] for r in rows} != {'left', 'right'}):
        raise ValueError(f'Incomplete converted source: {task}/{relative}')
    if {r['source_sha256'] for r in rows} != {_sha(path)}:
        raise ValueError(f'Raw source content differs from the converted data: {path}')
    for row in rows:
        target = (root / row['path']).resolve()
        if (row['task_id'] != task or row['source_file'].replace('\\', '/') != relative
                or not target.is_relative_to(root) or not target.is_file()):
            raise ValueError(f'Canonical record is missing or mismatched: {row["path"]}')


def _raw_inputs(raw, root):
    manifest = root / 'manifest.csv'
    existing = {}
    reuse_manifest = manifest.is_file()
    if reuse_manifest:
        for row in _rows(manifest):
            key = row['task_id'], row['source_file'].replace('\\', '/')
            existing.setdefault(key, []).append(row)
    rows = []
    for task, module_name in CONVERTERS.items():
        directory = Path(raw[task]).resolve()
        converter = importlib.import_module(f'semg_h5.{module_name}')
        for source in converter._source_files(directory):
            rel = source.relative_to(directory).as_posix()
            if reuse_manifest:
                batch = existing.pop((task, rel), [])
                _verify_source(root, task, rel, source, batch)
                continue
            # Publish all wrists from one source as a directory. A crash cannot
            # expose one half of a typing pair or a partly written receipt.
            key = hashlib.sha256(rel.encode('utf8')).hexdigest()
            dest = root / 'records' / task / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.is_dir():
                # Keep the converter's nested work tree close to the mount root.
                # Publish compact relative paths so large Windows mount paths
                # do not exceed HDF5's path limit on later reads.
                with tempfile.TemporaryDirectory(prefix='.h5-', dir=root) as temp:
                    stage = Path(temp)
                    ready = stage / 'ready'
                    ready.mkdir()
                    batch = converter.convert_file(source, stage, source_file=rel)
                    if isinstance(batch, dict):
                        batch = [batch]
                    for row in batch:
                        name = f"{row['side']}.h5" if task == 'typing' else 'record.h5'
                        (stage / row['path']).rename(ready / name)
                        row['path'] = (dest.relative_to(root) / name).as_posix()
                    (ready / 'manifest-rows.json').write_text(json.dumps(batch), encoding='utf8')
                    try:
                        ready.rename(dest)
                    except OSError:
                        if not dest.is_dir():
                            raise
                        batch = json.loads((dest / 'manifest-rows.json').read_text(encoding='utf8'))
                        _verify_source(root, task, rel, source, batch)
            else:
                batch = json.loads((dest / 'manifest-rows.json').read_text(encoding='utf8'))
                _verify_source(root, task, rel, source, batch)
            rows.extend(batch)
    if existing:
        raise ValueError(f'Canonical manifest lists sources absent from raw inputs, e.g. {next(iter(existing))}')
    if rows:
        with tempfile.TemporaryDirectory(dir=root) as temp:
            staged = Path(temp) / 'manifest.csv'
            with staged.open('w', encoding='utf8', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            _publish(staged, manifest)


def _make_release(root, refs, manifest, allow_subset):
    from .official_splits import GNI, reconcile

    paths = {'pose': Path(refs['pose_metadata']), 'typing': Path(refs['typing_config'])}
    paths.update({k: Path(refs['gni_dir']) / f'{name}_corpus.csv' for k, name in GNI.items()})
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=manifest.parent) as temp:
        split = Path(temp) / 'splits.csv'
        audit = Path(temp) / 'audit.json'
        try:
            reconcile(root / 'manifest.csv', paths, split, audit, allow_subset=allow_subset)
        except ValueError as error:
            if audit.is_file():
                failed = manifest.parent / f'split-audit.failed-{_sha(audit)[:16]}.json'
                _publish(audit, failed)
                raise ValueError(f'Official split alignment failed; see {failed}') from error
            raise
        _publish(split, manifest)
        _publish(audit, manifest.parent / 'split-audit.json')


def _check_segments(record):
    """Segments are ordered, non-overlapping half-open sample ranges, including adjacent ranges."""
    segments = record.get('segments')
    if not isinstance(segments, list):
        raise ValueError(f"Missing or invalid segments in {record['path']}")
    previous_end = 0
    for bounds in segments:
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(type(x) is not int for x in bounds)
                or not previous_end <= bounds[0] < bounds[1] <= record['sample_count']):
            raise ValueError(f"Invalid or overlapping segments in {record['path']}: {bounds}")
        previous_end = bounds[1]


def _check_pose_headers(h5, record):
    """Check arrays by their shapes, avoiding a pass over pose labels on a relocated index."""
    import h5py
    angles = h5.get('labels/joint_angles')
    width = record.get('output_dim')
    if (type(width) is not int or width <= 0 or not isinstance(angles, h5py.Dataset)
            or angles.shape != (record['sample_count'], width)):
        raise ValueError(f"{h5.filename}: labels/joint_angles differs from the frozen sample count or output_dim")
    mask = h5.get('labels/no_ik_failure')
    if mask is not None and (not isinstance(mask, h5py.Dataset) or mask.shape != (record['sample_count'],)):
        raise ValueError(f"{h5.filename}: labels/no_ik_failure must contain one value per frame")


def _check_index(root, manifest, prepared, clock, verify_h5=True):
    import h5py
    from semg_fm.data.manifest import canonical_signal_datasets, h5_text, load_manifest
    from .official_splits import record_key
    from .protocol import audit_frame, exclude_pose_counterparts

    artifact = json.loads(prepared.read_text(encoding='utf8'))
    version = artifact.get('version')
    if (type(version) is not int or version not in (3, 4) or artifact.get('split_policy') != 'official_release'
            or artifact.get('exclude_train_counterparts') is not True
            or artifact.get('manifest_sha256') != _sha(manifest)):
        raise ValueError(f'Prepared index must match the official release manifest and counterpart exclusion: {prepared}')
    if version >= 4 and artifact.get('gni_clock') != clock:
        raise ValueError(f"Prepared GNI clock={artifact.get('gni_clock')!r} differs from data.gni_clock={clock!r}. "
                         f"Match the frozen index when reusing {prepared}.")
    if version == 3 and clock != 'auto':
        raise ValueError('Frozen v3 index does not certify a new GNI clock policy. Set data.gni_clock=auto.')
    frame = load_manifest(manifest, root)
    if 'release_split' not in frame or set(frame.task_id) != set(CONVERTERS):
        raise ValueError('The study requires an official release manifest covering all five sources')
    frame = exclude_pose_counterparts(audit_frame(frame))
    fields = ('dataset_id', 'task_id', 'subject_id', 'session_id', 'side', 'pair_id', 'source_file',
              'source_sha256', 'sample_count', 'selected_split')
    records = artifact.get('records')
    if not isinstance(records, list) or not all(isinstance(r, dict) and isinstance(r.get('path'), str)
                                               for r in records):
        raise ValueError(f'Invalid frozen records: {prepared}')
    by_path = {r['path']: r for r in records}
    if len(by_path) != len(records) or set(by_path) != set(frame.path):
        raise ValueError(f'Prepared recording identities or splits differ from official manifest: {prepared}')
    rows = frame.to_dict('records')
    for row in rows:
        frozen = by_path[row['path']]
        if any(frozen.get(key) != row[key] for key in fields):
            raise ValueError(f"Prepared recording identities or splits differ for {row['path']}: {prepared}")
        _check_segments(frozen)
    if verify_h5:
        # A relocated index authenticates the CSV, but its root may now point to
        # another recording tree. Read only H5 headers, never waveform arrays.
        for index, row in enumerate(rows, 1):
            if index % 5000 == 0:
                print(f'Checking canonical H5 headers: {index}/{len(rows)}', file=sys.stderr, flush=True)
            path = row['resolved_path']
            with h5py.File(path, 'r') as h5:
                signal, _, _ = canonical_signal_datasets(h5, row, path)
                if (len(signal) != row['sample_count'] or
                        record_key(h5_text(h5.attrs.get('source_file', ''))) != record_key(row['source_file'])):
                    raise ValueError(f'Canonical H5 identity differs from the frozen index: {path}')
                if row['task_id'] == 'pose':
                    _check_pose_headers(h5, by_path[row['path']])
    training = set(frame.loc[frame.selected_split == 'train', 'task_id'])
    pose_splits = set(frame.loc[frame.task_id == 'pose', 'selected_split'])
    if training != set(CONVERTERS) or not {'val', 'test'} <= pose_splits:
        raise ValueError('Need all five train sources and pose validation and test records')


def prepare_inputs(cfg, *, plan=False):
    """Return canonical root, official split manifest and its prepared index."""
    data = cfg['data']
    if not data.get('root') or not cfg.get('output'):
        raise ValueError('data.root and output are required')
    root = Path(data['root']).resolve()
    work = Path(cfg['output']).resolve() / 'inputs'
    raw, refs = data.get('raw'), data.get('references')
    given_manifest, given_index = data.get('manifest'), data.get('prepared')
    clock = data.get('gni_clock', 'auto')
    if clock not in ('auto', 'raw', 'derive_nominal'):
        raise ValueError('unknown data.gni_clock')
    if raw is not None:
        if not isinstance(raw, dict) or set(raw) != set(CONVERTERS) or not all(raw.values()):
            raise ValueError('data.raw must specify five separate source directories')
        dirs = [Path(p).resolve() for p in raw.values()]
        for i, src in enumerate(dirs):
            if (root.is_relative_to(src) or src.is_relative_to(root)
                    or any(other.is_relative_to(src) or src.is_relative_to(other) for other in dirs[:i])):
                raise ValueError('Raw directories and canonical root must be separate, non-nested paths')
        if given_manifest or given_index:
            raise ValueError('raw input requires official references; omit manifest and prepared')
    if given_manifest:
        if refs is not None:
            raise ValueError('Choose external manifest or references, not both')
    elif (not isinstance(refs, dict) or set(refs) != {'pose_metadata', 'typing_config', 'gni_dir'}
          or not all(refs.values()) or given_index):
        raise ValueError('Provide an official manifest or all three references; prepared requires its manifest')
    allow_subset = data.get('allow_subset', False)
    if type(allow_subset) is not bool:
        raise ValueError('data.allow_subset must be a boolean')
    manifest = Path(given_manifest).resolve() if given_manifest else work / 'splits.release.csv'
    prepared = Path(given_index).resolve() if given_index else work / 'prepared.json'
    if manifest == prepared:
        raise ValueError('Choose separate paths for the split manifest and prepared index')
    if plan:
        return root, manifest, prepared
    if refs:
        # Catch missing references before a potentially multi-terabyte conversion.
        from .official_splits import GNI
        for path in [Path(refs['pose_metadata']), Path(refs['typing_config']),
                     *(Path(refs['gni_dir']) / f'{v}_corpus.csv' for v in GNI.values())]:
            if not path.is_file():
                raise FileNotFoundError(f'Missing official reference: {path}')
    if raw is not None:
        _raw_inputs(raw, root)
    if refs:
        _make_release(root, refs, manifest, allow_subset)
    if not manifest.is_file():
        raise FileNotFoundError(f'Missing official manifest: {manifest}')
    if given_index and not prepared.is_file():
        raise FileNotFoundError(f'Missing explicit prepared index: {prepared}')
    if not prepared.is_file():
        from .data import prepare
        # A user-provided canonical conversion manifest is not an official split.
        with manifest.open(encoding='utf-8-sig', newline='') as file:
            columns = set(csv.DictReader(file).fieldnames or ())
        if not {'release_split', 'release_intervals', 'release_reference_sha256'} <= columns:
            raise ValueError('Official release columns missing from manifest')
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as temp:
            candidate = Path(temp) / 'prepared.json'
            prepare(root, manifest, candidate, gni_clock=clock)
            _check_index(root, manifest, candidate, clock, verify_h5=False)
            _publish(candidate, prepared)
    else:
        _check_index(root, manifest, prepared, clock)
    return root, manifest, prepared
