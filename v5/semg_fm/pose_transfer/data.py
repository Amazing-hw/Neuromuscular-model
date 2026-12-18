"""Train-only preprocessing, continuous windows and explicit source sampling."""
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

import h5py
import numpy as np
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, Sampler

from semg_fm.data.manifest import canonical_signal_datasets, h5_text, load_manifest
from semg_fm.reproducibility import manifest_digest
from .official_splits import _atomic_write, record_key
from .release_ranges import pose_quality, pose_valid_mask, restrict_segments, signal_power
from .protocol import (TASKS, audit_frame, exclude_pose_counterparts, recording_key,
                       select_sessions, select_user_recordings, source_key)


def continuous_segments(time, max_gap_s):
    """Split at duplicates, backward clock jumps and missing-sample gaps."""
    if not np.isfinite(time).all():
        raise ValueError('nonfinite signal timestamps')
    delta = np.diff(time)
    cuts = np.r_[0, np.flatnonzero((delta <= 0) | (delta > max_gap_s)) + 1, len(time)]
    return [[int(a), int(b)] for a, b in zip(cuts[:-1], cuts[1:]) if b > a]


def _validate_sample_clock(dataset, count, rate, path):
    """Check the declared per-sample clock without loading another full recording."""
    if (not isinstance(dataset, h5py.Dataset) or dataset.shape != (count,)
            or dataset.dtype.kind != 'f'):
        raise ValueError(f'{path}: signal/sample_time_s must be a floating [T] dataset')
    last = -np.inf
    for start in range(0, count, 65536):
        end = min(count, start + 65536)
        clock = np.asarray(dataset[start:end], dtype=np.float64)
        expected = np.arange(start, end, dtype=np.float64) / rate
        # Permit rounding to a representable timestamp, up to a quarter sample.
        tolerance = np.minimum(np.spacing(expected.astype(dataset.dtype)).astype(np.float64),
                               .25 / rate)
        if (not np.isfinite(clock).all() or clock[0] <= last or np.any(np.diff(clock) <= 0)
                or np.any(np.abs(clock - expected) > np.maximum(tolerance, 1e-10))):
            raise ValueError(f'{path}: signal/sample_time_s must equal sample_index/sample_rate_hz')
        last = clock[-1]


def _wrist_arrival_segments(time, starts, lengths, rate):
    """Bound windows by observable gaps in the release's jittered 8/16-row packets.

    Meta's wrist loader resolves corpus intervals against timestamps, then slices
    by sample index. Arrival delay obscures individual sample loss. Short bursts
    with an ambiguous displacement of the sampling clock are excluded here.
    """
    block = 128  # roughly half a second at 2 kHz and eight samples per packet
    edges = np.r_[np.arange(0, len(starts), block), len(starts)]
    stamps = (time[starts] - time[0]) * rate
    samples = starts[::block]
    elapsed = np.diff(stamps[::block])
    # A sustained mismatch in nominal rate is not packet arrival jitter.
    ratio = elapsed / np.diff(samples)
    if not .98 <= np.median(ratio) <= 1.02:
        raise ValueError('wrist packet clock does not support the nominal sampling rate')

    # Low-delay observations give a local estimate of arrival time minus the
    # nominal sample index. Unlike one interarrival difference this is stable
    # when a late packet is followed promptly by the next one.
    phase = stamps - starts
    offset = np.array([np.quantile(phase[a:b], .1) for a, b in zip(edges[:-1], edges[1:])])
    unsafe = ~np.isin(lengths, (8, 16))
    for i in np.flatnonzero(np.abs(np.diff(offset)) >= 4.):  # half the smallest packet
        unsafe[edges[i]:edges[i + 2]] = True
    # Always cut resets and a timestamp jump exceeding four large packets
    # of excess delay (32 ms at 2 kHz), even if block offsets then recover.
    delta = np.diff(stamps)
    jump = (delta <= 0) | (delta - lengths[:-1] > 4 * 16)
    left = np.flatnonzero(~unsafe & np.r_[True, unsafe[:-1] | jump])
    right = np.flatnonzero(~unsafe & np.r_[unsafe[1:] | jump, True])
    bounds = np.r_[starts, len(time)]
    if not len(left):
        raise ValueError('no stable wrist packet span at the nominal sampling rate')
    return [[int(bounds[a]), int(bounds[b + 1])] for a, b in zip(left, right)]


def _window_segments(h5, task, time, rate, max_gap_samples, policy):
    if not np.isfinite(time).all():
        raise ValueError(f'{h5.filename}: nonfinite signal timestamps')
    gni = task in ('handwriting', 'discrete_gesture', 'wrist_angle')
    if not gni or policy == 'raw' or not np.any(time[1:] == time[:-1]):
        return continuous_segments(time, max_gap_samples/rate), 'time_s'

    nominal = h5.get('signal/sample_time_s')
    if nominal is None and policy != 'derive_nominal':
        raise ValueError(f'{h5.filename}: repeated GNI timestamps without signal/sample_time_s. '
                         'For verified packetized data select data.gni_clock=derive_nominal; '
                         'for individual timestamp errors select data.gni_clock=raw.')
    if nominal is not None:
        _validate_sample_clock(nominal, len(time), rate, h5.filename)

    # A packet stamp is repeated once per enclosed sample. A start-stamped
    # packet should advance by its sample count at the next packet boundary.
    starts = np.r_[0, np.flatnonzero(time[1:] != time[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(time)])
    elapsed = np.diff(time[starts]) * rate
    expected = lengths[:-1]
    contiguous = (elapsed > 0) & (np.abs(elapsed - expected) <= max_gap_samples - 1)
    # Explicitly opt into deriving the wrist clock. First recognize dense
    # arrival jitter and the released packet layout. Precisely timestamped
    # recordings retain the strict missing-sample boundary check below.
    if (task == 'wrist_angle' and len(starts) >= 3 * 128 and contiguous.mean() < .5
            and np.isin(lengths, (8, 16)).mean() >= .99):
        if policy == 'auto':
            raise ValueError(f'{h5.filename}: wrist packet arrival jitter requires '
                             'data.gni_clock=derive_nominal when building a new index')
        return _wrist_arrival_segments(time, starts, lengths, rate), 'derived_wrist_packet_index'
    confirmed = expected[contiguous & (expected > 1)]
    if not confirmed.size or lengths.max() > confirmed.max():
        raise ValueError(f'{h5.filename}: cannot verify GNI packet duration from the raw clock; '
                         'inspect packet timestamps and lengths before preparing this recording')
    cuts = np.r_[0, starts[1:][~contiguous], len(time)]
    segments = [[int(a), int(b)] for a, b in zip(cuts[:-1], cuts[1:])]
    return segments, 'sample_time_s' if nominal is not None else 'derived_sample_index'


def prepare(root, manifest, destination, max_gap_samples=1.5, exclude_train_counterparts=True,
            gni_clock='auto'):
    """Read metadata/clocks once; fit scales using train records only.

    The converter already stores per-channel RMS over each full recording.
    Reusing these sufficient statistics avoids rereading terabytes of EMG.
    """
    root, manifest = Path(root), Path(manifest)
    if gni_clock not in ('auto', 'raw', 'derive_nominal'):
        raise ValueError("gni_clock must be auto, raw or derive_nominal")
    if not np.isfinite(max_gap_samples) or max_gap_samples <= 1:
        raise ValueError('max_gap_samples must exceed 1 to tolerate clock jitter')
    frame = audit_frame(load_manifest(manifest, root))
    if exclude_train_counterparts:
        frame = exclude_pose_counterparts(frame)
    totals, records, quality = {}, [], {}
    has_reference = 'release_split' in frame
    for i, row in enumerate(frame.to_dict('records')):
        path = row['resolved_path']
        with h5py.File(path, 'r') as h5:
            signal, clock, rate = canonical_signal_datasets(h5, row, path)
            if has_reference and record_key(h5_text(h5.attrs.get('source_file', ''))) != record_key(row['source_file']):
                raise ValueError(f'{path}: H5 source_file differs from the official release manifest')
            if len(signal) != int(row['sample_count']):
                raise ValueError(f'{path}: manifest sample count mismatch')
            meta = json.loads(h5['meta/source_json'][()])
            attrs = meta.get('attributes', {})
            pose_assignment = row.get('release_split', row['official_split'])
            if row['task_id'] == 'pose' and attrs.get('split', pose_assignment) != pose_assignment:
                raise ValueError(f'{path}: pose official split differs from original source metadata')
            times = clock[:]
            row['segments'], row['window_clock'] = _window_segments(
                h5, row['task_id'], times, rate, max_gap_samples, gni_clock)
            gap_count = max(0, len(row['segments']) - 1)
            if row['selected_split'].startswith('excluded'):
                row['segments'] = []
            elif has_reference:
                row['segments'] = restrict_segments(times, row['segments'], row['release_intervals'],
                                                    meta.get('source_time_origin_s'))
            key = str(row['task_id']) + '/' + row['selected_split']
            metrics = quality.setdefault(key, dict(records=0, raw_samples=0, eligible_samples=0,
                                                   gaps=0, pose_valid_frames=0, pose_records_without_ik=0))
            metrics['records'] += 1
            metrics['raw_samples'] += len(signal)
            metrics['gaps'] += gap_count
            eligible = sum(b-a for a,b in row['segments'])
            metrics['eligible_samples'] += eligible
            row['budget_session'] = str(attrs.get('session') or attrs.get('session_name') or row['session_id'])
            row['generalization'] = str(attrs.get('generalization', 'unknown'))
            row['stage'] = str(attrs.get('stage', 'unknown'))
            if row['task_id'] == 'pose':
                label = h5.get('labels/joint_angles')
                if label is None or label.ndim != 2 or label.shape[0] != len(signal):
                    raise ValueError(f'{path}: pose labels are not sample-aligned')
                row['output_dim'] = int(label.shape[1])
                valid_count, has_ik = pose_quality(h5, row['segments'])
                metrics['pose_valid_frames'] += valid_count
                metrics['pose_records_without_ik'] += int(not has_ik)
            if row['selected_split'] == 'train':
                rms = np.asarray(h5['meta/quality/channel_rms'], dtype=np.float64)
                if rms.shape != (16,) or not np.isfinite(rms).all() or (rms < 0).any():
                    raise ValueError(f'{path}: invalid cached RMS statistics')
                count = len(signal)*16
                square, n = totals.get(source_key(row), (0., 0))
                if eligible < len(signal):
                    # Full-record RMS includes samples outside the official time partitions.
                    sum_square, count = signal_power(signal, row['segments'])
                else:
                    sum_square = float(np.square(rms).sum()) * len(signal)
                if count:
                    totals[source_key(row)] = (square + sum_square, n + count)
        row.pop('resolved_path')
        records.append(row)
        if (i+1) % 2000 == 0:
            print(f'Prepared {i+1}/{len(frame)} records', flush=True)
    expected_sources = {source_key(row) for row in records if row['selected_split'] == 'train'}
    if expected_sources.difference(totals):
        raise ValueError('An official train source has zero eligible samples')
    for key, metrics in quality.items():
        metrics['eligible_hours'] = metrics['eligible_samples'] / 2000 / 3600
        if key.startswith('pose/') and metrics['eligible_samples']:
            metrics['pose_valid_fraction'] = metrics['pose_valid_frames'] / metrics['eligible_samples']
    scales = {key: math.sqrt(square/n) for key, (square, n) in totals.items()}
    if not scales or any(not np.isfinite(x) or x <= 0 for x in scales.values()):
        raise ValueError('train-only source RMS must be finite and positive')
    result = dict(version=4, gni_clock=gni_clock, quality=quality, split_policy='official_release' if has_reference else 'manifest_assignments', manifest_sha256=manifest_digest(manifest), max_gap_samples=max_gap_samples,
                  exclude_train_counterparts=exclude_train_counterparts,
                  scales=scales, records=records,
                  split_counts=frame.groupby(['task_id', 'selected_split']).size().to_dict())
    result['split_counts'] = {'/'.join(k): int(v) for k, v in result['split_counts'].items()}
    result['limitations'] = ['Cross-release subject IDs have no verified identity mapping.',
                            'RMS statistics are trusted from canonical conversion; timestamps are scanned.',
                            'No automatic electrode order, polarity or left/right canonicalization.']
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(destination, lambda stream: json.dump(result, stream, indent=2))
    return result


class TransferWindows(Dataset):
    def __init__(self, root, records, scales, window_ms, stride_ms, supervised):
        self.root, self.records = Path(root), records
        # Local prepare stores one RMS per source. Frozen server indices can
        # store 16 RMS values; preserve their meaning and the model input dtype.
        self.scales = {}
        for key, value in scales.items():
            scale = np.asarray(value, dtype=np.float32)
            if scale.shape not in ((), (16,)) or not np.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError(f'{key}: expected a positive finite scalar or 16 channel RMS values')
            self.scales[key] = scale
        self.supervised = supervised
        self.window = int(round(window_ms*2))
        stride = int(round(stride_ms*2))
        if min(self.window, stride) <= 0:
            raise ValueError('positive window and stride required')
        # Compact segment geometry, not one Python object per window.
        self.entries, counts = [], []
        for r, record in enumerate(records):
            for a, b in record['segments']:
                count = max(0, (b-a-self.window)//stride+1)
                if count:
                    self.entries.append((r, a, stride)); counts.append(count)
        self.offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]
        if not len(self):
            raise ValueError('no continuous full windows in selected records')

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, index):
        padding = False
        if isinstance(index, tuple):
            index, padding = index
        entry = int(np.searchsorted(self.offsets, index, side='right') - 1)
        r, start, stride = self.entries[entry]
        start += (int(index)-int(self.offsets[entry]))*stride
        stop = start+self.window
        record = self.records[r]
        path = self.root / record['path']
        with h5py.File(path, 'r') as h5:
            x = np.asarray(h5['signal/emg'][start:stop], dtype=np.float32)
            if x.shape != (self.window, 16) or not np.isfinite(x).all():
                raise ValueError(f'{path}: invalid signal window')
            item = dict(emg=torch.from_numpy(x / self.scales[source_key(record)]),
                        weight=torch.tensor(0. if padding else 1.),
                        metadata=dict(path=record['path'], subject_id=record['subject_id'], side=record.get('side', 'unknown'),
                                      session_id=record['budget_session'], generalization=record['generalization'],
                                      stage=record['stage'], start_sample=start, end_sample=stop,
                                      source=source_key(record)))
            # SSL never loads labels from any of the five tasks.
            if self.supervised:
                y = np.asarray(h5['labels/joint_angles'][start:stop], dtype=np.float32)
                ik = h5.get('labels/no_ik_failure')
                valid = pose_valid_mask(y, ik[start:stop] if ik is not None else None)
                item.update(target=torch.from_numpy(np.nan_to_num(y)), target_mask=torch.from_numpy(valid))
        return item

    def segment_coverage(self):
        """Yield record, window count and unique covered samples per segment."""
        for i, (row, _, stride) in enumerate(self.entries):
            count = int(self.offsets[i+1] - self.offsets[i])
            yield self.records[row], count, self.window + (count - 1) * min(stride, self.window)

    def coverage(self):
        covered = sum(samples for _, _, samples in self.segment_coverage())
        return dict(records=len(self.records), windows=len(self), window_samples=self.window,
                    represented_records=len({r for r, _, _ in self.entries}),
                    subjects=len({r['subject_id'] for r in self.records}),
                    sessions=len({(r['subject_id'], r['budget_session']) for r in self.records}),
                    covered_samples=covered,
                    window_sample_presentations=len(self)*self.window,
                    raw_selected_samples=sum(int(r['sample_count']) for r in self.records))


def collate(items):
    batch = {key: torch.stack([r[key] for r in items]) for key in items[0] if key != 'metadata'}
    batch['metadata'] = [r['metadata'] for r in items]
    return batch


class MixtureBatches(Sampler):
    """p(source) ∝ n_windows**alpha; replacement draws, explicitly rank-sharded.

    Stores segment ranges only. All ranks draw the same global batch and take
    different slots; repeated examples are possible by design with replacement.
    """
    def __init__(self, dataset, batch_size, batches, alpha=.5, seed=0, rank=0, world_size=1, epoch=0):
        if batch_size < 1 or batches < 1 or not 0 <= rank < world_size or not 0 <= alpha <= 1:
            raise ValueError('invalid mixture sampler configuration')
        self.batch_size, self.batches = batch_size, batches
        self.seed, self.rank, self.world_size, self.epoch = seed, rank, world_size, epoch
        sources = {}
        for i, (r, _, _) in enumerate(dataset.entries):
            sources.setdefault(source_key(dataset.records[r]), []).append((int(dataset.offsets[i]), int(dataset.offsets[i+1])))
        self.groups = {}
        for key, ranges in sorted(sources.items()):
            starts = np.array([a for a,b in ranges], dtype=np.int64)
            offsets = np.r_[0, np.cumsum([b-a for a,b in ranges])]
            self.groups[key] = (starts, offsets)
        sizes = np.array([offsets[-1] for starts, offsets in self.groups.values()], dtype=float)
        self.probabilities = sizes**alpha / np.sum(sizes**alpha)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed+self.epoch)
        groups = list(self.groups.values())
        for _ in range(self.batches):
            starts, offsets = groups[int(rng.choice(len(groups), p=self.probabilities))]
            local = rng.integers(int(offsets[-1]), size=self.batch_size*self.world_size)
            part = np.searchsorted(offsets, local, side='right')-1
            indices = starts[part]+local-offsets[part]
            yield indices[self.rank::self.world_size].tolist()


class EvaluationBatches(Sampler):
    """Every real window once globally; duplicate padding carries zero weight."""
    def __init__(self, size, batch_size, rank=0, world_size=1):
        self.size, self.batch_size, self.rank, self.world_size = size, batch_size, rank, world_size

    def __len__(self):
        global_batch = self.batch_size * self.world_size
        return (self.size + global_batch - 1) // global_batch

    def __iter__(self):
        for step in range(len(self)):
            first = (step*self.world_size+self.rank)*self.batch_size
            yield [(i % self.size, i >= self.size) for i in range(first, first+self.batch_size)]


class FullPassBatches(EvaluationBatches):
    """Shuffle all eligible windows once per epoch, then shard and pad by rank.

    The permutation is one compact numeric array per training process. Worker
    processes receive the indices for individual batches through DataLoader.
    """
    def __init__(self, size, batch_size, seed=0, rank=0, world_size=1, epoch=0):
        if size < 1 or batch_size < 1 or not 0 <= rank < world_size:
            raise ValueError('invalid window count, batch size or rank')
        super().__init__(size, batch_size, rank, world_size)
        self.seed, self.epoch = seed, epoch

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        dtype = np.uint32 if self.size <= 2**32 else np.int64
        order = np.arange(self.size, dtype=dtype)
        rng.shuffle(order)
        for batch in super().__iter__():
            yield [(int(order[index]), padding) for index, padding in batch]


def _ssl_session_subset(dataset, fraction, seed):
    """Choose nested session prefixes independently per external source.

    Only sessions with a full continuous window enter the dose denominator.
    Group both wrists and all takes of a user's acquisition; keep the original
    recording order when building the selected window index.
    """
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        raise ValueError('external_fraction must be a number in (0,1]')
    if type(seed) is not int or seed < 0:
        raise ValueError('subset_seed must be a non-negative integer')

    def group(record):
        return source_key(record), str(record['subject_id']), str(record['budget_session'])

    def digest(value):
        encoded = json.dumps(value, separators=(',', ':'), ensure_ascii=False).encode('utf8')
        return hashlib.sha256(encoded).hexdigest()

    # Compute window count and covered samples from the actual index. Adjacent
    # 1s windows can overlap; sum the union of their sample spans per segment.
    groups = {source_key(record): {} for record in dataset.records}
    for record, windows, samples in dataset.segment_coverage():
        key = group(record)
        counts = groups[key[0]].setdefault(key, [0, 0])
        counts[0] += windows
        counts[1] += samples

    keep, sources = set(), {}
    # Treat a CLI fraction such as 0.07 as a decimal percentage: 7 of 100 sessions.
    proportion = Decimal(str(fraction))
    for source, sessions in sorted(groups.items()):
        if not sessions:
            raise ValueError(f'No full train windows for requested sources: {source}')
        # Include the source in the ranking and digest. Dataset releases need
        # not share a global subject or session namespace.
        ranked = sorted(sessions, key=lambda key: digest((seed, key)))
        n = len(ranked) if source.rsplit('/', 1)[-1] == 'pose' else math.ceil(len(ranked) * proportion)
        prefix = ranked[:n]
        keep.update(prefix)
        sources[source] = dict(eligible_sessions=len(ranked), selected_sessions=n,
                               eligible_subjects=len({k[1] for k in ranked}),
                               selected_subjects=len({k[1] for k in prefix}),
                               eligible_covered_samples=sum(v[1] for v in sessions.values()),
                               eligible_windows=sum(v[0] for v in sessions.values()),
                               selected_windows=sum(sessions[k][0] for k in prefix),
                               covered_samples=sum(sessions[k][1] for k in prefix),
                               ranked_sessions_sha256=digest(ranked),
                               selected_sessions_sha256=digest(prefix))
    selected = dataset.records
    if fraction < 1:
        selected = [r for r in selected if r['task_id'] == 'pose' or group(r) in keep]
    report = dict(policy='nested_external_sessions_v1', external_fraction=fraction, subset_seed=seed,
                  normalization='prepared_train_pool', sources=sources)
    return selected, report


def _supervised_subset(dataset, fraction, policy, seed):
    """Budget on the complete pose train index without reading any label arrays."""
    if policy not in ('sessions', 'per_user'):
        raise ValueError('label_policy must be sessions or per_user')
    if type(seed) is not int or seed < 0:
        raise ValueError('label_seed must be a non-negative integer or null')
    windows, covered = {}, {}
    for record, count, samples in dataset.segment_coverage():
        path = record['path']
        windows[path] = windows.get(path, 0) + count
        covered[path] = covered.get(path, 0) + samples

    if policy == 'sessions':
        # Preserve the historical ranking of all acquisition sessions.
        selected = select_sessions(dataset.records, fraction, seed, session_field='budget_session')
    else:
        selected = select_user_recordings(dataset.records, covered, fraction, seed)

    # Report represented records only. Hash the entire chosen list (including
    # short counterparts) using the same convention as the training contract.
    ids = sorted((str(r['path']), str(r.get('source_sha256', ''))) for r in selected)
    report = dict(label_policy=policy, label_seed=seed, label_fraction=fraction,
                  selected_records_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
    for prefix, rows in (('eligible', dataset.records), ('selected', selected)):
        active = [r for r in rows if r['path'] in covered]
        recordings = {recording_key(r) for r in active}
        report[prefix + '_subjects'] = len({k[:2] for k in recordings})
        report[prefix + '_sessions'] = len({(*recording_key(r)[:2], r['budget_session']) for r in active})
        report[prefix + '_recordings'] = len(recordings)
        report[prefix + '_records'] = len(active)
        report[prefix + '_windows'] = sum(windows[r['path']] for r in active)
        report[prefix + '_covered_samples'] = sum(covered[r['path']] for r in active)
    report['actual_fraction'] = report['selected_covered_samples'] / report['eligible_covered_samples']
    return selected, report


class TransferDataModule(LightningDataModule):
    def __init__(self, config, action, sources, seed, label_fraction=1.):
        super().__init__()
        self.config, self.action, self.sources = config, action, sources
        self.seed, self.label_fraction = seed, label_fraction
        ssl_sampling = config.get('ssl_sampling', 'fixed_steps')
        if ssl_sampling not in ('fixed_steps', 'full_pass'):
            raise ValueError('ssl_sampling must be fixed_steps or full_pass')
        self.full_pass = action == 'pretrain' and ssl_sampling == 'full_pass'
        self.full_pass_start_epoch = 0
        self.datasets = {}

    def setup(self, stage=None):
        if self.datasets:
            return
        c = self.config
        artifact = json.loads(Path(c['prepared']).read_text(encoding='utf-8'))
        if artifact['manifest_sha256'] != manifest_digest(c['manifest']):
            raise ValueError('prepared artifact belongs to a different manifest; run prepare again')
        self.artifact_hash = hashlib.sha256(Path(c['prepared']).read_bytes()).hexdigest()
        self.artifact = artifact
        ssl = self.action == 'pretrain'
        tasks = TASKS if self.sources == 'all' else (('pose',) if self.sources == 'pose' else TASKS[1:])
        external = c.get('external_tasks')
        if ssl and external is not None:
            if (not isinstance(external, list) or not external
                    or any(t not in TASKS[1:] for t in external) or len(set(external)) != len(external)):
                raise ValueError('external_tasks must be a nonempty list of unique external task names')
            tasks = tuple(t for t in tasks if t == 'pose' or t in external)
        records = artifact['records']
        if self.sources not in ('all', 'pose', 'external'):
            raise ValueError('sources must be all, pose or external')
        if ssl and set(tasks) - {r['task_id'] for r in records if r['selected_split'] == 'train'}:
            raise ValueError('requested pretraining pool has missing tasks')
        splits = ('train',) if ssl else (('test',) if self.action == 'evaluate' else ('train', 'val'))
        subset = label_budget = None
        for split in splits:
            selected = [r for r in records if r['selected_split'] == split and r['task_id'] in (tasks if ssl else ('pose',))]
            duration = c['window_ms'] if split == 'train' else c['eval_window_ms']
            stride = c['stride_ms'] if split == 'train' else duration
            dataset = TransferWindows(c['root'], selected, artifact['scales'], duration, stride, not ssl)
            if ssl:
                selected, subset = _ssl_session_subset(dataset, c.get('external_fraction', 1.), c.get('subset_seed', 0))
            elif split == 'train':
                label_seed = c.get('label_seed')
                selected, label_budget = _supervised_subset(
                    dataset, self.label_fraction, c.get('label_policy', 'sessions'),
                    self.seed if label_seed is None else label_seed)
            if len(selected) < len(dataset.records):
                dataset = TransferWindows(c['root'], selected, artifact['scales'], duration, stride, not ssl)
            self.datasets[split] = dataset
        self.summary = {split: ds.coverage() for split, ds in self.datasets.items()}
        if subset is not None:
            self.summary['ssl_subset'] = subset
        if label_budget is not None:
            self.summary['label_budget'] = label_budget
        if 'train' in self.datasets:
            train = self.datasets['train']
            counts = dict.fromkeys((source_key(record) for record in train.records), 0)
            for i, (record_index, _, _) in enumerate(train.entries):
                counts[source_key(train.records[record_index])] += int(train.offsets[i+1] - train.offsets[i])
            self.summary['source_window_counts'] = counts
            missing = sorted(key for key, count in counts.items() if count == 0)
            if ssl and missing:
                raise ValueError(f'No full train windows for requested sources: {missing}')
            if not self.full_pass:
                mixture = MixtureBatches(train, c['batch_size'], c['batches_per_epoch'], c['source_alpha'], self.seed)
                self.summary['sampling_probabilities'] = dict(zip(mixture.groups, mixture.probabilities.tolist()))
        self.summary['selected_sessions'] = sorted({r['budget_session'] for ds in self.datasets.values() for r in ds.records if r['selected_split'] == 'train'})

    def _loader(self, split):
        c = self.config; ds = self.datasets[split]
        trainer = self.trainer
        rank, world = (trainer.global_rank, trainer.world_size) if trainer else (0, 1)
        loader_generator = None
        if split == 'train' and self.full_pass:
            # Keep worker base seeds independent of the mask/dropout stream.
            loader_generator = torch.Generator().manual_seed(self.seed + rank)
            # Workers may prefetch before Lightning advances current_epoch on restore.
            epoch = max(self.full_pass_start_epoch, trainer.current_epoch if trainer else 0)
            sampler = FullPassBatches(len(ds), c['batch_size'], self.seed, rank, world, epoch)
        elif split == 'train':
            sampler = MixtureBatches(ds, c['batch_size'], c['batches_per_epoch'], c['source_alpha'], self.seed, rank, world)
        else:
            sampler = EvaluationBatches(len(ds), c['batch_size'], rank, world)
        # Lightning initializes the process group before the first iterator.
        # Forking workers afterwards can inherit NCCL state and deadlock.
        workers = c['num_workers']
        context = 'spawn' if world > 1 and workers > 0 else None
        return DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=workers,
                          multiprocessing_context=context, pin_memory=True,
                          persistent_workers=workers > 0, generator=loader_generator)

    def train_dataloader(self):
        return self._loader('train')

    def val_dataloader(self):
        return [] if self.action == 'pretrain' else self._loader('val')

    def test_dataloader(self):
        return self._loader('test')
