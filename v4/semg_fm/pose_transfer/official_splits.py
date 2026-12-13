"""Map canonical records to the five upstream split definitions, before windowing."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import tempfile

import pandas as pd
import yaml

SPLITS = {"train", "val", "test"}
GNI = {"discrete_gesture": "discrete_gestures", "handwriting": "handwriting", "wrist_angle": "wrist"}
REFERENCE_COLUMNS = {"release_split", "release_intervals", "release_reference_sha256"}


def record_key(name):
    name = str(name).replace("\\", "/").rsplit("/", 1)[-1]
    return name.removesuffix(".hdf5").removesuffix(".h5")


def portable_record_path(value, previous_root=None):
    """Preserve relative layout when moving a Windows/POSIX corpus to another mount."""
    value = str(value)
    win = PureWindowsPath(value)
    if win.drive or win.is_absolute():
        if not previous_root or not win.is_absolute():
            raise ValueError(f"Absolute Windows record paths require --previous-root: {value}")
        relative = win.relative_to(PureWindowsPath(previous_root)).as_posix()
    else:
        relative = value.replace("\\", "/")
        if relative.startswith("/"):
            if not previous_root:
                raise ValueError(f"Absolute POSIX record paths require --previous-root: {value}")
            relative = PurePosixPath(relative).relative_to(PurePosixPath(previous_root)).as_posix()
    path = PurePosixPath(relative)
    if not path.parts or ".." in path.parts or path.is_absolute():
        raise ValueError(f"Invalid relative canonical path: {value}")
    return path.as_posix()


def _add(mapping, name, split, interval=None):
    key = record_key(name)
    if not key or split not in SPLITS:
        raise ValueError(f"Invalid release assignment: {name} {split}")
    if key in mapping and (mapping[key][0] != split or interval is None):
        raise ValueError(f"Duplicate/conflicting release assignment for {name}")
    _, intervals = mapping.setdefault(key, (split, []))
    if interval is not None:
        intervals.append(interval)


def read_reference(task, path):
    entries = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        if task == "typing":
            dataset = yaml.safe_load(stream)["dataset"]
            for split in sorted(SPLITS):
                for row in dataset[split]:
                    _add(entries, row["session"], split)
        elif task == "pose":
            for row in csv.DictReader(stream):
                _add(entries, row["filename"], row["split"])
        else:
            # Match GNI DataSplit.from_csv float parsing at raw-clock sample boundaries.
            for row in pd.read_csv(stream).itertuples(index=False):
                start, end = float(row.start), float(row.end)
                if not start < end:
                    raise ValueError(f"Invalid release interval in {path}: {row}")
                _add(entries, row.dataset, row.split, (start, end))
    for key, (split, intervals) in entries.items():
        intervals.sort()
        if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError(f"Overlapping release intervals for {key}")
        # Official discrete_gestures_split.yaml pools test intervals only.
        if task == "discrete_gesture" and split == "test" and intervals:
            intervals[:] = [(intervals[0][0], intervals[-1][1])]
    if not entries:
        raise ValueError(f"Empty reference {path}")
    return entries


def _atomic_write(path, writer):
    path.parent.mkdir(exist_ok=True, parents=True)
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, delete=False)
    try:
        with handle:
            writer(handle)
        os.replace(handle.name, path)
    finally:
        Path(handle.name).unlink(missing_ok=True)


def _interval_json(intervals):
    # null lower/upper endpoints encode -/+infinity using portable JSON.
    return json.dumps([[v if math.isfinite(v) else None for v in pair] for pair in intervals],
                      allow_nan=False, separators=(",", ":"))


def reconcile(manifest, references, output, report, allow_subset=False, previous_root=None):
    manifest, output, report = map(Path, (manifest, output, report))
    inputs = {Path(path).resolve() for path in (manifest, *references.values())}
    if output.resolve() in inputs or report.resolve() in inputs or output.resolve() == report.resolve():
        raise ValueError("Use separate input, output manifest and report paths")
    if output.exists():
        raise FileExistsError(f"Choose a new output manifest: {output}")
    frame = pd.read_csv(manifest, keep_default_na=False, dtype=str)
    if REFERENCE_COLUMNS.intersection(frame.columns):
        raise ValueError("Input manifest already has release columns; use the original manifest")
    if set(frame.task_id) != set(references):
        raise ValueError("Manifest and reference tasks must match exactly")
    frame['path'] = [portable_record_path(name, previous_root) for name in frame.path]
    frame.drop(columns=['resolved_path'], errors='ignore', inplace=True)
    if frame.path.duplicated().any():
        raise ValueError("Duplicate canonical paths")
    audit = {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
             "allow_subset": allow_subset, "tasks": {}}
    errors = []
    for task, indices in frame.groupby("task_id").groups.items():
        path = Path(references[task])
        mapping = read_reference(task, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        seen, source_ids, wrists = set(), {}, {}
        missing_local, changes, excluded = [], [], []
        rows = frame.loc[indices].to_dict('records')
        assignments = []
        for row in rows:
            key = record_key(row['source_file'])
            old = row['official_split'] if row['official_split'] in SPLITS else row.get("split", "unknown")
            source_hash = row['source_sha256'].lower()
            if key in source_ids and (task != "typing" or source_hash != source_ids[key]):
                errors.append(f"{task}: ambiguous canonical source {key}")
            source_ids[key] = source_hash
            if task == "typing":
                sides = wrists.setdefault(key, set())
                side = row['side']
                if side in sides or side not in {'left', 'right'}:
                    errors.append(f"typing: invalid/duplicate wrist {side} in {key}")
                sides.add(side)
            if key in mapping:
                assigned, intervals = mapping[key]
                seen.add(key)
            else:
                # Generic typing config omits personalized sessions, intentionally.
                assigned, intervals = "excluded_release", []
                excluded.append(row['path'])
                if task != "typing":
                    missing_local.append(key)
            if old != assigned:
                changes.append({"path": row['path'], "before": old, "after": assigned})
            assignments.append((assigned, _interval_json(intervals), digest))
        columns = ["release_split", "release_intervals", "release_reference_sha256"]
        frame.loc[indices, columns] = pd.DataFrame(assignments, columns=columns, index=indices)
        missing = sorted(set(mapping) - seen)
        incomplete_pairs = sorted(key for key, sides in wrists.items() if sides != {"left", "right"})
        if missing_local or (not allow_subset and (missing or incomplete_pairs)):
            errors.append(f"{task}: {len(missing_local)} unmatched local, {len(missing)} missing official sources, {len(incomplete_pairs)} incomplete wrist pairs")
        audit["tasks"][task] = dict(reference=str(path), sha256=digest, expected_sources=len(mapping),
                                    matched_sources=len(seen), missing_sources=missing,
                                    unmatched_sources=sorted(set(missing_local)), excluded=excluded,
                                    incomplete_pairs=incomplete_pairs, changes=changes,
                                    canonical_counts=frame.loc[indices, "release_split"].value_counts().to_dict())
    from .protocol import audit_frame
    try:
        audit_frame(frame.assign(resolved_path=frame.path))
    except ValueError as exc:
        errors.append(str(exc))
    audit["errors"] = errors
    _atomic_write(report, lambda stream: json.dump(audit, stream, indent=2, ensure_ascii=False))
    if errors:
        raise ValueError(f"Release alignment failed; see {report}: {errors[:3]}")
    _atomic_write(output, lambda stream: frame.to_csv(stream, index=False, lineterminator="\n"))
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "pose-metadata", "typing-config", "gni-dir", "output", "report"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--allow-subset", action="store_true",
                        help="Allow missing official sources or single typing wrists and report all omissions")
    parser.add_argument("--previous-root", help="Original canonical H5 root if manifest paths are absolute")
    args = parser.parse_args()
    refs = {"pose": args.pose_metadata, "typing": args.typing_config}
    refs.update({task: args.gni_dir / f"{name}_corpus.csv" for task, name in GNI.items()})
    audit = reconcile(args.manifest, refs, args.output, args.report, args.allow_subset, args.previous_root)
    for task, info in audit["tasks"].items():
        print(task, info["canonical_counts"], "missing release sources:", len(info["missing_sources"]))


if __name__ == "__main__":
    main()
