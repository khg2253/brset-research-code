"""CPU feature remeasurement from existing BRSET chunks. Default: dry run.

No main.py call, model loading, config changes, or original M3 overwrites.
Each small measurement batch has its own output directory and resume marker.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import signal
import time
import sys

DEFAULT_PROJECT = Path.cwd()
INPUT_DIRS = ['M0/images', 'M2/binary_vessel/raw_binary',
              'M2/artery_vein/raw_binary', 'M2/optic_disc/raw_binary']
CORE = ['CRAE_Knudtson_artery_C', 'CRVE_Knudtson_vein_C', 'AVR_C',
        'fractal_dimension_artery_whole', 'fractal_dimension_vein_whole',
        'tortuosity_distance_artery_whole', 'tortuosity_distance_vein_whole']


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def inventory(project, chosen):
    root = project/'Data/Brset/AutoMorph'
    chunks = sorted(root.glob('chunk_*'))
    if chosen:
        unknown = set(chosen)-{p.name for p in chunks}
        if unknown:
            raise ValueError(f'Unknown chunks: {sorted(unknown)}')
        chunks = [p for p in chunks if p.name in chosen]
    if not chunks:
        raise ValueError(f'No existing chunks in {root}')
    plan, globally_seen = [], set()
    for chunk in chunks:
        sets = [{p.stem for p in (chunk/d).glob('*.png')} for d in INPUT_DIRS]
        if not sets[0] or any(s != sets[0] for s in sets[1:]):
            raise ValueError(f'{chunk.name}: M0/M2 image ID sets do not match')
        if globally_seen & sets[0]:
            raise ValueError('Image IDs appear in more than one chunk')
        globally_seen |= sets[0]
        _, crop = read_csv(chunk/'M0/crop_info.csv')
        crop_ids = [Path(r['Name']).stem for r in crop]
        if len(crop_ids) != len(set(crop_ids)) or not sets[0] <= set(crop_ids):
            raise ValueError(f'{chunk.name}: invalid crop_info.csv')
        _, original = read_csv(project/'Data/Brset/labels_brset_ICDR.csv')
        names = {Path(r['image_id']).stem.lower(): Path(r['image_id']).stem+'.jpg'
                 for r in original}
        ids = sorted(sets[0])
        if not set(ids) <= set(names):
            raise ValueError('M0 contains IDs absent from original labels')
        plan.append((chunk, [names[i] for i in ids]))
    return plan


def write_json(path, value):
    temp = Path(str(path)+'.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temp.replace(path)


def link_directory(source, destination):
    if destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise ValueError(f'Conflicting input symlink: {destination}')
    elif destination.exists():
        raise ValueError(f'Input directory must be a symlink: {destination}')
    else:
        destination.symlink_to(source.resolve(), target_is_directory=True)


def run_worker_bounded(command, cwd, env, log_path, timeout):
    """Bound a worker lifetime, including a dead leader with surviving threads."""
    with log_path.open('w') as log:
        process = subprocess.Popen(command, cwd=cwd, env=env,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            log.write(f'\nWATCHDOG: worker PID {process.pid} exceeded {timeout}s; terminating process group.\n')
            log.flush()
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                code = process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                raise RuntimeError(f'Worker PID {process.pid} did not exit after SIGKILL. '
                    f'No retry started. Inspect process/I/O state and {log_path}')
            return code, True


def run_batch(args, chunk, names, batch_id, code_root):
    out = args.output_root/chunk.name/f'batch_{batch_id:04d}'
    code = [code_root/'automorph/measure/measure_odfix.py',
            code_root/'automorph/measure/od_select.py',
            args.automorph_dir/'automorph/measure/get_vessel_coords.py',
            args.automorph_dir/'automorph/preprocess/fundus_prep.py']
    source_files = [chunk/'M0/crop_info.csv'] + [
        chunk/d/(Path(name).stem+'.png') for name in names for d in INPUT_DIRS]
    signature = dict(names=names, source_chunk=str(chunk.resolve()),
        code_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                     for f in code},
        inputs=[(str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in source_files])
    # JSON normalizes tuples into lists.
    signature = json.loads(json.dumps(signature))
    marker = out/'complete.json'
    if marker.exists():
        if json.loads(marker.read_text()) != signature:
            raise ValueError(f'Changed inputs/code in {out}. Choose a NEW output-root.')
        _, rows = read_csv(out/'M3/feature_measurements.csv')
        if {r['Filename'] for r in rows} != set(names) or len(rows) != len(names):
            raise ValueError(f'Completed batch has a damaged feature table: {out}')
        print('Resume: verified',out,flush=True)
        return out/'M3/feature_measurements.csv'
    if (out/'M3/feature_measurements.csv').exists():
        raise ValueError(f'Incomplete batch already has results: {out}. Inspect its log; '
                         'use a new output-root for retry, or archive this batch directory.')
    out.mkdir(parents=True, exist_ok=True)
    link_directory(chunk/'M0',out/'M0')
    link_directory(chunk/'M2',out/'M2')
    (out/'annotations').mkdir(exist_ok=True)
    # Existing manual annotations are deliberately not silently discarded.
    if list((chunk/'annotations').glob('*.nii.gz')):
        raise ValueError(f'Manual annotations present in {chunk}; review before remeasurement')
    (out/'M3').mkdir(exist_ok=True)
    write_json(out/'requested.json',signature)
    worker = Path(__file__).resolve()
    command = [sys.executable,str(worker),'--worker',str(out),
               '--automorph-dir',str(args.automorph_dir),'--code-root',str(code_root)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='',
               MPLCONFIGDIR=str(args.output_root/'matplotlib_cache'),
               NUMBA_CACHE_DIR=str(args.output_root/'numba_cache'),
               PYTHONDONTWRITEBYTECODE='1')
    log_path = out/'execution.log'
    for attempt in range(args.worker_retries + 1):
        if log_path.exists():
            log_path.replace(out/f'execution.previous.{time.time_ns()}.log')
        print('Starting', chunk.name, out.name, 'images', len(names),
              'attempt', attempt + 1, 'timeout_seconds', args.batch_timeout, flush=True)
        returncode, timed_out = run_worker_bounded(command, args.automorph_dir,
            env, log_path, args.batch_timeout)
        if not timed_out:
            if returncode:
                raise RuntimeError(f'Batch worker failed (exit {returncode}). Actual error log: {log_path}')
            break
        if (out/'M3/feature_measurements.csv').exists():
            raise RuntimeError(f'Timed-out worker left a CSV in {out}. No automatic overwrite; inspect its log.')
        if attempt == args.worker_retries:
            raise RuntimeError(f'Batch timed out after {attempt + 1} attempt(s): {out}. '
                               f'Completed batches are preserved. Actual error log: {log_path}')
        print('Watchdog: terminated timed-out worker; retrying', out, flush=True)
    table = out/'M3/feature_measurements.csv'
    _, rows = read_csv(table)
    if len(rows) != len(names) or {r['Filename'] for r in rows} != set(names):
        raise RuntimeError(f'Missing/duplicate measurement rows in {out}; inspect execution.log')
    write_json(marker,signature)
    print('Completed',chunk.name,out.name,'rows',len(rows),flush=True)
    return table


def worker(args):
    # Measure code uses absolute local imports; corrected code takes precedence.
    repo = args.automorph_dir
    sys.path[:0] = [str(args.code_root/'automorph/measure'),
        str(repo/'automorph/measure'),str(repo/'automorph'),str(repo)]
    from measure_odfix import feature_measurement
    names = json.loads((args.worker/'requested.json').read_text())['names']
    feature_measurement(names,str(args.worker))


def consolidate(args, tables):
    import numpy as np
    import pandas as pd
    frames = []
    for table in tables:
        frame = pd.read_csv(table)
        frame['source_chunk'] = table.parents[2].name
        frames.append(frame)
    features = pd.concat(frames,ignore_index=True)
    features['image_id'] = features.Filename.map(lambda x: Path(str(x)).stem.lower())
    if features.image_id.duplicated().any():
        raise ValueError('Duplicate measurements while merging batches')
    features.to_csv(args.output_root/'feature_measurements_odfix.csv',index=False)
    labels = pd.read_csv(args.project_root/'Data/Brset/labels_brset_ICDR.csv')
    labels['image_id'] = labels.image_id.map(lambda x: Path(str(x)).stem.lower())
    if labels.image_id.duplicated().any():
        raise ValueError('Duplicate label image IDs')
    if not set(features.image_id) <= set(labels.image_id):
        raise ValueError('Measured IDs absent from labels')
    numeric = features.select_dtypes(include='number').columns
    features[numeric] = features[numeric].replace([-1,np.inf,-np.inf],np.nan)
    # The corrected measurement module preserves a stable schema.
    missing = set(CORE)-set(features)
    if missing:
        raise ValueError(f'Missing core feature columns: {sorted(missing)}')
    merged = labels.merge(features.drop(columns='Filename'),on='image_id',how='left',
                          validate='one_to_one',indicator=True)
    merged['automorph_matched'] = merged['_merge'].eq('both').astype('int8')
    merged['automorph_core_valid'] = (merged[CORE].notna().all(axis=1) &
                                     merged.disc_valid.eq(1)).astype('int8')
    baseline = args.project_root/'(9) Agent/runs/20261001_210327_302629/split.csv'
    if baseline.exists():
        split = pd.read_csv(baseline,usecols=['image_id','split'])
        split['image_id'] = split.image_id.str.strip().str.lower()
        merged = merged.merge(split.rename(columns={'split':'baseline_split'}),
                              on='image_id',how='left',validate='one_to_one')
    merged.drop(columns='_merge').to_csv(args.output_root/'labels_brset_ICDR_odfix_with_features.csv',index=False)
    errors = merged.measurement_status.eq('error')
    merged.loc[errors].drop(columns='_merge').to_csv(
        args.output_root/'excluded_measurement_errors.csv', index=False)
    merged.loc[~errors].drop(columns='_merge').to_csv(
        args.output_root/'labels_brset_ICDR_odfix_cleaned_with_features.csv', index=False)
    qc_cols = ['measurement_status','measurement_error','empty_vessel_zones','source_chunk','disc_source','disc_valid','disc_selection_reason',
               'disc_center_x','disc_center_y','disc_radius_px']
    merged[['image_id','DR_ICDR',*qc_cols]].to_csv(args.output_root/'disc_qc.csv',index=False)
    summary = dict(measured=len(features), labels=len(labels),
        matched=int(merged.automorph_matched.sum()),
        core_valid=int(merged.automorph_core_valid.sum()),
        excluded_measurement_errors=int(errors.sum()),
        training_rows_after_error_exclusion=int((~errors).sum()),
        error_counts_by_icdr={str(k):int(v) for k,v in merged.loc[errors,'DR_ICDR'].value_counts().items()},
        measurement_status_counts=features.measurement_status.value_counts(dropna=False).to_dict(),
        sources=features.disc_source.value_counts(dropna=False).to_dict(),
        partial_run=bool(args.chunks or args.limit or args.image_ids))
    if 'baseline_split' in merged:
        fixed = merged[merged.baseline_split.notna()]
        summary.update(baseline_cohort=len(fixed),
            baseline_missing_measurements=int(fixed.automorph_matched.eq(0).sum()),
            baseline_invalid_disc=int((fixed.automorph_matched.eq(1) & fixed.disc_valid.ne(1)).sum()),
            baseline_excluded_errors=int(fixed.measurement_status.eq('error').sum()))
    write_json(args.output_root/'summary.json',summary)
    print(json.dumps(summary,indent=2,ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,default=DEFAULT_PROJECT)
    parser.add_argument('--automorph-dir',type=Path)
    parser.add_argument('--output-root',type=Path)
    parser.add_argument('--chunks',nargs='+')
    parser.add_argument('--image-ids',nargs='+',help='Specific eligible IDs for a pilot')
    parser.add_argument('--batch-size',type=int,default=100)
    parser.add_argument('--batch-timeout',type=float,default=600,help='Worker time limit in seconds (default: 600)')
    parser.add_argument('--worker-retries',type=int,default=1,help='Retries after a worker timeout (default: 1)')
    parser.add_argument('--limit',type=int,help='First N eligible images PER chunk (pilot only)')
    parser.add_argument('--execute',action='store_true',help='Start feature remeasurement')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--code-root',type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.project_root = args.project_root.resolve()
    args.automorph_dir = (args.automorph_dir or args.project_root/'AutoMorph/AutoMorphalyzer').resolve()
    args.output_root = (args.output_root or args.project_root/'Data/Brset/AutoMorph_odfix_v2').resolve()
    code_root = args.code_root or Path(__file__).resolve().parents[1]
    if args.worker:
        worker(args)
        return
    if args.batch_timeout <= 0 or args.worker_retries < 0:
        parser.error('batch-timeout must be positive; worker-retries must be nonnegative')
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error('batch-size and limit must be positive')
    plan = inventory(args.project_root,args.chunks)
    if args.image_ids:
        selected = {Path(i).stem.lower() for i in args.image_ids}
        existing = {Path(n).stem.lower() for _, names in plan for n in names}
        if not selected <= existing:
            raise ValueError(f'Unknown/unavailable image IDs: {sorted(selected-existing)}')
        plan = [(c,[n for n in names if Path(n).stem.lower() in selected]) for c,names in plan]
        plan = [(c,names) for c,names in plan if names]
    protected = [args.project_root/'Data/Brset/AutoMorph',
                 args.project_root/'Data/Brset/AutoMorph_merged',args.automorph_dir]
    if any(args.output_root == p.resolve() or p.resolve() in args.output_root.parents
           or args.output_root in p.resolve().parents for p in protected):
        raise ValueError('Output must be separate from existing results/code')
    for chunk,names in plan:
        n = min(len(names),args.limit) if args.limit else len(names)
        print(chunk.name,'existing',len(names),'requested',n,'batches',
              (n+args.batch_size-1)//args.batch_size)
    print('Output:',args.output_root)
    if not args.execute:
        print('DRY RUN. Add --execute to start; no output directory was created.')
        return
    from importlib.util import find_spec
    required = ['numpy','pandas','scipy','skimage','cv2','bottleneck','numba',
                'tqdm']
    missing = [name for name in required if find_spec(name) is None]
    if missing:
        raise RuntimeError('Use the existing AutoMorph Python environment. Missing: '+', '.join(missing))
    args.output_root.mkdir(parents=True,exist_ok=True)
    # Linux advisory lock is released automatically on exit/interruption.
    with (args.output_root/'.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another remeasurement process is using this output-root')
        tables = []
        for chunk,names in plan:
            names = names[:args.limit] if args.limit else names
            for offset in range(0,len(names),args.batch_size):
                tables.append(run_batch(args,chunk,names[offset:offset+args.batch_size],
                                        offset//args.batch_size+1,code_root))
        consolidate(args,tables)



if __name__ == '__main__':
    main()
