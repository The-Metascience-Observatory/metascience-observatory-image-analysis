"""Machine-local OCR scheduling profiles; never scientific cache identities.

Run explicitly with ``python -m ...image_forensics.resource_calibration``.
Only repeated trials with identical measured masks may save a profile.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path


def profile_path():
    return Path(os.environ.get('XDG_CACHE_HOME', str(Path.home()/'.cache')))/'metascience/image-resources/ocr-profile.json'


def machine_identity():
    from .text_regions import signature
    from ..compute.contracts import Execution
    from ..compute.devices import versions
    from .image_resources import cpu_capacity
    return dict(machine=platform.machine(), system=platform.system(),
                processor=platform.processor(), host=platform.node(),
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
                available_cpus=cpu_capacity(), localization=signature(Execution('cpu','cpu','craft','cpu_calibration',versions(),True)))


def selected_threads(cpus, memory_bytes=None):
    default = max(n for n in (1,2,4) if n <= cpus)
    path = profile_path()
    if not path.is_file():
        return default, 'uncalibrated'
    try:
        record = json.loads(path.read_text())
        if (record['schema_version'] != 1 or record['machine'] != machine_identity()
                or record['cpu_budget'] != cpus or not record['identical_masks']):
            return default, 'profile_not_applicable'
        threads = record['selected_threads']
        if type(threads) is not int or threads not in (1,2,4) or threads > cpus:
            raise ValueError('invalid thread count')
        if memory_bytes is not None:
            workers = max(1,min(cpus//threads,memory_bytes//(2*1024**3)))
            calibrated = {row['workers'] for row in record['trials'] if row['threads']==threads}
            if calibrated != {workers}:
                return default, 'profile_worker_allocation_changed'
        return threads, str(path)
    except (OSError, ValueError, KeyError, TypeError):
        return default, 'profile_invalid'


def _worker(task):
    os.environ['METASCIENCE_DEVICE'] = 'cpu'
    os.environ.pop('METASCIENCE_CRAFT_DEVICE', None)
    path, threads, cache = task
    import cv2
    import torch
    from .text_regions import TextRegionStore, CraftDetector, PreparedImage
    from .within_parallel import _init_limits
    global _store
    if '_store' not in globals():
        _init_limits()
        _store = TextRegionStore(cache, detector=CraftDetector(threads))
    torch.set_num_threads(threads)
    image = PreparedImage.from_bgr(cv2.imread(path))
    record, timing = _store.localize(image)
    return dict(pixel_sha256=image.pixel_sha256, mask_sha256=record.get('mask_sha256'),
                status=record['status'], actual_threads=torch.get_num_threads(), **timing)


def calibrate(paths, cpus, *, memory_bytes, rounds=2):
    """Alternate startup, warm-model inference and cached trials for each profile."""
    if rounds < 2:
        raise ValueError('At least two rounds are required')
    if not paths:
        raise ValueError('Supply representative image paths')
    if memory_bytes < 2*1024**3:
        raise MemoryError('OCR calibration needs a memory budget of at least 2 GiB')
    choices = [n for n in (1,2,4) if n <= cpus]
    rows = []
    for repeat in range(rounds):
        for threads in choices if repeat % 2 == 0 else reversed(choices):
            workers = max(1, min(cpus//threads, memory_bytes//(2*1024**3)))
            with tempfile.TemporaryDirectory(prefix='craft-calibration-') as cache:
                with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
                    for temperature in ('cold', 'warm_model_uncached', 'warm'):
                        if temperature == 'warm_model_uncached':
                            # Every prior task has joined. Remove only this
                            # benchmark's disposable localization records;
                            # persistent workers retain their loaded models.
                            for record in Path(cache).rglob('*.json'):
                                record.unlink()
                        started = time.monotonic()
                        result = list(pool.map(_worker, [(str(p),threads,cache) for p in paths]))
                        row = dict(round=repeat, threads=threads, workers=workers, cache=temperature,
                                   seconds=time.monotonic()-started, results=result)
                        rows.append(row)
                        print(json.dumps({k:v for k,v in row.items() if k != 'results'}), flush=True)
    masks = {tuple((r['pixel_sha256'],r['mask_sha256']) for r in row['results']) for row in rows}
    valid = len(masks) == 1 and all(r['status']=='measured' and r['mask_sha256'] and
                                   r['actual_threads']==row['threads'] for row in rows for r in row['results'])
    medians = {n: statistics.median(row['seconds'] for row in rows
                                  if row['threads']==n and row['cache']=='warm_model_uncached') for n in choices}
    cold_medians = {n: statistics.median(row['seconds'] for row in rows
                                       if row['threads']==n and row['cache']=='cold') for n in choices}
    return dict(schema_version=1, machine=machine_identity(), cpu_budget=cpus,
                memory_budget_bytes=memory_bytes, identical_masks=bool(valid),
                selection_metric='median warm-model inference with uncached localization',
                selected_threads=min(medians, key=medians.get) if valid else None,
                median_cold_seconds=cold_medians, median_warm_model_seconds=medians, image_references=len(paths),
                unique_images=len({r['pixel_sha256'] for r in rows[0]['results']}),
                input_list_sha256=hashlib.sha256(json.dumps([str(p) for p in paths]).encode()).hexdigest(), trials=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', type=Path, help='JSON list of image paths or objects with a path field')
    parser.add_argument('--cpu-budget', type=int, default=0)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--save-profile', action='store_true', help='Use this profile on this machine and CPU budget')
    args = parser.parse_args()
    from .image_resources import ResourceBudget
    from ..atomicio import atomic_write_text
    budget = ResourceBudget.resolve(args.cpu_budget)
    values = json.loads(args.images.read_text())
    paths = [Path(v['path'] if isinstance(v,dict) else v).resolve() for v in values]
    result = calibrate(paths, budget.cpus, memory_bytes=budget.memory_bytes, rounds=args.rounds)
    atomic_write_text(args.output, json.dumps(result, indent=2, allow_nan=False))
    if not result['identical_masks']:
        raise SystemExit('Calibration refused: masks or measurement statuses differ')
    if args.save_profile:
        destination = profile_path()
        destination.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(destination, json.dumps(result, allow_nan=False))
        print(f'Saved {destination}')


if __name__ == '__main__':
    main()
