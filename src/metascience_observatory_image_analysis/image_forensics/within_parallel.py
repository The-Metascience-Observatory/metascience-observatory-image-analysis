"""Bounded single-paper process scheduling, ordered results and durable progress.

Workers receive panel metadata, not the parent's decoded image arrays. Each owns
its OpenCV state and SQLite connection. Results are merged in enumeration order;
completion order affects only progress. No AI calls or corpus-wide work.
"""
from __future__ import annotations

import atexit
import json
import hashlib
import tempfile
import multiprocessing
import pickle
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path


from .image_resources import scheduled


def available_cpus():
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def available_memory():
    try:
        import psutil
        return psutil.virtual_memory().available
    except ImportError:
        try:
            return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                            if line.startswith('MemAvailable:'))) * 1024
        except (OSError, StopIteration):
            return None


# Clone memory is admitted per PANEL, not per worker. MEASURED 2026-09-25 on
# 10.1016/j.neuron.2016.05.021 (hybrid engine, one thread per search): peak
# RSS 0.16-0.39 GB for 0.03-0.3 MP panels and 1.7-1.9 GB for 6.5-7.1 MP whole
# figures; the 2026-09-24 run saw 1.5-2.4 GB. A flat 3 GiB per worker capped
# that paper at 9 searches on 20 CPUs while most panels needed a tenth of it.
# Each worker slot now leases CLONE_SLOT_BYTES and `run_clones` starts a panel
# only while the estimates of the panels in flight fit inside the lease.
# Scheduling order never changes results: they are merged by index.
CLONE_SLOT_BYTES = 1024**3


def clone_memory_estimate(shape):
    """Upper-bound style peak for one hybrid search of a panel of `shape`."""
    if not shape:
        return CLONE_SLOT_BYTES
    return int(256 * 1024**2 + 320 * 1024**2 * shape[0] * shape[1] / 1e6)


def resolve_workers(requested=0, stage='pairs'):
    if requested < 0:
        raise ValueError('image_workers must be zero (automatic) or positive')
    from .image_resources import ResourceBudget
    cpu = ResourceBudget.resolve().cpus
    count = min(requested or cpu, cpu)
    memory = available_memory()
    if memory is not None:
        # Dense clone fields can consume several GiB per panel. Keep headroom
        # for the coordinator and unrelated jobs instead of saturating swap.
        per_worker = CLONE_SLOT_BYTES if stage == 'clones' else .75 * 1024**3
        count = min(count, max(1, int(memory * .75 / per_worker)))
    return max(1, count)


class PaperProgress:
    def __init__(self, path, requested_workers):
        self.path = Path(path)
        self.started = time.monotonic()
        self.state = {'requested_workers': requested_workers, 'available_cpus': available_cpus(),
                      'stages': {}, 'status': 'running'}
        self.last_write = 0.
        self.save(force=True)

    def save(self, force=False):
        now = time.monotonic()
        if not force and now - self.last_write < 1:
            return
        self.state['elapsed_seconds'] = round(now - self.started, 3)
        self.state['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        from ..atomicio import atomic_write_text
        atomic_write_text(self.path, json.dumps(self.state, indent=2))
        self.last_write = now

    def update(self, stage, completed, total, workers, started, status='running'):
        elapsed = time.monotonic() - started
        self.state['stage'] = stage
        if status == 'failed':
            self.state['status'] = 'failed'
        self.state['stages'][stage] = {
            'completed': completed, 'total': total, 'workers': workers, 'status': status,
            'opencv_threads_per_worker': self.state.get('native_threads', {}).get(stage, [1] * workers),
            'elapsed_seconds': round(elapsed, 3),
            'items_per_second': round(completed / elapsed, 3) if elapsed else None,
            'eta_seconds': round(elapsed * (total - completed) / completed, 1) if completed else None,
        }
        self.save(force=status != 'running' or completed == 0)

    def finish(self):
        self.state['status'] = 'completed'
        self.save(force=True)
        return self.state


def _init_limits(opencv_threads=1):
    # Linux must not leave expensive searches alive after the coordinator dies.
    if sys.platform == 'linux' and multiprocessing.current_process().name != 'MainProcess':
        import ctypes
        import signal
        parent = os.getppid()
        if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), 'cannot install worker parent-death signal')
        if parent == 1 or os.getppid() != parent:
            os.kill(os.getpid(), signal.SIGTERM)
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    import cv2
    cv2.setNumThreads(opencv_threads)
    # BLAS stays serial to avoid nested pools inside a threaded OpenCV call.
    # Spawn may import NumPy before the initializer. Pin already loaded pools too.
    from threadpoolctl import threadpool_limits
    global _native_limits
    _native_limits = threadpool_limits(limits=1)


def _init_clone_limits(allocation, counter):
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    _init_limits(allocation[index % len(allocation)])


def _panel_record(panel):
    return (panel.uid, panel.doc, panel.p, panel.parent_path, panel.perc_reason)


def _restore(record):
    from .image_analysis import _PoolPanel
    uid, doc, data, parent_path, reason = record
    panel = _PoolPanel(uid, doc, data, parent_path)
    panel.perc_reason = reason
    return panel


def _init_pairs(records, mode, uncertain, max_pairs, feature_store):
    _init_limits()
    from .image_analysis import _pair_evaluator
    global _evaluate_pair, _pair_panels, _pixel_store
    _pair_panels = {r[0]: _restore(r) for r in records}
    _pixel_store = feature_store
    _evaluate_pair, close, _ = _pair_evaluator(list(_pair_panels.values()), mode,
                                          uncertain, max_pairs, [], bounded_cache=True,
                                          feature_store=feature_store)
    atexit.register(close)


def feature_path(store, uid, flipped):
    name = hashlib.sha256(uid.encode()).hexdigest() + ('_flip' if flipped else '')
    return Path(store) / (name + '.npz')


def load_features(store, uid, flipped):
    import numpy as np
    with np.load(feature_path(store, uid, flipped), allow_pickle=False) as data:
        return data['points'], data['descriptors'] if data['present'].item() else None


def _prepare_pair_features(task):
    import numpy as np
    from .image_analysis import _pair_evaluator
    record, mode, store = task
    panel = _restore(record)
    _, close, features = _pair_evaluator([panel], mode, False, 1, [])
    try:
        for flipped in (False, True):
            points, descriptors = features(panel, flipped)
            np.savez(feature_path(store, panel.uid, flipped), points=points,
                     descriptors=descriptors if descriptors is not None else np.empty(0),
                     present=np.array(descriptors is not None),
                     sizes=features.metadata.get((panel.uid, flipped), {}).get("sizes", np.empty(0)),
                     original_count=features.metadata.get((panel.uid, flipped), {}).get("original_count", 0))
        # Workers map these immutable arrays instead of each decoding the same
        # multi-megapixel parent PNG for every crop. Files live only for this run.
        for kind, pixels in (('gray', panel.gray()), ('color', panel.color())):
            if pixels is not None:
                np.save(feature_path(store, panel.uid, False).with_suffix('.' + kind + '.npy'), pixels)
    finally:
        close()
    return panel.uid


def _pair_batch(batch):
    import numpy as np
    results = []
    for pair in batch:
        for uid in pair:
            panel = _pair_panels[uid]
            for kind in ('gray', 'color'):
                if not getattr(panel, '_' + kind + '_loaded'):
                    path = feature_path(_pixel_store, uid, False).with_suffix('.' + kind + '.npy')
                    setattr(panel, '_' + kind, np.load(path, mmap_mode='r') if path.exists() else None)
                    setattr(panel, '_' + kind + '_loaded', True)
        result = _evaluate_pair(pair)
        if result is not None:
            results.append(result)
    return results, _take_refusals(_evaluate_pair)


def _take_refusals(evaluate):
    take = getattr(evaluate, "take_refusals", None)
    return take() if take is not None else None


def _chart_mask(valid, shape, boxes):
    """Eligibility with chart sub-panel boxes (row0, col0, row1, col1 in the
    searched pixels) removed. `valid` None means everything was eligible."""
    import numpy as np
    out = np.ones(shape, dtype=bool) if valid is None else np.array(valid, dtype=bool, copy=True)
    for r0, c0, r1, c1 in boxes:
        out[max(0, int(r0)):max(0, int(r1)), max(0, int(c0)):max(0, int(c1))] = False
    return out


def _clone_task(task):
    record, engine, *rest = task
    chart_boxes = rest[0] if rest else ()
    from .copy_move_hybrid import detect_copy_move_hybrid
    from .search_checkpoint import SearchCheckpoint, array_hash
    panel = _restore(record)
    gray = panel.gray()
    if gray is None:
        return None, 'pixels_unavailable'
    try:
        from .prepared_images import eligibility
        valid = eligibility(panel, 'clones').valid()
        if chart_boxes:
            # A whole figure's chart sub-panels are not searched here either:
            # the parent search would otherwise re-find the markers and
            # glyphs that chart-typed panels are withheld for.
            valid = _chart_mask(valid, gray.shape, chart_boxes)
        def calculate(checkpoint=None):
            from .eligibility_audit import capture
            from .copy_move import detect_copy_move
            def detect():
                if engine == 'legacy':
                    return detect_copy_move(gray) if valid is None else detect_copy_move(gray, valid=valid)
                return detect_copy_move_hybrid(gray, checkpoint=checkpoint,
                    **({"proposal_profile": {"hybrid_core": "core", "hybrid_fast": "fast"}[engine]}
                       if engine in ("hybrid_core", "hybrid_fast") else {}), **({'valid':valid} if valid is not None else {}))
            if valid is None:
                return detect()
            with capture(gray.shape) as entries:
                result = detect()
            result['eligibility_audit'] = list(entries.values())
            return result
        if engine == 'legacy':
            return calculate(), None
        checkpoint = SearchCheckpoint('within-clones')
        try:
            identity = {'pixels': array_hash(gray), 'dense': True, 'engine': engine}
            if valid is not None:
                identity['text_mask'] = array_hash(valid)
            result = checkpoint.evaluate(identity,
                                         lambda: calculate(checkpoint),
                                         reusable=lambda value: value.get('complete', False))
        finally:
            checkpoint.close()
        from .image_analysis import active_experiments
        from . import clone_gate
        experiments = set(active_experiments())
        if {clone_gate.EXPERIMENT, clone_gate.EXPERIMENT + '_annotate'} & experiments:
            # After the checkpoint: the raw search stays reusable whatever the
            # gate decides. Measured here, in the worker, on the searched pixels.
            # Both experiments measure by the same cascade: uniqueness only
            # where the cheaper rules passed (full measurement of every hit
            # took hours on one paper's 137k hits; the calibration script
            # measures dataset hits in full itself).
            result['clone_gate'] = clone_gate.apply(gray, result.get('hits') or [],
                                                    panel_type=panel.p.get('panel_type'))
        return result, None
    except Exception as exc:
        return None, f'{type(exc).__name__}: {exc}'


def _clone_to_disk(task):
    """Return a tiny IPC payload; raw matches can be hundreds of megabytes."""
    clone_task, destination = task
    result = _clone_task(clone_task)
    payload, error = result
    if payload is not None and isinstance(payload.get("coverage"), dict):
        # JSON checkpoints expand the same immutable coverage once per hit.
        # Restore sharing only after equality verification; values stay exact.
        coverage = payload["coverage"]
        for hit in payload.get("hits", []):
            if hit.get("search_coverage") == coverage:
                hit["search_coverage"] = coverage
    path = Path(destination)
    with path.open('wb') as stream:
        pickle.dump(result, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return str(path)


def _map_tasks(tasks, function, *, workers, initializer, initargs, stage, progress, weights, executor=None,
               memory=None, memory_budget=None):
    """Bound pending work, report real completions, preserve scientific order.

    With `memory` (bytes per task) a task is submitted only while the queued
    and running estimates fit `memory_budget`; one task always runs, so an
    oversize panel is admitted alone rather than refused. Submission stays in
    task order.
    """
    from tqdm import tqdm
    started = time.monotonic()
    total = sum(weights)
    completed = 0
    workers = min(workers, max(1, len(tasks)))
    if progress:
        progress.update(stage, 0, total, workers, started)
    bar = tqdm(total=total, desc=f'image {stage} [{workers} workers]', file=sys.stderr,
               unit='pairs' if stage == 'pairs' else 'panels', mininterval=2,
               disable=False, dynamic_ncols=True)
    results = {}
    owns_executor = executor is None
    try:
        if workers == 1 and executor is None:
            if initializer:
                initializer(*initargs)
            for index, task in enumerate(tasks):
                results[index] = function(task)
                completed += weights[index]
                bar.update(weights[index])
                if progress:
                    progress.update(stage, completed, total, workers, started)
        else:
            if executor is None:
                executor = ProcessPoolExecutor(max_workers=workers,
                                          mp_context=multiprocessing.get_context('spawn'),
                                          initializer=initializer, initargs=initargs)
            pending = {}
            cursor = 0
            reserved = 0
            while cursor < len(tasks) or pending:
                while cursor < len(tasks) and len(pending) < 2 * workers:
                    need = memory[cursor] if memory is not None else 0
                    if memory is not None and pending and reserved + need > memory_budget:
                        break
                    pending[executor.submit(function, tasks[cursor])] = cursor
                    reserved += need
                    cursor += 1
                done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    index = pending.pop(future)
                    if memory is not None:
                        reserved -= memory[index]
                    results[index] = future.result()
                    completed += weights[index]
                    bar.update(weights[index])
                if progress:
                    progress.update(stage, completed, total, workers, started)
        if progress:
            progress.update(stage, completed, total, workers, started, 'completed')
        return [results[i] for i in range(len(tasks))]
    except BaseException:
        if progress:
            progress.update(stage, completed, total, workers, started, 'failed')
        # Cancel running workers too: shutdown(cancel_futures=True) alone waits
        # for active dense searches and makes Ctrl-C appear to be ignored.
        if executor:
            for process in list((executor._processes or {}).values()):
                process.terminate()
        raise
    finally:
        if executor and owns_executor:
            executor.shutdown(wait=True, cancel_futures=True)
        bar.close()


@scheduled(768 * 1024**2)
def run_pairs(candidates, pairs, mode, uncertain, max_pairs, *, workers, progress, caveats,
              refusals: dict | None = None):
    """Every pair through one comparator; groups in pair order. `refusals`,
    when given, receives the merged `image_analysis.new_refusal_tally` of
    every worker, so a run can say which gate stopped which pairs."""
    from .image_analysis import _pair_evaluator, merge_refusal_tally
    batch_size = min(32, max(1, len(pairs) // max(1, workers * 4)))
    if workers == 1:
        evaluate, close, _ = _pair_evaluator(candidates, mode, uncertain, max_pairs, caveats)
        try:
            def batch(items):
                return ([r for pair in items if (r := evaluate(pair)) is not None],
                        _take_refusals(evaluate))
            batches = [pairs[i:i+batch_size] for i in range(0, len(pairs), batch_size)]
            rows = _map_tasks(batches, batch, workers=1, initializer=None, initargs=(),
                              stage='pairs', progress=progress, weights=[len(b) for b in batches])
        finally:
            close()
    else:
        # Instantiate once in parent to validate mode/engine and retain caveats.
        _, close, _ = _pair_evaluator([], mode, uncertain, max_pairs, caveats)
        close()
        batches = [pairs[i:i+batch_size] for i in range(0, len(pairs), batch_size)]
        records = [_panel_record(p) for p in candidates]
        with tempfile.TemporaryDirectory(prefix='image-pair-features-') as feature_store:
            with ProcessPoolExecutor(max_workers=min(workers, max(1, len(batches))),
                                     mp_context=multiprocessing.get_context('spawn'),
                                     initializer=_init_pairs,
                                     initargs=(records, mode, uncertain, max_pairs, feature_store)) as executor:
                _map_tasks([(record, mode, feature_store) for record in records], _prepare_pair_features,
                           workers=workers, initializer=None, initargs=(), executor=executor,
                           stage='features', progress=progress, weights=[1] * len(records))
                rows = _map_tasks(batches, _pair_batch, workers=workers, initializer=None,
                                  initargs=(), executor=executor,
                                  stage='pairs', progress=progress, weights=[len(b) for b in batches])
    if refusals is not None:
        for _, part in rows:
            merge_refusal_tally(refusals, part)
    return [group for groups, _ in rows for group in groups]


@scheduled(CLONE_SLOT_BYTES)
def run_clones(pool, *, workers, progress, engine="hybrid", chart_boxes=None):
    # Keep original first-occurrence order, which defines retained candidate IDs.
    unique = {}
    for p in pool:
        unique.setdefault(p.uid, p)
    panels = list(unique.values())
    from .search_checkpoint import array_hash
    unique_pixels = {}
    representatives = []
    estimates = []
    assignments = []
    for panel in panels:
        gray = panel.gray()
        ref = panel.p.get('text_regions') or {}
        key = ((array_hash(gray), ref.get('sha256'), tuple((chart_boxes or {}).get(panel.uid, ())))
               if gray is not None else ('missing', panel.uid))
        if key not in unique_pixels:
            unique_pixels[key] = len(representatives)
            representatives.append(panel)
            estimates.append(clone_memory_estimate(None if gray is None else gray.shape))
        assignments.append(unique_pixels[key])
        # Hashing must not keep every decoded full-resolution figure resident.
        panel._gray = panel._color = None
        panel._gray_loaded = panel._color_loaded = False
    workers = min(workers, max(1, len(representatives)))
    cpu_budget = workers
    cpu_budget = min(cpu_budget or available_cpus(), available_cpus())
    native_threads = [max(1, cpu_budget // workers + (i < cpu_budget % workers))
                      for i in range(workers)]
    if progress:
        progress.state.setdefault('native_threads', {})['clones'] = native_threads
        progress.save(force=True)
    memory_budget = workers * CLONE_SLOT_BYTES
    print(f'image clones: {workers} processes, OpenCV thread allocation {native_threads} '
          f'(CPU budget {cpu_budget}; BLAS threads 1; memory admission '
          f'{memory_budget / 1024**3:.0f} GiB by panel size)', file=sys.stderr, flush=True)
    counter = multiprocessing.get_context('spawn').Value('i', 0)
    # Private, locally generated pickle files; never load external artifacts here.
    # Keep the spool beside the run so a large paper does not fill system /tmp.
    spool_parent = progress.path.parent if progress else None
    with tempfile.TemporaryDirectory(prefix='clone-results-', dir=spool_parent) as spool:
        tasks = [((_panel_record(p), engine, tuple((chart_boxes or {}).get(p.uid, ()))),
                  str(Path(spool) / f'{i}.pickle'))
                 for i, p in enumerate(representatives)]
        paths = _map_tasks(tasks, _clone_to_disk,
                          workers=workers, initializer=_init_clone_limits, initargs=(native_threads, counter),
                          stage='clones', progress=progress, weights=[1] * len(representatives),
                          memory=estimates, memory_budget=memory_budget)
        if progress:
            progress.state['stages']['clones']['input_panel_records'] = len(panels)
            progress.state['stages']['clones']['unique_pixel_searches'] = len(representatives)
            progress.save(force=True)
        started = time.monotonic()
        from tqdm import tqdm
        for completed, (panel, index) in enumerate(tqdm(zip(panels, assignments), total=len(panels),
                desc='image clone merge', file=sys.stderr, mininterval=2), 1):
            # Reload each occurrence so downstream annotations cannot leak into
            # another occurrence. Only one raw result is resident in this process.
            with open(paths[index], 'rb') as stream:
                result, error = pickle.load(stream)
            from .prepared_images import retain_sampling_usage
            audit_error = error
            if result and result.get('complete') is False:
                audit_error = result.get('reason') or 'incomplete clone search'
            retain_sampling_usage(panel, 'clones', (result or {}).get('eligibility_audit', []), error=audit_error)
            try:
                yield panel, result, error
            finally:
                panel._gray = panel._color = None
                panel._gray_loaded = panel._color_loaded = False
                del result
            if progress:
                progress.update('clone_merge', completed, len(panels), 1, started,
                                'completed' if completed == len(panels) else 'running')
