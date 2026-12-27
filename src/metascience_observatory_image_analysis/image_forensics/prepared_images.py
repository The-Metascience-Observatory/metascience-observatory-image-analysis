"""Prepare localization before detection; retain a panel audit independent of hits."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import uuid
from concurrent.futures import wait, FIRST_COMPLETED
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..atomicio import atomic_write_text
from .text_regions import PreparedImage, TextRegionStore, Eligibility, policy, signature, rollout_status


@contextmanager
def pixel_admission(panel):
    """Reserve decode/snapshot memory from source headers before allocating pixels."""
    from PIL import Image
    from .image_resources import stage_slots
    paths = [(panel.p.get('pixel_source') or {}).get('path'),
             panel.p.get('image_path'), panel.parent_path]
    sizes = []
    for path in dict.fromkeys(p for p in paths if p):
        try:
            with Image.open(path) as image:
                sizes.append(image.width*image.height)
        except (OSError, ValueError):
            continue
    if not sizes:
        raise ValueError('analysis_source_dimensions_unavailable')
    # Color + gray + immutable copy + encoding/spool temporaries. Parent sizes
    # matter for crops because OpenCV decodes the parent before slicing it.
    with stage_slots(1, max(64*1024**2, max(sizes)*16)):
        yield


def load_record(panel):
    ref = panel.p.get('text_regions') if hasattr(panel, 'p') else panel.get('text_regions')
    if not ref:
        return None
    path = Path(ref['path'])
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != ref['sha256']:
        raise ValueError('Retained text localization changed')
    return json.loads(content)


def eligibility(panel, consumer):
    try:
        record = load_record(panel)
    except (OSError, ValueError, KeyError) as exc:
        record = dict(status='unavailable', reason=str(exc))
    return Eligibility(record, consumer)


def eligible_panels(panels, consumer, coverage):
    kept, incomplete = [], []
    for panel in panels:
        e = eligibility(panel, consumer)
        if e.mode == 'enforce' and e.reason:
            incomplete.append(dict(uid=panel.uid, **e.ledger()))
        else:
            kept.append(panel)
    coverage[consumer] = dict(policy=policy(consumer), eligible=len(kept),
                              total=len(panels), incomplete=incomplete,
                              status='incomplete' if incomplete else 'completed')
    return kept


def perceptual_support(a, b):
    """A global hash is only a proposal; verify eligible whole-frame pixels."""
    from .sample_validity import resize_valid, neighborhood
    import cv2
    ea, eb = eligibility(a, 'perceptual'), eligibility(b, 'perceptual')
    if ea.mode != 'enforce':
        return dict(status='diagnostic', accepted=True)
    if ea.reason or eb.reason:
        return dict(status='incomplete', accepted=False, reason=ea.reason or eb.reason)
    ga, gb = a.gray(), b.gray()
    if ga is None or gb is None:
        return dict(status='incomplete', accepted=False, reason='pixels_unavailable')
    shape = (min(ga.shape[0],gb.shape[0]),min(ga.shape[1],gb.shape[1]))
    x = cv2.resize(ga, shape[::-1], interpolation=cv2.INTER_AREA)
    y = cv2.resize(gb, shape[::-1], interpolation=cv2.INTER_AREA)
    valid = neighborhood(resize_valid(ea.valid(), shape) & resize_valid(eb.valid(), shape), 1)
    count = int(valid.sum())
    insufficient = count < 2000 or x[valid].std() < 2 or y[valid].std() < 2
    retain_pair_grid(a, b, 'perceptual', valid, 'paired_nontext_verification',
                     dict(radius=1, units='comparison-grid pixels'),
                     error='insufficient_nontext_support' if insufficient else None)
    if insufficient:
        return dict(status='incomplete', accepted=False, reason='insufficient_nontext_support', valid_pixels=count)
    correlation = float(np.corrcoef(x[valid],y[valid])[0,1])
    return dict(status='measured', accepted=correlation>=.95, correlation=correlation,
                threshold=.95, valid_pixels=count)


def prepare(panels, out_root, progress=None):
    """Bounded preparation, deduplicated by actual pixels; no pair-level OCR."""
    from .image_resources import execution_resources
    mode = policy('transformed')
    if mode == 'off':
        for panel in panels:
            for name in ('_prepared_pixels', 'text_regions', 'text_analysis_image'):
                panel.p.pop(name, None)
            panel._gray = panel._color = None
            panel._gray_loaded = panel._color_loaded = False
        previous_index = Path(out_root)/'text_regions/index.json'
        if previous_index.exists():
            # A new off-mode run must not archive a previous run's active mask
            # index. Sealed content-addressed artifacts remain untouched.
            atomic_write_text(previous_index, json.dumps(dict(schema_version=1,
                              policy='off', status='disabled', panels=[])))
        return dict(status='disabled', policy=mode, panels=0)
    destination = Path(out_root)/'text_regions'
    destination.mkdir(parents=True, exist_ok=True)
    (destination/'media').mkdir(exist_ok=True)
    started = time.monotonic()
    audit_generation = uuid.uuid4().hex
    rows, unique, seen, preparation_times = [], {}, set(), {}
    requested = [p for p in panels if not (p.uid in seen or seen.add(p.uid))]
    counters = dict(measured=0, unavailable=0, excessive=0, cache_hits=0, unique_images=0)
    engine = signature()
    cache = TextRegionStore(engine_signature=engine)
    with execution_resources() as coordinator, tempfile.TemporaryDirectory(prefix='image-text-') as spool:
        resources = coordinator.describe()
        def finish(panel, record, timing):
            try:
                ref = TextRegionStore.retain(record, destination)
            except ValueError as exc:
                record = dict(key=record['key'], status='unavailable',
                              reason=str(exc), provenance=engine, size=record.get('size'),
                              pixel_sha256=record.get('pixel_sha256'))
                ref = TextRegionStore.retain(record, destination)
            panel.p['text_regions'] = dict(ref, path=str(destination/ref['file']),
                                          audit_generation=audit_generation,
                                          status=record['status'], size=record.get('size'),
                                          mask_fraction=record.get('mask_fraction'))
            rows.append(dict(uid=panel.uid, image_path=panel.p.get('image_path'),
                             parent_path=panel.parent_path, crop_box=panel.p.get('crop_box'),
                             pixel_source=panel.p.get('pixel_source'), localization=ref,
                             status=record['status'], timing={**preparation_times.get(panel.uid, {}), **timing},
                             coordinates=coordinate_mapping(panel, record),
                             analysis_image=panel.p.get('text_analysis_image')))
            counters['measured' if record['status']=='measured' else 'unavailable'] += 1
            counters['excessive'] += record.get('mask_fraction', 0) > .25
            if progress:
                progress.update('text_localization', len(rows), len(requested), resources['ocr_workers'], started)
            panel._gray = panel._color = None
            panel._gray_loaded = panel._color_loaded = False
        from .image_resources import localization_executor
        with localization_executor(coordinator, resources['ocr_workers']) as executor:
            pending, future_to_key, verified, cursor = {}, {}, set(), 0
            while cursor < len(requested) or pending:
                while cursor < len(requested) and len(pending) < resources['ocr_workers']:
                    panel = requested[cursor]; cursor += 1
                    prepared = gray = bgr = None
                    try:
                        with pixel_admission(panel):
                            # A new preparation always resolves the current source;
                            # consumers subsequently use the immutable run snapshot.
                            panel.p.pop('_prepared_pixels', None)
                            panel._gray = panel._color = None
                            panel._gray_loaded = panel._color_loaded = False
                            decode_started = time.monotonic()
                            gray = panel.gray()
                            bgr = panel.color()
                            decoded = time.monotonic()
                            preparation_times[panel.uid] = dict(decode_seconds=decoded-decode_started)
                            if bgr is None or gray is None or bgr.shape[:2] != gray.shape:
                                raise ValueError('analysis_color_pixels_unavailable_or_mismatched')
                            prepared = PreparedImage.from_bgr(bgr)
                            key = prepared.pixel_sha256
                            import cv2
                            media = destination/'media'/(key+'.png')
                            if not media.exists():
                                from ..atomicio import _unique_tmp
                                ok, encoded = cv2.imencode('.png', prepared.pixels)
                                if not ok: raise ValueError('analysis_image_encoding_failed')
                                temporary = _unique_tmp(media)
                                temporary.write_bytes(encoded.tobytes())
                                temporary.replace(media)
                                verified.add(media)
                            elif media not in verified:
                                if PreparedImage.from_bgr(cv2.imread(str(media))).pixel_sha256 != key:
                                    raise ValueError('Immutable analysis color snapshot changed')
                                verified.add(media)
                            panel.p['text_analysis_image'] = str(media)
                            from .search_checkpoint import array_hash
                            gray_sha = array_hash(gray)
                            gray_path = destination/'media'/(gray_sha+'-gray.npy')
                            if not gray_path.exists():
                                from ..atomicio import _unique_tmp
                                temporary = _unique_tmp(gray_path)
                                with temporary.open('wb') as stream:
                                    np.save(stream, gray, allow_pickle=False)
                                temporary.replace(gray_path)
                                verified.add(gray_path)
                            elif gray_path not in verified:
                                if array_hash(np.load(gray_path, mmap_mode='r', allow_pickle=False)) != gray_sha:
                                    raise ValueError('Immutable analysis gray snapshot changed')
                                verified.add(gray_path)
                            panel.p['_prepared_pixels'] = dict(color=str(media), gray=str(gray_path))
                            preparation_times[panel.uid]['snapshot_seconds'] = time.monotonic()-decoded
                            if key in unique:
                                value = unique[key]
                                if isinstance(value, tuple):
                                    finish(panel, *value)
                                else:
                                    pending[value].append(panel)
                                continue
                            counters['unique_images'] += 1
                            lookup_started = time.monotonic()
                            cached = cache.lookup(key)
                            if cached is not None:
                                timing = dict(cache_hit=True, cache_lookup_seconds=time.monotonic()-lookup_started,
                                              localization_seconds=0.)
                                counters['cache_hits'] += 1
                                unique[key] = (cached, timing)
                                finish(panel, cached, timing)
                                continue
                            path = Path(spool)/(key+'.npy')
                            np.save(path, prepared.pixels, allow_pickle=False)
                            future = executor.submit(coordinator.localize, str(path), os.getpid())
                            pending[future] = [panel]
                            future_to_key[future] = key
                            unique[key] = future
                    except Exception as exc:
                        record = dict(key=hashlib.sha256(panel.uid.encode()).hexdigest(),
                                      status='unavailable', reason=f'{type(exc).__name__}: {exc}', provenance=engine)
                        finish(panel, record, {})
                    finally:
                        prepared = gray = bgr = None
                        panel._gray = panel._color = None
                        panel._gray_loaded = panel._color_loaded = False
                if pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        occurrences = pending.pop(future)
                        key = future_to_key.pop(future)
                        try:
                            record, timing = future.result()
                        except Exception as exc:
                            record, timing = dict(key=key, pixel_sha256=key, status='unavailable',
                                                  reason=f'{type(exc).__name__}: {exc}', provenance=engine), {}
                        counters['cache_hits'] += bool(timing.get('cache_hit'))
                        unique[key] = (record, timing)
                        for panel in occurrences:
                            finish(panel, record, timing)
        resources = coordinator.describe()
    order = {panel.uid: i for i, panel in enumerate(requested)}
    rows.sort(key=lambda row: order[row['uid']])
    result = dict(schema_version=1, policy=mode, rollout=rollout_status(), provenance=engine, panels=rows,
                  audit_generation=audit_generation,
                  counts=counters, resources=resources, seconds=time.monotonic()-started,
                  status='incomplete' if counters['unavailable'] or counters['excessive'] else 'completed')
    atomic_write_text(destination/'index.json', json.dumps(result, allow_nan=False))
    if progress:
        progress.update('text_localization', len(rows), len(requested), resources['ocr_workers'], started, 'completed')
    return {k: v for k, v in result.items() if k != 'panels'} | {'index': str(destination/'index.json')}


def retain_feature_usage(panel, consumer, exclusion, keys_before, keys_after, *, flipped=False, chrome=False):
    """Compact per-feature-set audit; counts refer to features, never false positives."""
    ref = panel.p.get('text_regions') or {}
    if not ref.get('path'):
        return
    kept = {id(k) for k in keys_after}
    w = (exclusion.record or {}).get('size', [0,0])[0]
    excluded = [[float(w-1-k.pt[0] if flipped else k.pt[0]), float(k.pt[1]), float(np.ceil(3*k.size))]
                for k in keys_before if id(k) not in kept]
    ledger = exclusion.ledger()
    ledger.update(uid=panel.uid, sample_type='keypoints', total_features=len(keys_before),
                  audit_generation=ref.get('audit_generation'),
                  excluded_features=len(excluded), remaining_features=len(keys_after),
                  footprint='square radius ceil(3 * keypoint.size)', reflected=flipped,
                  chrome_mask_applied=chrome, excluded_feature_footprints=excluded)
    if ledger['applied'] and len(keys_before)>=15 and len(keys_after)<15:
        ledger.update(status='incomplete', reason='insufficient_nontext_features')
    directory = Path(ref['path']).parent
    key = hashlib.sha256(json.dumps([panel.uid,consumer,flipped,chrome]).encode()).hexdigest()
    atomic_write_text(directory/f'usage_{key}.json', json.dumps(ledger, allow_nan=False))


def finalize_audit(out_root, coverage):
    """Link actual consumer ledgers into the run's immutable panel audit."""
    directory = Path(out_root)/'text_regions'
    path = directory/'index.json'
    if not path.is_file():
        return
    index = json.loads(path.read_text())
    rows = {row['uid']: row for row in index['panels']}
    for row in rows.values():
        row['consumers'] = []
    for file in sorted(directory.glob('usage_*.json')):
        data = file.read_bytes()
        ledger = json.loads(data)
        row = rows.get(ledger['uid'])
        if row is None:
            continue
        if (ledger.get('localization_key') != (row.get('localization') or {}).get('key')
                or ledger.get('policy') != policy(ledger['consumer'])
                or ledger.get('audit_generation') != index.get('audit_generation')):
            continue
        # Dense geometry remains in its separately fetched artifact.
        summary = {k:v for k,v in ledger.items() if k not in ('excluded_feature_footprints','mask_bits')}
        summary['artifact'] = dict(file=file.name, sha256=hashlib.sha256(data).hexdigest())
        row.setdefault('consumers', []).append(summary)
        if ledger['applied'] and ledger['status']=='incomplete':
            entry = coverage.setdefault(ledger['consumer'],dict(incomplete=[]))
            entry['status'] = 'incomplete'
            if not any(r['uid']==ledger['uid'] for r in entry['incomplete']):
                entry['incomplete'].append(summary)
    atomic_write_text(path, json.dumps(index, allow_nan=False))


def retain_sampling_usage(panel, consumer, entries, *, error=None):
    """Persist actual grid/feature populations, including cache-restored records."""
    ref = panel.p.get('text_regions') or {}
    if not ref.get('path'):
        return
    exclusion = eligibility(panel, consumer)
    base = dict(exclusion.ledger(), uid=panel.uid, audit_generation=ref.get('audit_generation'))
    if error:
        base.update(status='incomplete', reason=error)
    entries = entries or [dict(sample_type='not_recorded', stage='input_eligibility',
                               reason=base.get('reason') or 'No effective sampling ledger recorded')]
    for entry in entries:
        ledger = dict(base, **entry)
        content = json.dumps(ledger, sort_keys=True, allow_nan=False)
        sha = hashlib.sha256(content.encode()).hexdigest()
        destination = Path(ref['path']).parent/f'usage_{sha}.json'
        if not destination.exists():
            atomic_write_text(destination, content)


def retain_pair_grid(a, b, consumer, valid, stage, footprint, *, error=None):
    from .eligibility_audit import capture, grid
    for panel, other in ((a,b),(b,a)):
        if not hasattr(panel, 'uid'):
            continue
        shape = panel.gray().shape
        with capture(shape) as entries:
            grid(stage, valid, footprint)
        for entry in entries.values():
            entry.update(paired_with=other.uid, population='joint valid comparison samples')
        retain_sampling_usage(panel, consumer, list(entries.values()), error=error)


def coordinate_mapping(panel, localization):
    size = localization.get('size')
    if not size:
        return dict(status='unavailable', reason='analysis_dimensions_unavailable')
    w, h = size
    if w <= 0 or h <= 0:
        return dict(status='unavailable', reason='invalid_analysis_dimensions')
    crop = panel.p.get('crop_box')
    if crop:
        r0, c0, r1, c1 = map(float, crop)
        sx, sy = (c1-c0)/w, (r1-r0)/h
    else:
        r0 = c0 = 0.
        source = panel.p.get('pixel_source') or {}
        sx, sy = 1./float(source.get('scale_x') or 1.), 1./float(source.get('scale_y') or 1.)
    if not np.isfinite([sx,sy,r0,c0]).all() or sx <= 0 or sy <= 0:
        return dict(status='unavailable', reason='invalid_source_coordinate_mapping')
    return dict(status='measured', analysis_size=[w,h], crop_order='row0,column0,row1,column1',
                analysis_to_source=[[sx,0.,c0],[0.,sy,r0]],
                source_to_analysis=[[1./sx,0.,-c0/sx],[0.,1./sy,-r0/sy]],
                source=panel.parent_path or panel.p.get('image_path'),
                composite_members=panel.p.get('member_panel_ids'))


def retain_aligned_usage(a, b, consumer, valid, affine=None, *, flip=False, stage, error=None):
    """Retain joint comparison samples with explicit mappings to both originals."""
    from .eligibility_audit import capture, grid
    h,w = valid.shape
    if affine is None:
        ah,aw = a.gray().shape
        to_a = np.array([[aw/w,0,0],[0,ah/h,0],[0,0,1]],float)
    else:
        # OpenCV fits pixel centers; overlays describe pixel edges.
        center = np.array([[1,0,.5],[0,1,.5],[0,0,1]],float)
        matrix = np.vstack([np.asarray(affine,float),[0,0,1]])
        to_a = center @ np.linalg.inv(matrix) @ np.linalg.inv(center)
    to_b = np.array([[-1,0,w],[0,1,0],[0,0,1]],float) if flip else np.eye(3)
    with capture(valid.shape) as records:
        grid(stage, valid, 'joint eligibility after resampling and filter footprint')
    for panel,other,mapping in ((a,b,to_a),(b,a,to_b)):
        if not hasattr(panel,'uid'):
            continue
        ph,pw = panel.gray().shape
        entries = [dict(entry, analysis_size=[pw,ph], to_analysis=mapping[:2].tolist(),
                        paired_with=other.uid, population='joint aligned comparison samples')
                   for entry in records.values()]
        retain_sampling_usage(panel,consumer,entries,error=error)
