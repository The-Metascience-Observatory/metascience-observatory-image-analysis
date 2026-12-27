"""Compact records of actual sampling populations, independent of findings.

Call sites record the grid they really used after footprint expansion. These
are eligible sample centers, not artificially edited images or FP estimates.
Only grids in the analysis image's orientation are accepted here; paired/warped
verification must supply its own explicit frame rather than guessing a mapping.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

_active = ContextVar('image_eligibility_audit', default=None)


@contextmanager
def capture(shape):
    state = {'shape': tuple(shape), 'frame':(0,0,shape[1],shape[0]), 'entries': {}}
    token = _active.set(state)
    try:
        yield state['entries']
    finally:
        _active.reset(token)


@contextmanager
def crop_frame(box):
    """Record grids from an analysis-image crop without pretending it is full-frame."""
    state = _active.get()
    if state is None:
        yield
        return
    r0,c0,r1,c1 = box
    token = _active.set(dict(state, frame=(c0,r0,c1-c0,r1-r0)))
    try:
        yield
    finally:
        _active.reset(token)


def grid(name, valid, footprint):
    """Record once per distinct grid, including scale and exact excluded raster."""
    state = _active.get()
    if state is None or valid is None:
        return valid
    from .search_checkpoint import array_hash
    from .text_regions import encode_mask
    valid = np.asarray(valid, bool)
    h,w = valid.shape
    excluded = ~valid
    sha = array_hash(excluded)
    key = (name, sha, str(footprint), state['frame'])
    if key not in state['entries']:
        source_h,source_w = state['shape']
        x0,y0,frame_w,frame_h = state['frame']
        state['entries'][key] = dict(
            sample_type='grid_centers', stage=name, footprint=footprint,
            coordinates='pixel_edges',
            size=[w,h], analysis_size=[source_w,source_h],
            to_analysis=[[frame_w/w,0,x0],[0,frame_h/h,y0]],
            mask_bits=encode_mask(excluded), mask_sha256=sha,
            mask_fraction=float(excluded.mean()),
            total_samples=int(valid.size), remaining_samples=int(valid.sum()),
            excluded_samples=int(excluded.sum()))
    return valid


def features(name, keys, keep, shape, *, reflected=False):
    state = _active.get()
    if state is None:
        return
    selected = set(keep)
    h,w = shape
    footprints = [[float(w-1-k.pt[0] if reflected else k.pt[0]),
                   float(k.pt[1]),float(np.ceil(3*k.size))]
                  for i,k in enumerate(keys) if i not in selected]
    state['entries'][(name,reflected)] = dict(
        sample_type='keypoints', stage=name, reflected=reflected,
        footprint='square radius ceil(3 * keypoint.size)',
        size=[w,h], analysis_size=[w,h], to_analysis=[[1,0,0],[0,1,0]],
        total_features=len(keys), remaining_features=len(keep),
        excluded_features=len(footprints), excluded_feature_footprints=footprints)


def snapshot():
    state = _active.get()
    return list(state['entries'].values()) if state is not None else []


def restore(entries):
    state = _active.get()
    if state is not None:
        for i,entry in enumerate(entries):
            state['entries'][('restored',i)] = entry
