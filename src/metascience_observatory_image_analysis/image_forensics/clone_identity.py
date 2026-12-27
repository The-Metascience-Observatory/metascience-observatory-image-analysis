"""Merge geometrically equivalent clone observations through proven ancestry.

Different documents and unrelated renditions are never joined by figure number.
The representative keeps its own pixel geometry; every alternate observation
keeps its own placements and transform for inspection and later projection.
"""
from __future__ import annotations

import numpy as np


def _root_geometry(panel, lookup):
    transform = np.eye(3)
    seen = set()
    while panel.uid not in seen:
        seen.add(panel.uid)
        record = panel.p
        ps = record.get('pixel_source') or {}
        sx, sy = float(ps.get('scale_x') or 1), float(ps.get('scale_y') or 1)
        if min(sx, sy) <= 0:
            return None
        step = np.diag([1/sx, 1/sy, 1.])
        box, parent_id = record.get('crop_box'), record.get('parent_panel_id')
        if not box or not parent_id:
            return (panel.doc, panel.uid), step @ transform
        step[0,2], step[1,2] = round(box[1]*sx)/sx, round(box[0]*sy)/sy
        parent = lookup.get((panel.doc, parent_id))
        if parent is None:
            return None
        transform = step @ transform
        # Parent pixel_source is already undone by this crop's scale. The
        # next iteration must operate in its native stream coordinates.
        if parent.p.get('pixel_source') and not parent.p.get('parent_panel_id'):
            return (parent.doc, parent.uid), transform
        panel = parent
    return None


def _aliases(graph):
    """Map mutually unique, fully registered parents to one coordinate frame.

    Labels never create an edge. The existing source-identity instrument proves
    full-figure agreement and rejects competing parents before this is called.
    """
    if not graph:
        return {}
    edges, maps = {}, {}
    for (a, b), registration in graph['edges'].items():
        matrix = np.vstack([registration['affine'], [0., 0., 1.]])
        edges.setdefault(a, []).append((b, np.linalg.inv(matrix)))
        edges.setdefault(b, []).append((a, matrix))
    for root in sorted(edges, key=lambda uid: (graph['by_uid'][uid].get('doc_role') != 'main', uid)):
        if root in maps:
            continue
        pending = [(root, np.eye(3))]
        component = {}
        inconsistent = False
        while pending:
            uid, to_root = pending.pop()
            if uid in component:
                if not np.allclose(component[uid], to_root, atol=.1, rtol=.001):
                    inconsistent = True
                continue
            component[uid] = to_root
            pending.extend((other, to_root @ other_to_current)
                           for other, other_to_current in edges.get(uid, []))
        for uid, transform in component.items():
            maps[uid] = None if inconsistent else (root, transform)
    return {uid: value for uid, value in maps.items() if value is not None}


def deduplicate(groups, pool, *, alias_graph=None):
    from .copy_move_hybrid import _Discoveries
    by_uid = {p.uid:p for p in pool}
    lookup = {(p.doc,p.p.get('panel_id')):p for p in pool}
    aliases = _aliases(alias_graph)
    retained, roots, frames = [], {}, {}
    for group in groups:
        uid = group['panels'][0]
        panel = by_uid.get(uid)
        if uid not in frames:
            frames[uid] = _root_geometry(panel, lookup) if panel else None
        geometry = frames[uid]
        if geometry is None:
            retained.append(group)
            continue
        root, to_root = geometry
        alias = aliases.get(root[1])
        if alias:
            root = ('verified_rendition', alias[0])
            to_root = alias[1] @ to_root
        stats = group['match_stats']
        affine = to_root @ np.vstack([stats['affine'],[0,0,1]]) @ np.linalg.inv(to_root)
        regions = []
        for region in stats['regions']:
            points = np.asarray(region['polygon']) @ to_root[:2,:2].T + to_root[:2,2]
            lo, hi = points.min(0), points.max(0)
            regions.append({'bbox': [*lo,*hi], 'polygon': points.tolist()})
        if root not in roots:
            roots[root] = _Discoveries()
        equivalent = roots[root].equivalent(affine[:2], regions)
        observation = {'panel': uid, 'regions': stats['regions'], 'affine': stats['affine'],
                       'placements': group['placements'].get(uid,[]),
                       'pixel_source': panel.p.get('pixel_source'), 'engines': stats['engines']}
        observations = stats.get('equivalent_observations') or [observation]
        if equivalent is not None:
            equivalent['group']['match_stats']['equivalent_observations'].extend(observations)
        else:
            stats['equivalent_observations'] = observations
            roots[root].append({'affine':affine[:2].tolist(),'regions':regions,'group':group})
            retained.append(group)
    return retained
