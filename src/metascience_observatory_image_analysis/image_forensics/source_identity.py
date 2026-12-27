"""Reconcile alternate downloads of one published figure, not scientific reuse.

The coordinate proof is deliberately independent of model verdicts. A matching
patch alone cannot establish an alias: the full parent figures must register,
then the candidate's transform must agree with that registration after crop
origins are restored. Original panel IDs and finding positions never change.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np

REVISION = 3

_MIN_PARENT_INLIERS = 80
_MIN_PARENT_INLIER_RATIO = .70
_MIN_PARENT_AXIS_SUPPORT = .60
_MIN_PARENT_MATCHED_FRAC = .80
_MIN_PARENT_COVERAGE = .90
_MIN_PARENT_GRAIN = .80
_PARENT_BORDER_EROSION = .02
_MIN_CONTENT_TILES = 8
_MIN_GOOD_TILE_FRACTION = .75
_MIN_TILE_R = .90
_MIN_MEDIAN_TILE_R = .95
# Above this resolution ratio, grain and tile content are compared at the
# coarser rendition's sampling (see register_parents).
_RESAMPLE_ABOVE = 1.25


def _asset_key(name: str) -> str:
    name = Path(name).stem.lower()
    # Taylor & Francis print/online-colour variants are alternate figure assets.
    return re.sub(r'_(?:pb|oc)$', '', name)


def figure_assets(paper_dir: Path) -> dict[str, str]:
    assets = {}
    for path in sorted(Path(paper_dir).glob('*.xml')):
        try:
            root = ET.parse(path).getroot()
        except (OSError, ET.ParseError):
            continue
        for fig in root.iter():
            if fig.tag.split('}')[-1] != 'fig':
                continue
            label = next((''.join(e.itertext()).strip() for e in fig
                          if e.tag.split('}')[-1] == 'label'), '')
            if not label:
                continue
            for el in fig.iter():
                if el.tag.split('}')[-1] != 'graphic':
                    continue
                href = el.get('{http://www.w3.org/1999/xlink}href', '')
                if href:
                    assets[_asset_key(href)] = label
    return assets


def _external_label(rec: dict, assets: dict) -> str | None:
    name = _asset_key(rec.get('image_path') or rec.get('panel_id', ''))
    if name.endswith('.jpg') or name.endswith('.png'):
        name = _asset_key(name)  # saved media PNG wraps the original JPEG name
    found = {lab for key, lab in assets.items() if name == key or name.endswith('_' + key)}
    if len(found) == 1:
        return found.pop()
    if rec.get('doc_role') == 'pmc_render' or rec.get('doc') == 'pmc_figures':
        labs = {p.get('figure_label') for p in rec.get('placements', []) if p.get('figure_label')}
        if len(labs) == 1:
            return labs.pop()
    return None


def register_parents(path_a: str, path_b: str) -> dict | None:
    """Conservative whole-layout registration; coordinates are native pixels.

    Alternate deliveries commonly add a few pixels of border or replace panel
    letters.  Those are not scientific differences, so registration is based
    on broad, bidirectional content support rather than exact canvas corners.
    A copied patch cannot pass the matched-area, coverage and distributed-tile
    gates together.
    """
    import cv2
    images = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in (path_a, path_b)]
    if any(im is None or min(im.shape) < 32 for im in images):
        return None
    scales = [min(1., 1600 / max(im.shape)) for im in images]
    small = [cv2.resize(im, None, fx=s, fy=s) if s < 1 else im for im, s in zip(images, scales)]
    sift = cv2.SIFT_create(nfeatures=5000)
    features = [sift.detectAndCompute(im, None) for im in small]
    if any(des is None or len(des) < 30 for _, des in features):
        return None
    matches = cv2.BFMatcher().knnMatch(features[0][1], features[1][1], k=2)
    good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < .7 * pair[1].distance]
    if len(good) < _MIN_PARENT_INLIERS:
        return None
    a = np.float32([features[0][0][m.queryIdx].pt for m in good])
    b = np.float32([features[1][0][m.trainIdx].pt for m in good])
    M, mask = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3)
    if M is None or mask is None:
        return None
    keep = mask.ravel().astype(bool)
    if keep.sum() < _MIN_PARENT_INLIERS or keep.mean() < _MIN_PARENT_INLIER_RATIO:
        return None
    # Broad support is essential: a copied single micrograph is not a figure alias.
    for pts, im in ((a[keep], small[0]), (b[keep], small[1])):
        h, w = im.shape
        if np.any(np.ptp(pts, axis=0) / [w, h] < _MIN_PARENT_AXIS_SUPPORT):
            return None
        quadrants = {(int(x >= w/2), int(y >= h/2)) for x, y in pts}
        if len(quadrants) < 3:
            return None
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    rotation = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    if np.linalg.det(M[:, :2]) <= 0 or abs(rotation) >= 1 or not (.2 <= scale <= 5):
        return None
    h, w = small[0].shape
    hb, wb = small[1].shape
    ext_a = np.ptp(a[keep], axis=0)
    ext_b = np.ptp(b[keep], axis=0)
    matched_a = float(ext_a[0] * ext_a[1] / max(w * h, 1))
    matched_b = float(ext_b[0] * ext_b[1] / max(wb * hb, 1))
    if min(matched_a, matched_b) < _MIN_PARENT_MATCHED_FRAC:
        return None
    ones_a = np.full((h, w), 255, np.uint8)
    ones_b = np.full((hb, wb), 255, np.uint8)
    valid_b = cv2.warpAffine(ones_a, M, (wb, hb)) > 0
    inv = cv2.invertAffineTransform(M)
    valid_a = cv2.warpAffine(ones_b, inv, (w, h)) > 0
    coverage_ab, coverage_ba = float(valid_b.mean()), float(valid_a.mean())
    if min(coverage_ab, coverage_ba) < _MIN_PARENT_COVERAGE:
        return None

    # Grain and tiles are compared at the COARSER rendition's sampling. A PMC
    # copy enlarged ~2.5x onto a publisher's has no fine grain left to agree
    # with: 10.1016/j.bbamcr.2014.10.017 Figs 1, 2, 5 and 6 measured grain
    # 0.64-0.70 that way and 0.86-0.91 with the finer copy shrunk instead,
    # every other gate passing, so every PMC-vs-publisher match of that paper
    # stood as evidence. Pairs within _RESAMPLE_ABOVE keep the native path.
    ca, cb, Mc, pts_b, valid_c = small[0], small[1], M, b[keep], valid_b
    compared_at = 'native'
    if scale > _RESAMPLE_ABOVE:
        f = 1 / scale
        cb = cv2.resize(small[1], None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        Mc, pts_b, compared_at = M * f, b[keep] * f, 'coarser_rendition'
    elif scale < 1 / _RESAMPLE_ABOVE:
        ca = cv2.resize(small[0], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        Mc = M.copy()
        Mc[:, :2] = M[:, :2] / scale
        compared_at = 'coarser_rendition'
    hc, wc = cb.shape
    if compared_at != 'native':
        valid_c = cv2.warpAffine(np.full(ca.shape, 255, np.uint8), Mc, (wc, hc)) > 0

    from .image_analysis import _grain_residual_r
    grain, _grain_note = _grain_residual_r(ca, cb, Mc, cv2, inlier_pts=pts_b)
    if grain is None or grain < _MIN_PARENT_GRAIN:
        return None

    # Compare distributed content after removing the narrow perimeter where
    # alternate renderers add borders.  Unlike the old all-tiles rule, one
    # changed panel letter cannot veto an otherwise identical figure.
    aligned = cv2.warpAffine(ca, Mc, (wc, hc))
    aa = cv2.GaussianBlur(aligned.astype(np.float32), (0, 0), 1)
    bb = cv2.GaussianBlur(cb.astype(np.float32), (0, 0), 1)
    hb, wb, valid_b = hc, wc, valid_c
    erode = max(1, int(round(_PARENT_BORDER_EROSION * min(wb, hb))))
    valid = cv2.erode(valid_b.astype(np.uint8), np.ones((2*erode+1, 2*erode+1), np.uint8)) > 0
    correlations = []
    for y in range(4):
        for x in range(4):
            ys, xs = slice(y*hb//4, (y+1)*hb//4), slice(x*wb//4, (x+1)*wb//4)
            mask_tile = valid[ys, xs]
            if mask_tile.mean() < .8:
                continue
            at, bt = aa[ys, xs][mask_tile], bb[ys, xs][mask_tile]
            if max(at.std(), bt.std()) < 8:
                continue
            if min(at.std(), bt.std()) < 8:
                return None
            r = float(np.corrcoef(at, bt)[0, 1])
            if np.isfinite(r):
                correlations.append(r)
    if (len(correlations) < _MIN_CONTENT_TILES
            or float(np.median(correlations)) < _MIN_MEDIAN_TILE_R
            or sum(r >= _MIN_TILE_R for r in correlations) / len(correlations)
               < _MIN_GOOD_TILE_FRACTION):
        return None
    native = M.copy()
    native[:, :2] *= scales[0] / scales[1]
    native[:, 2] /= scales[1]
    return {'affine': native.tolist(), 'n_inliers': int(keep.sum()),
            'inlier_ratio': round(float(keep.mean()), 4),
            'shape_a': list(images[0].shape), 'shape_b': list(images[1].shape),
            'scale': round(scale * scales[0] / scales[1], 6),
            'rotation_deg': round(rotation, 3),
            'matched_frac_a': round(matched_a, 4),
            'matched_frac_b': round(matched_b, 4),
            'coverage_ab': round(coverage_ab, 4),
            'coverage_ba': round(coverage_ba, 4),
            'grain_residual_r': round(float(grain), 4),
            'compared_at': compared_at,
            'content_tiles': len(correlations),
            'median_tile_correlation': round(float(np.median(correlations)), 4),
            'good_tile_fraction': round(sum(r >= _MIN_TILE_R for r in correlations) /
                                        len(correlations), 4)}


def _origin(rec: dict) -> np.ndarray:
    box = rec.get('crop_box') or [0, 0, 0, 0]
    return np.array([box[1], box[0]], dtype=float)


def same_location(stats: dict, a: dict, b: dict, registration: dict) -> bool:
    """Does the observed child match describe the parent's SAME spatial region?"""
    affine = stats.get('affine')
    P = np.array(registration['affine'])
    tolerance = max(4., .01 * min(registration['shape_b']))
    if affine is None:
        if not a.get('parent_panel_id') and not b.get('parent_panel_id'):
            return True
        # No measured transform (a perceptual-hash match): the crops must then
        # correspond themselves -- crop A's box, carried by the full-figure
        # registration, lands on crop B's box. Measured on bbamcr.2014.10.017's
        # four PMC-vs-publisher hash groups: corner error 0.4-4.1 px.
        box_a, box_b = a.get('crop_box'), b.get('crop_box')
        if not (a.get('parent_panel_id') and b.get('parent_panel_id') and box_a and box_b):
            return False
        corners_of = lambda r: np.array([[r[1], r[0]], [r[3], r[0]], [r[3], r[2]], [r[1], r[2]]], dtype=float)
        mapped = corners_of(box_a) @ P[:, :2].T + P[:, 2]
        return bool(np.linalg.norm(mapped - corners_of(box_b), axis=1).max() <= tolerance)
    M = np.array(affine, dtype=float)
    if M.shape != (2, 3) or not np.isfinite(M).all():
        return False
    M[:, 2] += _origin(b) - M[:, :2] @ _origin(a)
    h, w = registration['shape_a']
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]])
    error = np.linalg.norm(corners @ (M[:, :2] - P[:, :2]).T + M[:, 2] - P[:, 2], axis=1)
    return bool(max(error) <= tolerance)


def _uid(rec: dict) -> str:
    return rec.get('uid') or f"{rec.get('doc')}:{rec.get('panel_id')}"


def _parent(rec: dict, by_uid: dict[str, dict]) -> dict:
    return by_uid.get(f"{rec.get('doc')}:{rec.get('parent_panel_id')}", rec)


def _labels(rec: dict, assets: dict) -> list[str]:
    from .figure_context import figure_key
    values = [_external_label(rec, assets)] + list(rec.get('figure_labels', []))
    values += [p.get('figure_label') for p in rec.get('placements', [])]
    return sorted({figure_key(v) or str(v).rstrip('.:') for v in values if v})


def _invert_affine(matrix: np.ndarray) -> np.ndarray:
    full = np.vstack([matrix, [0., 0., 1.]])
    return np.linalg.inv(full)[:2]


def build_alias_graph(groups: list[dict], records: list[dict], paper_dir: Path) -> dict:
    """Return mutually-unique parent aliases implicated by detector groups."""
    by_uid = {_uid(r): r for r in records if r.get('doc') and r.get('panel_id')}
    assets = figure_assets(paper_dir)
    attempted: dict[tuple[str, str], dict | None] = {}
    candidates: dict[tuple[str, str], tuple[dict, dict]] = {}
    for group in groups:
        for ua, ub in combinations(group.get('panels', []), 2):
            a, b = by_uid.get(ua), by_uid.get(ub)
            if not a or not b or a.get('doc') == b.get('doc'):
                continue
            pa, pb = _parent(a, by_uid), _parent(b, by_uid)
            # At least one side must be tied to an external figure asset or a
            # named alternate-render role.  Two arbitrary files are not
            # alternate publications merely because their pixels match.
            external = (_external_label(pa, assets) or _external_label(pb, assets)
                        or pa.get('doc_role') in ('pmc_render', 'publisher_render')
                        or pb.get('doc_role') in ('pmc_render', 'publisher_render'))
            # Indexes record absolute paths into the run's work copy, which is
            # deleted afterwards; a retained repair must find the same PNGs.
            from .panels import resolve_panel_image
            ia, ib = resolve_panel_image(paper_dir, pa), resolve_panel_image(paper_dir, pb)
            if not external or not ia or not ib:
                continue
            ka, kb = _uid(pa), _uid(pb)
            key = (ka, kb)
            if key not in attempted:
                try:
                    attempted[key] = register_parents(str(ia), str(ib))
                except (ImportError, OSError, ValueError):
                    attempted[key] = None
            if attempted[key]:
                candidates[key] = (pa, pb)

    rivals: dict[tuple[str, str], set[str]] = {}
    for (ka, kb), (pa, pb) in candidates.items():
        rivals.setdefault((ka, str(pb.get('doc'))), set()).add(kb)
        rivals.setdefault((kb, str(pa.get('doc'))), set()).add(ka)
    accepted = {key: pair for key, pair in candidates.items()
                if len(rivals[(key[0], str(pair[1].get('doc')))]) == 1
                and len(rivals[(key[1], str(pair[0].get('doc')))]) == 1}

    parent = {u: u for key in accepted for u in key}
    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u
    for a, b in accepted:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    components: dict[str, set[str]] = {}
    for u in parent:
        components.setdefault(find(u), set()).add(u)
    # Transitive components may not contain two figures from one document.
    ambiguous = set()
    for members in components.values():
        docs = [str(by_uid[u].get('doc')) for u in members]
        if len(docs) != len(set(docs)):
            ambiguous.update(members)
    edge_map = {}
    for key, pair in accepted.items():
        if not (set(key) & ambiguous):
            edge_map[key] = attempted[key]
    return {'revision': REVISION, 'by_uid': by_uid, 'assets': assets,
            'edges': edge_map, 'components': components,
            'n_parent_pairs_evaluated': len(attempted),
            'n_parent_aliases': len(edge_map),
            'n_ambiguous_parents': len(ambiguous)}


def resolve_groups(groups: list[dict], records: list[dict], paper_dir: Path, *, alias_graph=None) -> dict:
    """Annotate groups in place. A failed proof leaves the candidate standing."""
    graph = alias_graph if alias_graph is not None else build_alias_graph(groups, records, paper_dir)
    by_uid, assets, edges = graph['by_uid'], graph['assets'], graph['edges']
    cleared, unresolved = [], []
    for index, group in enumerate(groups, 1):
        nlabels = len(set(group.get('figure_labels', [])))
        group['figure_attribution'] = ('cross_figure' if nlabels > 1 else
                                      'one_known_figure' if nlabels else 'unresolved')
        if (group.get('source_identity') or {}).get('verified'):
            # Caption recovery deliberately preserves both documents' printed
            # labels, so a renumbered alias can have two labels.  Do not let
            # that derived label count reopen an already verified clearance.
            group['duplication_evidence'] = False
            group['spans_figures'] = False
            group['figure_attribution'] = 'same_published_figure'
            continue
        uids = group.get('panels', [])
        if len(uids) < 2 or group.get('kind') == 'intra_panel_clone':
            continue
        proofs = []
        candidate = False
        for ua, ub in combinations(uids, 2):
            a, b = by_uid.get(ua), by_uid.get(ub)
            if not a or not b or a['doc'] == b['doc']:
                break
            pa, pb = _parent(a, by_uid), _parent(b, by_uid)
            la, lb = _external_label(pa, assets), _external_label(pb, assets)
            if not (la or lb or pa.get('doc_role') in ('pmc_render', 'publisher_render')
                    or pb.get('doc_role') in ('pmc_render', 'publisher_render')):
                break
            candidate = True
            key = (_uid(pa), _uid(pb))
            reg = edges.get(key)
            if reg is None and (key[1], key[0]) in edges:
                reg = edges[(key[1], key[0])]
                # Registration must describe this group's a->b direction.
                native = np.array(reg['affine'], dtype=float)
                reg = dict(reg, affine=_invert_affine(native).tolist(),
                           shape_a=reg['shape_b'], shape_b=reg['shape_a'])
            # An affine belongs to the recorded first->second pair, never
            # to arbitrary edges of a multi-member group.
            stats = group.get('match_stats') or {}
            if len(uids) > 2 and any(r.get('parent_panel_id') for r in (a, b)):
                break
            if not reg or not same_location(stats, a, b, reg):
                break
            source_labels = {str(pa.get('doc')): _labels(pa, assets),
                             str(pb.get('doc')): _labels(pb, assets)}
            flat_labels = sorted({x for xs in source_labels.values() for x in xs})
            proofs.append({'panels': [ua, ub], 'parents': [pa['panel_id'], pb['panel_id']],
                           'figure': flat_labels[0] if flat_labels else None,
                           'source_labels': source_labels,
                           'renumbered': len(flat_labels) > 1,
                           'registration': reg})
        else:
            if proofs:
                evidence = {'revision': REVISION, 'verified': True,
                            'reason': 'same_published_figure', 'pairs': proofs}
                group['source_identity'] = evidence
                group['duplication_evidence'] = False
                group['spans_figures'] = False
                group['figure_labels'] = sorted(set(group.get('figure_labels', [])) |
                                                {x for p in proofs
                                                 for xs in p['source_labels'].values() for x in xs})
                group['figure_attribution'] = 'same_published_figure'
                old = group.get('adjudication')
                if old:
                    group.setdefault('adjudication_before_source_identity', old)
                group['adjudication'] = {
                    'verdict': 'explained', 'category': 'same_published_figure',
                    'explanation': 'Alternate extractions of the same published figure region; full-figure registration and crop coordinates agree.',
                    'evidence_quote': '', 'basis': 'verified_source_geometry'}
                cleared.append(index)
                continue
        if candidate:
            unresolved.append(index)
    return {**{k: graph[k] for k in ('revision', 'n_parent_pairs_evaluated',
                                     'n_parent_aliases', 'n_ambiguous_parents')},
            'verified_artifacts': cleared, 'unresolved': unresolved}


def recover_captions(pdf_path: Path, records: list[dict]) -> list[dict]:
    """Fallback for captions embedded after panel-letter lines in a text block.

    Only a unique nearby caption below the image in its own column may claim
    it. No model guesses and no page-wide nearest-caption assignment.
    """
    import fitz
    recovered = []
    with fitz.open(pdf_path) as doc:
        for number, page in enumerate(doc, 1):
            from ..extraction.figures import find_captions_in_blocks
            captions = [(label, rect, text) for label, text, rect in find_captions_in_blocks(page)]
            for rec in records:
                for pl in rec.get('placements', []):
                    if pl.get('page') != number or pl.get('figure_label') or not pl.get('bbox'):
                        continue
                    x0, y0, x1, y1 = pl['bbox']
                    candidates = [(label, bbox, text) for label, bbox, text in captions
                                  if -3 <= bbox[1] - y1 <= 72
                                  and max(0, min(x1, bbox[2])-max(x0, bbox[0])) / max(x1-x0, 1) >= .7]
                    if len(candidates) != 1:
                        continue
                    label, _, text = candidates[0]
                    pl['figure_label'] = label
                    pl['figure_label_source'] = 'pdf_caption_geometry_v1'
                    item = {'label': label, 'page': number, 'bbox': pl['bbox'], 'caption': text,
                            'source': 'pdf_caption_geometry_v1'}
                    if item not in recovered:
                        recovered.append(item)
    return recovered


def refresh_counts(result: dict) -> None:
    from .image_analysis import _overall_severity
    if result.get('success') is False:
        return  # A refused analysis is not a zero-finding analysis.
    groups = result.get('duplicate_groups', [])
    evidence = [g for g in groups if g.get('duplication_evidence') is not False]
    result['n_duplicate_groups'] = len(evidence)
    result['n_context_groups'] = len(groups) - len(evidence)
    result['n_duplicate_pairs'] = sum(g.get('n_pairs', 0) for g in evidence)
    result['n_panels_implicated'] = len({p for g in evidence for p in g.get('panels', [])})
    severity = _overall_severity(groups, result.get('n_perceptual_eligible') or 0)
    result['severity_before_quarantine' if result.get('quarantined') else 'severity'] = severity


def _group_placements(group: dict) -> dict:
    placements = group.get('placements') or {}
    if isinstance(placements, dict):
        return placements
    uids = group.get('panels') or []
    return {uids[0]: placements} if isinstance(placements, list) and len(uids) == 1 else {}


def resolve_retained(result: dict, records: list[dict], paper_dir: Path) -> dict:
    """Hydrate legacy panel indexes, restore caption attribution, then resolve."""
    by_uid = {r.get('uid') or f"{r['doc']}:{r['panel_id']}": r for r in records}
    for g in result.get('duplicate_groups', []):
        for uid, placements in _group_placements(g).items():
            if uid in by_uid:
                by_uid[uid].setdefault('placements', placements)
    recovered = []
    errors = []
    for doc in sorted({r['doc'] for r in records if r.get('doc', '').endswith('.pdf')}):
        path = paper_dir / doc
        if path.is_file() and any(
                pl.get('bbox') and not pl.get('figure_label')
                for r in records if r['doc'] == doc for pl in r.get('placements', [])):
            try:
                recovered.extend(recover_captions(path, [r for r in records if r['doc'] == doc]))
            except Exception as exc:
                errors.append(f'{doc}: caption recovery failed: {type(exc).__name__}: {exc}')
    changed_captions = []
    for i, g in enumerate(result.get('duplicate_groups', []), 1):
        old = list(g.get('figure_labels', []))
        for uid in g.get('panels', []):
            rec = by_uid.get(uid, {})
            if rec.get('placements'):
                if isinstance(g.get('placements'), list):
                    g['placements'] = rec['placements']
                else:
                    g.setdefault('placements', {})[uid] = rec['placements']
        labels = {p['figure_label'] for ps in _group_placements(g).values() for p in ps if p.get('figure_label')}
        g['figure_labels'] = sorted(labels | set(old))
        g['spans_figures'] = len(g['figure_labels']) >= 2
        if g['figure_labels'] != old:
            changed_captions.append(i)
    report = resolve_groups(result.get('duplicate_groups', []), records, paper_dir)
    report.update(recovered_captions=recovered, changed_captions=changed_captions, errors=errors)
    for g in result.get('duplicate_groups', []):
        proof = g.get('source_identity') or {}
        if not proof.get('verified'):
            continue
        for pair in proof['pairs']:
            for uid, parent in zip(pair['panels'], pair['parents']):
                if uid in by_uid:
                    by_uid[uid]['source_identity'] = {'revision': REVISION, 'figure': pair['figure'],
                        'parent_panel_id': parent, 'basis': 'verified_full_figure_registration'}
    refresh_counts(result)
    return report
