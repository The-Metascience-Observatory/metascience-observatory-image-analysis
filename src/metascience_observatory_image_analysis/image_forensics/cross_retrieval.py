"""Cross-paper candidate retrieval: which panel pairs are worth verifying.

Exhaustive cross-paper comparison is quadratic: ~95k panels is ~4.5e9 pairs,
14+ days on 20 CPUs. Retrieval replaces enumeration with a descriptor index.
Each panel contributes a capped set of SIFT descriptors -- the same detector,
the same text eligibility, normal AND horizontally reflected -- and every
descriptor asks the index for its nearest descriptors in OTHER papers. A panel
pair is scored by how many of its descriptors found each other, each vote
weighted by 1/(number of panels that descriptor found), so a generic corner
that matches everything votes for nothing in particular. Only shortlisted pairs
reach the UNCHANGED pair matcher (`InventoryMatcher` / `_match_once`).

Retrieval decides which pairs are compared, never what a comparison answers.
Its sensitivity is finite and MEASURED: `scripts/cross_retrieval_recall.py`
replays every on-disk complete checkpoint and reports which of their matched
pairs the shortlist recovers. A pair the shortlist omits was not compared;
coverage says so, with the parameters and the measured recall, and the run is
never reported as exhaustive.

The index is an inverted file (IVF) over RootSIFT vectors, built with numpy
only (no ANN library is installed here: no faiss, hnswlib or annoy):
spherical k-means cells, each database descriptor in its nearest cell, each
query probing its `nprobe` nearest cells, exact distances inside a cell.

MEASURED 2026-10-01 (4 BLAS threads, machine shared with production runs),
index + search + score over the union of 17 author populations' descriptors:
5,000 panels 68 s, 11,000 panels 248 s, 17,365 panels 883 s; shortlist
~12 pairs per panel (0.14% of all pairs at 17k). Time grows close to N^2
(skewed cells: generic descriptors pile into a few), so ~95k panels would
take on the order of 7 h -- against >= 14 days for exhaustive enumeration.
Balancing heavy cells is the next lever if that matters.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

VERSION = 1

#: MEASURED 2026-10-01 on 8 on-disk complete checkpoints; see
#: `scripts/cross_retrieval_recall.py` and the run's coverage record.
PARAMETERS = {
    'per_panel': 400,           # QUERY descriptors per panel and orientation, by SIFT response
    'per_panel_index': 0,       # INDEXED descriptors per panel (normal only); 0 = every one
    'transform': 'rootsift',
    'tau': 0.30,                # RootSIFT L2 distance admitting a neighbour
    'neighbors': 8,             # nearest admitted neighbours kept per query per cell
    'cells': 0,                 # 0: chosen from the database size
    'nprobe': 4,
    'train_sample': 200_000,
    'train_iterations': 12,
    'seed': 0,
    'min_score': 2.0,           # weighted votes for a pair to be verified
    'top_per_panel': 3,         # and each panel's best-scoring partners regardless
}


def rootsift(descriptors) -> np.ndarray:
    """uint8/float SIFT -> unit-length RootSIFT float32 (Arandjelovic 2012)."""
    x = np.asarray(descriptors, np.float32)
    x = x / (x.sum(axis=1, keepdims=True) + 1e-7)
    return np.sqrt(x, dtype=np.float32)


def select(points, responses, descriptors, limit):
    """The `limit` strongest keypoints (stable on ties), as uint8 descriptors."""
    descriptors = np.asarray(descriptors)
    if descriptors is None or not len(descriptors):
        return np.zeros((0, 128), np.uint8)
    order = np.argsort(-np.asarray(responses, np.float64), kind='stable')[:limit]
    return np.clip(np.rint(descriptors[order]), 0, 255).astype(np.uint8)


def _cells_for(n: int, requested: int) -> int:
    if requested:
        return max(1, min(requested, n))
    return int(max(1, min(n, 16384, max(16, round(2 * math.sqrt(n))))))


def train_cells(vectors: np.ndarray, n_cells: int, *, iterations: int, seed: int,
                sample: int) -> np.ndarray:
    """Spherical k-means centroids; deterministic for a given input and seed."""
    rng = np.random.default_rng(seed)
    if len(vectors) > sample:
        vectors = vectors[np.sort(rng.choice(len(vectors), sample, replace=False))]
    data = rootsift(vectors)
    n_cells = min(n_cells, len(data))
    centroids = data[np.sort(rng.choice(len(data), n_cells, replace=False))].copy()
    for _ in range(iterations):
        label = _nearest(data, centroids, 1)[:, 0]
        sums = np.zeros_like(centroids)
        np.add.at(sums, label, data)
        counts = np.bincount(label, minlength=n_cells)
        empty = np.flatnonzero(counts == 0)
        if len(empty):
            sums[empty] = data[rng.choice(len(data), len(empty), replace=False)]
        norms = np.linalg.norm(sums, axis=1, keepdims=True)
        centroids = (sums / np.maximum(norms, 1e-12)).astype(np.float32)
    return centroids


def _nearest(data: np.ndarray, centroids: np.ndarray, k: int, block: int = 65536) -> np.ndarray:
    out = np.empty((len(data), k), np.int32)
    block = max(256, min(block, (1 << 24) // max(1, len(centroids))))   # <= ~64 MB of similarities
    for start in range(0, len(data), block):
        sims = data[start:start + block] @ centroids.T
        if k == 1:
            out[start:start + block, 0] = sims.argmax(axis=1)
        else:
            top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(sims, top, axis=1), axis=1, kind='stable')
            out[start:start + block] = np.take_along_axis(top, order, axis=1)
    return out


def assign(descriptors: np.ndarray, centroids: np.ndarray, k: int, block: int = 65536) -> np.ndarray:
    out = np.empty((len(descriptors), k), np.int32)
    for start in range(0, len(descriptors), block):
        out[start:start + block] = _nearest(rootsift(descriptors[start:start + block]), centroids, k)
    return out


def search(db, db_owner, db_cell, queries, query_owner, query_cells, owner_paper, *,
           tau, neighbors, block=4096):
    """Admitted neighbours of every query, as (query index, db owner, distance).

    A neighbour is admitted when its RootSIFT distance is below `tau` and its
    owner is not the query's owner or a panel of the same (single) paper.
    `owner_paper[o]` is o's paper id, or -1 when o occurs in several papers
    (such a panel is cross-paper to every other panel). At most `neighbors`
    admitted neighbours per query per probed cell are kept, nearest first.
    """
    tau2 = float(tau) ** 2
    order_db = np.argsort(db_cell, kind='stable')
    bounds_db = np.searchsorted(db_cell[order_db], np.arange(db_cell.max(initial=-1) + 2))
    flat_q = np.repeat(np.arange(len(queries)), query_cells.shape[1])
    flat_c = query_cells.reshape(-1)
    order_q = np.argsort(flat_c, kind='stable')
    flat_q, flat_c = flat_q[order_q], flat_c[order_q]
    starts = np.flatnonzero(np.r_[True, flat_c[1:] != flat_c[:-1]])
    ends = np.r_[starts[1:], len(flat_c)]
    out_q, out_o, out_d = [], [], []
    for start, end in zip(starts, ends):
        cell = flat_c[start]
        if cell + 1 >= len(bounds_db):
            continue
        members = order_db[bounds_db[cell]:bounds_db[cell + 1]]
        if not len(members):
            continue
        dvec = rootsift(db[members])
        downer = db_owner[members]
        dpaper = owner_paper[downer]
        qall = flat_q[start:end]
        # Bound the distance matrix (~32M entries, ~128 MB float32, plus its
        # masks) whatever the cell size: a skewed cell holds tens of
        # thousands of descriptors, and a fixed query block would multiply.
        rows_per_block = max(16, min(block, (1 << 25) // max(1, len(members))))
        for qs in range(0, len(qall), rows_per_block):
            qi = qall[qs:qs + rows_per_block]
            d2 = 2.0 - 2.0 * (rootsift(queries[qi]) @ dvec.T)
            qowner = query_owner[qi]
            qpaper = owner_paper[qowner]
            exclude = (downer[None, :] == qowner[:, None]) | (
                (dpaper[None, :] == qpaper[:, None]) & (qpaper[:, None] >= 0))
            d2[exclude] = np.inf
            admitted = d2 < tau2
            counts = admitted.sum(axis=1)
            rows = np.flatnonzero(counts)
            if not len(rows):
                continue
            sub = d2[rows]
            if neighbors and counts.max() > neighbors:
                kth = min(neighbors, sub.shape[1]) - 1
                part = np.argpartition(sub, kth, axis=1)[:, :neighbors]
                vals = np.take_along_axis(sub, part, axis=1)
                keep = vals < tau2
                r_idx = np.repeat(rows, part.shape[1]).reshape(part.shape)[keep]
                c_idx = part[keep]
                dist = vals[keep]
            else:
                r_local, c_idx = np.nonzero(sub < tau2)
                r_idx = rows[r_local]
                dist = sub[r_local, c_idx]
            out_q.append(qi[r_idx])
            out_o.append(downer[c_idx])
            out_d.append(np.sqrt(np.maximum(dist, 0)).astype(np.float32))
    if not out_q:
        return (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32))
    return (np.concatenate(out_q).astype(np.int64), np.concatenate(out_o).astype(np.int64),
            np.concatenate(out_d))


def score_pairs(query_index, hit_owner, query_owner, n_owners):
    """Weighted votes per unordered owner pair: {(a, b): score}, a < b.

    Each query votes once per owner it reached, weighted 1/(owners reached),
    so a descriptor shared by many panels says little about any one of them.
    """
    if not len(query_index):
        return {}
    key = query_index * n_owners + hit_owner
    key = np.unique(key)
    q = key // n_owners
    o = key % n_owners
    unique_q, inverse, df = np.unique(q, return_inverse=True, return_counts=True)
    weight = 1.0 / df[inverse]
    a = query_owner[q]
    lo, hi = np.minimum(a, o), np.maximum(a, o)
    pair = lo * n_owners + hi
    unique_pair, inverse = np.unique(pair, return_inverse=True)
    total = np.bincount(inverse, weights=weight)
    return {(int(p // n_owners), int(p % n_owners)): float(s) for p, s in zip(unique_pair, total)}


def shortlist(scores: dict, *, min_score: float, top_per_panel: int):
    """Pairs at or above `min_score`, plus each owner's `top_per_panel` best."""
    chosen = {pair for pair, value in scores.items() if value >= min_score}
    if top_per_panel:
        best: dict[int, list] = {}
        for pair, value in scores.items():
            for owner in pair:
                best.setdefault(owner, []).append((-value, pair))
        for entries in best.values():
            entries.sort()
            chosen.update(pair for _, pair in entries[:top_per_panel])
    return sorted(chosen)


def _stack(arrays):
    lengths = np.array([len(d) for d in arrays], np.int64)
    data = np.concatenate([d for d in arrays if len(d)] or [np.zeros((0, 128), np.uint8)])
    return data, np.repeat(np.arange(len(arrays)), lengths), lengths


def build_index_and_shortlist(indexed, normal, mirrored, owner_paper, params=None, *, progress=None):
    """Score and shortlist owner pairs from per-owner descriptor arrays.

    `indexed[o]`: uint8 [k, 128], owner o's INDEXED (normal-orientation)
    descriptors; `normal[o]` / `mirrored[o]`: its QUERY descriptors in each
    orientation (k may be 0). Indexing more than is queried is deliberate: a
    small panel duplicated inside a large one matches keypoints the large
    panel ranks low, and those are found only if they are in the index.
    Returns (pairs, scores, stats); `pairs` are sorted (a, b), a < b.
    """
    p = {**PARAMETERS, **(params or {})}
    n_owners = len(indexed)
    db, db_owner, lengths = _stack(indexed)
    qn, qn_owner, _ = _stack(normal)
    qm, qm_owner, _ = _stack(mirrored)
    queries = np.concatenate([qn, qm])
    query_owner = np.concatenate([qn_owner, qm_owner])
    owner_paper = np.asarray(owner_paper, np.int64)
    stats = {'n_owners': n_owners, 'n_database': int(len(db)), 'n_queries': int(len(queries)),
             'owners_without_descriptors': int((lengths == 0).sum())}
    if len(db) == 0:
        return [], {}, {**stats, 'n_cells': 0, 'n_admitted': 0, 'n_scored_pairs': 0}
    n_cells = _cells_for(len(db), p['cells'])
    centroids = train_cells(db, n_cells, iterations=p['train_iterations'], seed=p['seed'],
                            sample=p['train_sample'])
    n_cells = len(centroids)
    nprobe = min(p['nprobe'], n_cells)
    if progress:
        progress(f'retrieval: {len(db)} descriptors, {n_cells} cells; assigning')
    db_cell = assign(db, centroids, 1)[:, 0]
    query_cells = assign(queries, centroids, nprobe)
    if progress:
        progress(f'retrieval: searching {len(queries)} queries, nprobe {nprobe}')
    qi, owner, dist = search(db, db_owner, db_cell, queries, query_owner, query_cells,
                             owner_paper, tau=p['tau'], neighbors=p['neighbors'])
    scores = score_pairs(qi, owner, query_owner, n_owners)
    pairs = shortlist(scores, min_score=p['min_score'], top_per_panel=p['top_per_panel'])
    stats.update(n_cells=n_cells, nprobe=nprobe, n_admitted=int(len(qi)),
                 n_scored_pairs=len(scores), n_shortlisted=len(pairs),
                 centroids_sha256=hashlib.sha256(centroids.tobytes()).hexdigest())
    return pairs, scores, stats


def parameters_identity(params=None) -> dict:
    p = {**PARAMETERS, **(params or {})}
    return {'version': VERSION, 'parameters': p,
            'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def describe(params=None) -> str:
    return json.dumps(parameters_identity(params), sort_keys=True)


#: MEASURED 2026-10-01 (`scripts/cross_retrieval_recall.py`, PARAMETERS
#: above): every feature-matched pair recorded in the on-disk complete
#: checkpoints of 2026-10-01, against the shortlist built over that
#: checkpoint's whole population. Exact-identity pairs are excluded from the
#: denominator: they are found by the hash join, never by retrieval.
MEASURED_RECALL = {
    'measured_on': '2026-10-01', 'version': 1,
    'record': 'eval/bench/cross_retrieval/recall_2026-10-01.json (host repository)',
    'population': '21 non-empty complete checkpoints of 2026-09-30/10-01 author runs, '
                  'each shortlisted over its own whole population',
    'keypoint_matches': 429, 'recovered': 429, 'missed': 0,
    'identity_matches_found_by_hash_join': '141 of 141',
    'content_pairs': 19_474_950, 'shortlisted': 342_623,
    'note': 'Recall of pairs the exhaustive matcher accepted on these populations; '
            'not a sensitivity bound for other corpora or for pairs the matcher itself misses.'}


def _sorted_features(detector, gray, eligible, flip):
    keys, descriptors = detector.detectAndCompute(gray, None)
    keys, descriptors = eligible.keypoints(keys, descriptors, flip=flip)
    if descriptors is None or not len(keys):
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    order = np.argsort(-np.float64([k.response for k in keys]), kind='stable')
    points = np.float32([keys[i].pt for i in order])
    return points, np.clip(np.rint(descriptors[order]), 0, 255).astype(np.uint8)


class _Extractor:
    """Per-process detector, eligibility rule and descriptor cache."""

    def __init__(self):
        import cv2
        from .image_analysis import _make_detector
        from .feature_store import FeatureStore
        cv2.setNumThreads(1)
        engine = _make_detector()
        if engine is None:
            raise RuntimeError('No keypoint detector; retrieval impossible')
        self.name, self.detector, self.norm, self.cv2 = engine
        self.store = FeatureStore({'engine': self.name, 'norm': int(self.norm),
                                   'purpose': 'cross_retrieval', 'order': 'response_desc'})

    def __call__(self, ref, per_panel, per_panel_index):
        from .shared_inventory import sha256
        from .text_regions import Eligibility
        if sha256(Path(ref['image_path'])) != ref['pixel_sha256']:
            raise ValueError(f"Inventory pixels changed: {ref['image_path']}")
        text = ref.get('text_regions') or {}
        record = None
        if text.get('path'):
            payload = Path(text['path']).read_bytes()
            if hashlib.sha256(payload).hexdigest() != text.get('sha256'):
                raise ValueError('Cross-paper text artifact changed')
            record = json.loads(payload)
        eligible = Eligibility(record, 'cross_paper')
        eligible.require()
        gray = None
        out = []
        for flip in (False, True):
            def compute(flip=flip):
                nonlocal gray
                if gray is None:
                    gray = self.cv2.imread(ref['image_path'], self.cv2.IMREAD_GRAYSCALE)
                    if gray is None:
                        raise ValueError(f"Cannot decode inventory pixels: {ref['image_path']}")
                image = np.ascontiguousarray(gray[:, ::-1]) if flip else gray
                return _sorted_features(self.detector, image, eligible, flip)
            _, descriptors = self.store.get({'pixels': ref['pixel_sha256'], 'reflected': flip,
                                             'text': text.get('sha256'), 'policy': eligible.mode},
                                            compute)
            out.append(np.asarray(descriptors))
        normal, mirrored = out
        return (normal[:per_panel_index] if per_panel_index else normal.copy(),
                normal[:per_panel].copy(), mirrored[:per_panel].copy())


_EXTRACTOR = None


def _extract_chunk(refs, per_panel, per_panel_index):
    global _EXTRACTOR
    if _EXTRACTOR is None:
        from .within_parallel import _init_limits
        _init_limits()
        _EXTRACTOR = _Extractor()
    results = []
    for ref in refs:
        try:
            results.append((_EXTRACTOR(ref, per_panel, per_panel_index), None))
        except Exception as exc:
            results.append((None, f'{type(exc).__name__}: {exc}'))
    return results


def extract_all(refs, params=None, *, workers=1, progress=None, chunk=64):
    """(indexed, normal, mirrored) descriptor lists, plus [(index, error)].

    A panel whose descriptors cannot be computed contributes none and is
    named; its pairs are not shortlisted, so the run stays partial."""
    p = {**PARAMETERS, **(params or {})}
    empty = np.zeros((0, 128), np.uint8)
    indexed, normal, mirrored = [empty] * len(refs), [empty] * len(refs), [empty] * len(refs)
    errors = []
    chunks = [list(range(s, min(s + chunk, len(refs)))) for s in range(0, len(refs), chunk)]
    args = (p['per_panel'], p['per_panel_index'])
    if workers > 1 and len(chunks) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn')) as executor:
            futures = [executor.submit(_extract_chunk, [refs[i] for i in c], *args) for c in chunks]
            results = []
            for n, (c, future) in enumerate(zip(chunks, futures)):
                results.append((c, future.result()))
                if progress and n % 50 == 49:
                    progress(f'retrieval: descriptors {sum(len(x) for x, _ in results)}/{len(refs)}')
    else:
        results = [(c, _extract_chunk([refs[i] for i in c], *args)) for c in chunks]
    for c, values in results:
        for i, (value, error) in zip(c, values):
            if error is not None:
                errors.append((i, error))
            else:
                indexed[i], normal[i], mirrored[i] = value
    return (indexed, normal, mirrored), errors
