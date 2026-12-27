"""Candidate searches for the corpus re-use screen, on a GPU.

Two searches NOMINATE panel pairs; neither decides anything. Every nominated
pair still goes to the unchanged pair matcher.

Keypoint voting is `cross_retrieval`'s method with the same contract -- each
descriptor asks an inverted file for its neighbours within `tau` in other
papers, at most `neighbors` per probed cell -- computed with torch so a
corpus-sized index is minutes, not days (`cross_retrieval.search` is numpy and
close to N^2: 883 s at 17k panels). `tests/test_corpus_index.py` holds the two
implementations to the same answer.

`nearest` is the exact search over whole-panel descriptors (`copy_descriptor`).
A fingerprint aggregated from the SAME keypoints (VLAD + PCA) was built and
dropped: on 9,600 planted copies it added 203 nominations to keypoint voting's
7,595, because it fails on the panels where keypoints fail (2026-11-21).

A horizontally MIRRORED panel is searched without touching pixels:
`mirror_descriptors` rearranges a SIFT descriptor into the one its mirror
image gives (rows of the 4x4 grid reversed, orientation bins negated).
MEASURED 2026-11-21 on a CC0 panel, 148 keypoints paired by position: mean
absolute difference to the mirror image's real descriptor 6.1 with the
rearrangement, 22.8 without.

Retrieval only: not fingerprinted, no stamp flag.
"""
from __future__ import annotations

import numpy as np

from .cross_retrieval import PARAMETERS


def _mirror_index() -> np.ndarray:
    idx = np.arange(128).reshape(4, 4, 8)
    out = np.empty(128, np.int64)
    for r in range(4):
        for c in range(4):
            for o in range(8):
                out[idx[r, c, o]] = idx[3 - r, c, (-o) % 8]
    return out


MIRROR_INDEX = _mirror_index()


def mirror_descriptors(desc: np.ndarray) -> np.ndarray:
    """The descriptors the horizontally mirrored image would give."""
    return np.ascontiguousarray(np.asarray(desc)[:, MIRROR_INDEX])


def _torch(device: str):
    import torch
    return torch, torch.device(device)


def _unit(torch, x):
    """uint8 SIFT on the device -> unit RootSIFT float32 (as `rootsift`)."""
    x = x.to(torch.float32)
    return torch.sqrt(x / (x.sum(dim=1, keepdim=True) + 1e-7))


def train_cells(vectors: np.ndarray, n_cells: int, *, iterations: int = 12, seed: int = 0,
                sample: int = 200_000, device: str = "cpu") -> np.ndarray:
    """Spherical k-means centroids of RootSIFT vectors; seeded."""
    torch, dev = _torch(device)
    rng = np.random.default_rng(seed)
    if len(vectors) > sample:
        vectors = vectors[np.sort(rng.choice(len(vectors), sample, replace=False))]
    data = _unit(torch, torch.from_numpy(np.ascontiguousarray(vectors)).to(dev))
    n_cells = min(n_cells, len(data))
    cent = data[torch.from_numpy(np.sort(rng.choice(len(data), n_cells, replace=False))).to(dev)].clone()
    for _ in range(iterations):
        label = torch.cat([(data[s:s + 65536] @ cent.T).argmax(dim=1)
                           for s in range(0, len(data), 65536)])
        sums = torch.zeros_like(cent).index_add_(0, label, data)
        counts = torch.bincount(label, minlength=n_cells)
        empty = torch.nonzero(counts == 0).flatten()
        if len(empty):
            sums[empty] = data[torch.from_numpy(rng.choice(len(data), len(empty), replace=False)).to(dev)]
        cent = sums / sums.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return cent.cpu().numpy().astype(np.float32)


def assign(desc: np.ndarray, centroids: np.ndarray, k: int, *, device: str = "cpu",
           block: int = 262_144) -> np.ndarray:
    """Each descriptor's `k` nearest cells, nearest first."""
    torch, dev = _torch(device)
    cent = torch.from_numpy(centroids).to(dev)
    out = np.empty((len(desc), k), np.int32)
    for s in range(0, len(desc), block):
        x = _unit(torch, torch.from_numpy(np.ascontiguousarray(desc[s:s + block])).to(dev))
        out[s:s + block] = (x @ cent.T).topk(k, dim=1).indices.cpu().numpy()
    return out


def search(db, db_owner, db_cell, queries, query_owner, query_cells, owner_paper, *,
           tau: float = PARAMETERS["tau"], neighbors: int = PARAMETERS["neighbors"],
           device: str = "cpu", budget: int = 1 << 26):
    """`cross_retrieval.search`, on a device: (query index, db owner, distance).

    A neighbour is admitted when its RootSIFT distance is below `tau` and its
    owner is neither the query's owner nor a panel of the same single paper
    (`owner_paper` -1 means "in several papers": cross-paper to everything).
    At most `neighbors` admitted neighbours per query per probed cell.
    """
    torch, dev = _torch(device)
    tau2 = float(tau) ** 2
    db_cell = np.asarray(db_cell)
    order_db = np.argsort(db_cell, kind="stable")
    n_cells = int(db_cell.max(initial=-1)) + 1
    bounds = np.searchsorted(db_cell[order_db], np.arange(n_cells + 1))
    t_db = torch.from_numpy(np.ascontiguousarray(db[order_db])).to(dev)
    owner_sorted = np.asarray(db_owner)[order_db]
    t_owner = torch.from_numpy(owner_sorted.astype(np.int64)).to(dev)
    t_paper = torch.from_numpy(np.asarray(owner_paper, np.int64)).to(dev)
    t_q = torch.from_numpy(np.ascontiguousarray(queries)).to(dev)
    t_qowner = torch.from_numpy(np.asarray(query_owner, np.int64)).to(dev)
    flat_q = np.repeat(np.arange(len(queries)), query_cells.shape[1])
    flat_c = np.asarray(query_cells).reshape(-1)
    order_q = np.argsort(flat_c, kind="stable")
    flat_q, flat_c = flat_q[order_q], flat_c[order_q]
    starts = np.flatnonzero(np.r_[True, flat_c[1:] != flat_c[:-1]]) if len(flat_c) else np.zeros(0, int)
    ends = np.r_[starts[1:], len(flat_c)]
    t_flat_q = torch.from_numpy(flat_q).to(dev)
    out_q, out_o, out_d = [], [], []
    for start, end in zip(starts, ends):
        cell = int(flat_c[start])
        if cell >= n_cells or bounds[cell] == bounds[cell + 1]:
            continue
        lo, hi = int(bounds[cell]), int(bounds[cell + 1])
        dvec = _unit(torch, t_db[lo:hi])
        downer = t_owner[lo:hi]
        dpaper = t_paper[downer]
        rows = max(16, budget // (hi - lo))
        for qs in range(start, end, rows):
            qi = t_flat_q[qs:min(end, qs + rows)]
            d2 = 2.0 - 2.0 * (_unit(torch, t_q[qi]) @ dvec.T)
            qowner = t_qowner[qi]
            qpaper = t_paper[qowner]
            exclude = (downer[None, :] == qowner[:, None]) | (
                (dpaper[None, :] == qpaper[:, None]) & (qpaper[:, None] >= 0))
            d2 = d2.masked_fill(exclude, float("inf"))
            k = min(neighbors, d2.shape[1]) if neighbors else d2.shape[1]
            vals, cols = d2.topk(k, dim=1, largest=False)
            keep = vals < tau2
            if not bool(keep.any()):
                continue
            r_idx = torch.nonzero(keep)
            out_q.append(qi[r_idx[:, 0]].cpu().numpy())
            out_o.append(downer[cols[keep]].cpu().numpy())
            out_d.append(vals[keep].clamp_min(0).sqrt().cpu().numpy().astype(np.float32))
    if not out_q:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32)
    return np.concatenate(out_q).astype(np.int64), np.concatenate(out_o).astype(np.int64), np.concatenate(out_d)


def directed_scores(query_index, hit_owner, query_owner, n_owners: int):
    """(query owner, hit owner, score) arrays: `score_pairs`' weighting --
    each descriptor votes once per owner it reached, weighted 1/(owners
    reached) -- kept per DIRECTION and as arrays, for corpora where a dict of
    every pair does not fit."""
    if not len(query_index):
        z = np.zeros(0, np.int64)
        return z, z, np.zeros(0, np.float64)
    key = np.unique(np.asarray(query_index, np.int64) * n_owners + np.asarray(hit_owner, np.int64))
    q, o = key // n_owners, key % n_owners
    _, inverse, df = np.unique(q, return_inverse=True, return_counts=True)
    pair = np.asarray(query_owner, np.int64)[q] * n_owners + o
    unique_pair, inv = np.unique(pair, return_inverse=True)
    total = np.bincount(inv, weights=1.0 / df[inverse])
    return unique_pair // n_owners, unique_pair % n_owners, total


def nearest(query: np.ndarray, database: np.ndarray, k: int, *, query_paper=None, db_paper=None,
            device: str = "cpu", block: int = 4096):
    """(indices, cosine) of each query's `k` best database rows in OTHER
    papers (paper -1: cross-paper to everything)."""
    torch, dev = _torch(device)
    db = torch.from_numpy(database.astype(np.float32)).to(dev)
    dbp = None if db_paper is None else torch.from_numpy(np.asarray(db_paper, np.int64)).to(dev)
    idx = np.empty((len(query), k), np.int64)
    sim = np.empty((len(query), k), np.float32)
    for s in range(0, len(query), block):
        q = torch.from_numpy(query[s:s + block].astype(np.float32)).to(dev)
        scores = q @ db.T
        if dbp is not None:
            qp = torch.from_numpy(np.asarray(query_paper[s:s + block], np.int64)).to(dev)
            scores = scores.masked_fill((dbp[None, :] == qp[:, None]) & (qp[:, None] >= 0), -2.0)
        top = scores.topk(k, dim=1)
        idx[s:s + block], sim[s:s + block] = top.indices.cpu().numpy(), top.values.cpu().numpy()
    return idx, sim
