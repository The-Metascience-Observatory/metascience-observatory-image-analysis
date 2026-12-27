"""Exact accelerator prefilter for the cross-paper pair stage.

`InventoryMatcher.__call__` (exhaustive_pairs.py) spends nearly all of its time
on pairs that end in `_match_once`'s first gate: fewer than
`max(4, _MIN_INLIERS_CORROBORATED)` ratio-test survivors, so no RANSAC, no
pixels compared, outcome "no match". This module decides that gate for a whole
batch on the GPU (`compute.match`, exact by construction and by machine-local
qualification) and sends only the pairs that could match -- plus every pair
whose analysis pixels are identical -- to the unchanged CPU verifier.

Every outcome is the one the CPU path would record:

* a pair the CPU path would fail fails here with the SAME error text, decided
  in the same order the verifier would meet it (pixels of a, pixels of b, then
  -- unless the pixels are identical -- features of a, of b, of reflected b),
  and wrapped as the worker pool wraps it ("RuntimeError: <type>: <msg>");
* a pair under the survivor floor in BOTH orientations is a completed pair
  with no hits (`[]`), as `_match_once` returning None twice gives;
* everything else is verified by the CPU pool exactly as before -- handed
  the device's survivor lists (`compute.match.as_dmatches`) for both
  orientations, so it skips the two 2-NN searches it would otherwise repeat.
  An orientation under the floor is handed an empty list: `_match_once`
  returns None for it, as it would after computing the same short list.

A pair whose CPU comparison would have hit the per-pair timeout now completes
when the prefilter rules it out: that is the one intended difference, and the
batch statistics count it (`prefilter.ruled_out`).
"""
from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np


def _wrap(exc: BaseException) -> str:
    # The pool reports a worker exception as RuntimeError(f"{type}: {exc}"),
    # then formats THAT: keep the failure rows byte-identical.
    return f"RuntimeError: {type(exc).__name__}: {exc}"


class _Panel:
    __slots__ = ("pix_err", "shape", "digest", "err", "des", "n", "err_r", "des_r", "n_r")

    def __init__(self):
        self.pix_err = self.err = self.err_r = None
        self.shape = self.digest = None
        self.des = self.des_r = None
        self.n = self.n_r = 0


class PairPrefilter:
    """One batch at a time: prepare panels (CPU threads), count survivors (GPU),
    decide outcomes, and hand the survivors to `verify(pairs)`."""

    def __init__(self, rows, gpu, *, threads=4, log=None):
        from .image_analysis import _MIN_INLIERS_CORROBORATED
        from .image_analysis import _SIFT_RATIO
        self.rows = rows
        self.gpu = gpu
        self.threads = max(1, int(threads))
        self.floor = max(4, _MIN_INLIERS_CORROBORATED)
        self.ratio = _SIFT_RATIO
        self.log = log
        self._local = threading.local()
        self.stats = {"batches": 0, "pairs": 0, "ruled_out": 0, "verified": 0, "failed": 0,
                      "identical_pixels": 0, "tiles": 0, "combinations": 0,
                      "seconds": {"prepare": 0.0, "match": 0.0, "verify": 0.0}}

    def _matcher(self):
        if not hasattr(self._local, "m"):
            from .exhaustive_pairs import InventoryMatcher
            import cv2
            cv2.setNumThreads(1)
            self._local.m = InventoryMatcher()
        return self._local.m

    def _prepare(self, index, reflected_needed):
        """What the verifier would meet for this panel, in its order."""
        from .shared_inventory import sha256  # noqa: F401  (imported by _pixels)
        row = self.rows[index]
        m = self._matcher()
        p = _Panel()
        try:
            gray = m._pixels(row["image_path"], row["pixel_sha256"])
        except Exception as exc:  # noqa: BLE001 -- the verifier records it as the pair's failure
            p.pix_err = _wrap(exc)
            return p
        # `_features` re-reads, re-hashes and re-decodes the PNG on every call
        # (twice more here). Within this one preparation the file was verified
        # milliseconds ago, so its pixels are lent for the duration; the
        # matcher is this thread's own, and the loan ends below.
        m._pixels = lambda path, digest: gray
        try:
            return self._features_of(m, row, p, gray, reflected_needed)
        finally:
            del m._pixels

    def _features_of(self, m, row, p, gray, reflected_needed):
        p.shape = gray.shape
        p.digest = hashlib.sha256(np.ascontiguousarray(gray).tobytes()).hexdigest()
        regions = row.get("text_regions") or {}
        kwargs = dict(text_path=regions.get("path"), text_sha=regions.get("sha256"))
        try:
            _, (pts, des), _ = m._features(row["image_path"], row["pixel_sha256"], **kwargs)
            p.n = len(pts)
            p.des = None if des is None else np.asarray(des, np.float32)
        except Exception as exc:  # noqa: BLE001
            p.err = _wrap(exc)
        if reflected_needed:
            try:
                _, (pts, des), _ = m._features(row["image_path"], row["pixel_sha256"], True, **kwargs)
                p.n_r = len(pts)
                p.des_r = None if des is None else np.asarray(des, np.float32)
            except Exception as exc:  # noqa: BLE001
                p.err_r = _wrap(exc)
        return p

    #: Source-group sizes tried when tiling a batch, and what one extra device
    #: call is worth in (source x target) combinations. A tile's counts are
    #: the same numbers the whole matrix holds -- each (query, key) count is
    #: independent of every other -- so tiling changes cost, never an outcome.
    TILE_SOURCES = (256, 64, 16)
    CALL_COST = 5000

    def _tiles(self, pairs, src_pos, tgt_pos):
        """(source positions, target positions) tiles covering every pair.

        `survivors_dense` computes EVERY source x target combination. A batch
        whose pairs fill that rectangle (row-major enumeration: a few sources,
        each against thousands of targets) is one tile, as before. A sparse
        batch -- content pairs within one paper, pairs touching a content
        panel that several papers share, a retrieval shortlist -- would pay
        for combinations nobody asked about (MEASURED 2026-10-01 on 63
        papers: 3.8M combinations for 1.44M content pairs, against 1.7M for
        the row enumeration). Groups of consecutive sources, each against
        the union of its own targets, are used when they cost less."""
        by_source: dict[int, set] = {}
        for a, b in pairs:
            by_source.setdefault(src_pos[a], set()).add(tgt_pos[b])
        order = sorted(by_source)
        whole = [(order, sorted(set().union(*by_source.values())))]
        best = (len(order) * len(whole[0][1]) + self.CALL_COST, whole)
        for size in self.TILE_SOURCES:
            if size >= len(order):
                continue
            tiles = []
            for s in range(0, len(order), size):
                chunk = order[s:s + size]
                tiles.append((chunk, sorted(set().union(*(by_source[i] for i in chunk)))))
            cost = sum(len(c) * len(t) for c, t in tiles) + self.CALL_COST * len(tiles)
            if cost < best[0]:
                best = (cost, tiles)
        self.stats["tiles"] += len(best[1])
        self.stats["combinations"] += sum(len(c) * len(t) for c, t in best[1])
        return best[1]

    def _dense(self, bank, queries, targets, tiles):
        """Counts [sources, targets] and survivor lists keyed by (source
        position, target position), tile by tile. Combinations outside every
        tile stay 0 and are never read: each pair lies in its source's tile."""
        counts = np.zeros((len(queries), len(targets)), np.int64)
        lists = {}
        for rows, cols in tiles:
            sub, found = bank.survivors_dense([queries[i] for i in rows], [targets[j] for j in cols],
                                              self.ratio, floor=self.floor)
            counts[np.ix_(rows, cols)] = sub
            for (qi, kj), value in found.items():
                lists[(rows[qi], cols[kj])] = value
        return counts, lists

    def outcomes(self, batch, verify):
        """Outcomes for `batch` (a list of (a, b) row indices), in batch order.
        `verify(pairs, goods)` returns the CPU verifier's outcomes for a
        sub-list; `goods[k]` is {reflected: survivor arrays} for pair k, or
        None (identical pixels: no features are read)."""
        t0 = time.perf_counter()
        as_b = {b for _, b in batch}
        wanted = sorted({i for pair in batch for i in pair})
        with ThreadPoolExecutor(self.threads) as pool:
            prepared = dict(zip(wanted, pool.map(lambda i: self._prepare(i, i in as_b), wanted)))
        t1 = time.perf_counter()

        # Pairs that reach the descriptor gate at all.
        decided: dict[int, tuple] = {}
        to_match: list[int] = []
        for k, (a, b) in enumerate(batch):
            pa, pb = prepared[a], prepared[b]
            err = pa.pix_err or pb.pix_err
            if err:
                decided[k] = (None, err)
                continue
            if pa.shape == pb.shape and pa.digest == pb.digest:
                continue                      # identical pixels: the verifier's own branch
            err = pa.err or pb.err or pb.err_r
            if err:
                decided[k] = (None, err)
                continue
            to_match.append(k)

        # Survivor counts, both orientations, one bank per orientation.
        sources = sorted({batch[k][0] for k in to_match})
        targets = sorted({batch[k][1] for k in to_match})
        src_pos = {a: i for i, a in enumerate(sources)}
        tgt_pos = {b: j for j, b in enumerate(targets)}
        counts_n = counts_r = None
        lists_n = lists_r = {}
        if to_match:
            def usable(n, des):
                return des if (des is not None and n >= 2) else None
            q = [usable(prepared[a].n, prepared[a].des) for a in sources]
            tiles = self._tiles([batch[k] for k in to_match], src_pos, tgt_pos)
            bank_n = self.gpu.bank({t: usable(prepared[t].n, prepared[t].des) for t in targets})
            try:
                counts_n, lists_n = self._dense(bank_n, q, targets, tiles)
            finally:
                bank_n.close()
            bank_r = self.gpu.bank({t: usable(prepared[t].n_r, prepared[t].des_r) for t in targets})
            try:
                counts_r, lists_r = self._dense(bank_r, q, targets, tiles)
            finally:
                bank_r.close()
        t2 = time.perf_counter()
        matched = set(to_match)
        ruled_out = identical = 0
        survivors, goods = [], []
        none = (np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32))
        for k in range(len(batch)):
            if k in decided:
                continue
            a, b = batch[k]
            if k in matched:
                i, j = src_pos[a], tgt_pos[b]
                if max(counts_n[i, j], counts_r[i, j]) < self.floor:
                    decided[k] = ([], None)
                    ruled_out += 1
                    continue
                goods.append({False: lists_n.get((i, j), none), True: lists_r.get((i, j), none)})
            else:
                identical += 1
                goods.append(None)
            survivors.append(k)
        if survivors:
            verified = verify([batch[k] for k in survivors], goods)
            for k, outcome in zip(survivors, verified):
                decided[k] = outcome
        t3 = time.perf_counter()
        s = self.stats
        s["batches"] += 1
        s["pairs"] += len(batch)
        s["ruled_out"] += ruled_out
        s["verified"] += len(survivors)
        s["identical_pixels"] += identical
        s["failed"] += sum(1 for o in decided.values() if o[1] is not None)
        for name, dt in (("prepare", t1 - t0), ("match", t2 - t1), ("verify", t3 - t2)):
            s["seconds"][name] = round(s["seconds"][name] + dt, 3)
        return [decided[k] for k in range(len(batch))]
