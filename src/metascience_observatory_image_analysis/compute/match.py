"""Exact 2-NN ratio-test survivor counts for SIFT descriptors, on an accelerator.

The cross-paper stage spends almost all of its time in `cv2.BFMatcher`
2-NN searches whose answer is "fewer than 15 ratio-test survivors, no match"
(`image_analysis._match_once` returns before RANSAC). This module answers that
question for many descriptor sets at once on a GPU, and answers it EXACTLY:

* OpenCV's float SIFT descriptors are whole numbers 0..255, so every squared
  L2 distance is an integer below 2^24 (128 * 255^2 * 2 < 16,777,216). A
  float32 matrix product with TF32 OFF is therefore exact in any summation
  order, and so is ||a||^2 + ||b||^2 - 2 a.b.
* OpenCV ranks by the float32 square root of that integer; distinct integers
  in range never share a float32 root, so the two smallest SQUARED distances
  give the two smallest distances, ties included (only the values matter for a
  count, not which neighbour wins a tie).
* `sqrt` is taken in float64 and rounded to float32, which is the correctly
  rounded float32 root (53 >= 2*24 + 2, so double rounding is innocuous) --
  the value OpenCV's `std::sqrt(float)` gives. The ratio test is then the
  Python one, in float64: `d1 < ratio * d2`.

Anything that breaks those premises (non-integer descriptors, as RootSIFT
modes produce; values above 255) raises `NotExact` and the caller keeps the
CPU path. The machine-local qualification (`calibrate`) proves equality with
`cv2.BFMatcher` on real descriptors before `auto` uses a device.

Portability: CUDA does the whole tail on the device. MPS has no float64, so
the two smallest squared distances come back to the CPU and numpy finishes
(float32 sqrt is IEEE correctly rounded there). CPU never imports torch.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np

ALGORITHM = {"algorithm": "exact_bruteforce_l2_2nn_ratio_count", "distance": "float32_integer",
             "sqrt": "float64_rounded_float32", "tf32": False, "survivor_lists": True,
             "version": 2}

#: Working memory one matcher may hold on its device, before the host lease.
DEFAULT_WORK_BYTES = 2 * 1024 ** 3
_MAX_DESCRIPTOR = 255.0


class NotExact(ValueError):
    """The exactness premises do not hold for these descriptors."""


def exact_descriptors(values: Optional[np.ndarray]) -> bool:
    if values is None or len(values) == 0:
        return True
    v = np.asarray(values)
    if v.dtype != np.float32 or v.ndim != 2:
        return False
    return bool(np.all(v >= 0) and np.all(v <= _MAX_DESCRIPTOR) and np.all(np.floor(v) == v))


def cpu_good(query, train, ratio: float):
    """The reference survivor LIST: `_good_matches(..., mode='plain')` as
    (queryIdx, trainIdx, distance) arrays, in OpenCV's order."""
    import cv2
    if query is None or train is None or len(query) == 0 or len(train) == 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(query, train, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    return (np.array([m.queryIdx for m in good], np.int32),
            np.array([m.trainIdx for m in good], np.int32),
            np.array([m.distance for m in good], np.float32))


def as_dmatches(lists):
    """cv2.DMatch objects for a survivor list, as `_good_matches` returns them.

    A survivor's nearest neighbour is UNIQUE (d1 < ratio * d2 < d2), so its
    trainIdx cannot depend on how either implementation breaks ties."""
    import cv2
    qi, ti, d = lists
    return [cv2.DMatch(int(q), int(t), float(x)) for q, t, x in zip(qi, ti, d)]


def cpu_survivors(query, trains, ratio: float) -> np.ndarray:
    """The reference: exactly what `_good_matches(..., mode='plain')` counts."""
    import cv2
    out = np.zeros(len(trains), np.int64)
    if query is None or len(query) == 0:
        return out
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for k, train in enumerate(trains):
        if train is None or len(train) == 0:
            continue
        knn = matcher.knnMatch(query, train, k=2)
        out[k] = sum(1 for pair in knn if len(pair) == 2
                     and pair[0].distance < ratio * pair[1].distance)
    return out


class Matcher:
    """Exact survivor counts on one torch device ('cuda:N' or 'mps').

    Holds a host-wide device lease for its working memory, so it shares the
    GPU with the CRAFT broker instead of racing it. `close()` releases it."""

    def __init__(self, device: str, *, work_bytes: Optional[int] = None):
        import torch
        self.torch = torch
        self.device = device
        self.kind = device.split(":")[0]
        if self.kind == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
        self.work_bytes = int(work_bytes or os.environ.get("METASCIENCE_MATCH_WORK_BYTES")
                              or DEFAULT_WORK_BYTES)
        self._lease = None
        self._reserve()

    # -- memory --------------------------------------------------------------
    def _reserve(self):
        if self.kind != "cuda":
            return
        from .devices import discover
        from .contracts import DeviceBudget
        from .leases import HostLeases
        report = discover()
        dev = next((d for d in report["devices"] if d["device"] == self.device), None)
        if dev is None:
            raise RuntimeError(f"match: {self.device} not present")
        # The ceiling is judged on TOTAL memory, as the broker judges it: other
        # holders' leases are subtracted by `reserve_device` itself, so a
        # ceiling from current free memory would count the broker twice. What
        # is free right now must still cover the request (non-leasing apps).
        budget = DeviceBudget.resolve(dev["total_bytes"], dev["total_bytes"])
        free_now = max(0, dev["free_bytes"] - budget.reserve_bytes)
        self.work_bytes = min(self.work_bytes, budget.ceiling_bytes // 4, free_now)
        if self.work_bytes < 128 * 1024 ** 2:
            raise MemoryError(f"match: under 128 MiB free on {self.device}")
        key = f"match-{os.getpid()}-{id(self)}"
        if not HostLeases().reserve_device(key, os.getpid(), dev.get("uuid") or self.device,
                                           self.work_bytes, budget.ceiling_bytes):
            raise MemoryError(f"match: no device memory for {self.work_bytes} bytes on {self.device}")
        self._lease = key

    def close(self):
        if self._lease is not None:
            from .leases import HostLeases
            HostLeases().release(self._lease)
            self._lease = None
        if self.kind == "cuda":
            self.torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- resident descriptor bank (the batched cross-paper path) ------------
    def bank(self, sets: dict) -> "DescriptorBank":
        """Upload descriptor sets once (uint8, bucketed by length) so many
        queries can be matched against them without re-uploading."""
        return DescriptorBank(self, sets)

    def _counts(self, q, qn, b, lengths, ratio):
        """Survivor counts of one query [n,128] float32 against a padded
        train block b [T,M,128] float32 with true `lengths` [T]."""
        torch = self.torch
        mmax = b.shape[1]
        bn = (b * b).sum(-1)
        d2 = qn[None, :, None] + bn[:, None, :] - 2.0 * torch.matmul(q[None], b.transpose(1, 2))
        pad = torch.arange(mmax, device=self.device)[None, :] >= lengths[:, None]
        d2 = d2.masked_fill(pad[:, None, :], float("inf"))
        two = torch.topk(d2, 2, dim=-1, largest=False, sorted=True).values
        if self.kind == "cuda":
            if not bool(torch.all(two == torch.round(two))):
                raise NotExact("non-integer squared distance on device")
            s = torch.sqrt(two.to(torch.float64)).to(torch.float32).to(torch.float64)
            return (s[..., 0] < ratio * s[..., 1]).sum(-1).cpu().numpy()
        host = two.cpu().numpy()
        if not np.all(host == np.round(host)):
            raise NotExact("non-integer squared distance on device")
        s = np.sqrt(host.astype(np.float32)).astype(np.float64)
        return (s[..., 0] < ratio * s[..., 1]).sum(-1)

    # -- the kernel ----------------------------------------------------------
    def survivors(self, query, trains, ratio: float) -> np.ndarray:
        """Ratio-test survivor count of `query` against each of `trains`.

        Equal to `cpu_survivors(query, trains, ratio)` element for element."""
        torch = self.torch
        out = np.zeros(len(trains), np.int64)
        if query is None or len(query) == 0:
            return out
        if not exact_descriptors(query):
            raise NotExact("query descriptors are not integers in 0..255")
        live = []
        for k, t in enumerate(trains):
            if t is None or len(t) < 2:
                continue          # knnMatch yields < 2 neighbours: no survivor
            if not exact_descriptors(t):
                raise NotExact("train descriptors are not integers in 0..255")
            live.append(k)
        if not live:
            return out
        live.sort(key=lambda k: len(trains[k]))
        q = torch.from_numpy(np.ascontiguousarray(query, np.float32)).to(self.device)
        qn = (q * q).sum(1)
        n = len(query)
        start = 0
        while start < len(live):
            # Grow the chunk while its padded tensors fit the working budget:
            # dot + d2 (float32) and the padded train block, per element.
            stop = start + 1
            while stop < len(live):
                m = len(trains[live[stop]])
                if (stop - start + 1) * m * (n * 8 + 128 * 4) > self.work_bytes:
                    break
                stop += 1
            chunk = live[start:stop]
            mmax = len(trains[chunk[-1]])
            block = np.zeros((len(chunk), mmax, trains[chunk[0]].shape[1]), np.float32)
            lengths = np.empty(len(chunk), np.int64)
            for r, k in enumerate(chunk):
                block[r, :len(trains[k])] = trains[k]
                lengths[r] = len(trains[k])
            b = torch.from_numpy(block).to(self.device)
            bn = (b * b).sum(-1)                                   # [T, M]
            d2 = qn[None, :, None] + bn[:, None, :] - 2.0 * torch.matmul(q[None], b.transpose(1, 2))
            pad = torch.arange(mmax, device=self.device)[None, :] >= \
                torch.from_numpy(lengths).to(self.device)[:, None]
            d2 = d2.masked_fill(pad[:, None, :], float("inf"))
            two = torch.topk(d2, 2, dim=-1, largest=False, sorted=True).values   # [T, n, 2]
            if self.kind == "cuda":
                if not bool(torch.all(two == torch.round(two))):
                    raise NotExact("non-integer squared distance on device")
                s = torch.sqrt(two.to(torch.float64)).to(torch.float32).to(torch.float64)
                counts = (s[..., 0] < ratio * s[..., 1]).sum(-1).cpu().numpy()
            else:
                host = two.cpu().numpy()
                if not np.all(host == np.round(host)):
                    raise NotExact("non-integer squared distance on device")
                s = np.sqrt(host.astype(np.float32)).astype(np.float64)
                counts = (s[..., 0] < ratio * s[..., 1]).sum(-1)
            for r, k in enumerate(chunk):
                out[k] = int(counts[r])
            start = stop
        return out


class DescriptorBank:
    """Descriptor sets resident on the device, bucketed by length.

    Stored as uint8 (the descriptors ARE integers 0..255, checked on entry):
    a 2000x128 set is 256 KB, so a batch's ten thousand panels fit in a few
    GB beside the CRAFT model. Chunks are widened to float32 only inside the
    working budget while matching."""

    #: Bucket upper bounds: padding waste is at most 25% of a bucket's rows.
    _GROWTH = 1.25

    def __init__(self, matcher: Matcher, sets: dict):
        torch = matcher.torch
        self.m = matcher
        self.where: dict = {}          # key -> (bucket, row, length)
        self.buckets: list = []        # (uint8 tensor [K,M,128], lengths tensor [K], M)
        live = {}
        for key, values in sets.items():
            if values is None or len(values) < 2:
                continue
            if not exact_descriptors(values):
                raise NotExact(f"descriptors for {key!r} are not integers in 0..255")
            live[key] = values
        order = sorted(live, key=lambda k: len(live[k]))
        i = 0
        while i < len(order):
            first = len(live[order[i]])
            cap = max(first, int(math.ceil(first * self._GROWTH)))
            j = i
            while j < len(order) and len(live[order[j]]) <= cap:
                j += 1
            keys = order[i:j]
            mmax = len(live[keys[-1]])
            block = np.zeros((len(keys), mmax, 128), np.uint8)
            lengths = np.empty(len(keys), np.int64)
            for r, k in enumerate(keys):
                block[r, :len(live[k])] = live[k]
                lengths[r] = len(live[k])
                self.where[k] = (len(self.buckets), r, len(live[k]))
            self.buckets.append((torch.from_numpy(block).to(matcher.device),
                                 torch.from_numpy(lengths).to(matcher.device), mmax))
            i = j

    def survivors(self, query, keys, ratio: float) -> np.ndarray:
        """Survivor counts of `query` against the banked sets named by `keys`
        (0 for a key holding fewer than two descriptors, as knnMatch gives)."""
        torch = self.m.torch
        out = np.zeros(len(keys), np.int64)
        if query is None or len(query) == 0:
            return out
        if not exact_descriptors(query):
            raise NotExact("query descriptors are not integers in 0..255")
        per_bucket: dict = {}
        for pos, key in enumerate(keys):
            loc = self.where.get(key)
            if loc is not None:
                per_bucket.setdefault(loc[0], []).append((pos, loc[1]))
        if not per_bucket:
            return out
        q = torch.from_numpy(np.ascontiguousarray(query, np.float32)).to(self.m.device)
        qn = (q * q).sum(1)
        n = len(query)
        for b_idx, members in per_bucket.items():
            block, lengths, mmax = self.buckets[b_idx]
            per_row = mmax * (n * 8 + 128 * 4)
            step = max(1, int(self.m.work_bytes // max(1, per_row)))
            for s in range(0, len(members), step):
                part = members[s:s + step]
                rows = torch.tensor([r for _, r in part], device=self.m.device)
                b = block.index_select(0, rows).to(torch.float32)
                counts = self.m._counts(q, qn, b, lengths.index_select(0, rows), ratio)
                for (pos, _), c in zip(part, counts):
                    out[pos] = int(c)
        return out

    def survivors_dense(self, queries: list, keys: list, ratio: float, floor=None):
        """Counts for EVERY (query, key) combination: an [S, len(keys)] matrix.

        All query sets are stacked into one matrix, so each chunk of banked
        sets costs one large product instead of one per query -- the shape of
        a cross-paper batch (a few sources against thousands of targets).
        Identical, element for element, to calling `survivors` per query.

        With `floor`, also returns the survivor LISTS (`cpu_good`'s arrays)
        of every combination with at least `floor` survivors, keyed
        (query index, key position): the CPU verifier then skips its own
        2-NN search for exactly the pairs it still has to verify."""
        torch = self.m.torch
        out = np.zeros((len(queries), len(keys)), np.int64)
        lists: dict = {}
        live = [(i, q) for i, q in enumerate(queries) if q is not None and len(q)]
        if not live or not keys:
            return out if floor is None else (out, lists)
        for i, q in live:
            if not exact_descriptors(q):
                raise NotExact(f"query {i} descriptors are not integers in 0..255")
        widest = max((m for _, _, m in self.buckets), default=0)
        n_desc = sum(len(q) for _, q in live)
        if len(live) > 1 and widest * n_desc * 12 > self.m.work_bytes:
            # One target row of the stacked product would exceed the working
            # budget (a large batch on a small GPU): halve the queries. Each
            # query's answer is independent of its neighbours, so this is exact.
            half = len(live) // 2
            for group in (live[:half], live[half:]):
                idx = [i for i, _ in group]
                sub = self.survivors_dense([q for _, q in group], keys, ratio, floor)
                counts, found = (sub, {}) if floor is None else sub
                out[idx] = counts
                for (gi, pos), value in found.items():
                    lists[(idx[gi], pos)] = value
            return out if floor is None else (out, lists)
        stacked = np.concatenate([np.asarray(q, np.float32) for _, q in live])
        ends = np.cumsum([len(q) for _, q in live])
        Q = torch.from_numpy(stacked).to(self.m.device)
        qn = (Q * Q).sum(1)
        nq = len(stacked)
        ends_t = torch.from_numpy(ends - 1).to(self.m.device)
        per_bucket: dict = {}
        for pos, key in enumerate(keys):
            loc = self.where.get(key)
            if loc is not None:
                per_bucket.setdefault(loc[0], []).append((pos, loc[1]))
        rows_of = [i for i, _ in live]
        for b_idx, members in per_bucket.items():
            block, lengths, mmax = self.buckets[b_idx]
            per_row = mmax * nq * 12 + mmax * 128 * 4
            step = max(1, int(self.m.work_bytes // max(1, per_row)))
            for s in range(0, len(members), step):
                part = members[s:s + step]
                rows = torch.tensor([r for _, r in part], device=self.m.device)
                b = block.index_select(0, rows).to(torch.float32)
                lens = lengths.index_select(0, rows)
                bn = (b * b).sum(-1)
                d2 = qn[None, :, None] + bn[:, None, :] - 2.0 * torch.matmul(Q[None], b.transpose(1, 2))
                pad = torch.arange(mmax, device=self.m.device)[None, :] >= lens[:, None]
                d2 = d2.masked_fill(pad[:, None, :], float("inf"))
                top = torch.topk(d2, 2, dim=-1, largest=False, sorted=True)
                two = top.values                                                    # [t, nq, 2]
                del d2
                if self.m.kind == "cuda":
                    if not bool(torch.all(two == torch.round(two))):
                        raise NotExact("non-integer squared distance on device")
                    sq = torch.sqrt(two.to(torch.float64)).to(torch.float32).to(torch.float64)
                    mask = sq[..., 0] < ratio * sq[..., 1]                             # [t, nq]
                    csum = mask.to(torch.int64).cumsum(1).index_select(1, ends_t)     # [t, S]
                    per_q = torch.diff(csum, dim=1, prepend=torch.zeros_like(csum[:, :1]))
                    per_q = per_q.cpu().numpy()
                else:
                    host = two.cpu().numpy()
                    if not np.all(host == np.round(host)):
                        raise NotExact("non-integer squared distance on device")
                    sq = np.sqrt(host.astype(np.float32)).astype(np.float64)
                    mask = sq[..., 0] < ratio * sq[..., 1]
                    csum = mask.astype(np.int64).cumsum(1)[:, ends - 1]
                    per_q = np.diff(csum, axis=1, prepend=0)
                for (pos, _), counts in zip(part, per_q):
                    out[rows_of, pos] = counts
                if floor is not None:
                    self._collect(lists, part, per_q, floor, mask, top.indices[..., 0], sq,
                                  ends, rows_of)
        return out if floor is None else (out, lists)

    @staticmethod
    def _collect(lists, part, per_q, floor, mask, nearest, sq, ends, rows_of):
        """Survivor lists of the combinations at or over `floor`, ascending
        queryIdx as `knnMatch` emits them. One host copy per chunk, and only
        when the chunk holds such a combination."""
        hits = np.argwhere(per_q >= floor)
        if not len(hits):
            return

        def host(x):
            return x if isinstance(x, np.ndarray) else x.cpu().numpy()

        mask, nearest, d1 = host(mask), host(nearest), host(sq[..., 0])
        for r, li in hits:
            lo = 0 if li == 0 else int(ends[li - 1])
            hi = int(ends[li])
            m = mask[r, lo:hi]
            lists[(rows_of[li], part[r][0])] = (np.flatnonzero(m).astype(np.int32),
                                                nearest[r, lo:hi][m].astype(np.int32),
                                                d1[r, lo:hi][m].astype(np.float32))

    def close(self):
        self.buckets.clear()
        self.where.clear()


def open_matcher(log=None):
    """The qualified accelerator matcher, or None (CPU path) -- with the reason.

    Returns (matcher_or_None, execution). Never raises for an absent or
    unqualified device in `auto`; an explicit device that fails raises."""
    from .devices import resolve
    execution = resolve("match")
    if execution.device == "cpu":
        return None, execution
    try:
        return Matcher(execution.device), execution
    except (MemoryError, RuntimeError, ImportError, OSError) as exc:
        if execution.requested != "auto":
            raise
        if log:
            log(f"match: {execution.device} unavailable ({type(exc).__name__}: {exc}); CPU path")
        from .contracts import Execution
        return None, Execution("auto", "cpu", "match", f"accelerator_failed: {exc}",
                               execution.runtime, False)


def calibrate(descriptor_sets, *, device="cuda:0", ratio=0.7, pairs=None, log=print) -> dict:
    """Prove `Matcher.survivors` == `cpu_survivors` on real descriptor sets.

    `descriptor_sets` is a list of float32 [n,128] arrays (SIFT, plain mode).
    Every set is matched against every other (or the given `pairs`), in both
    implementations; the comparison is exact, count for count."""
    import time
    sets = [np.ascontiguousarray(s, np.float32) for s in descriptor_sets]
    if pairs is None:
        pairs = [(i, j) for i in range(len(sets)) for j in range(len(sets)) if i != j]
    by_query: dict[int, list[int]] = {}
    for i, j in pairs:
        by_query.setdefault(i, []).append(j)
    t0 = time.perf_counter()
    cpu = {i: cpu_survivors(sets[i], [sets[j] for j in js], ratio) for i, js in by_query.items()}
    t_cpu = time.perf_counter() - t0
    with Matcher(device) as m:
        m.survivors(sets[0], sets[1:3], ratio)          # warm-up (kernel load)
        t0 = time.perf_counter()
        gpu = {i: m.survivors(sets[i], [sets[j] for j in js], ratio) for i, js in by_query.items()}
        t_gpu = time.perf_counter() - t0
        # The survivor LISTS the verifier is handed: every combination at or
        # over the candidate floor, from the dense path production uses.
        floor = 15
        bank = m.bank(dict(enumerate(sets)))
        keys = list(range(len(sets)))
        list_mismatches, n_lists = [], 0
        try:
            queries = sorted(by_query)
            for start in range(0, len(queries), 8):
                chunk = queries[start:start + 8]
                counts, found = bank.survivors_dense([sets[i] for i in chunk], keys, ratio, floor=floor)
                for ci, i in enumerate(chunk):
                    for j in by_query[i]:
                        if counts[ci, j] < floor:
                            continue
                        n_lists += 1
                        ref = cpu_good(sets[i], sets[j], ratio)
                        got = found.get((ci, j))
                        if got is None or any(not np.array_equal(x, y) for x, y in zip(ref, got)):
                            list_mismatches.append((i, j))
        finally:
            bank.close()
    mismatches = [(i, j, int(cpu[i][r]), int(gpu[i][r]))
                  for i, js in by_query.items() for r, j in enumerate(js) if cpu[i][r] != gpu[i][r]]
    mismatches += [(i, j, "survivor_list", None) for i, j in list_mismatches]
    report = {"passed": not mismatches, "status": "completed", "workload": "match",
              "algorithm": ALGORITHM, "unique_images": len(sets), "comparisons": len(pairs),
              "survivor_pairs": int(sum(int((c >= 15).sum()) for c in cpu.values())),
              "survivor_lists_compared": n_lists,
              "mismatches": mismatches[:50], "n_mismatches": len(mismatches),
              "seconds": {"cpu_single_thread": round(t_cpu, 3), device: round(t_gpu, 3)},
              "speedup": round(t_cpu / t_gpu, 2) if t_gpu else None, "ratio": ratio}
    log(f"match calibration: {len(pairs)} comparisons, {len(mismatches)} mismatches, "
        f"cpu {t_cpu:.1f}s vs {device} {t_gpu:.1f}s")
    return report
