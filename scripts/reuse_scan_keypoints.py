#!/usr/bin/env python
"""Step 2: keypoint-voting scan on a SUBSET that fits in memory.

Whole chunks are drawn in a seeded order until the subset holds about
`--panels` searched panels. Every panel of the subset queries every other one,
with its stored descriptors and with their mirrored rearrangement
(`corpus_index.mirror_descriptors`), through `corpus_index.search`.

Memory: the database is sent to the GPU one CELL GROUP at a time. `search`
compares only inside a cell and caps neighbours per probed cell, so splitting
the cells into groups gives the same hits as one call; a query's probes
outside the group are pointed at a cell that does not exist there. Scores
(`directed_scores`) are computed per query batch, which holds whole panels.
Normal and mirrored votes are scored SEPARATELY, so a pair says which found it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import reuse_scan_common as C  # noqa: E402

GPU_CAP_GB = 4.5
KEEP_SCORE = 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--groups", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4_000_000, help="query descriptors per batch")
    ap.add_argument("--cells", type=int, default=16384)
    args = ap.parse_args()
    if not C.GO_FILE.exists():
        print("SCAN_GO is absent: no GPU work")
        return 2
    import torch

    from metascience_observatory_image_analysis.image_forensics import corpus_index as ci
    from metascience_observatory_image_analysis.image_forensics.cross_retrieval import PARAMETERS
    torch.cuda.set_per_process_memory_fraction(GPU_CAP_GB * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    s = C.Scan()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(s.chunks))
    per_chunk = np.bincount(s.panel_chunk[s.searched], minlength=len(s.chunks))
    take = order[:int(np.searchsorted(np.cumsum(per_chunk[order]), args.panels)) + 1]
    # Search policy: exact-only classes (Blots) are not nominated by keypoints,
    # so their descriptors are not loaded. The chunk draw is unchanged.
    from metascience_observatory_image_analysis.image_forensics import corpus_search_policy as policy
    fuzzy = policy.fuzzy_mask(s.panel_cls, C.CLASS_NAMES)
    drawn = np.isin(s.panel_chunk, take) & s.searched
    in_subset = drawn & fuzzy
    withheld = {"date": policy.POLICY_DATE, "exact_only_classes": sorted(policy.EXACT_ONLY_CLASSES),
                "panels_withheld": int((drawn & ~fuzzy).sum()),
                "descriptors_not_loaded": int(s.panel_ndesc[drawn & ~fuzzy].sum())}
    print("policy:", json.dumps(withheld), flush=True)
    panels = np.flatnonzero(in_subset)                    # global panel ids, ascending
    lengths = s.panel_ndesc[panels].astype(np.int64)
    starts = np.r_[0, np.cumsum(lengths)]
    cache = C.OUT / "kp_cache"
    cache.mkdir(exist_ok=True)
    db_file = cache / f"db_seed{args.seed}_{len(panels)}.npy"
    if db_file.exists():
        db = np.load(db_file)
    else:
        db = np.empty((int(starts[-1]), 128), np.uint8)
        for c in np.sort(take):
            rows = np.flatnonzero(s.panel_chunk[panels] == c)
            if not len(rows):
                continue
            d, cid = s.chunks[int(c)]
            z = np.load(C.SHARD_DIRS[d] / f"{cid}.npz")
            desc, ds = z["desc"], z["desc_start"]
            for r in rows:
                pr = int(s.panel_row[panels[r]])
                db[starts[r]:starts[r + 1]] = desc[ds[pr]:ds[pr + 1]]
        np.save(db_file, db)
    n = len(panels)
    owner = np.repeat(np.arange(n), lengths)
    papers = s.panel_paper[panels]
    print(f"subset: {len(take)} chunks, {n} panels, {len(db)} descriptors, "
          f"{len(np.unique(papers))} papers, loaded in {time.time() - t0:.0f}s", flush=True)

    n_cells = args.cells
    cell_file = cache / f"cells{n_cells}_seed{args.seed}_{len(panels)}.npz"
    if cell_file.exists():
        cent, db_cell = np.load(cell_file)["cent"], np.load(cell_file)["db_cell"]
    else:
        cent = ci.train_cells(db, n_cells, device="cuda", seed=args.seed)
        db_cell = ci.assign(db, cent, 1, device="cuda", block=32768)[:, 0]
        np.savez(cell_file, cent=cent, db_cell=db_cell)
    # cell groups of about equal descriptor count
    counts = np.bincount(db_cell, minlength=n_cells)
    edges = np.searchsorted(np.cumsum(counts), np.linspace(0, len(db), args.groups + 1)[1:-1])
    group_of_cell = np.searchsorted(edges, np.arange(n_cells), side="right")
    group_rows = [np.flatnonzero(group_of_cell[db_cell] == g) for g in range(args.groups)]
    print("cells trained and assigned", round(time.time() - t0), "s; group sizes",
          [len(g) for g in group_rows], flush=True)
    nowhere = np.int32(1 << 30)

    out = {"normal": [[], [], []], "mirrored": [[], [], []]}
    hits_total = {"normal": 0, "mirrored": 0}
    # batches of whole panels
    bounds = [0]
    while bounds[-1] < n:
        end = int(np.searchsorted(starts, starts[bounds[-1]] + args.batch, side="right")) - 1
        bounds.append(min(n, max(end, bounds[-1] + 1)))
    for bi, (p0, p1) in enumerate(zip(bounds[:-1], bounds[1:])):
        q_base = db[starts[p0]:starts[p1]]
        q_owner = owner[starts[p0]:starts[p1]]
        if not len(q_base):
            continue
        for mode in ("normal", "mirrored"):
            q = q_base if mode == "normal" else ci.mirror_descriptors(q_base)
            probes = ci.assign(q, cent, PARAMETERS["nprobe"], device="cuda", block=32768)
            qi_all, hit_all = [], []
            for g in range(args.groups):
                pc = np.where(group_of_cell[probes] == g, probes, nowhere)
                rows = group_rows[g]
                tg = time.time()
                qi, hit, _ = ci.search(db[rows], owner[rows], db_cell[rows], q, q_owner, pc, papers,
                                       device="cuda", budget=1 << 25)
                if bi == 0:
                    print(f"  {mode} group {g}: {time.time() - tg:.1f}s, {len(qi)} hits", flush=True)
                qi_all.append(qi)
                hit_all.append(hit)
                torch.cuda.empty_cache()
            qi, hit = np.concatenate(qi_all), np.concatenate(hit_all)
            hits_total[mode] += len(qi)
            tg = time.time()
            a, b, sc = ci.directed_scores(qi, hit, q_owner, n)
            if bi == 0:
                print(f"  {mode} scores: {time.time() - tg:.1f}s, {len(sc)} directed pairs", flush=True)
            keep = sc >= KEEP_SCORE
            out[mode][0].append(a[keep].astype(np.int32))
            out[mode][1].append(b[keep].astype(np.int32))
            out[mode][2].append(sc[keep].astype(np.float32))
        print(f"batch {bi + 1}/{len(bounds) - 1} panels {p1}/{n} {time.time() - t0:.0f}s "
              f"gpu {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
    save = {"panels": panels}
    report = {"seed": args.seed, "chunks": int(len(take)), "panels": int(n), "descriptors": int(len(db)),
              "panels_with_descriptors": int((lengths > 0).sum()),
              "panels_with_15plus_descriptors": int((lengths >= 15).sum()),
              "papers": int(len(np.unique(papers))), "cells": n_cells, "parameters": PARAMETERS,
              "by_class": {C.class_name(c): int((s.panel_cls[panels] == c).sum()) for c in (-1, 0, 2, 3, 4)},
              "kept_score_floor": KEEP_SCORE, "hits": hits_total, "policy": withheld}
    for mode in out:
        a, b, sc = (np.concatenate(x) for x in out[mode])
        save[f"{mode}_a"], save[f"{mode}_b"], save[f"{mode}_score"] = panels[a], panels[b], sc
        report[mode] = {"directed_pairs_at_or_above_" + str(f): int((sc >= f).sum()) for f in (KEEP_SCORE,) + C.KP_FLOORS}
    np.savez(C.OUT / "kp_pairs.npz", **save)
    report["seconds"] = round(time.time() - t0, 1)
    report["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (C.OUT / "keypoints.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
