#!/usr/bin/env python
"""Step 1: whole-panel fingerprint scan, routed by panel class.

  Blots       -> NOT SEARCHED here (corpus_search_policy, 2026-11-22: blots keep
                 only the exact / near-exact route, scripts/blot_exact_scan.py);
                 they are neither queries nor database entries of any route,
                 and the count withheld is in the report
  Microscopy  -> specialist_microscopy (queries and database: Microscopy panels)
  the rest    -> SSCD copy descriptor  (queries: Body Imaging, Flow Cytometry and
                 untyped panels; database: every searched panel the policy allows,
                 so a pair whose other side was typed Microscopy is still reachable)

Probe-flagged panels (panel_nonphoto >= 0.99) are neither queries nor database.
Top-k neighbours in OTHER papers (paper = PMCID number, so two versions of one
PMCID are one paper). Only the stored, upright fingerprints are searched:
mirrored and rotated copies are NOT covered here (the specialist models are
blind to in-between rotations, and no fingerprint of flipped pixels is stored);
they are covered only by the keypoint scan (reuse_scan_keypoints.py).

GPU memory is held under a hard per-process cap; a block that does not fit is
halved, never forced.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import reuse_scan_common as C  # noqa: E402

K = 10
GPU_CAP_GB = 4.5


def nearest_capped(ci, q, db, qp, dbp, block):
    import torch
    while True:
        try:
            return ci.nearest(q, db, K, query_paper=qp, db_paper=dbp, device="cuda", block=block), block
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if block <= 16:
                raise
            block //= 2
            print("  out of GPU memory: block ->", block, flush=True)


def main() -> int:
    if not C.GO_FILE.exists():
        print("SCAN_GO is absent: no GPU work")
        return 2
    import torch

    from metascience_observatory_image_analysis.image_forensics import corpus_index as ci
    torch.cuda.set_per_process_memory_fraction(GPU_CAP_GB * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    from metascience_observatory_image_analysis.image_forensics import corpus_search_policy as policy
    s = C.Scan()
    # Search policy: exact-only classes (Blots) are neither queries nor database
    # entries of any fingerprint route, and their specialist route is not run.
    fuzzy = policy.fuzzy_mask(s.panel_cls, C.CLASS_NAMES)
    routes = [r for r in C.ROUTES if policy.fuzzy_searchable({"blots": "Blots", "microscopy": "Microscopy"}.get(r))]
    report = {"k": K, "gpu_cap_gb": GPU_CAP_GB, "routes": {},
              "policy": {"date": policy.POLICY_DATE, "exact_only_classes": sorted(policy.EXACT_ONLY_CLASSES),
                         "routes_not_run": [r for r in C.ROUTES if r not in routes],
                         "scanned_panels_withheld": int((s.searched & ~fuzzy).sum()),
                         "withheld_by_class": {C.class_name(c): int((s.searched & ~fuzzy & (s.panel_cls == c)).sum())
                                               for c in sorted(set(s.panel_cls[s.searched & ~fuzzy].tolist()))}}}
    print("policy:", json.dumps(report["policy"]), flush=True)
    for route in routes:
        t = time.time()
        if route == "sscd":
            db_panel = np.flatnonzero(s.searched & fuzzy)
            emb = C.unit(np.load(C.OUT / "sscd_f16.npy", mmap_mode="r")[db_panel])
            is_query = np.asarray([C.route_of(c) == "sscd" for c in (-1, 0, 1, 2, 3, 4)])[s.panel_cls[db_panel] + 1]
            block = 192
        else:
            owners = np.load(C.OUT / f"{route}_panel.npy")
            ok = s.searched[owners] & fuzzy[owners]
            db_panel = owners[ok]
            emb = C.unit(np.load(C.OUT / f"{route}_f16.npy")[ok])
            is_query = np.ones(len(db_panel), bool)
            block = 512
        bad = ~np.isfinite(emb).all(axis=1)
        emb[bad] = 0
        papers = s.panel_paper[db_panel]
        q_rows = np.flatnonzero(is_query)
        print(route, "db", len(db_panel), "queries", len(q_rows), flush=True)
        idx = np.empty((len(q_rows), K), np.int64)
        sim = np.empty((len(q_rows), K), np.float32)
        step = 50_000
        for start in range(0, len(q_rows), step):
            rows = q_rows[start:start + step]
            (i_, s_), block = nearest_capped(ci, emb[rows], emb, papers[rows], papers, block)
            idx[start:start + step], sim[start:start + step] = i_, s_
            print(f"  {start + len(rows)}/{len(q_rows)} {time.time() - t:.0f}s "
                  f"gpu {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
        np.savez(C.OUT / f"nn_{route}.npz", query=db_panel[q_rows], idx=db_panel[idx], sim=sim)
        floors = {}
        for f in C.FLOORS[route]:
            m = sim >= f
            a = np.repeat(db_panel[q_rows], K)[m.ravel()]
            b = db_panel[idx].ravel()[m.ravel()]
            pairs = np.unique(np.minimum(a, b) * s.n + np.maximum(a, b))
            floors[str(f)] = {"directed_hits_capped_at_k": int(m.sum()), "queries_with_any": int(m.any(axis=1).sum()),
                              "queries_with_all_k_above": int(m.all(axis=1).sum()),
                              "unordered_pairs": int(len(pairs))}
        report["routes"][route] = {
            "database_panels": int(len(db_panel)), "query_panels": int(len(q_rows)),
            "non_finite_rows_zeroed": int(bad.sum()), "block": block, "seconds": round(time.time() - t, 1),
            "top1_cosine_percentiles": {str(p): round(float(np.percentile(sim[:, 0], p)), 3)
                                        for p in (50, 90, 99, 99.9)} if len(q_rows) else None,
            "floors": floors}
        print(json.dumps(report["routes"][route]), flush=True)
        del emb
        torch.cuda.empty_cache()
    report["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (C.OUT / "fingerprints.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
