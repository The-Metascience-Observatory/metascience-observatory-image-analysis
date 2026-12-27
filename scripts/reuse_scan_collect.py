#!/usr/bin/env python
"""Step 0 of the re-use test scan: snapshot the sealed chunks and collect the
per-panel table and the three fingerprint matrices (CPU and disk only).

A figure prepared twice (the two preparation folders were sampled with
different seeds) is kept ONCE, first occurrence in snapshot order.

Figures of an article whose KIND is not searched (news, editorial, commentary,
correction, protocol, preprint) are left out, counted by kind. The kind comes
from the shard row, else from the preparation folder's article_kinds.sqlite;
with neither it is unknown and the figure is KEPT and counted as kind_unknown.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import reuse_scan_common as C  # noqa: E402


def main() -> int:
    for folder in C.SHARD_DIRS:
        if not folder.is_dir() or not any(folder.glob("*.json")):
            raise SystemExit(f"No prepared shards in {folder}")
    C.OUT.mkdir(parents=True, exist_ok=True)
    config = C.OUT / "shard_paths.json"
    paths = [str(p) for p in C.SHARD_DIRS]
    if config.exists() and json.loads(config.read_text()) != paths:
        raise SystemExit("Shard paths changed. Use a fresh METASCIENCE_REUSE_ROOT.")
    if not config.exists():
        if (C.OUT / "chunks_snapshot.json").exists():
            raise SystemExit("Existing snapshot has no path record. Use a fresh METASCIENCE_REUSE_ROOT.")
        config.write_text(json.dumps(paths))
    snap = C.OUT / "chunks_snapshot.json"
    if snap.exists():
        chunks = json.loads(snap.read_text())
    else:
        chunks = [[d, p.stem] for d, root in enumerate(C.SHARD_DIRS) for p in sorted(root.glob("*.json"))
                  if not p.name.startswith(".")]
        snap.write_text(json.dumps(chunks))
    print("chunks", len(chunks), flush=True)
    fig_key, fig_md5, fig_status = [], [], {}
    seen: dict = {}
    cols = {k: [] for k in ("panel_chunk", "panel_row", "panel_fig", "panel_box", "panel_cls", "panel_conf",
                            "panel_keypoints", "panel_nonphoto", "panel_sha256", "panel_paper", "panel_ndesc")}
    sscd, blot, micro, blot_panel, micro_panel = [], [], [], [], []
    dup_figs = dup_panels = 0
    from metascience_observatory_image_analysis.image_forensics.corpus_article_kinds import EXCLUDED
    kinds = C.ArticleKinds()
    figs_by_kind, panels_by_kind = {}, {}
    n_panels = 0
    t0 = time.time()
    for ci, (d, cid) in enumerate(chunks):
        rec = json.loads((C.SHARD_DIRS[d] / f"{cid}.json").read_text())
        if rec["class_names"] and rec["class_names"] != C.CLASS_NAMES:
            raise SystemExit(f"class names differ in {cid}: {rec['class_names']}")
        z = np.load(C.SHARD_DIRS[d] / f"{cid}.npz")
        local_to_global = np.full(len(rec["figures"]), -1, np.int64)
        fig_kind = [kinds.of(d, f) for f in rec["figures"]]
        for i, f in enumerate(rec["figures"]):
            fig_status[f["status"].split(":")[0]] = fig_status.get(f["status"].split(":")[0], 0) + 1
            figs_by_kind[fig_kind[i]] = figs_by_kind.get(fig_kind[i], 0) + 1
            if fig_kind[i] in EXCLUDED:
                continue
            if f["key"] in seen:
                dup_figs += 1
                continue
            seen[f["key"]] = len(fig_key)
            local_to_global[i] = len(fig_key)
            fig_key.append(f["key"])
            fig_md5.append(f.get("md5") or "")
        pf = z["panel_fig"]
        keep = local_to_global[pf] >= 0
        for k in pf.tolist():
            panels_by_kind[fig_kind[k]] = panels_by_kind.get(fig_kind[k], 0) + 1
        left_out = np.asarray([k in EXCLUDED for k in fig_kind], bool)[pf] if len(pf) else np.zeros(0, bool)
        dup_panels += int((~keep & ~left_out).sum())
        rows = np.flatnonzero(keep)
        gfig = local_to_global[pf[rows]]
        cols["panel_chunk"].append(np.full(len(rows), ci, np.int32))
        cols["panel_row"].append(rows.astype(np.int32))
        cols["panel_fig"].append(gfig.astype(np.int32))
        cols["panel_box"].append(z["panel_box"][rows])
        cols["panel_cls"].append(z["panel_cls"][rows])
        cols["panel_conf"].append(z["panel_conf"][rows])
        cols["panel_keypoints"].append(z["panel_keypoints"][rows])
        cols["panel_nonphoto"].append(z["panel_nonphoto"][rows].astype(np.float32))
        cols["panel_sha256"].append(z["panel_sha256"][rows])
        cols["panel_paper"].append(np.asarray([C.paper_of(fig_key[g]) for g in gfig], np.int64))
        cols["panel_ndesc"].append(np.diff(z["desc_start"])[rows].astype(np.int32))
        if len(rows):
            sscd.append(z["copy_descriptor"][rows])
        new_index = np.full(len(pf), -1, np.int64)
        new_index[rows] = n_panels + np.arange(len(rows))
        for name, store, owners in (("blots", blot, blot_panel), ("microscopy", micro, micro_panel)):
            sp = z[f"specialist_{name}_panel"]
            if len(sp) and (new_index[sp] >= 0).any():
                ok = new_index[sp] >= 0
                store.append(z[f"specialist_{name}"][ok])
                owners.append(new_index[sp][ok])
        n_panels += len(rows)
        if ci % 50 == 0:
            print(ci, n_panels, round(time.time() - t0), flush=True)
    if not n_panels or not sscd:
        raise SystemExit("No usable panels with copy descriptors. Check preparation coverage.")
    arrays = {k: np.concatenate(v) for k, v in cols.items()}
    np.savez(C.OUT / "panels.npz", **arrays)
    np.save(C.OUT / "sscd_f16.npy", np.concatenate(sscd))
    for name, descriptors, owners in (("blots", blot, blot_panel), ("microscopy", micro, micro_panel)):
        vectors = np.concatenate(descriptors) if descriptors else np.empty((0, 0), dtype=np.float16)
        indices = np.concatenate(owners) if owners else np.empty(0, dtype=np.int64)
        np.save(C.OUT / f"{name}_f16.npy", vectors)
        np.save(C.OUT / f"{name}_panel.npy", indices)
    (C.OUT / "figures.json").write_text(json.dumps({"chunks": chunks, "fig_key": fig_key, "fig_md5": fig_md5}))
    cls, flag = arrays["panel_cls"], arrays["panel_nonphoto"] >= C.PROBE_FLAG
    summary = {"chunks": len(chunks), "figure_rows": int(sum(fig_status.values())), "figure_status": fig_status,
               "figures_distinct": len(fig_key), "figures_prepared_twice_dropped": dup_figs,
               "panels_dropped_with_them": dup_panels, "panels_kept": int(n_panels),
               # every figure row and every prepared panel, by its article's kind (kind_unknown: kept)
               "figure_rows_by_article_kind": figs_by_kind, "panels_by_article_kind": panels_by_kind,
               "figure_rows_left_out_by_article_kind": int(sum(v for k, v in figs_by_kind.items() if k in EXCLUDED)),
               "panels_left_out_by_article_kind": int(sum(v for k, v in panels_by_kind.items() if k in EXCLUDED)),
               "panels_probe_flagged": int(flag.sum()), "panels_searched": int((~flag).sum()),
               "papers": int(len(np.unique(arrays["panel_paper"]))),
               "searched_by_class": {C.class_name(c): int(((cls == c) & ~flag).sum()) for c in (-1, 0, 2, 3, 4)},
               "kept_by_class": {C.class_name(c): int((cls == c).sum()) for c in (-1, 0, 1, 2, 3, 4)},
               "specialist_rows": {"blots": int(sum(len(x) for x in blot_panel)),
                                   "microscopy": int(sum(len(x) for x in micro_panel))},
               "seconds": round(time.time() - t0)}
    (C.OUT / "collect.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
