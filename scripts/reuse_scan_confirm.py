#!/usr/bin/env python
"""Step 3: nominate, fetch pixels, confirm with the existing pair matcher.

    nominate   union of the fingerprint and keypoint nominations above their
               floors; counts with denominators; the seeded selection (cap)
    fetch      re-read each selected panel from the mirror, in path order, one
               thread, decoded as the preparation lane decoded it
    match      overlap_bench.match_pair (shipped tiers 3, 4, 6) on each pair,
               round-robin over the strata so a deadline cuts every stratum
               alike; resumable

CPU only. Candidates for review, never findings.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import reuse_scan_common as C  # noqa: E402

SOURCES = ("blots", "microscopy", "sscd", "kp")
KP_BANDS = (2.0, 4.0, 8.0, 16.0, 1e9)


def band_of(source: str, score: float) -> str:
    edges = KP_BANDS[:-1] if source == "kp" else C.FLOORS[source]
    lo = max([e for e in edges if score >= e], default=edges[0])
    return f"{source}>={lo:g}"


def nominate(args) -> int:
    s = C.Scan()
    n = s.n
    table: dict = {}

    def add(a, b, col, val):
        key = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
        order = np.lexsort((-val, key))
        key, val = key[order], val[order]
        first = np.ones(len(key), dtype=bool)
        first[1:] = key[1:] != key[:-1]
        table[col] = (key[first], val[first].astype(np.float32))

    from metascience_observatory_image_analysis.image_forensics import corpus_search_policy as policy
    fuzzy = policy.fuzzy_mask(s.panel_cls, C.CLASS_NAMES)
    route_class = {"blots": "Blots", "microscopy": "Microscopy"}
    counts: dict = {"fingerprints": {}, "keypoints": {},
                    "policy": {"date": policy.POLICY_DATE, "exact_only_classes": sorted(policy.EXACT_ONLY_CLASSES),
                               "routes_not_read": [], "pairs_withheld": {}}}
    for route in C.ROUTES:
        if not policy.fuzzy_searchable(route_class.get(route)):
            # exact-only class: its nominations are not read, even where an older scan wrote them
            counts["policy"]["routes_not_read"].append(route)
            table[route] = (np.zeros(0, np.int64), np.zeros(0, np.float32))
            continue
        z = np.load(C.OUT / f"nn_{route}.npz")
        k = z["idx"].shape[1]
        m = z["sim"] >= C.FLOORS[route][0]
        add(np.repeat(z["query"], k)[m.ravel()], z["idx"].ravel()[m.ravel()], route, z["sim"].ravel()[m.ravel()])
    z = np.load(C.OUT / "kp_pairs.npz")
    kp_panels = z["panels"]
    for mode in ("normal", "mirrored"):
        m = z[f"{mode}_score"] >= C.KP_FLOORS[0]
        add(z[f"{mode}_a"][m], z[f"{mode}_b"][m], f"kp_{mode}", z[f"{mode}_score"][m])
    # a pair with an exact-only panel on either side is not nominated by any fuzzy search
    for col, (k_, v_) in list(table.items()):
        ok = fuzzy[k_ // n] & fuzzy[k_ % n]
        counts["policy"]["pairs_withheld"][col] = int((~ok).sum())
        table[col] = (k_[ok], v_[ok])
    keys = np.unique(np.concatenate([v[0] for v in table.values()]))
    cols = {}
    for col, (k_, v_) in table.items():
        full = np.full(len(keys), np.nan, np.float32)
        full[np.searchsorted(keys, k_)] = v_
        cols[col] = full
    a, b = keys // n, keys % n
    cols["kp"] = np.fmax(cols["kp_normal"], cols["kp_mirrored"])
    same_md5 = np.asarray([bool(s.fig_md5[i]) and s.fig_md5[i] == s.fig_md5[j]
                           for i, j in zip(s.panel_fig[a], s.panel_fig[b])], dtype=bool)
    same_sha = (s.panel_sha256[a] == s.panel_sha256[b]).all(axis=1)
    cls_a, cls_b = s.panel_cls[a], s.panel_cls[b]

    def by_class(mask):
        out: dict = {}
        for x, y in zip(cls_a[mask], cls_b[mask]):
            name = " x ".join(sorted((C.class_name(x), C.class_name(y))))
            out[name] = out.get(name, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    for src in SOURCES:
        floors = C.KP_FLOORS if src == "kp" else C.FLOORS[src]
        block = {}
        for f in floors:
            m = cols[src] >= f
            block[f"{f:g}"] = {"pairs": int(m.sum()), "papers_pairs": int(len(np.unique(
                np.minimum(s.panel_paper[a[m]], s.panel_paper[b[m]]) * 10**9 + np.maximum(s.panel_paper[a[m]], s.panel_paper[b[m]])))),
                "byte_identical_figure_files": int((m & same_md5).sum()),
                "identical_panel_pixels": int((m & same_sha).sum()), "by_class": by_class(m)}
        counts["keypoints" if src == "kp" else "fingerprints"][src] = block
    kp_m = cols["kp"] >= C.KP_FLOORS[0]
    counts["keypoints"]["found_only_mirrored_at_2"] = int((kp_m & ~(cols["kp_normal"] >= 2)).sum())
    counts["keypoints"]["subset_panels"] = int(len(kp_panels))
    in_kp = np.zeros(n, bool)
    in_kp[kp_panels] = True
    both_in = in_kp[a] & in_kp[b]
    fp_any = np.zeros(len(keys), bool)
    for r in C.ROUTES:
        fp_any |= cols[r] >= C.FLOORS[r][0]
    counts["overlap_inside_keypoint_subset"] = {
        "fingerprint_pairs_with_both_panels_in_subset": int((fp_any & both_in).sum()),
        "of_which_also_keypoint_nominated": int((fp_any & both_in & kp_m).sum()),
        "keypoint_pairs": int(kp_m.sum()), "of_which_also_fingerprint_nominated": int((kp_m & fp_any).sum())}
    counts["union_pairs"] = int(len(keys))

    # ---- selection for confirmation
    rng = np.random.default_rng(args.seed)
    per = args.cap // len(SOURCES)
    chosen = np.zeros(len(keys), bool)
    stratum = np.full(len(keys), "", object)
    sel_report = {}
    for src in SOURCES:
        sc = cols[src]
        cand = np.flatnonzero(~np.isnan(sc) & (sc >= (C.KP_FLOORS[0] if src == "kp" else C.FLOORS[src][0])))
        top = cand[np.argsort(-sc[cand], kind="stable")][:per // 2]
        rest = np.setdiff1d(cand, top)
        bands = np.asarray([band_of(src, v) for v in sc[rest]], object)
        names = sorted(set(bands))
        picked = []
        quota = (per - len(top)) // max(1, len(names))
        for name in names:
            pool = rest[bands == name]
            picked.append(rng.choice(pool, min(quota, len(pool)), replace=False))
        picked = np.concatenate(picked) if picked else np.zeros(0, np.int64)
        for i in top:
            if not chosen[i]:
                stratum[i] = f"{src}:top"
        for i in picked:
            if not chosen[i] and not stratum[i]:
                stratum[i] = f"{src}:sample:{band_of(src, sc[i])}"
        chosen[top] = True
        chosen[picked] = True
        sel_report[src] = {"nominated": int(len(cand)), "top": int(len(top)), "sampled": int(len(picked)),
                           "sampled_by_band": {nm: int(min(quota, (bands == nm).sum())) for nm in names},
                           "top_min_score": float(sc[top].min()) if len(top) else None}
    idx = np.flatnonzero(chosen)
    counts["selection"] = {"cap": args.cap, "seed": args.seed, "selected_pairs": int(len(idx)), "by_source": sel_report}
    np.savez(C.OUT / "nominated.npz", a=a, b=b, same_md5=same_md5, same_sha=same_sha, chosen=chosen,
             stratum=stratum.astype(str), **cols)
    (C.OUT / "nominations.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1))
    return 0


def fetch(args) -> int:
    import cv2
    s = C.Scan()
    z = np.load(C.OUT / "nominated.npz")
    idx = np.flatnonzero(z["chosen"])
    panels = np.unique(np.r_[z["a"][idx], z["b"][idx]])
    crops = C.OUT / "crops"
    crops.mkdir(exist_ok=True)
    from metascience_observatory_image_analysis.image_forensics import corpus_prep
    order = sorted(panels, key=lambda p: str(corpus_prep.figure_path(C.MIRROR, s.key(p))))
    cache: dict = {}
    t0, missing = time.time(), 0
    for i, p in enumerate(order):
        dest = crops / f"{p}.png"
        if dest.exists():
            continue
        crop, _ = C.read_panel(s.key(p), s.panel_box[p], cache)
        if crop is None or crop.size == 0:
            missing += 1
            continue
        # Written under a temporary name and renamed: a killed fetch must not
        # leave a truncated PNG that `dest.exists()` then counts as done.
        part = dest.with_name(f".{dest.stem}.{os.getpid()}.png")
        if not cv2.imwrite(str(part), crop):
            part.unlink(missing_ok=True)
            missing += 1
            continue
        os.replace(part, dest)
        if i % 2000 == 0:
            print(i, len(order), round(time.time() - t0), flush=True)
    print("panels", len(order), "unreadable", missing, "seconds", round(time.time() - t0))
    (C.OUT / "fetch.json").write_text(json.dumps({"panels": len(order), "unreadable": missing,
                                                  "seconds": round(time.time() - t0)}))
    return 0


def match(args) -> int:
    import cv2
    os.environ.setdefault("METASCIENCE_FREEZE", "0")
    from metascience_observatory_image_analysis.image_forensics import overlap_bench, retain
    overlap_bench._matcher_environment()
    z = np.load(C.OUT / "nominated.npz")
    idx = np.flatnonzero(z["chosen"])
    strata = z["stratum"][idx]
    # round-robin over strata, strongest first inside each
    best = np.nanmax(np.stack([z[c][idx] / (16.0 if c == "kp" else 1.0) for c in SOURCES]), axis=0)
    queues = {}
    for name in sorted(set(strata)):
        rows = np.flatnonzero(strata == name)
        queues[name] = list(idx[rows[np.argsort(-best[rows], kind="stable")]])
    order = []
    while any(queues.values()):
        for name in queues:
            if queues[name]:
                order.append(int(queues[name].pop(0)))
    out_path = C.OUT / "confirm.jsonl"
    # A row is done once the matcher MEASURED it. `pixels_unavailable` is
    # retried on the next run (a later `fetch` may have written the crop); the
    # export reads the LAST row for each pair, so the retry supersedes it.
    done = set()
    if out_path.exists():
        last = {}
        for line in out_path.read_text().splitlines():
            if line.strip():
                rec_ = json.loads(line)
                last[rec_["row"]] = rec_.get("outcome")
        done = {row for row, outcome in last.items() if outcome != "pixels_unavailable"}
    meta = {"matcher": "overlap_bench.match_pair (shipped tiers 3, 4, 6)",
            "defaults": overlap_bench.shipped_matcher_defaults(),
            "detector_fingerprint": retain.detector_fingerprint()[:12], "text_exclusion": "off (as the overlap bench)"}
    (C.OUT / "confirm_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    deadline = time.time() + args.minutes * 60
    t0, n_done = time.time(), 0
    with open(out_path, "a") as fh:
        for row in order:
            if row in done:
                continue
            if time.time() > deadline:
                print("deadline reached")
                break
            a, b = int(z["a"][row]), int(z["b"][row])
            ia, ib = (cv2.imread(str(C.OUT / "crops" / f"{p}.png"), cv2.IMREAD_COLOR) for p in (a, b))
            rec = {"row": row, "a": a, "b": b, "stratum": str(z["stratum"][row])}
            if ia is None or ib is None:
                rec["outcome"] = "pixels_unavailable"
            else:
                t = time.time()
                try:
                    r = overlap_bench.match_pair(ia, ib, diagnose=False)
                    rec.update({"outcome": r["outcome"], "independent": r["independent"],
                                "panel_refusals": r.get("panel_refusals"), "phash_hamming": r.get("phash_hamming"),
                                "entropy_bits": r.get("entropy_bits"), "shape_a": ia.shape[:2], "shape_b": ib.shape[:2]})
                except Exception as exc:  # recorded by name, never read as a miss
                    rec["outcome"] = f"matcher_error:{type(exc).__name__}"
                    rec["error"] = str(exc)[:300]
                rec["seconds"] = round(time.time() - t, 3)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            n_done += 1
            if n_done % 500 == 0:
                print(n_done, round(time.time() - t0), flush=True)
    print("matched", n_done, "of", len(order) - len(done), "seconds", round(time.time() - t0))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("nominate", "fetch", "match"))
    ap.add_argument("--cap", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=100.0)
    args = ap.parse_args()
    return {"nominate": nominate, "fetch": fetch, "match": match}[args.step](args)


if __name__ == "__main__":
    raise SystemExit(main())
