#!/usr/bin/env python
"""Step 5: report.md + report.json and contact sheets for the re-use test scan.

Counts are printed beside their denominators. Nothing here is a finding:
confirmed pairs are candidates for human review.

    python scripts/reuse_scan_report.py [--sheets]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import reuse_scan_common as C  # noqa: E402

SOURCES = ("blots", "microscopy", "sscd", "kp")


def jl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def outcome_class(o: str) -> str:
    if o.startswith("hit_"):
        return "confirmed"
    if o.startswith("demoted:"):
        return "matched_then_demoted"
    if o.startswith("refused"):
        return "refused"
    return o if o in ("miss", "pixels_unavailable") else "error"


def class_pair(s, a, b) -> str:
    return " x ".join(sorted((C.class_name(int(s.panel_cls[a])), C.class_name(int(s.panel_cls[b])))))


def sheet(path: Path, rows: list, side: int = 260) -> None:
    """rows: (panel a, panel b, [text lines])"""
    import cv2
    out = []
    for a, b, lines in rows:
        cells = []
        for p in (a, b):
            im = cv2.imread(str(C.OUT / "crops" / f"{p}.png"), cv2.IMREAD_COLOR)
            if im is None:
                im = np.full((side, side, 3), 200, np.uint8)
            h, w = im.shape[:2]
            sc = side / max(h, w)
            im = cv2.resize(im, (max(1, int(w * sc)), max(1, int(h * sc))),
                            interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_NEAREST)
            canvas = np.full((side, side, 3), 255, np.uint8)
            canvas[:im.shape[0], :im.shape[1]] = im
            cells.append(canvas)
        strip = np.full((side, 430, 3), 255, np.uint8)
        for i, line in enumerate(lines[:11]):
            cv2.putText(strip, str(line)[:58], (6, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        out.append(np.hstack([cells[0], np.full((side, 6, 3), 255, np.uint8), cells[1], strip]))
        out.append(np.full((6, out[-1].shape[1], 3), 160, np.uint8))
    if out:
        cv2.imwrite(str(path), np.vstack(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", action="store_true")
    args = ap.parse_args()
    s = C.Scan()
    z = np.load(C.OUT / "nominated.npz")
    load = lambda n: json.loads((C.OUT / n).read_text()) if (C.OUT / n).exists() else {}  # noqa: E731
    collect, fps, kps, noms = load("collect.json"), load("fingerprints.json"), load("keypoints.json"), load("nominations.json")
    confirm = C.confirm_rows()
    labels = {r["row"]: r for r in jl(C.OUT / "labels.jsonl")}
    report: dict = {"collect": collect, "fingerprints": fps, "keypoints": kps, "nominations": noms,
                    "confirm_meta": load("confirm_meta.json")}

    def score_text(row):
        parts = []
        for c, name in (("sscd", "sscd"), ("blots", "blot"), ("microscopy", "micro"), ("kp_normal", "kp"), ("kp_mirrored", "kpM")):
            v = float(z[c][row])
            if not np.isnan(v):
                parts.append(f"{name} {v:.2f}" if c[:2] != "kp" else f"{name} {v:.1f}")
        return " ".join(parts)

    # ---- confirmation tables
    by_stratum: dict = {}
    for r in confirm:
        src = r["stratum"].split(":")[0]
        part = "top" if r["stratum"].endswith(":top") else r["stratum"].split(":")[-1]
        cell = by_stratum.setdefault(src, {}).setdefault(part, Counter())
        cell[outcome_class(r["outcome"])] += 1
        cell["n"] += 1
    report["confirmation_by_stratum"] = {k: {p: dict(c) for p, c in v.items()} for k, v in by_stratum.items()}
    report["confirmation_outcomes"] = dict(Counter(r["outcome"] for r in confirm))
    selected = int(z["chosen"].sum())
    report["confirmation_totals"] = {"selected": selected, "matcher_run": len(confirm),
                                     "not_reached_before_deadline": selected - len(confirm),
                                     **dict(Counter(outcome_class(r["outcome"]) for r in confirm))}
    hits = [r for r in confirm if r["outcome"].startswith("hit_")]
    dem = [r for r in confirm if r["outcome"].startswith("demoted:")]
    report["confirmed_by_class_pair"] = dict(Counter(class_pair(s, r["a"], r["b"]) for r in hits).most_common())
    report["confirmed_by_tier"] = dict(Counter(r["outcome"] for r in hits))
    report["confirmed_by_label"] = dict(Counter(labels[r["row"]]["flags"]["primary"] for r in hits if r["row"] in labels).most_common())
    report["demoted_by_label"] = dict(Counter(labels[r["row"]]["flags"]["primary"] for r in dem if r["row"] in labels).most_common())
    lab_by_src: dict = {}
    for r in hits:
        if r["row"] in labels:
            lab_by_src.setdefault(r["stratum"].split(":")[0], Counter())[labels[r["row"]]["flags"]["primary"]] += 1
    report["confirmed_by_source_and_label"] = {k: dict(v.most_common()) for k, v in lab_by_src.items()}
    lab_by_cls: dict = {}
    for r in hits:
        if r["row"] in labels:
            lab_by_cls.setdefault(class_pair(s, r["a"], r["b"]), Counter())[labels[r["row"]]["flags"]["primary"]] += 1
    report["confirmed_by_class_pair_and_label"] = {k: dict(v.most_common()) for k, v in lab_by_cls.items()}
    flags = Counter()
    for r in hits:
        if r["row"] in labels:
            for k, v in labels[r["row"]]["flags"].items():
                if v is True:
                    flags[k] += 1
    report["confirmed_flag_counts_not_exclusive"] = dict(flags.most_common())
    papers = {(min(int(s.panel_paper[r["a"]]), int(s.panel_paper[r["b"]])), max(int(s.panel_paper[r["a"]]), int(s.panel_paper[r["b"]]))) for r in hits}
    report["confirmed_distinct_paper_pairs"] = len(papers)
    secs = [r.get("seconds", 0) for r in confirm if "seconds" in r]
    report["matcher_seconds"] = {"total": round(sum(secs)), "median": float(np.median(secs)) if secs else None,
                                 "p95": float(np.percentile(secs, 95)) if secs else None}

    # ---- triage
    calls = jl(C.OUT / "triage_calls.jsonl")
    eye = load("eye_labels.json")
    if calls:
        from reuse_scan_triage import PRICE
        tri: dict = {"calls_total_including_failures": len(calls), "cap": 500, "by_model": {}}
        ans: dict = {}
        for m in sorted({c["model"] for c in calls}):
            cm = [c for c in calls if c["model"] == m]
            u_in = sum((c.get("usage") or {}).get("input_tokens", 0) or 0 for c in cm)
            u_out = sum((c.get("usage") or {}).get("output_tokens", 0) or 0 for c in cm)
            ok = [c for c in cm if isinstance(c.get("cross_paper_triage"), dict) and not any(
                e.startswith("triage") for e in c.get("schema_errors") or [])]
            tri["by_model"][m] = {
                "calls": len(cm), "api_errors": sum("error" in c for c in cm),
                "stop_reasons": dict(Counter(str(c.get("stop_reason")) for c in cm)),
                "parse": dict(Counter(str(c.get("parse")) for c in cm)),
                "usable_triage_answers": len(ok), "input_tokens": u_in, "output_tokens": u_out,
                "cost_usd": round(u_in / 1e6 * PRICE[m][0] + u_out / 1e6 * PRICE[m][1], 4),
                "category": dict(Counter(c["cross_paper_triage"]["category"] for c in ok).most_common()),
                "v6_decision": dict(Counter(str((c.get("screen") or {}).get("decision")) for c in cm if isinstance(c.get("screen"), dict))),
                "v6_mapped_category": dict(Counter(str(c.get("v6_mapped_category")) for c in cm if c.get("v6_mapped_category")).most_common()),
                "v6_passes_existing_validator": sum(bool(c.get("v6_validated")) for c in cm),
                "v6_validator_errors": dict(Counter(e[:90] for c in cm for e in (c.get("v6_validation_errors") or [])).most_common(12)),
                "direct_vs_v6_mapped_agree": sum(c["cross_paper_triage"]["category"] == c.get("v6_mapped_category") for c in ok),
            }
            for c in ok:
                ans.setdefault(c["pair_id"], {})[m] = c["cross_paper_triage"]["category"]
        tri["cost_usd_total"] = round(sum(v["cost_usd"] for v in tri["by_model"].values()), 4)
        models = sorted(tri["by_model"])

        def table(get_a, get_b, ids):
            t: dict = {}
            n = agree = 0
            for pid in ids:
                x, y = get_a(pid), get_b(pid)
                if x is None or y is None:
                    continue
                t.setdefault(x, Counter())[y] += 1
                n += 1
                agree += x == y
            return {"n": n, "agree": agree, "table_rows_first_cols_second": {k: dict(v) for k, v in t.items()}}

        if len(models) == 2:
            tri["agreement_haiku_vs_sonnet"] = table(lambda p: ans.get(p, {}).get(models[0]),
                                                     lambda p: ans.get(p, {}).get(models[1]), ans)
        if eye:
            for m in models:
                tri[f"agreement_{m}_vs_reader"] = table(lambda p, m=m: ans.get(p, {}).get(m),
                                                        lambda p: (eye.get(p) or {}).get("category"), eye)
            blind = {k: v for k, v in eye.items() if str(v.get("read", "")).startswith("blind")}
            for m in models:
                tri[f"agreement_{m}_vs_reader_blind_only"] = table(lambda p, m=m: ans.get(p, {}).get(m),
                                                                   lambda p: (blind.get(p) or {}).get("category"), blind)
            tri["reader_pairs_blind"] = len(blind)
            tri["reader_labels"] = dict(Counter(v["category"] for v in eye.values()).most_common())
            tri["reader_pairs"] = len(eye)
        report["triage"] = tri
        report["triage_prepare"] = json.loads((C.OUT / "triage" / "prepare.json").read_text())
    (C.OUT / "report.json").write_text(json.dumps(report, indent=1))

    # ---- markdown
    L = ["# Cross-paper re-use TEST SCAN (reuse_scan_v1)", "",
         "Candidates for human review, never findings. Nothing was written to any database.", "",
         "## 1. Panels", "",
         f"- chunks in the snapshot: {collect.get('chunks')}; figure rows {collect.get('figure_rows')}, distinct figures "
         f"{collect.get('figures_distinct')} ({collect.get('figures_prepared_twice_dropped')} prepared twice, kept once)",
         f"- kept panels {collect.get('panels_kept')}; probe-flagged (>= 0.99, not scanned) {collect.get('panels_probe_flagged')}; "
         f"SCANNED {collect.get('panels_searched')} in {collect.get('papers')} papers",
         "- scanned by class: " + ", ".join(f"{k} {v}" for k, v in (collect.get("searched_by_class") or {}).items()), "",
         "## 2. Fingerprint scan (all scanned panels; upright fingerprints only)", "",
         "Mirrored and rotated copies are NOT covered by this search: no fingerprint of flipped pixels is stored and the "
         "specialist models are blind to in-between rotations. Flips/rotations are covered only by the keypoint scan (section 3), "
         "which ran on a subset.", "",
         "| route | database | queries | floor | unordered pairs | queries with any | queries with all 10 above |", "|---|---|---|---|---|---|---|"]
    for route, r in (fps.get("routes") or {}).items():
        for f, v in r["floors"].items():
            L.append(f"| {route} | {r['database_panels']} | {r['query_panels']} | {f} | {v['unordered_pairs']} | "
                     f"{v['queries_with_any']} | {v['queries_with_all_k_above']} |")
    L += ["", f"GPU peak {fps.get('gpu_peak_gb')} GB (cap {fps.get('gpu_cap_gb')}). Top-{fps.get('k')} neighbours per query, other papers only.", "",
          "Nominated pairs by class pair, at each route's lowest floor:", ""]
    for src in ("blots", "microscopy", "sscd"):
        blk = (noms.get("fingerprints") or {}).get(src) or {}
        if blk:
            f0 = next(iter(blk))
            L.append(f"- {src} >= {f0}: {blk[f0]['pairs']} pairs ({blk[f0]['papers_pairs']} paper pairs; "
                     f"{blk[f0]['byte_identical_figure_files']} byte-identical files, {blk[f0]['identical_panel_pixels']} identical panel pixels): "
                     + ", ".join(f"{k} {v}" for k, v in list(blk[f0]["by_class"].items())[:6]))
    L += ["", "## 3. Keypoint-voting scan (subset)", "",
          f"- subset: {kps.get('panels')} panels in {kps.get('chunks')} whole chunks (seed {kps.get('seed')}), {kps.get('papers')} papers, "
          f"{kps.get('descriptors')} descriptors; {kps.get('panels_with_15plus_descriptors')} panels have >= 15 descriptors",
          "- by class: " + ", ".join(f"{k} {v}" for k, v in (kps.get("by_class") or {}).items()),
          f"- every subset panel queried the subset, normal and mirrored; {kps.get('seconds')} s; GPU peak {kps.get('gpu_peak_gb')} GB", "",
          "| floor (one-direction score) | unordered pairs | paper pairs | byte-identical files | top class pairs |", "|---|---|---|---|---|"]
    for f, v in ((noms.get("keypoints") or {}).get("kp") or {}).items():
        L.append(f"| {f} | {v['pairs']} | {v['papers_pairs']} | {v['byte_identical_figure_files']} | "
                 + ", ".join(f"{k} {n}" for k, n in list(v["by_class"].items())[:4]) + " |")
    kn = noms.get("keypoints") or {}
    ov = noms.get("overlap_inside_keypoint_subset") or {}
    L += ["", f"- pairs found only by the mirrored query at score >= 2: {kn.get('found_only_mirrored_at_2')}",
          f"- inside the subset: fingerprint pairs with both panels in the subset {ov.get('fingerprint_pairs_with_both_panels_in_subset')}, "
          f"of which keypoints also nominated {ov.get('of_which_also_keypoint_nominated')}; keypoint pairs {ov.get('keypoint_pairs')}, "
          f"of which a fingerprint also nominated {ov.get('of_which_also_fingerprint_nominated')}",
          f"- union of all nominations: {noms.get('union_pairs')} pairs", "",
          "## 4. Confirmation (existing matcher, tiers 3/4/6)", ""]
    t = report["confirmation_totals"]
    L += [f"- selected {t['selected']} (cap {noms.get('selection', {}).get('cap')}); matcher run on {t['matcher_run']}; "
          f"not reached before the deadline {t['not_reached_before_deadline']}",
          "- outcomes: " + ", ".join(f"{k} {v}" for k, v in t.items() if k not in ("selected", "matcher_run", "not_reached_before_deadline")),
          "- raw outcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(report["confirmation_outcomes"].items(), key=lambda kv: -kv[1])),
          f"- matcher detector fingerprint {report['confirm_meta'].get('detector_fingerprint')}, text exclusion off (as the overlap bench); "
          f"median {report['matcher_seconds']['median']} s per pair", "",
          "| source | stratum | run | confirmed | demoted | miss | refused | other |", "|---|---|---|---|---|---|---|---|"]
    for src in SOURCES:
        for part, c in sorted((by_stratum.get(src) or {}).items()):
            other = c["n"] - c["confirmed"] - c["matched_then_demoted"] - c["miss"] - c["refused"]
            L.append(f"| {src} | {part} | {c['n']} | {c['confirmed']} | {c['matched_then_demoted']} | {c['miss']} | {c['refused']} | {other} |")
    L += ["", f"Confirmed pairs: {len(hits)} in {report['confirmed_distinct_paper_pairs']} distinct paper pairs. By class pair: "
          + ", ".join(f"{k} {v}" for k, v in report["confirmed_by_class_pair"].items()), "",
          "## 5. Confirmed pairs by label of a known mundane explanation (labels, not judgements)", "",
          "| primary label | confirmed pairs |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in report["confirmed_by_label"].items()]
    L += ["", "By source: " + "; ".join(f"{k}: " + ", ".join(f"{a} {b}" for a, b in v.items()) for k, v in report["confirmed_by_source_and_label"].items()), "",
          "By class pair: " + "; ".join(f"{k}: " + ", ".join(f"{a} {b}" for a, b in v.items()) for k, v in report["confirmed_by_class_pair_and_label"].items()), "",
          "Flags (not exclusive): " + ", ".join(f"{k} {v}" for k, v in report["confirmed_flag_counts_not_exclusive"].items()), ""]
    if calls:
        tri = report["triage"]
        L += ["## 6. API triage", "", f"- calls made, failures included: {tri['calls_total_including_failures']} of a cap of 500; "
              f"total cost ${tri['cost_usd_total']}",
              f"- pairs: {report['triage_prepare']['pairs']} ({report['triage_prepare']['confirmed']} confirmed, "
              f"{report['triage_prepare']['unconfirmed_fill']} unconfirmed fill)", ""]
        for m, v in tri["by_model"].items():
            L += [f"### {m}", "",
                  f"- calls {v['calls']}, API errors {v['api_errors']}, stop reasons {v['stop_reasons']}, parse {v['parse']}, usable answers {v['usable_triage_answers']}",
                  f"- tokens in {v['input_tokens']}, out {v['output_tokens']}; cost ${v['cost_usd']}",
                  f"- category: {v['category']}",
                  f"- image-screen-v6 decision: {v['v6_decision']}; mapped to the five categories: {v['v6_mapped_category']}",
                  f"- direct category equals the v6-mapped one on {v['direct_vs_v6_mapped_agree']} of {v['usable_triage_answers']}",
                  f"- v6 answers passing the existing validator unchanged: {v['v6_passes_existing_validator']} of {v['calls']}; commonest errors: {v['v6_validator_errors']}", ""]
        for name in [k for k in tri if k.startswith("agreement_")]:
            a = tri[name]
            L += [f"### {name}: {a['agree']} of {a['n']} agree", "", "```", json.dumps(a["table_rows_first_cols_second"], indent=1), "```", ""]
    (C.OUT / "report_auto.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    if args.sheets:
        sheets = C.OUT / "sheets"
        sheets.mkdir(exist_ok=True)
        rng = np.random.default_rng(0)

        def lines(r):
            lab = labels.get(r["row"], {}).get("flags", {})
            g = next((x[0] for x in (r.get("independent") or {}).values() if x), {})
            return [f"row {r['row']}  {r['outcome']}", f"A {s.key(r['a'])}"[:58], f"B {s.key(r['b'])}"[:58],
                    class_pair(s, r["a"], r["b"]), score_text(r["row"]), r["stratum"],
                    f"inl {g.get('n_inliers')} sc {g.get('scale')} rot {g.get('rotation_deg')} flip {g.get('flip')}",
                    f"frac {g.get('matched_frac')} grain {g.get('grain_residual_r')}",
                    f"label {lab.get('primary')}", f"authors shared {lab.get('shared_surnames')} title J {lab.get('title_jaccard')}"]

        def write(name, rs, per=10, maxsheets=3):
            for i in range(0, min(len(rs), per * maxsheets), per):
                sheet(sheets / f"{name}_{i // per + 1}.png", [(r["a"], r["b"], lines(r)) for r in rs[i:i + per]])

        norm = lambda r: np.nanmax([float(z[c][r["row"]]) / (16.0 if c == "kp" else 1.0) for c in SOURCES])  # noqa: E731
        for src in SOURCES:
            hs = [r for r in hits if r["stratum"].startswith(src + ":")]
            col = "kp" if src == "kp" else src
            hs.sort(key=lambda r: -float(np.nan_to_num(z[col][r["row"]], nan=-1)))
            write(f"confirmed_top_{src}", hs, maxsheets=2)
            low = [r for r in hs if not r["stratum"].endswith(":top")]
            low.sort(key=lambda r: float(np.nan_to_num(z[col][r["row"]], nan=9e9)))
            write(f"confirmed_near_floor_{src}", low, maxsheets=2)
            ds = [r for r in dem if r["stratum"].startswith(src + ":")]
            write(f"demoted_{src}", list(rng.permutation(np.asarray(ds, object)))[:10] if ds else [], maxsheets=1)
            ms = [r for r in confirm if r["outcome"] == "miss" and r["stratum"] == f"{src}:top"]
            write(f"miss_in_top_{src}", ms[:10], maxsheets=1)
        for cp in list(report["confirmed_by_class_pair"])[:8]:
            hs = [r for r in hits if class_pair(s, r["a"], r["b"]) == cp]
            hs = list(rng.permutation(np.asarray(hs, object)))
            write("confirmed_class_" + cp.replace(" x ", "_x_").replace(" ", ""), hs, maxsheets=1)
        nolink = [r for r in hits if labels.get(r["row"], {}).get("flags", {}).get("primary") == "no_known_link"]
        nolink.sort(key=lambda r: -norm(r))
        write("confirmed_no_known_link", nolink, maxsheets=4)
        # triage pairs, in packet order
        pk = C.OUT / "triage" / "packets.json"
        if pk.exists():
            byrow = {r["row"]: r for r in confirm}
            order = [byrow[p["row"]] for p in json.loads(pk.read_text())]
            write("triage", order, per=8, maxsheets=40)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
