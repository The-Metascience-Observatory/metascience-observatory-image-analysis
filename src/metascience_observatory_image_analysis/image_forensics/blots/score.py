"""Score blot-pass sidecars against PubPeer labels: a paper-level fire table.

The reader of `blot_scan.json` / `blot_pairs.jsonl.gz`. NOT in
`scan.SCAN_FILES`: a new rule here never makes a scan stale.

POPULATIONS (the same definitions as the 2026-09-28 Berrio harness,
`scripts/blot_berrio/analyze_v4.py`, so the two are comparable):

    reuse positives   image-integrity papers, figures not corrected, whose
                      reviewed figures allege a blot or autoradiograph reused
                      WITHIN the paper (cross_panel_within_paper or
                      intra_panel_clone). A hit needs a firing pair whose
                      figures agree with an alleged figure.
    blot positives    any positive with a reviewed blot/autoradiograph figure,
                      whatever the mechanism; reported as "any fire" only.
    negatives         screened-clean papers (PubPeer-screened, nothing found).

Every paper in a population is accounted for: scored, or counted by why not
(no sidecar, stale, not_run code). A paper over the pair budget is scored and
ALSO listed as incomplete -- its silence is not clean.

The scorer refuses to pool sidecars from different blot code, detector
fingerprints, panel models, text policies or NCC executions: two scans
across that boundary are not one measurement.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

from . import scan as SC

REUSE_MECHANISMS = ("cross_panel_within_paper", "intra_panel_clone")
BLOT_KINDS = ("blot", "autoradiograph")
SHAPES = (0.85, 0.9, 0.95)
GRAINS = (0.3, 0.5, 0.7)
#: (grain measurement, minimum flat-pixel noise on both sides). `grain_r` is
#: floored at strips.GRAIN_MIN_NOISE inside the measurement (its 2026-09-28
#: meaning); `grain_flat_r` is unfloored and the floor is a RULE here, chosen
#: by measurement -- a real published blot row has noise ~0.47
#: (tests/test_blots_known.py), under the old 0.5.
GRAIN_RULES = (("grain_r", None), ("grain_whole", None),
               ("grain_flat_r", 0.0), ("grain_flat_r", 0.2), ("grain_flat_r", 0.3), ("grain_flat_r", 0.4))
GRAIN_KEYS = ("grain_r", "grain_whole", "grain_flat_r")
#: Which pairs a rule looks at, by region basis: any strip, a strip the
#: panel model also calls a blot on at least one side, or on both sides.
BASES = ("any", "learned_one", "learned_both")
#: The stamp fields that must agree across every sidecar pooled in one table.
POOLED_STAMP = ("blot_code_sha", "panel_model", "text", "ncc_execution", "gray_source", "options")


class MixedScans(ValueError):
    pass


#: Pair-row and `match_stats` keys the scan writes that no rule here reads,
#: each with WHY -- a decision, not an oversight (LESSONS 3: a value in a
#: record is not a guard). `tests/test_blots_score.py` fails on a new key that
#: is neither read here (quoted) nor listed.
NOT_SCORED = {
    "kind": "group-schema placeholder ('blot_strip_pair') for the future detector tier; one value",
    "tier": "group-schema placeholder: null until the strip matcher is a calibrated detector tier",
    "duplication_evidence": "group-schema placeholder: null -- the scan never decides evidence",
    "verdict": "group-schema placeholder: null -- the scan carries no threshold and no verdict",
    "panels": "parent uids, for locating a pair; the rules score figures, not uids",
    "region_ids": "stable region identity, for joining a pair to its regions and seams in blot_scan.json",
    "figure_labels": "union of fig_a and fig_b, which the rules read directly",
    "spans_figures": "derived from fig_a / fig_b; kept for the future group schema",
    "band_h": "strip geometry for inspection and a candidate rule feature, not yet a rule",
    "lanes": "lane counts for inspection and a candidate rule feature, not yet a rule",
    "error": "a pair whose compare raised: its paper is complete:false and listed incomplete here",
    "transform": "the alignment found (identity/mirror/rot180), for exhibits and reading a hit",
    "dy": "alignment offset, for exhibits; the rules read the correlations measured at it",
    "dx": "alignment offset, for exhibits; the rules read the correlations measured at it",
    "overlap_w": "overlap width in pixels, for reading a hit; overlap_frac is its normalised form",
    "overlap_frac": "share of the shorter strip overlapped; a candidate rule feature, not yet a rule",
    "scale": "resampling applied to B, for exhibits and for reading a scaled hit",
    "scaled": "whether B was resampled; with scale, for reading a hit",
    "box_a": "the overlap box in A's parent, for exhibits",
    "grain_px": "flat pixels behind grain_r: the denominator a reader checks before trusting grain_r",
    "text_px_excluded": "overlap pixels the text mask removed; the audit of text exclusion per pair",
}


def populations(labels_file: Path, review_dir: Optional[Path]) -> dict[str, Any]:
    from ...pubpeer import figures_agree  # noqa: F401 -- imported for its availability check
    from .. import labels as L
    payload = L.load_labels(str(labels_file))
    if review_dir is not None and Path(review_dir).is_dir():
        L.apply_review(payload, str(review_dir))
    lab = {v["paper_dir"]: v for v in payload["labels"].values() if v.get("paper_dir")}

    def alleged(v, mechanisms=REUSE_MECHANISMS):
        fr = v.get("figure_review") or {}
        return {f for f, e in fr.items() if e.get("mechanism") in mechanisms and e.get("kind") in BLOT_KINDS}

    reuse = {k: alleged(v) for k, v in lab.items()
             if v.get("is_image_integrity") and v.get("figure_state") != "corrected" and alleged(v)}
    blot = {k for k, v in lab.items() if v.get("is_image_integrity") and v.get("figure_state") != "corrected"
            and any(e.get("kind") in BLOT_KINDS for e in (v.get("figure_review") or {}).values())}
    neg = {k for k, v in lab.items() if v.get("screened_clean")}
    return {"reuse": reuse, "blot": blot, "negatives": neg,
            "excluded_uncertain": sorted(k for k, v in lab.items()
                                         if k not in blot and k not in neg and k not in reuse
                                         and v.get("status") == "uncertain")}


def flat(row: dict) -> Optional[dict]:
    """A pair row as the rules read it: one shape, both grains, both sides'
    figures and region bases. Accepts a sidecar row (`match_stats`) or a
    2026-09-28 harness row (flat keys, no bases)."""
    m = row.get("match_stats", row)
    if m.get("shape_r") is None:
        return None
    regions = row.get("regions") or [{}, {}]
    na, nb = m.get("noise_a"), m.get("noise_b")
    return {"shape_r": m["shape_r"], "grain_r": m.get("grain_r"), "grain_whole": m.get("grain_whole"),
            "grain_flat_r": m.get("grain_flat_r"), "noise": None if na is None or nb is None else min(na, nb),
            "figs": list(row.get("fig_a") or []) + list(row.get("fig_b") or []),
            "learned": sum(1 for r in regions if r.get("basis") in ("both", "learned"))}


def _fires(rows: list[dict], key: str, shape: float, grain: float, basis: str,
           figs: Optional[set] = None, noise_floor: Optional[float] = None) -> bool:
    from ...pubpeer import figures_agree
    need = {"any": 0, "learned_one": 1, "learned_both": 2}[basis]
    for r in rows:
        if noise_floor is not None and (r["noise"] is None or r["noise"] < noise_floor):
            continue
        if r["shape_r"] >= shape and (r[key] if r[key] is not None else -1) >= grain and r["learned"] >= need:
            if figs is None or figures_agree(figs, r["figs"]):
                return True
    return False


def fire_table(rows_by_paper: dict[str, list[dict]], scored: set[str], pops: dict,
               bases: Iterable[str] = BASES) -> list[dict]:
    """One row per rule: hits on reuse positives (figure-agreeing), any fire
    on reuse and blot positives, fires on negatives -- each beside its
    denominator, which is the SCORED members of that population."""
    reuse = [k for k in pops["reuse"] if k in scored]
    blot = [k for k in pops["blot"] if k in scored]
    neg = [k for k in pops["negatives"] if k in scored]
    out = []
    rows = lambda k: rows_by_paper.get(k, [])  # noqa: E731
    for basis in bases:
        for key, floor in GRAIN_RULES:
            for s in SHAPES:
                for g in GRAINS:
                    out.append({
                        "basis": basis, "grain_key": key, "noise_floor": floor, "shape": s, "grain": g,
                        "reuse_hit": sum(_fires(rows(k), key, s, g, basis, pops["reuse"][k], floor) for k in reuse),
                        "reuse_any": sum(_fires(rows(k), key, s, g, basis, None, floor) for k in reuse),
                        "blot_any": sum(_fires(rows(k), key, s, g, basis, None, floor) for k in blot),
                        "neg_fire": sum(_fires(rows(k), key, s, g, basis, None, floor) for k in neg),
                        "n_reuse": len(reuse), "n_blot": len(blot), "n_neg": len(neg)})
    return out


def legacy_rows(jsonl: Path) -> tuple[dict[str, list[dict]], set[str], set]:
    """(rows by paper, papers with a done marker, blot_strips shas) from a
    2026-09-28 harness file -- the replication input (LESSONS 13: a new
    scorer is checked against the old one on the same rows first)."""
    rows, done, shas = defaultdict(list), set(), set()
    for line in open(jsonl, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("done"):
            done.add(r["paper"])
            shas.add(r.get("blot_strips_sha"))
        elif (r.get("shape_r") or -1) >= min(SHAPES):
            f = flat(r)
            if f:
                rows[r["paper"]].append(f)
    return rows, done, shas


def sidecar_rows(corpus: Path, papers: Iterable[str]) -> dict[str, Any]:
    """Current sidecars for `papers`, their pair rows above the lowest shape
    rule, and every paper NOT scored, by reason."""
    rows: dict[str, list[dict]] = {}
    scored: set[str] = set()
    why_not: dict[str, str] = {}
    incomplete: list[str] = []
    stamps: list[dict] = []
    for name in sorted(set(papers)):
        paper = Path(corpus) / name
        try:
            side = json.loads((paper / SC.SIDECAR_DIR / SC.SIDECAR).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            why_not[name] = "no_sidecar"
            continue
        stamp = side.get("stamp") or {}
        state = SC.is_current(paper, SC.ScanOptions(**(stamp.get("options") or {})),
                              stamp.get("panel_model") or {}, stamp.get("ncc_execution") or SC.CPU_NCC)
        if state != "current":
            why_not[name] = state
            continue
        if side.get("state") != "ran":
            why_not[name] = f"not_run:{(side.get('not_run') or {}).get('code')}"
            continue
        stamps.append(stamp)
        scored.add(name)
        if not side.get("complete"):
            incomplete.append(name)
        rows[name] = [f for f in (flat(r) for r in SC.iter_pairs(paper)) if f and f["shape_r"] >= min(SHAPES)]
    for field in POOLED_STAMP:
        values = {json.dumps(s.get(field), sort_keys=True) for s in stamps}
        if len(values) > 1:
            raise MixedScans(f"refusing to pool sidecars with {len(values)} different {field!r}")
    fps = {(s.get("derived_from") or {}).get("detector_fingerprint") for s in stamps}
    if len(fps) > 1:
        raise MixedScans(f"refusing to pool sidecars derived from {len(fps)} detector fingerprints")
    return {"rows": rows, "scored": scored, "why_not": why_not, "incomplete": incomplete,
            "stamp": {f: stamps[0].get(f) for f in POOLED_STAMP} if stamps else None,
            "detector_fingerprint": next(iter(fps)) if fps else None}


def benchmark(corpus: Path, labels_file: Path, review_dir: Optional[Path], split: str) -> dict:
    pops = populations(labels_file, review_dir)
    members = set(pops["reuse"]) | pops["blot"] | pops["negatives"]
    got = sidecar_rows(corpus, members)
    scored = got["scored"]

    def account(names):
        names = set(names)
        return {"total": len(names), "scored": len(names & scored),
                "not_scored": dict(Counter(got["why_not"][n] for n in names if n in got["why_not"])),
                "incomplete": sorted(set(got["incomplete"]) & names)}
    return {"split": split, "corpus": str(corpus), "labels": str(labels_file),
            "stamp": got["stamp"], "detector_fingerprint": got["detector_fingerprint"],
            "populations": {"reuse_positives": account(pops["reuse"]), "blot_positives": account(pops["blot"]),
                            "negatives": account(pops["negatives"]),
                            "excluded_uncertain": len(pops["excluded_uncertain"])},
            "table": fire_table(got["rows"], scored, pops)}


def record_path(root: Path, result: dict) -> Path:
    sha = ((result.get("stamp") or {}).get("blot_code_sha") or "unscanned")[:12]
    return Path(root) / f"{sha}-{result['split']}.json"


def write_record(root: Path, result: dict, *, overwrite: bool = False) -> Path:
    """Write `eval/blots/<blot sha>-<split>.json`. A HOLDOUT record is
    written once per blot code: scoring the holdout again after looking at
    it is how a holdout stops being one."""
    path = record_path(root, result)
    if path.exists() and result["split"] == "holdout" and not overwrite:
        raise FileExistsError(f"{path} exists: the holdout has been scored for this blot code")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return path
