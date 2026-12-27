"""Which panel classes the corpus re-use search may match FUZZILY, and the
exact / near-exact route that is all the others get.

POLICY (Dan, 2026-11-22). Blots are NOT searched across papers by whole-panel
fingerprint, keypoint voting or a learned matcher: blots look alike in general
and every test produced look-alikes, not copies. MEASURED on the 2026-11-21
test scan (768 chunks, 43,632 blot panels): the existing matcher confirmed 4 of
2,020 blot-specialist nominations (two an erratum, one a scanned page, one a
credited reuse); LoMa-R at T = 30 gave 40 blot pairs, all 40 read by Dan, 0
real. So a class in `EXACT_ONLY_CLASSES` keeps only the route in this module:

  exact_pixels   two panels in different papers with one `panel_sha256`
  near_exact     the same picture saved again: a very high specialist cosine
                 nominates, and the stored pixels must then pass ALL of
                 `NEAR_EXACT` -- near-identity geometry from the shipped tier-3 /
                 tier-4 matcher, the match covering most of BOTH panels, and
                 shared grain at the detector's own whole-panel floor

A pair with an exact-only panel on EITHER side is treated as exact-only. Blots
stay PREPARED (the shards keep their descriptors and pixels), so this is a
decision about searching, reversible without reading the mirror again.

Every caller reports what the policy withheld; nothing is silently absent.
Search policy and packaging: outside `retain.FINGERPRINT_FILES`, no stamp flag.
It only CALLS the detector (`overlap_bench.match_pair`,
`image_analysis._grain_residual_r`, `_GRAIN_SAME_SOURCE_MIN`); it restates none
of its thresholds.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

POLICY_DATE = "2026-11-22"
EXACT_ONLY_CLASSES = frozenset({"Blots"})
#: The export's filter reason for a non-exact pair with an exact-only panel.
FUZZY_REASON = "blot_fuzzy_match"
#: Routes a row may name (`row['exact_route']`) to pass the export's filter.
EXACT_ROUTES = ("exact_pixels", "near_exact")
#: Specialist cosine that NOMINATES a near-exact pair; counts are also reported
#: at `COSINE_REPORT`. Nomination only: the pixel checks below decide.
COSINE_FLOOR = 0.98
COSINE_REPORT = (0.95, 0.98, 0.99)
#: The near-exact rule. Geometry is the shipped matcher's own measurement.
NEAR_EXACT = {
    "scale": (0.9, 1.1),            # a re-save, not an enlargement
    "rotation_deg": 3.0,            # of 0 or of 180; a pure mirror is allowed
    "matched_frac": 0.8,            # in BOTH panels: the whole picture, not a part
    "whole_frame_aspect": 0.1,      # tier 3 has no geometry: frames must agree this closely
}
#: A panel in this many papers is furniture (a ladder, a logo, a scanned page).
FURNITURE_PAPERS = 3
#: Pixel sanity, as `scripts/loma_scan_select.py`: a blank panel is not a copy.
MIN_STD, MIN_ENTROPY = 8.0, 3.0


def fuzzy_searchable(class_name: Optional[str]) -> bool:
    """May panels of this class enter a fuzzy search (fingerprint, keypoints,
    learned matcher)? Untyped (None, '', 'untyped') is searchable."""
    return (class_name or "") not in EXACT_ONLY_CLASSES


def pair_fuzzy_searchable(class_a: Optional[str], class_b: Optional[str]) -> bool:
    """A mixed pair is treated as exact-only."""
    return fuzzy_searchable(class_a) and fuzzy_searchable(class_b)


def fuzzy_mask(class_index, class_names: Iterable[str]) -> np.ndarray:
    """Boolean array: which panels (by splitter class index, -1 = untyped) may
    be searched fuzzily."""
    names = list(class_names)
    table = np.asarray([True] + [fuzzy_searchable(n) for n in names])      # slot 0 is index -1
    idx = np.asarray(class_index, np.int64)
    return table[np.where((idx >= 0) & (idx < len(names)), idx + 1, 0)]


def grain_floor() -> float:
    """The detector's whole-panel shared-grain floor, read, never restated."""
    from . import image_analysis as IA
    return float(IA._GRAIN_SAME_SOURCE_MIN)


# --------------------------------------------------------------- exact pixels

def identical_pixel_pairs(sha256: np.ndarray, paper: np.ndarray, eligible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(pairs [n, 2] of panel indices, papers per sha group for every panel).

    A pair is two panels with one sha256 in DIFFERENT papers, at least one of
    them `eligible` (an exact-only panel). `paper` is the PMCID number, so two
    versions of one article are one paper. Groups are returned whole, so a
    caller can drop furniture by the second array."""
    sha = np.ascontiguousarray(sha256)
    key = sha.view([("", sha.dtype)] * sha.shape[1]).ravel()
    _, inverse = np.unique(key, return_inverse=True)
    order = np.lexsort((paper, inverse))
    g = inverse[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], len(g)]
    papers_in_group = np.zeros(len(key), np.int64)
    pairs = []
    for s, e in zip(starts, ends):
        if e - s < 2:
            papers_in_group[order[s:e]] = 1
            continue
        members = order[s:e]
        n_papers = len(np.unique(paper[members]))
        papers_in_group[members] = n_papers
        if n_papers < 2 or not eligible[members].any():
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = int(members[i]), int(members[j])
                if paper[a] != paper[b] and (eligible[a] or eligible[b]):
                    pairs.append((min(a, b), max(a, b)))
    return np.asarray(sorted(set(pairs)), np.int64).reshape(-1, 2), papers_in_group


# ----------------------------------------------------------------- near exact

def near_exact_candidates(descriptors: np.ndarray, paper: np.ndarray, floor: float = min(COSINE_REPORT),
                          block: int = 2048) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(i, j, cosine) for every cross-paper pair i < j at or above `floor`.

    Exact, on the CPU, in blocks; float32 math on unit vectors. Rows that are
    not finite are zeroed (they match nothing)."""
    x = np.asarray(descriptors, np.float32)
    x = np.where(np.isfinite(x).all(axis=1, keepdims=True), x, 0.0)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    paper = np.asarray(paper)
    out_i, out_j, out_s = [], [], []
    for start in range(0, len(x), block):
        scores = x[start:start + block] @ x.T
        rows, cols = np.nonzero(scores >= floor)
        rows = rows + start
        keep = (cols > rows) & (paper[rows] != paper[cols])
        out_i.append(rows[keep])
        out_j.append(cols[keep])
        out_s.append(scores[rows[keep] - start, cols[keep]])
    if not out_i:
        z = np.zeros(0, np.int64)
        return z, z, np.zeros(0, np.float32)
    return np.concatenate(out_i), np.concatenate(out_j), np.concatenate(out_s).astype(np.float32)


def pixel_reason(bgr) -> Optional[str]:
    """Why a panel cannot carry an exact-route pair, or None."""
    import cv2
    if bgr is None or bgr.size == 0 or min(bgr.shape[:2]) < 2:
        return "pixels_unavailable"
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / gray.size
    if float(gray.std()) < MIN_STD or float(-(p * np.log2(p)).sum()) < MIN_ENTROPY:
        return "near_constant_panel"
    return None


def _whole_frame_grain(a_bgr, b_bgr, flip: bool = False) -> tuple[Optional[float], str]:
    """Grain for a tier-3 hit, which records no transform: panel A's frame is
    mapped onto panel B's frame and the detector's own residual is asked."""
    import cv2

    from . import image_analysis as IA
    ga, gb = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b_bgr, cv2.COLOR_BGR2GRAY)
    if flip:
        gb = np.ascontiguousarray(gb[:, ::-1])
    M = np.float64([[gb.shape[1] / ga.shape[1], 0, 0], [0, gb.shape[0] / ga.shape[0], 0]])
    return IA._grain_residual_r(ga, gb, M, cv2)


def confirm_near_exact(a_bgr, b_bgr, match: Optional[dict] = None) -> dict:
    """Is B the same picture as A, saved again? `{'near_exact': bool, 'reason':
    first rule that failed or '', ...measurements}`.

    `match` is `overlap_bench.match_pair(a, b, diagnose=False)`; it is run here
    when not given. The first tier-3 or tier-4 group is read whether the
    detector called it evidence or demoted it: `chart_furniture` is the
    detector's name for an elongated match that did not move, which is what an
    exact copy of a blot strip is, and the rules below are stricter than it.
    Nothing here re-derives geometry: no group, no near-exact."""
    out: dict = {"near_exact": False, "reason": "", "grain_floor": grain_floor()}
    for side, im in (("a", a_bgr), ("b", b_bgr)):
        why = pixel_reason(im)
        if why:
            out["reason"] = why
            return out
    if match is None:
        # As the overlap bench runs the tiers on a bare pair: text exclusion off
        # (no localization exists for two loose crops), CPU.
        from . import overlap_bench
        overlap_bench._matcher_environment()
        match = overlap_bench.match_pair(a_bgr, b_bgr, diagnose=False)
    out["matcher_outcome"] = match.get("outcome")
    groups = match.get("independent") or {}
    tier, group = next(((t, g[0]) for t, g in ((3, groups.get("tier3")), (4, groups.get("tier4"))) if g), (None, None))
    if group is None:
        out["reason"] = "no_tier3_or_tier4_match"
        return out
    out["tier"] = tier
    (ha, wa), (hb, wb) = a_bgr.shape[:2], b_bgr.shape[:2]
    lo, hi = NEAR_EXACT["scale"]
    if tier == 3:
        # Perceptual-hash agreement of the two whole frames: geometry is the
        # frame-to-frame mapping, so the frames themselves must agree.
        sx, sy = wb / wa, hb / ha
        out.update(scale=round(float(np.sqrt(sx * sy)), 4), rotation_deg=None, flip=None,
                   matched_frac=1.0, matched_frac_a=1.0, max_hamming=group.get("max_hamming"))
        if abs(sx / sy - 1.0) > NEAR_EXACT["whole_frame_aspect"]:
            out["reason"] = "frames_differ_in_shape"
            return out
        if not lo <= out["scale"] <= hi:
            out["reason"] = "scale_outside_near_identity"
            return out
        grain, note = _whole_frame_grain(a_bgr, b_bgr)
    else:
        scale, rot = group.get("scale"), group.get("rotation_deg")
        out.update(scale=scale, rotation_deg=rot, flip=group.get("flip"), n_inliers=group.get("n_inliers"),
                   matched_frac=group.get("matched_frac"), matched_frac_a=group.get("matched_frac_a"),
                   detector_kind=group.get("kind"))
        if scale is None or rot is None:
            out["reason"] = "geometry_unmeasured"
            return out
        if not lo <= float(scale) <= hi:
            out["reason"] = "scale_outside_near_identity"
            return out
        turn = abs(float(rot)) % 360.0
        turn = min(turn, 360.0 - turn)
        if min(turn, abs(turn - 180.0)) > NEAR_EXACT["rotation_deg"]:
            out["reason"] = "rotated"
            return out
        fracs = (group.get("matched_frac"), group.get("matched_frac_a"))
        if any(f is None or float(f) < NEAR_EXACT["matched_frac"] for f in fracs):
            out["reason"] = "match_covers_part_of_a_panel"
            return out
        grain, note = group.get("grain_residual_r"), "as the detector measured it inside the matched region"
    out["grain_residual_r"] = None if grain is None else round(float(grain), 3)
    out["grain_note"] = note
    if grain is None:
        out["reason"] = "grain_unmeasured"
    elif float(grain) < out["grain_floor"]:
        out["reason"] = "grain_not_shared"
    else:
        out["near_exact"] = True
    return out


def furniture_panels(pairs: Iterable[tuple[int, int]], paper_of) -> set[int]:
    """Panels of every connected cluster of `pairs` that spans
    `FURNITURE_PAPERS` or more papers."""
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(int(a))] = find(int(b))
    clusters: dict[int, set[int]] = {}
    for x in list(parent):
        clusters.setdefault(find(x), set()).add(x)
    out: set[int] = set()
    for members in clusters.values():
        if len({int(paper_of(m)) for m in members}) >= FURNITURE_PAPERS:
            out |= members
    return out
