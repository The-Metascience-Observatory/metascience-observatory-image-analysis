"""Tier-5 clone gate: which hybrid clone hits are worth a reviewer's time.

Experiment `clone_gate_v3` (off by default). The hybrid engines verify a
transform when two regions correlate pixel by pixel, and nothing more: a
culture dish matches itself under rotation, a gutter matches itself a few
pixels along, a blot lane matches its neighbour, a ruler matches its own ticks.
None of the legacy region gates is applied to those hits; they are annotations
(`image_analysis._tier5_hybrid`). On one 2026 JEM retraction the hybrid
engine returned 136,989 hits over 100 panels and none of 38 checked by eye was
real (2026-10-24).

This module measures, for every hit, the facts that tell a copied region from
one of those coincidences, and refuses a hit only by a NAMED rule:

- geometry: A and B overlap (`self_overlap`), or the region is tiny
  (`tiny_region`), or it lies in the panel's border strip (`border_strip`);
- texture: too little of the region has 2-D structure (structure-tensor
  minimum eigenvalue), so 1-D edges, rims, frame lines, gutters and flat
  fills, which match themselves along their own direction, fail
  (`untextured_region`);
- uniqueness: the copied content matches the image at the claimed source no
  better than somewhere else (periodic lanes, ladders, rulers, 1-D ridges,
  symmetric objects); measured as the high-pass NCC peak at the claimed
  source minus the best peak elsewhere (`not_unique`);
- (optional, off by default) a learned panel type such as `Body Imaging`;
- a translation-first prior: a rotated, rescaled or reflected hit was found
  in a far larger hypothesis space and must clear stricter texture and
  uniqueness floors, and its regions may not touch (`transform_not_identified`).

The checks are computed on the hit's own pixels, without reading truth.
Every threshold below was chosen on the measurement recorded in
`docs/datasets/clone-gate-2026-10-24.md`; change one only with that
measurement re-run.
"""
from __future__ import annotations

import math

import numpy as np

VERSION = "1"
EXPERIMENT = "clone_gate_v3"

#: Structure tensor: gradient smoothing and integration scales (px), and the
#: minimum eigenvalue (grey levels^2 per px^2) above which a pixel has 2-D
#: structure. JPEG noise on a flat field sits well below it.
_GRAD_SIGMA = 1.0
_TENSOR_SIGMA = 2.0
LMIN_FLOOR = 0.25
#: Floors recorded for calibration (the decision reads LMIN_FLOOR).
TEXTURE_FLOORS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
#: High-pass for uniqueness and residual tests: gray - Gaussian(sigma).
_HP_SIGMA = 2.0
#: Positions within this radius of the claimed source (and, for a
#: near-identity map, of the copy itself) are the match, not an alternative.
UNIQ_RADIUS = 4
#: Side (px) of the most textured window of the copy used for `core_*`.
CORE_SIDE = 32
#: Uniqueness is searched within this many region sides of A and B.
SEARCH_MARGIN = 2.0
#: `g*` variants (smoothed gray), as shares of the template's smaller side:
#: the claim is the best NCC within CLAIM_FRAC of the expected source, and an
#: alternative must lie EXCL_FRAC away from A and from B.
CLAIM_FRAC = 0.15
EXCL_FRAC = 0.5
#: An image window whose std is below this share of the template's is flat.
FLAT_WINDOW_FRAC = 0.05

# Decision thresholds (see the module docstring).
MIN_AREA_PX = 100
MAX_OVERLAP = 0.2           # |A & B| / min(|A|, |B|)
BORDER_FRAC = 0.03          # border band width, of the smaller panel side
MAX_BORDER_SHARE = 0.5      # of a region inside that band
MIN_TEXTURED = 0.05         # share of region pixels with 2-D structure
MIN_UNIQUENESS = 0.01       # claim NCC minus best elsewhere (smoothed gray)
MIN_TEXTURED_TRANSFORMED = 0.05
MIN_UNIQUENESS_TRANSFORMED = 0.03
#: Median lambda_min / lambda_max over a region's structured pixels: 0 for an
#: edge, ridge or ring, ~0.4 for isotropic texture.
MIN_ISOTROPY = 0.0
#: Translation first: a rotated/rescaled/reflected reading must have a
#: measured uniqueness (or a passing translation reading), and may not
#: rescale by more than this ratio (0: no limit).
REQUIRE_MEASURED_TRANSFORMED = True
MAX_SCALE_RATIO_TRANSFORMED = 0.0
#: A rotated/rescaled/reflected hit proposed ONLY by these engines is refused.
#: `dense_templates` (the `hybrid` profile's 30-degree angle x scale patch
#: lattice) proposed 106,121 of one paper's 136,989 hits. MEASURED 2026-10-24
#: (`hybrid` profile, BioFors IDD): refusing its transformed-only readings
#: kept 88 of 94 localised positives (91 without the rule) and cut negative-
#: image hits 7,049 -> 1,034; adding `dense_multiscale` kept 86, cut to 471.
TRANSFORMED_PROPOSAL_ONLY_ENGINES: tuple[str, ...] = ("dense_templates",)
MIN_ISOTROPY_TRANSFORMED = 0.0
#: Panel types refused outright. EMPTY by default. MEASURED 2026-10-24: on
#: the retracted paper every `Body Imaging` panel was a mouse, a dish or a
#: tumour (62,330 hits), but on a blot paper (10.1038--ncb2090) the learned
#: typer gave that type to fluorescence micrographs and a blot (8 of the 9
#: largest such panels checked by eye; 25,146 hits), and its confidence does
#: not separate the two (0.81-0.97 vs 0.43-0.94). Without the rule the pixel
#: rules and the cap leave 63 more hits on the retracted paper's 15 dish and
#: mouse panels. Coverage is not given away on a type the typer gets wrong.
REFUSED_PANEL_TYPES: frozenset[str] = frozenset()
#: Of the hits every rule passed, a panel keeps at most this many, in
#: `rank_score` order (0: no cap). The engines verify overlapping readings of
#: the same structure by the hundred; a reviewer reads the first few.
MAX_PER_PANEL = 5


def is_translation(hit: dict) -> bool:
    return (not hit.get("flip") and abs(float(hit.get("rotation_deg") or 0)) < 1
            and abs(float(hit.get("scale") or 1) - 1) < .02)


def _near_identity(hit: dict) -> bool:
    return (not hit.get("flip") and abs(float(hit.get("rotation_deg") or 0)) < 5
            and abs(math.log(max(float(hit.get("scale") or 1), 1e-6))) < .05)


class PanelMaps:
    """Per-panel planes every hit reads: high-pass and the structure tensor's
    minimum eigenvalue. Computed once per panel."""

    def __init__(self, gray: np.ndarray, cv2):
        g = np.asarray(gray, dtype=np.float32)
        self.shape = g.shape
        self.gray = g
        self.hp = g - cv2.GaussianBlur(g, (0, 0), _HP_SIGMA)
        smooth = cv2.GaussianBlur(g, (0, 0), _GRAD_SIGMA)
        self.smooth = smooth
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        jxx = cv2.GaussianBlur(gx * gx, (0, 0), _TENSOR_SIGMA)
        jyy = cv2.GaussianBlur(gy * gy, (0, 0), _TENSOR_SIGMA)
        jxy = cv2.GaussianBlur(gx * gy, (0, 0), _TENSOR_SIGMA)
        half_trace = (jxx + jyy) / 2
        disc = np.sqrt(np.maximum(((jxx - jyy) / 2) ** 2 + jxy * jxy, 0))
        self.lmin = half_trace - disc
        self.lmax = half_trace + disc
        h, w = g.shape
        b = max(3, int(round(BORDER_FRAC * min(h, w))))
        self.border = b
        self.cv2 = cv2


def _mask(region: dict, shape, cv2) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """The region's mask over its own (clipped) bounding box, and that box."""
    h, w = shape
    x0, y0, x1, y1 = [int(round(v)) for v in region["bbox"]]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 0), bool), (x0, y0, x0, y0)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    poly = region.get("polygon") or []
    if len(poly) >= 3:
        pts = np.rint(np.asarray(poly, dtype=np.float64) - [x0, y0]).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    else:
        m[:] = 1
    return m.astype(bool), (x0, y0, x1, y1)


def _intersection(ma, ba, mb, bb) -> int:
    x0, y0 = max(ba[0], bb[0]), max(ba[1], bb[1])
    x1, y1 = min(ba[2], bb[2]), min(ba[3], bb[3])
    if x1 <= x0 or y1 <= y0:
        return 0
    a = ma[y0 - ba[1]:y1 - ba[1], x0 - ba[0]:x1 - ba[0]]
    b = mb[y0 - bb[1]:y1 - bb[1], x0 - bb[0]:x1 - bb[0]]
    return int((a & b).sum())


def _peaks(plane, template, expected, self_pos, prefix: str, area, cv2, radius: float,
           claim_radius: float = 2.83) -> dict:
    """NCC of `template` over `plane` inside `area` (x0, y0, x1, y1): its best
    value within `claim_radius` of `expected` (the claimed source), and the best value
    more than `radius` px from it (and from `self_pos`, the copy's own place).
    Image windows with no variance are not candidates: NCC is undefined there
    and OpenCV reports +-1 on them."""
    ax0, ay0, ax1, ay1 = area
    th, tw = template.shape
    tstd = float(template.std())
    # A template may span the area's full width OR height (a strip still has
    # positions to compare along the other axis); one that fills both has no
    # alternative position at all.
    if (th < 4 or tw < 4 or th > ay1 - ay0 or tw > ax1 - ax0
            or (th == ay1 - ay0 and tw == ax1 - ax0) or tstd < 1e-3):
        return {f"{prefix}_status": "unmeasurable"}
    window = np.ascontiguousarray(plane[ay0:ay1, ax0:ax1], dtype=np.float32)
    score = cv2.matchTemplate(window, np.ascontiguousarray(template, dtype=np.float32),
                              cv2.TM_CCOEFF_NORMED)
    mean = cv2.boxFilter(window, cv2.CV_64F, (tw, th), anchor=(0, 0), normalize=True,
                         borderType=cv2.BORDER_CONSTANT)[:score.shape[0], :score.shape[1]]
    sq = cv2.boxFilter(window.astype(np.float64) ** 2, cv2.CV_64F, (tw, th), anchor=(0, 0),
                       normalize=True, borderType=cv2.BORDER_CONSTANT)[:score.shape[0], :score.shape[1]]
    flat = np.sqrt(np.maximum(sq - mean * mean, 0)) < FLAT_WINDOW_FRAC * tstd
    score = np.where(flat, -1.0, np.nan_to_num(score, nan=-1.0, posinf=-1.0, neginf=-1.0))
    sh, sw = score.shape
    yy, xx = np.ogrid[:sh, :sw]
    ex, ey = expected[0] - ax0, expected[1] - ay0
    if self_pos is not None:
        self_pos = (self_pos[0] - ax0, self_pos[1] - ay0)
    near = (xx - ex) ** 2 + (yy - ey) ** 2
    claim_window = near <= claim_radius ** 2
    if not claim_window.any():
        return {f"{prefix}_status": "source_outside_search"}
    claim = float(score[claim_window].max())
    excluded = near <= radius ** 2
    if self_pos is not None:
        excluded |= (xx - self_pos[0]) ** 2 + (yy - self_pos[1]) ** 2 <= radius ** 2
    masked = np.where(excluded, -2.0, score)
    flat_i = int(np.argmax(masked))
    second = float(masked.flat[flat_i]) if (~excluded).any() else -1.0
    where = np.unravel_index(flat_i, score.shape)
    return {f"{prefix}_status": "measured", f"{prefix}_claim": round(claim, 4),
            f"{prefix}_second": round(second, 4), f"{prefix}_margin": round(claim - second, 4),
            f"{prefix}_second_at": [int(where[1]) + ax0, int(where[0]) + ay0]}


def _uniqueness(maps: PanelMaps, hit: dict, ba, bb, full: bool = True) -> dict:
    """High-pass NCC of the copy's content at the claimed source, and the best
    NCC anywhere else in the panel: over the copy's whole box (`uniq`) and over
    its most textured CORE_SIDE window (`core`), where a blot's band edges and a
    gutter's ridge carry less weight than the region's distinctive structure."""
    cv2 = maps.cv2
    h, w = maps.shape
    matrix = np.asarray(hit["affine"], dtype=np.float64)
    if is_translation(hit):
        box = bb
        x0, y0, x1, y1 = box
        templates = {"hp": maps.hp[y0:y1, x0:x1], "gray": maps.smooth[y0:y1, x0:x1]}
        lbox = maps.lmin[y0:y1, x0:x1]
        inverse = cv2.invertAffineTransform(matrix)
        identity_self = True
    else:
        # Q(x) = plane(M x): B's content laid over A's frame, computed over
        # A's box only (a whole-panel warp per hit cost hours on one paper).
        box = ba
        x0, y0, x1, y1 = box
        local = matrix.copy()
        local[:, 2] = matrix[:, :2] @ [x0, y0] + matrix[:, 2]
        flags, size = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, (x1 - x0, y1 - y0)
        templates = {"hp": cv2.warpAffine(maps.hp, local, size, flags=flags),
                     "gray": cv2.warpAffine(maps.smooth, local, size, flags=flags)}
        lbox = cv2.warpAffine(maps.lmin, local, size, flags=flags)
        ok = cv2.warpAffine(np.ones((h, w), np.float32), local, size, flags=flags) > .99
        if ok.mean() < .9:
            return {f"{u}_status": "copy_leaves_panel" for u in ("uniq", "core", "guniq", "gcore")}
        inverse = None
        identity_self = _near_identity(hit)
    # The search area: both regions and SEARCH_MARGIN region-sides around
    # them -- lanes, ladders, ridges and symmetric halves are neighbours.
    reach = int(SEARCH_MARGIN * max(ba[2] - ba[0], ba[3] - ba[1], bb[2] - bb[0], bb[3] - bb[1], 16))
    area = (max(0, min(ba[0], bb[0]) - reach), max(0, min(ba[1], bb[1]) - reach),
            min(w, max(ba[2], bb[2]) + reach), min(h, max(ba[3], bb[3]) + reach))

    def source_for(px, py, tw, th):
        """Top-left of the claimed source of the template at (px, py). For a
        near-translation the displacement is taken AT the template's centre:
        the matrix's translation column is the displacement at the origin,
        which a 0.5-degree rotation moves by ~6 px at 700 px from it."""
        if inverse is None:
            return (px, py)
        c = inverse[:, :2] @ [px + tw / 2, py + th / 2] + inverse[:, 2]
        return (c[0] - tw / 2, c[1] - th / 2)

    def self_for(px, py, tw, th):
        """Where the template's content sits in the panel itself (B), for a
        map close enough to identity that this trivially matches."""
        if not identity_self:
            return None
        if inverse is not None:
            return (px, py)
        c = matrix[:, :2] @ [px + tw / 2, py + th / 2] + matrix[:, 2]
        return (c[0] - tw / 2, c[1] - th / 2)

    side = min(CORE_SIDE, x1 - x0, y1 - y0)
    core = None
    if side >= 8:
        energy = cv2.boxFilter(np.ascontiguousarray(lbox, dtype=np.float32), -1,
                               (side, side), normalize=False, anchor=(0, 0),
                               borderType=cv2.BORDER_CONSTANT)
        energy = energy[:y1 - y0 - side + 1, :x1 - x0 - side + 1]
        cy, cx = np.unravel_index(int(np.argmax(energy)), energy.shape)
        core = (x0 + int(cx), y0 + int(cy))
    out = {}
    originals = {"hp": maps.hp, "gray": maps.smooth}
    if not full:
        # What the decision reads: the gray whole-box test (and, below, the
        # translation reading). The high-pass and core variants are
        # calibration instruments.
        templates = {"gray": templates["gray"]}
        core = None
    for name, template in templates.items():
        search = originals[name]       # B's content (template) sought in the panel itself
        pre = "" if name == "hp" else "g"

        def radii(extent):
            # High-pass: a 2 px claim window, alternatives beyond UNIQ_RADIUS.
            # Gray: the fitted map can be a few px off the true alignment and
            # smooth content has a wide correlation lobe, so the claim is the
            # best value within CLAIM_FRAC of the template side and an
            # alternative must sit EXCL_FRAC of a side away from A and B.
            if name == "hp":
                return UNIQ_RADIUS, 2.83
            return max(UNIQ_RADIUS, EXCL_FRAC * extent), max(2.83, CLAIM_FRAC * extent)
        r, c = radii(min(x1 - x0, y1 - y0))
        out.update(_peaks(search, template, source_for(x0, y0, x1 - x0, y1 - y0),
                          self_for(x0, y0, x1 - x0, y1 - y0), pre + "uniq", area, cv2, r, c))
        if core is None:
            out[pre + "core_status"] = "region_too_small" if full else "not_computed"
            continue
        px, py = core
        r, c = radii(side)
        out.update(_peaks(search, template[py - y0:py - y0 + side, px - x0:px - x0 + side],
                          source_for(px, py, side, side),
                          self_for(px, py, side, side), pre + "core", area, cv2, r, c))
    if core is not None:
        out["core_side"] = int(side)
    # TRANSLATION READING of the same region pair (`tuniq`): B's own pixels
    # sought at A's place by the centroid shift, whatever transform verified.
    # A symmetric band verifies mirrored as readily as copied; the simplest
    # map that explains the pair is the one to judge first.
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    ext = min(tw, th)
    expected = ((ba[0] + ba[2]) / 2 - tw / 2, (ba[1] + ba[3]) / 2 - th / 2)
    out.update(_peaks(maps.smooth, maps.smooth[bb[1]:bb[3], bb[0]:bb[2]], expected, (bb[0], bb[1]),
                      "tuniq", area, cv2, max(UNIQ_RADIUS, EXCL_FRAC * ext), max(2.83, CLAIM_FRAC * ext)))
    return out


def features(maps: PanelMaps, hit: dict, full: bool = True, params: dict | None = None) -> dict:
    """Every measurement the rules read. With `full=False` (the refusing
    experiment) the uniqueness search -- the costly part, ~0.1 s a hit on a
    2,000 px panel -- runs only when the cheaper rules have passed, and only
    the variants the decision reads."""
    cv2 = maps.cv2
    regs = hit.get("regions") or []
    if len(regs) < 2:
        return {"status": "no_region_pair"}
    ma, ba = _mask(regs[0], maps.shape, cv2)
    mb, bb = _mask(regs[1], maps.shape, cv2)
    area_a, area_b = int(ma.sum()), int(mb.sum())
    out = {"status": "measured", "translation": is_translation(hit),
           "area_a": area_a, "area_b": area_b}
    if not area_a or not area_b:
        out["status"] = "empty_region"
        return out
    inter = _intersection(ma, ba, mb, bb)
    out["overlap"] = round(inter / min(area_a, area_b), 4)
    gx = max(0, max(ba[0], bb[0]) - min(ba[2], bb[2]))
    gy = max(0, max(ba[1], bb[1]) - min(ba[3], bb[3]))
    out["bbox_gap_px"] = round(math.hypot(gx, gy), 1)
    ca = np.array([(ba[0] + ba[2]) / 2, (ba[1] + ba[3]) / 2])
    cb = np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2])
    out["shift_px"] = round(float(np.linalg.norm(cb - ca)), 1)
    h, w = maps.shape
    bw = maps.border
    shares, textured, counts = [], [], []
    floors = {f: [] for f in TEXTURE_FLOORS}
    iso, grain = [], []
    for m, (x0, y0, x1, y1) in ((ma, ba), (mb, bb)):
        yy, xx = np.mgrid[y0:y1, x0:x1]
        band = (xx < bw) | (yy < bw) | (xx >= w - bw) | (yy >= h - bw)
        shares.append(float((band & m).sum()) / max(1, int(m.sum())))
        lmin = maps.lmin[y0:y1, x0:x1][m]
        lmax = maps.lmax[y0:y1, x0:x1][m]
        tex = lmin >= LMIN_FLOOR
        textured.append(float(tex.mean()) if tex.size else 0.0)
        counts.append(int(tex.sum()))
        for f in TEXTURE_FLOORS:
            floors[f].append(float((lmin >= f).mean()) if lmin.size else 0.0)
        strong = lmax >= 1.0
        iso.append(float(np.median(lmin[strong] / lmax[strong])) if strong.sum() >= 16 else 0.0)
        grain.append(float(maps.hp[y0:y1, x0:x1][m].std()))
    out["border_share"] = round(max(shares), 4)
    out["textured"] = round(min(textured), 4)
    out["textured_px"] = min(counts)
    for f in TEXTURE_FLOORS:
        out[f"textured_{f:g}"] = round(min(floors[f]), 4)
    out["isotropy"] = round(min(iso), 4)
    out["grain"] = round(min(grain), 3)
    # Residual correlation of A and B, restricted to B's textured pixels.
    matrix = np.asarray(hit["affine"], dtype=np.float64)
    x0, y0, x1, y1 = bb
    adjusted = matrix.copy()
    adjusted[:, 2] -= [x0, y0]
    warped = cv2.warpAffine(maps.hp, adjusted, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                            borderValue=float("nan"))
    hb = maps.hp[y0:y1, x0:x1]
    sel = mb & (maps.lmin[y0:y1, x0:x1] >= LMIN_FLOOR) & np.isfinite(warped)
    if sel.sum() >= 30:
        a, b = hb[sel].astype(np.float64), warped[sel].astype(np.float64)
        a, b = a - a.mean(), b - b.mean()
        den = math.sqrt(float((a * a).sum() * (b * b).sum()))
        out["residual_textured"] = round(float((a * b).sum() / den), 4) if den > 0 else None
    else:
        out["residual_textured"] = None
    if not full and refusals(out, hit, params=params, cheap_only=True):
        out["uniq_status"] = out["guniq_status"] = out["tuniq_status"] = "skipped_after_refusal"
        return out
    out.update(_uniqueness(maps, hit, ba, bb, full=full))
    return out


#: The decision's parameters, so a measurement can evaluate alternatives
#: through the same code path the pipeline runs.
DEFAULTS = {
    "min_area_px": MIN_AREA_PX, "max_overlap": MAX_OVERLAP, "max_border_share": MAX_BORDER_SHARE,
    "texture_floor": LMIN_FLOOR, "min_textured": MIN_TEXTURED,
    "min_textured_transformed": MIN_TEXTURED_TRANSFORMED,
    "uniqueness": "guniq", "min_uniqueness": MIN_UNIQUENESS,
    "min_uniqueness_transformed": MIN_UNIQUENESS_TRANSFORMED,
    "refuse_touching_transformed": True,
    "translation_reading": True,
    "require_measured_transformed": REQUIRE_MEASURED_TRANSFORMED,
    "max_scale_ratio_transformed": MAX_SCALE_RATIO_TRANSFORMED,
    "transformed_proposal_only_engines": TRANSFORMED_PROPOSAL_ONLY_ENGINES,
    "min_isotropy": MIN_ISOTROPY, "min_isotropy_transformed": MIN_ISOTROPY_TRANSFORMED,
    "refused_panel_types": REFUSED_PANEL_TYPES,
}


def refusals(f: dict, hit: dict, panel_type: str | None = None,
             params: dict | None = None, cheap_only: bool = False) -> list[tuple[str, str]]:
    """Every rule the hit fails, in cascade order; empty means it stands.
    `cheap_only` stops before the uniqueness rule (the cascade's probe)."""
    p = DEFAULTS if params is None else {**DEFAULTS, **params}
    out = []
    if panel_type in p["refused_panel_types"]:
        out.append(("panel_type_not_clone_searched",
                    f"the learned detector typed this panel {panel_type}: whole animals, "
                    "dishes and organs match themselves under rotation and reflection"))
    if f.get("status") == "measured_panel_type_only" and out:
        return out
    if f.get("status") != "measured":
        out.append(("clone_gate_unmeasurable", f"region pair could not be measured ({f.get('status')})"))
        return out
    if min(f["area_a"], f["area_b"]) < p["min_area_px"]:
        out.append(("tiny_region", f"{min(f['area_a'], f['area_b'])} px < {p['min_area_px']}"))
    if f["overlap"] > p["max_overlap"]:
        out.append(("self_overlap", f"A and B share {f['overlap']:.0%} of the smaller region: "
                                    "a region matching itself a few pixels over"))
    if f["border_share"] > p["max_border_share"]:
        out.append(("border_strip", f"{f['border_share']:.0%} of a region lies in the panel's "
                                    "border band: frame lines and margins"))
    translation = f["translation"]
    textured = f.get(f"textured_{p['texture_floor']:g}", f.get("textured"))
    tex_floor = p["min_textured"] if translation else p["min_textured_transformed"]
    if textured < tex_floor:
        out.append(("untextured_region", f"only {textured:.0%} of a region has 2-D structure "
                                         f"(floor {tex_floor:.0%}): edges, rims, gutters and fills "
                                         "match themselves along their own direction"))
    iso_floor = p["min_isotropy"] if translation else p["min_isotropy_transformed"]
    if f.get("isotropy", 1.0) < iso_floor:
        out.append(("one_dimensional_structure", f"the region's structure is {f['isotropy']:.3f} isotropic "
                                                 f"(floor {iso_floor}): an edge, rim, ridge or band border, "
                                                 "which matches itself along its own direction"))
    only = set(p["transformed_proposal_only_engines"] or ())
    engines = set(hit.get("engines") or ())
    if not translation and only and engines and engines <= only:
        out.append(("transformed_proposal_only", f"a rotated, rescaled or reflected reading proposed only by "
                                                 f"{', '.join(sorted(engines))}: those lattices verify such "
                                                 "readings of rims, edges and tissue everywhere"))
    if not translation and p["max_scale_ratio_transformed"]:
        scale = float(hit.get("scale") or 1.0)
        ratio = max(scale, 1 / max(scale, 1e-6))
        if ratio > p["max_scale_ratio_transformed"]:
            out.append(("implausible_rescale", f"a {ratio:.2f}x rescaled copy inside one panel "
                                               f"(limit {p['max_scale_ratio_transformed']}x): the "
                                               "multiscale proposals' coincidences, not a paste"))
    if not translation and p["refuse_touching_transformed"] and f["bbox_gap_px"] <= 0:
        out.append(("transform_not_identified", "a rotated, rescaled or reflected match between "
                                                "touching regions: a symmetric object read against itself"))
    if cheap_only:
        return out
    u = p["uniqueness"]
    if (u and not translation and p["require_measured_transformed"]
            and f.get(f"{u}_status") != "measured"
            and not (p.get("translation_reading", True) and f.get("tuniq_status") == "measured"
                     and f["tuniq_margin"] >= p["min_uniqueness"])):
        out.append(("transform_not_identified", f"uniqueness could not be measured "
                                                f"({f.get(f'{u}_status')}) for a rotated, rescaled or "
                                                "reflected reading, and a plain copy does not explain the pair"))
    if u and f.get(f"{u}_status") == "measured":
        floor = p["min_uniqueness"] if translation else p["min_uniqueness_transformed"]
        if f[f"{u}_margin"] < floor:
            # Translation first: a rotated/reflected reading that fails may
            # still be a plain copy of a symmetric region.
            t_ok = (not translation and p.get("translation_reading", True)
                    and f.get("tuniq_status") == "measured"
                    and f["tuniq_margin"] >= p["min_uniqueness"])
            if not t_ok:
                out.append(("not_unique", f"the copy matches the claimed source at {f[f'{u}_claim']:.2f} and "
                                          f"elsewhere at {f[f'{u}_second']:.2f} (margin floor {floor}): "
                                          "a periodic, ridged or symmetric structure, not a one-off paste"))
    return out


def rank_score(f: dict, hit: dict) -> float:
    """Review order among hits the gate keeps: a translation before any
    rotated/rescaled/reflected reading, then the most verified correspondences
    (`n_inliers`); ties keep the engine's order. This is what `triage_rank`
    orders a hybrid clone by. MEASURED 2026-10-24 (BioFors IDD, `hybrid`
    profile, 42 localised positives): a localising hit is in a panel's top 5
    for 39 under this order and for 24 when the uniqueness margin orders first
    -- the template engine's proposals carry no inliers, and they are most of
    what a panel yields."""
    return (1e6 if f.get("translation") else 0.0) + float(hit.get("n_inliers") or 0)


def rank_score_vector(v: dict) -> np.ndarray:
    """`rank_score` over the measurement table's columns."""
    return v["translation"] * 1e6 + v["n_inliers"]


def apply(gray: np.ndarray, hits: list[dict], *, panel_type: str | None = None,
          full: bool = False) -> dict:
    """Measure and judge every hit in place (`hit['clone_gate']`); return a
    count of refusals by first-failing rule. `full` measures every feature of
    every hit (calibration, `clone_gate_v3_annotate`)."""
    import cv2
    counts: dict[str, int] = {}
    if not hits:
        return counts
    maps = None
    for hit in hits:
        if not full and panel_type in REFUSED_PANEL_TYPES:
            f = {"status": "measured_panel_type_only"}
        else:
            maps = maps or PanelMaps(gray, cv2)
            f = features(maps, hit, full=full)
        refused = refusals(f, hit, panel_type)
        hit["clone_gate"] = {"version": VERSION, "features": f,
                             "refused": [{"reason": r, "detail": d} for r, d in refused]}
        key = refused[0][0] if refused else "passed"
        counts[key] = counts.get(key, 0) + 1
    return counts
