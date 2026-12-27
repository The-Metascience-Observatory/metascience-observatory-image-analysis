"""Partial-overlap recall benchmark: one factor at a time, on real panel pixels.

WHY THIS EXISTS. The synthetic RSIID scorecard says the detector finds plain
inter-panel copies (31 of 38) and very few of everything else: partial-overlap
families 21 of 154, splicing 0 of 35, rotation-by-90 9 of 34. RSIID mixes
overlap, scale, rotation and post-processing inside each case, so a recall
lever -- a gate loosened, a matcher replaced -- moves that number for reasons
nobody can name. This module isolates the factors: every positive is a pair
of crops of ONE real panel, and each family varies ONE factor (or one factor
at a second, partial-overlap base) while the rest stay at a fixed base, on
the SAME sources at every level of that factor. A cell is therefore a paired
comparison, and two runs on one fingerprint pair can be diffed item by item.

TWO LAYERS, deliberately separate.

* MATCHER. The shipped tier functions run directly on each pair --
  `_tier3_phash`, `_tier4_transformed`, `_tier6_overlap` (and
  `_tier5_copy_move` for the within-panel clone family, an opt-in tier) --
  with the panels built as two crop siblings of one figure, the within-figure
  case the Masliah allegations live in. Nothing is re-implemented except the
  ~20-line routing block of `analyze_paper_images` that decides which pool a
  panel enters (perceptual / low-texture keypoint-only / excluded), which is
  mirrored in `_route`. Text exclusion is OFF at this layer (no CRAFT masks
  exist for a synthetic pair) and the OCR `text_support` second opinion is
  disabled while its policy is `diagnostic`, because in that policy it can
  never change an outcome (`demote` requires POLICY == "demote"); both are
  written into the run's settings.
* PIPELINE. A subset of pairs is pasted into multi-panel composites with
  distractor panels (`dataset_composites.compose`) and run end to end through
  `analyze_paper_images` in a child process (`dataset_benchmark`'s worker),
  with the production sweep's flags read from `sweep.run_sweep`'s signature,
  so segmentation, gates and demotions are measured too. Text exclusion there
  is whatever the policy resolves to; the run records it and whether the
  CRAFT weights were present.

WHAT A HIT IS. A group whose `duplication_evidence is not False` containing
both panels. A group demoted to context (`chart_furniture`,
`same_field_independent_capture`, `channel_overlay_reshow`, ...) is
`demoted:<kind>` -- found and explained away, which for a positive is a miss
with a named cause, and for a negative is not a false positive. The matcher
outcome follows the production cascade (tier 4 skips a pair tier 3 grouped;
tier 6 skips a pair tiers 3-4 grouped) and the per-tier answers are kept
beside it (`independent`), so a regression in one tier hidden by another is
still visible.

WHAT IT IS NOT. The sources are BioFors pristine panels (CC0, test split,
referenced by no EDD/IDD/CSTD annotation): small panels pulled from PDFs,
median micrograph ~205 x 177 px, blots ~263 x 52. The pool keeps only the
larger ones (`POOL_RULES`) so the absolute-pixel gates (100-px band and
overlap sides, 40-px clusters) are measured on panels of a realistic size
rather than refusing everything by construction -- but small panels remain
the population the gates were tuned against, and a number here is a
statement about THIS generator. It is an instrument for comparing two
detector fingerprints, not a recall estimate for papers.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from .local_paths import DATASETS_DEFAULT

SCHEMA_VERSION = 1
GENERATOR_VERSION = 1
POOL_NAME = "overlap_pool_v1"
#: The frozen source pool ships with the package so the standalone CLI finds
#: it; `build_pool` regenerates it byte-identically from the dataset.
POOL_PATH = Path(__file__).resolve().parents[1] / "data" / f"{POOL_NAME}.json"
SEED = 0

CLASSES = ("micrograph", "blot_gel", "other")
BIOFORS_CLASS = {"Microscopy": "micrograph", "Blot/Gel": "blot_gel",
                 "Macroscopy": "other", "FACS": "other"}
#: Per-class quota and minimum size. MEASURED 2026-10-01 on the BioFors test
#: split's 15,528 pristine images: 2,131 micrographs have a short side >= 200;
#: 532 blots are >= 300 wide and >= 80 tall; 482 Macroscopy/FACS images have a
#: short side >= 160. At most `PER_PAPER` per class per paper, for spread.
POOL_RULES = {
    "micrograph": {"quota": 160, "min_short": 200, "min_long": 200},
    "blot_gel": {"quota": 160, "min_short": 80, "min_long": 300},
    "other": {"quota": 80, "min_short": 160, "min_long": 160},
}
PER_PAPER = 2
#: A source this flat is a blank strip, not a panel; it is left out of the
#: pool (counted in the manifest), never silently.
MIN_GRAY_STD = 8.0

#: Profile sizes: sources per family per class. The design is paired, so each
#: family's sources see every level of that family.
PROFILES = {
    "dev": {"micrograph": 4, "blot_gel": 4, "other": 3, "pipeline_positives": 48, "pipeline_negatives": 12},
    "full": {"micrograph": 14, "blot_gel": 14, "other": 8, "pipeline_positives": 80, "pipeline_negatives": 20},
    # The golden test's own tiny profile is built in the test from checked-in
    # crops; it never reads the dataset.
}

PHOTOMETRIC = ("none", "gamma_0.7", "gamma_1.4", "contrast_+30", "contrast_-30",
               "jpeg_75", "noise_8", "pseudocolour_green")
BASE = {"overlap": 1.0, "scale": 1.0, "rotation": 0, "flip": False, "photometric": "none"}
#: (family, varied factor, levels, fixed overrides of BASE). The `_partial`
#: families are the second base of the two-factor design: the same factor at
#: overlap 0.5, where a region rather than a whole panel is shared.
PAIR_FAMILIES: tuple[tuple[str, str, tuple, dict], ...] = (
    ("overlap", "overlap", (0.1, 0.25, 0.5, 0.75, 1.0), {}),
    ("scale", "scale", (1.0, 1.25, 1.6, 2.0), {}),
    ("scale_partial", "scale", (1.0, 1.25, 1.6, 2.0), {"overlap": 0.5}),
    ("rotation", "rotation", (0, 3, 8, 90, 180), {}),
    ("rotation_flip", "rotation", (0, 3, 8, 90, 180), {"flip": True}),
    ("rotation_partial", "rotation", (0, 3, 8, 90, 180), {"overlap": 0.5}),
    ("photometric", "photometric", PHOTOMETRIC, {}),
    ("photometric_partial", "photometric", PHOTOMETRIC, {"overlap": 0.5}),
    # ANISOTROPIC rescale: B's width times `aspect`, height unchanged. The
    # tier-4 fit is a similarity (`estimateAffinePartial2D`), which cannot
    # represent it. Not in BASE, so adding it changed no existing item id.
    # MEASURED 2026-10-01 before it joined the generator (40 micrographs,
    # overlap 0.5): isotropic x1.25 35/40 hits, x1.25 width only 18/40,
    # x1.5 width only 1/40; at overlap 1.0 the pHash tier rescues all three.
    ("aspect", "aspect", (1.0, 1.1, 1.25, 1.5), {}),
    ("aspect_partial", "aspect", (1.0, 1.1, 1.25, 1.5), {"overlap": 0.5}),
)
#: Region reuse: a patch of A, this share of host B's area, pasted into an
#: unrelated panel of the same class. Splice: this share of B's long axis is
#: A's content, the rest an unrelated panel, joined at a hard seam. Clone:
#: one region of a single panel copied elsewhere in it (tier 5, opt-in).
REGION_LEVELS = (0.1, 0.2, 0.4)
SPLICE_LEVELS = (0.33, 0.5)
CLONE_LEVELS = (0.05, 0.1)
NEGATIVE_FAMILIES = ("neg_adjacent", "neg_different")
#: Negatives draw this many times a family's per-class source count, so the
#: false-positive rate has a denominator worth quoting (dev 66, full 216).
NEGATIVE_MULTIPLIER = 3
#: The minimum overlap the crop geometry must accommodate; fixing the crop
#: size at it keeps one source's crops the same size at every overlap level.
_MIN_OVERLAP = 0.1
#: The pipeline layer's two native-size layouts (`grid_tight` resizes panels
#: to one cell and would rewrite the scale factor).
PIPELINE_LAYOUTS = ("grid_gutter", "banner_grid")
PIPELINE_TIMEOUT_S = 600.0


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonl(path: Path, rows: Iterable[dict]) -> None:
    from ..atomicio import atomic_write_text
    atomic_write_text(path, "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# The frozen source pool
# ---------------------------------------------------------------------------

def _texture_stats(gray: np.ndarray) -> tuple[float, float, float]:
    from .panels import shannon_entropy_bits, top_bin_fraction
    return (round(float(shannon_entropy_bits(gray)), 3), round(float(top_bin_fraction(gray)), 4),
            round(float(gray.std()), 2))


def build_pool(dataset_root: str | Path) -> dict:
    """The pool manifest, computed from BioFors's released JSON and pixels.

    Deterministic and timestamp-free, so a rebuild on any machine holding the
    same dataset is byte-identical to the committed file (`--build-pool`
    verifies that). Pristine means: a test-split image named by none of the
    paper's EDD pairs, IDD images or CSTD images. Train-split papers carry no
    annotation at all, so their silence is not evidence and they are not used.
    """
    from PIL import Image
    root = Path(dataset_root).resolve()
    ann = root / "biofors" / "annotation_files"
    classes = json.loads((ann / "classification.json").read_text())
    test = json.loads((ann / "edd_test_pairs.json").read_text())
    edd = json.loads((ann / "edd_gt.json").read_text())
    idd = json.loads((ann / "idd_gt.json").read_text())
    cstd = json.loads((ann / "cstd_gt.json").read_text())
    candidates: dict[str, list[dict]] = defaultdict(list)
    counts = Counter()
    for paper in sorted(test):
        named = set()
        for key in edd.get(paper, {}):
            named.update(key.split())
        named.update(idd.get(paper, {}))
        named.update(cstd.get(paper, {}))
        for name, biofors_class in sorted(classes[paper].items()):
            cls = BIOFORS_CLASS.get(biofors_class)
            if cls is None:
                continue
            counts["test_split_images"] += 1
            if name in named:
                counts["annotated_excluded"] += 1
                continue
            rel = f"biofors/biofors_images/{paper}/{name}"
            with Image.open(root / rel) as im:
                w, h = im.size
            rule = POOL_RULES[cls]
            if min(w, h) < rule["min_short"] or max(w, h) < rule["min_long"]:
                counts["below_size"] += 1
                continue
            candidates[cls].append({"paper": paper, "name": name, "rel": rel, "w": w, "h": h,
                                    "biofors_class": biofors_class})
    sources = []
    for cls in CLASSES:
        rows = sorted(candidates[cls], key=lambda r: _sha(f"{POOL_NAME}:{r['rel']}"))
        per_paper: Counter = Counter()
        taken = 0
        for r in rows:
            if taken >= POOL_RULES[cls]["quota"]:
                break
            if per_paper[r["paper"]] >= PER_PAPER:
                continue
            gray = np.asarray(Image.open(root / r["rel"]).convert("L"))
            entropy, top_bin, std = _texture_stats(gray)
            if std < MIN_GRAY_STD:
                counts[f"{cls}_flat_excluded"] += 1
                continue
            per_paper[r["paper"]] += 1
            taken += 1
            sources.append({"sha256": _file_sha256(root / r["rel"]), "path": r["rel"], "class": cls,
                            "biofors_class": r["biofors_class"], "paper": r["paper"],
                            "width": r["w"], "height": r["h"], "entropy_bits": entropy,
                            "top_bin": top_bin, "gray_std": std})
        counts[f"{cls}_eligible"] = len(rows)
        counts[f"{cls}_selected"] = taken
    return {"schema_version": SCHEMA_VERSION, "name": POOL_NAME, "dataset": "biofors",
            "dataset_licence": "CC0-1.0 (biofors/LICENSE)",
            "dataset_root_note": "paths are relative to the image-dataset root (image-dataset-fetch --root)",
            "selection": {"split": "test (edd_test_pairs.json keys)",
                          "pristine": "named by no edd_gt pair, idd_gt or cstd_gt entry of its paper",
                          "rules": POOL_RULES, "per_paper_per_class": PER_PAPER,
                          "min_gray_std": MIN_GRAY_STD, "order": f"sha256('{POOL_NAME}:' + path)"},
            "counts": dict(sorted(counts.items())), "sources": sources}


def load_pool(path: str | Path | None = None) -> dict:
    pool = json.loads(Path(path or POOL_PATH).read_text(encoding="utf-8"))
    if pool.get("schema_version") != SCHEMA_VERSION or pool.get("name") != POOL_NAME:
        raise ValueError(f"unsupported overlap pool manifest: {path or POOL_PATH}")
    return pool


# ---------------------------------------------------------------------------
# The generator: specs are parameters only; pixels come from `materialize`
# ---------------------------------------------------------------------------

def _ordered(sources: list[dict], key: str) -> list[dict]:
    return sorted(sources, key=lambda s: _sha(f"{key}:{s['sha256']}"))


def _partner(source: dict, pool_class: list[dict], key: str, exclude: set[str] = frozenset()) -> dict:
    """A same-class source from a DIFFERENT paper: an unrelated panel."""
    for cand in _ordered(pool_class, f"{key}:partner:{source['sha256']}"):
        if cand["paper"] != source["paper"] and cand["sha256"] not in exclude:
            return cand
    raise ValueError(f"no partner from another paper for {source['path']}")


def _item_id(spec: dict) -> str:
    keys = ("generator_version", "seed", "family", "factor", "level", "factors", "source_sha256",
            "partner_sha256", "layer")
    return _sha(json.dumps({k: spec.get(k) for k in keys}, sort_keys=True))[:16]


def generate(pool: dict, profile: str, seed: int = SEED) -> list[dict]:
    """Every item spec of a profile, in a stable order."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; one of {sorted(PROFILES)}")
    size = PROFILES[profile]
    by_class: dict[str, list[dict]] = defaultdict(list)
    for s in pool["sources"]:
        by_class[s["class"]].append(s)
    specs: list[dict] = []

    def emit(family, factor, level, factors, source, *, partner=None, target=True):
        spec = {"generator_version": GENERATOR_VERSION, "seed": seed, "layer": "matcher",
                "family": family, "factor": factor, "level": level, "factors": factors,
                "class": source["class"], "target": target,
                "source_sha256": source["sha256"], "source_path": source["path"],
                "partner_sha256": partner["sha256"] if partner else None,
                "partner_path": partner["path"] if partner else None}
        spec["item_id"] = _item_id(spec)
        specs.append(spec)

    for cls in CLASSES:
        n = size[cls]
        members = by_class.get(cls, [])
        for family, factor, levels, fixed in PAIR_FAMILIES:
            for src in _ordered(members, f"{seed}:{family}")[:n]:
                for level in levels:
                    factors = {**BASE, **fixed, factor: level}
                    emit(family, factor, level, factors, src)
        for family, levels in (("region_reuse", REGION_LEVELS), ("splice", SPLICE_LEVELS)):
            for src in _ordered(members, f"{seed}:{family}")[:n]:
                partner = _partner(src, members, f"{seed}:{family}")
                for level in levels:
                    emit(family, "patch_frac" if family == "region_reuse" else "splice_frac",
                         level, {"frac": level}, src, partner=partner)
        for src in _ordered(members, f"{seed}:clone")[:n]:
            for level in CLONE_LEVELS:
                emit("clone", "clone_frac", level, {"frac": level}, src)
        for src in _ordered(members, f"{seed}:neg_adjacent")[:n * NEGATIVE_MULTIPLIER]:
            emit("neg_adjacent", "negative", "adjacent_zero_overlap", {}, src, target=False)
        for src in _ordered(members, f"{seed}:neg_different")[:n * NEGATIVE_MULTIPLIER]:
            partner = _partner(src, members, f"{seed}:neg_different")
            emit("neg_different", "negative", "different_panel_same_class", {}, src,
                 partner=partner, target=False)
    ids = [s["item_id"] for s in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("overlap bench generated duplicate item ids")
    return specs


def _rng(item_id: str, salt: str = "") -> random.Random:
    return random.Random(int(_sha(f"{item_id}:{salt}")[:16], 16))


def _crop_geometry(h: int, w: int, overlap: float, item_rng: random.Random) -> dict:
    """Two equal crops of an (h, w) source overlapping by `overlap` of their
    area. The crop SIZE depends only on the source, never on the level, so a
    family's levels compare like with like; only B's offset moves.

    Long sources (aspect >= 1.6, every blot) shift along the long axis;
    the rest shift diagonally or along the long axis by a per-source coin."""
    long_axis = max(h, w) / max(1, min(h, w)) >= 1.6 or item_rng.random() < 0.5
    if long_axis:
        if w >= h:
            cw, ch = int(w / (2 - _MIN_OVERLAP)), h
            dx, dy = int(round((1 - overlap) * cw)), 0
        else:
            cw, ch = w, int(h / (2 - _MIN_OVERLAP))
            dx, dy = 0, int(round((1 - overlap) * ch))
        mode = "long_axis"
    else:
        t_max = 1 - math.sqrt(_MIN_OVERLAP)
        cw, ch = int(w / (1 + t_max)), int(h / (1 + t_max))
        t = 1 - math.sqrt(overlap)
        dx, dy = int(round(t * cw)), int(round(t * ch))
        mode = "diagonal"
    achieved = max(0, cw - dx) * max(0, ch - dy) / float(cw * ch)
    return {"mode": mode, "crop_w": cw, "crop_h": ch, "a": [0, 0, cw, ch],
            "b": [dx, dy, dx + cw, dy + ch], "achieved_overlap": round(achieved, 4)}


def _inscribed_rotation(b: np.ndarray, degrees: float, cv2) -> tuple[np.ndarray, list[int]]:
    """Rotate about the centre and keep the largest centred axis-aligned
    rectangle with no fill: a rotated reuse is always also a crop."""
    h, w = b.shape[:2]
    th = math.radians(abs(degrees))
    k = min(w / (w * math.cos(th) + h * math.sin(th)), h / (w * math.sin(th) + h * math.cos(th)))
    M = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), degrees, 1.0)
    rot = cv2.warpAffine(b, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    iw, ih = int(math.floor(w * k)) - 2, int(math.floor(h * k)) - 2
    x0, y0 = (w - iw) // 2, (h - ih) // 2
    return rot[y0:y0 + ih, x0:x0 + iw].copy(), [x0, y0, x0 + iw, y0 + ih]


def photometric(img: np.ndarray, name: str, item_id: str, cv2) -> np.ndarray:
    """One named photometric change; deterministic in `item_id`."""
    if name == "none":
        return img
    if name.startswith("gamma_"):
        g = float(name.split("_")[1])
        lut = np.clip(np.rint(255.0 * (np.arange(256) / 255.0) ** g), 0, 255).astype(np.uint8)
        return cv2.LUT(img, lut)
    if name.startswith("contrast_"):
        c = 1.0 + float(name.split("_")[1]) / 100.0
        mean = float(img.mean())
        return np.clip(np.rint(mean + (img.astype(np.float64) - mean) * c), 0, 255).astype(np.uint8)
    if name.startswith("jpeg_"):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(name.split("_")[1])])
        if not ok:
            raise ValueError("JPEG encode failed")
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if name.startswith("noise_"):
        # Luminance noise, the same on every channel: independent per-channel
        # noise would paint chroma onto a grey panel, which no re-save or
        # rescan does, and the channel-reshow measurement reads chroma.
        sigma = float(name.split("_")[1])
        rng = np.random.default_rng(int(_sha(f"{item_id}:noise")[:16], 16))
        noise = rng.normal(0, sigma, img.shape[:2])
        if img.ndim == 3:
            noise = noise[:, :, None]
        return np.clip(np.rint(img.astype(np.float64) + noise), 0, 255).astype(np.uint8)
    if name == "pseudocolour_green":
        # A grey field re-shown as a fluorescence channel: the intensity moves
        # into one colour plane, the other two go black.
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        z = np.zeros_like(gray)
        return np.dstack([z, gray, z])
    raise ValueError(f"unknown photometric change {name!r}")


def _load_bgr(path: Path, cv2) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"unreadable image: {path}")
    return img


def make_pair(src: np.ndarray, factors: dict, item_id: str, cv2,
              geometry_key: str | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """(A, B, truth) for one pair-family item. B is A's region moved by the
    crop offset, then rotated/flipped, rescaled and photometrically changed,
    in that order (then an anisotropic width change when `aspect` is
    given). `truth["box_b"]` is the shared region in B's frame when no
    geometric change makes it a non-rectangle. `geometry_key` (the source's
    sha256 in the bench) fixes the shift direction per SOURCE, so every level
    of a family moves B the same way."""
    h, w = src.shape[:2]
    geo = _crop_geometry(h, w, float(factors["overlap"]), _rng(geometry_key or item_id, "geometry"))
    ax0, ay0, ax1, ay1 = geo["a"]
    bx0, by0, bx1, by1 = geo["b"]
    a = src[ay0:ay1, ax0:ax1].copy()
    b = src[by0:by1, bx0:bx1].copy()
    # Shared region in B's frame before any geometric change.
    box_b = [max(ax0, bx0) - bx0, max(ay0, by0) - by0, min(ax1, bx1) - bx0, min(ay1, by1) - by0]
    truth = {"geometry": geo, "box_b": box_b}
    rot = int(factors.get("rotation") or 0)
    if rot in (90, 180, 270):
        b = np.ascontiguousarray(np.rot90(b, k=rot // 90))
        truth["box_b"] = None
    elif rot:
        b, inner = _inscribed_rotation(b, float(rot), cv2)
        truth["rotation_inner_box"] = inner
        truth["box_b"] = None
    if factors.get("flip"):
        b = np.ascontiguousarray(b[:, ::-1])
        truth["box_b"] = None
    s = float(factors.get("scale") or 1.0)
    if s != 1.0:
        b = cv2.resize(b, (int(round(b.shape[1] * s)), int(round(b.shape[0] * s))),
                       interpolation=cv2.INTER_CUBIC)
        if truth["box_b"] is not None:
            truth["box_b"] = [int(round(v * s)) for v in truth["box_b"]]
    aspect = float(factors.get("aspect") or 1.0)
    if aspect != 1.0:
        b = cv2.resize(b, (int(round(b.shape[1] * aspect)), b.shape[0]), interpolation=cv2.INTER_CUBIC)
        if truth["box_b"] is not None:
            x0, y0, x1, y1 = truth["box_b"]
            truth["box_b"] = [int(round(x0 * aspect)), y0, int(round(x1 * aspect)), y1]
    b = photometric(b, factors.get("photometric", "none"), item_id, cv2)
    truth.update(a_shape=list(a.shape[:2]), b_shape=list(b.shape[:2]))
    return a, b, truth


def make_region_reuse(src: np.ndarray, host: np.ndarray, frac: float, item_id: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """A = the whole source panel; B = an unrelated panel carrying a patch of
    A, `frac` of B's area, at the host's own aspect."""
    rng = _rng(item_id, "region")
    hh, hw = host.shape[:2]
    ph, pw = int(round(math.sqrt(frac) * hh)), int(round(math.sqrt(frac) * hw))
    shrink = min(1.0, src.shape[0] / ph, src.shape[1] / pw)
    ph, pw = max(8, int(ph * shrink)), max(8, int(pw * shrink))
    sy, sx = rng.randrange(0, src.shape[0] - ph + 1), rng.randrange(0, src.shape[1] - pw + 1)
    ty, tx = rng.randrange(0, hh - ph + 1), rng.randrange(0, hw - pw + 1)
    b = host.copy()
    b[ty:ty + ph, tx:tx + pw] = src[sy:sy + ph, sx:sx + pw]
    return src.copy(), b, {"box_a": [sx, sy, sx + pw, sy + ph], "box_b": [tx, ty, tx + pw, ty + ph],
                           "achieved_frac": round(ph * pw / float(hh * hw), 4)}


def make_splice(src: np.ndarray, host: np.ndarray, frac: float, item_id: str, cv2) -> tuple[np.ndarray, np.ndarray, dict]:
    """B = `frac` of the long axis taken from A (at a random offset), the rest
    from an unrelated panel resized to A's shape, joined at a hard seam."""
    rng = _rng(item_id, "splice")
    h, w = src.shape[:2]
    other = cv2.resize(host, (w, h), interpolation=cv2.INTER_AREA)
    b = other.copy()
    if w >= h:
        ws = max(8, int(round(frac * w)))
        o = rng.randrange(0, w - ws + 1)
        b[:, :ws] = src[:, o:o + ws]
        box_b, box_a = [0, 0, ws, h], [o, 0, o + ws, h]
    else:
        hs = max(8, int(round(frac * h)))
        o = rng.randrange(0, h - hs + 1)
        b[:hs, :] = src[o:o + hs, :]
        box_b, box_a = [0, 0, w, hs], [0, o, w, o + hs]
    return src.copy(), b, {"box_a": box_a, "box_b": box_b}


def make_clone(src: np.ndarray, frac: float, item_id: str) -> tuple[np.ndarray, dict]:
    """One panel with a region (`frac` of its area, the panel's aspect)
    copied to a non-overlapping place inside it."""
    rng = _rng(item_id, "clone")
    h, w = src.shape[:2]
    rh, rw = max(8, int(round(math.sqrt(frac) * h))), max(8, int(round(math.sqrt(frac) * w)))
    out = src.copy()
    for _ in range(200):
        sy, sx = rng.randrange(0, h - rh + 1), rng.randrange(0, w - rw + 1)
        ty, tx = rng.randrange(0, h - rh + 1), rng.randrange(0, w - rw + 1)
        if abs(sy - ty) >= rh or abs(sx - tx) >= rw:
            out[ty:ty + rh, tx:tx + rw] = src[sy:sy + rh, sx:sx + rw]
            return out, {"box_source": [sx, sy, sx + rw, sy + rh], "box_copy": [tx, ty, tx + rw, ty + rh]}
    raise ValueError("no non-overlapping clone placement")


def make_negative(src: np.ndarray, family: str, partner: Optional[np.ndarray], item_id: str,
                  geometry_key: str | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Adjacent zero-overlap crops of one panel (same field, same stain, no
    shared pixels), or same-size crops of two unrelated panels."""
    h, w = src.shape[:2]
    if family == "neg_adjacent":
        if w >= h:
            cw = w // 2
            return src[:, :cw].copy(), src[:, cw:2 * cw].copy(), {"split": "columns"}
        ch = h // 2
        return src[:ch].copy(), src[ch:2 * ch].copy(), {"split": "rows"}
    geo = _crop_geometry(h, w, 1.0, _rng(geometry_key or item_id, "geometry"))
    a = src[0:geo["crop_h"], 0:geo["crop_w"]].copy()
    ph, pw = partner.shape[:2]
    b = partner[0:min(ph, geo["crop_h"]), 0:min(pw, geo["crop_w"])].copy()
    return a, b, {"geometry": geo}


def load_source(dataset_root: Path, rel: str, sha: str, cv2, cache: dict | None = None) -> np.ndarray:
    """A pool source's pixels, refused unless its bytes match the manifest."""
    cache = cache if cache is not None else {}
    if rel not in cache:
        path = Path(dataset_root) / rel
        got = _file_sha256(path)
        if got != sha:
            raise ValueError(f"source changed: {rel} sha256 {got[:12]} != manifest {sha[:12]}")
        cache[rel] = _load_bgr(path, cv2)
    return cache[rel]


def materialize(spec: dict, dataset_root: Path, cv2, cache: dict | None = None) -> dict:
    """Pixels for one spec, after verifying every source's sha256."""
    cache = cache if cache is not None else {}
    src = load_source(dataset_root, spec["source_path"], spec["source_sha256"], cv2, cache)
    partner = (load_source(dataset_root, spec["partner_path"], spec["partner_sha256"], cv2, cache)
               if spec.get("partner_path") else None)
    family, iid = spec["family"], spec["item_id"]
    if family == "clone":
        panel, truth = make_clone(src, float(spec["level"]), iid)
        return {"panels": [panel], "truth": truth}
    if family == "region_reuse":
        a, b, truth = make_region_reuse(src, partner, float(spec["level"]), iid)
    elif family == "splice":
        a, b, truth = make_splice(src, partner, float(spec["level"]), iid, cv2)
    elif family in NEGATIVE_FAMILIES:
        a, b, truth = make_negative(src, family, partner, iid, geometry_key=spec["source_sha256"])
    else:
        a, b, truth = make_pair(src, spec["factors"], iid, cv2, geometry_key=spec["source_sha256"])
    return {"panels": [a, b], "truth": truth}


# ---------------------------------------------------------------------------
# Matcher layer: the shipped tier functions on one pair
# ---------------------------------------------------------------------------

def _matcher_environment(compute_cache: str | None = None) -> None:
    """Process-level settings for the matcher layer, applied in every worker.

    Text exclusion OFF: a synthetic pair has no CRAFT localization, and the
    enforce policy would refuse every panel as `text_localization_unavailable`
    -- a property of the bench, not the detector. The OCR second opinion is
    switched off ONLY while its policy is diagnostic, where it cannot change
    an outcome; were it ever promoted to `demote` it would stay on.

    The host lease ledger is redirected to a run-private directory when
    `compute_cache` is given: the tier functions admit themselves through
    `image_resources.stage_slots`, and on a host where a production sweep
    holds every slot the bench would otherwise wait out the admission deadline
    on every pair. The bench's own concurrency is bounded by `workers`.
    """
    os.environ["METASCIENCE_TEXT_EXCLUSION"] = "off"
    os.environ.setdefault("METASCIENCE_DEVICE", "cpu")
    os.environ.setdefault("METASCIENCE_IMAGE_CPU_BUDGET", "1")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    if compute_cache:
        os.environ["METASCIENCE_COMPUTE_CACHE"] = compute_cache
    from . import text_support
    if text_support.POLICY == "diagnostic":
        text_support.capability = lambda: (None, "overlap_bench: diagnostic-only OCR second opinion disabled")
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass


def _panel(uid: str, bgr: np.ndarray, box: list[int], *, image_path: str = "") -> Any:
    """A crop sibling of one virtual figure, with pixels attached directly.

    The record carries exactly what the harvest gives a `crop_segment`
    (`panels.py`): width/height, a pHash and entropy computed on the decoded
    gray, an empty `content_sha256`, the parent id and crop box, and the
    parent's placement (one figure label)."""
    import cv2
    from . import image_analysis as IA
    from .panels import CROP_SEGMENT, phash64, shannon_entropy_bits
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    rec = {"panel_id": uid, "width": int(bgr.shape[1]), "height": int(bgr.shape[0]),
           "phash": phash64(gray), "entropy_bits": round(float(shannon_entropy_bits(gray)), 3),
           "content_sha256": "", "acquisition": CROP_SEGMENT, "parent_panel_id": "bench_figure",
           "crop_box": box, "placements": [{"page": 1, "figure_label": "Figure 1"}],
           "source": "overlap_bench"}
    if image_path:
        rec["image_path"] = image_path
    p = IA._PoolPanel(f"bench:{uid}", "bench.pdf", rec)
    p._gray, p._gray_loaded = gray, True
    p._color, p._color_loaded = bgr, True
    return p


def _route(panels: list, low_texture_keypoints: bool) -> tuple[list, list, dict]:
    """Which pool each panel enters -- MIRRORS the routing block of
    `analyze_paper_images` ("perceptual eligibility (tiers 3-4)"): no
    exclusion -> both pools; low texture with routing on and not chart-typed
    -> keypoint pool only, tagged `low_texture`; anything else -> no tier."""
    from . import image_analysis as IA
    perceptual, keypoint, refused = [], [], {}
    for p in panels:
        reason = IA._perceptual_exclusion(p)
        p.perc_reason = reason
        if reason == IA._LOW_TEXTURE_REASON and low_texture_keypoints \
                and str(p.p.get("panel_type")) not in IA._CHART_PANEL_TYPES \
                and IA._keypoint_exclusion(p) is None:
            p.p["low_texture"] = True
            keypoint.append(p)
        elif reason is None:
            perceptual.append(p)
            if IA._keypoint_exclusion(p) is None:
                keypoint.append(p)
        else:
            refused[p.uid] = reason
    return perceptual, keypoint, refused


def _evidence(group: dict) -> bool:
    return group.get("duplication_evidence") is not False


def _group_summary(g: dict) -> dict:
    ms = g.get("match_stats") or {}
    keep = ("n_inliers", "inlier_ratio", "scale", "rotation_deg", "flip", "grain_residual_r",
            "matched_frac", "matched_frac_a", "inlier_box_b", "inlier_box_a", "translation_frac")
    out = {"tier": g.get("tier"), "kind": g.get("kind"), "evidence": _evidence(g)}
    out.update({k: ms[k] for k in keep if k in ms})
    if "max_hamming" in g:
        out["max_hamming"] = g["max_hamming"]
    if ms.get("overlap_field"):
        blk = ms["overlap_field"]
        out["overlap_field"] = {k: blk.get(k) for k in ("peak", "margin", "overlap_frac")}
    return out


def _outcome(groups: list[dict]) -> str:
    if not groups:
        return "miss"
    g = groups[0]
    return f"hit_tier{g['tier']}" if _evidence(g) else f"demoted:{g['kind']}"


def _located(group: dict, box_b: list | None, uid_b: str, panels: list[str]) -> Optional[bool]:
    """Did a keypoint/overlap hit land on the shared region? None when the
    tier reports no box (pHash) or the truth is not a rectangle."""
    ms = group.get("match_stats") or {}
    if box_b is None or "inlier_box_b" not in ms:
        return None
    # Stats describe the direction that matched; b may be either panel.
    box = ms["inlier_box_b"] if group["panels"][1] == uid_b else ms.get("inlier_box_a")
    if not box:
        return None
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    x0, y0, x1, y1 = box_b
    mx, my = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
    return bool(x0 - mx <= cx <= x1 + mx and y0 - my <= cy <= y1 + my)


def match_pair(a_bgr: np.ndarray, b_bgr: np.ndarray, *, keypoint_mode: str | None = None,
               low_texture_keypoints: bool | None = None, max_pairs: int | None = None,
               box_b: list | None = None, diagnose: bool = True) -> dict:
    """Run tiers 3, 4 and 6 on one pair exactly as `analyze_paper_images`
    would on two sub-panels of one figure, and say what happened.

    Defaults are READ from the shipped code (`analyze_paper_images`'s
    signature, `_MAX_TRANSFORM_PAIRS`), never restated here."""
    import cv2
    from . import image_analysis as IA
    from . import overlap_field as OF
    defaults = shipped_matcher_defaults()
    keypoint_mode = keypoint_mode or defaults["keypoint_mode"]
    low_texture_keypoints = defaults["low_texture_keypoints"] if low_texture_keypoints is None else low_texture_keypoints
    max_pairs = defaults["max_pairs"] if max_pairs is None else max_pairs
    gap = 24
    pa = _panel("A", a_bgr, [0, 0, a_bgr.shape[0], a_bgr.shape[1]])
    pb = _panel("B", b_bgr, [0, a_bgr.shape[1] + gap, b_bgr.shape[0], a_bgr.shape[1] + gap + b_bgr.shape[1]])
    perceptual, keypoint, refused = _route([pa, pb], low_texture_keypoints)
    caveats: list[str] = []
    t3 = IA._tier3_phash(perceptual, caveats) if len(perceptual) == 2 else []
    t4 = IA._tier4_transformed(keypoint, set(), caveats, max_pairs=max_pairs,
                               keypoint_mode=keypoint_mode) if len(keypoint) == 2 else []
    t6 = IA._tier6_overlap(keypoint, set(), caveats) if len(keypoint) == 2 else []
    independent = {"tier3": [_group_summary(g) for g in t3], "tier4": [_group_summary(g) for g in t4],
                   "tier6": [_group_summary(g) for g in t6]}
    # The production cascade: tier 4 skips a pair any tier-3 group holds,
    # tier 6 one that any tier-3/4 group holds.
    cascade = t3 or t4 or t6
    out = {"outcome": _outcome(cascade), "independent": independent,
           "panel_refusals": refused, "routes": {p.uid: ("keypoint_only" if p.p.get("low_texture") else "both")
                                                 for p in keypoint},
           "entropy_bits": [pa.p["entropy_bits"], pb.p["entropy_bits"]],
           "phash_hamming": None}
    from .panels import hamming64
    out["phash_hamming"] = hamming64(pa.p["phash"], pb.p["phash"])
    if not cascade and refused:
        out["outcome"] = "refused:" + "+".join(sorted(set(refused.values())))
    if cascade and box_b is not None:
        out["located"] = _located(cascade[0], box_b, pb.uid, [pa.uid, pb.uid])
    if diagnose and not any(_evidence(g) for g in cascade) and len(keypoint) == 2:
        # COUNTS, never a verdict: how far the keypoint tier got before a gate
        # refused, and why tier 6 refused. Measured with the tier's own
        # functions (`_good_matches`, `_raw_inliers`, `overlap_field`).
        diag = {}
        engine = IA._make_detector()
        if engine is not None:
            name, det, norm, cv2_ = engine
            fa = det.detectAndCompute(pa.gray(), None)
            fb = det.detectAndCompute(pb.gray(), None)
            feats = []
            for kps, des in (fa, fb):
                feats.append((np.float32([k.pt for k in kps]) if kps else np.empty((0, 2), np.float32), des))
            diag["n_keypoints"] = [len(feats[0][0]), len(feats[1][0])]
            if feats[0][1] is not None and feats[1][1] is not None and len(feats[0][0]) >= 2 and len(feats[1][0]) >= 2:
                cv2.setRNGSeed(0)
                diag["n_ratio_matches"] = len(IA._good_matches(feats[0][1], feats[1][1], norm, cv2_, keypoint_mode))
                diag["n_raw_inliers"] = IA._raw_inliers(feats[0], feats[1], norm, cv2_, keypoint_mode)
            diag["note"] = "default-contrast detection only; the tier retries below 300 keypoints"
        blk = OF.measure(pa.color(), pb.color(), cv2)
        diag["tier6_refusal"] = OF.refusal(blk)
        if blk:
            diag["tier6_block"] = {k: blk.get(k) for k in ("peak", "margin", "overlap_frac", "overlap_w", "overlap_h")}
        out["diagnostics"] = diag
    return out


def match_clone(panel_bgr: np.ndarray, workdir: Path) -> dict:
    """Tier 5 (`intra_panel_clone`, legacy engine) on one panel. The tier
    reloads pixels from disk, so the panel is written to `workdir` first."""
    import cv2
    from . import image_analysis as IA
    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / f"clone_{os.getpid()}.png"
    cv2.imwrite(str(path), panel_bgr)
    p = _panel("C", panel_bgr, [0, 0, panel_bgr.shape[0], panel_bgr.shape[1]], image_path=str(path))
    p.p["acquisition"] = "embedded_stream"
    p.p.pop("parent_panel_id", None)
    p.p.pop("crop_box", None)
    caveats, excluded = [], []
    groups = IA._tier5_copy_move([p], caveats, excluded, workers=1)
    out = {"outcome": _outcome(groups), "independent": {"tier5": [_group_summary(g) for g in groups]},
           "caveats": caveats[:3]}
    if not groups and excluded:
        out["outcome"] = "refused:" + "+".join(sorted({e["reason"] for e in excluded}))
    return out


_WORKER_STATE: dict = {}


def _init_matcher(dataset_root: str, compute_cache: str, workdir: str) -> None:
    _matcher_environment(compute_cache)
    _WORKER_STATE.update(root=Path(dataset_root), workdir=Path(workdir), cache={})


def _run_matcher_item(spec: dict) -> dict:
    import cv2
    started = time.monotonic()
    row = {k: spec[k] for k in ("item_id", "family", "factor", "level", "factors", "class", "target",
                                "source_path", "partner_path")}
    import contextlib
    import io
    chatter = io.StringIO()
    try:
        cache = _WORKER_STATE["cache"]
        if len(cache) > 64:
            cache.clear()
        made = materialize(spec, _WORKER_STATE["root"], cv2, cache)
        truth = made["truth"]
        # The tiers' progress bars write to stderr with `disable=False`; one
        # bar per pair from every worker drowns the log. Kept, not discarded:
        # a failed item carries its tail.
        with contextlib.redirect_stderr(chatter):
            if spec["family"] == "clone":
                result = match_clone(made["panels"][0], _WORKER_STATE["workdir"])
                row["panel_shapes"] = [list(made["panels"][0].shape[:2])]
            else:
                a, b = made["panels"]
                result = match_pair(a, b, box_b=truth.get("box_b"))
                row["panel_shapes"] = [list(a.shape[:2]), list(b.shape[:2])]
        row.update(result, truth=truth, status="completed")
    except Exception as exc:  # noqa: BLE001 -- a failed item is named, never dropped
        row.update(status="failed", outcome=None, error=f"{type(exc).__name__}: {exc}",
                   stderr_tail=chatter.getvalue()[-2000:])
    row["wall_seconds"] = round(time.monotonic() - started, 3)
    return row


def shipped_matcher_defaults() -> dict:
    """The settings the matcher layer uses, read from the code that ships."""
    from . import image_analysis as IA
    sig = inspect.signature(IA.analyze_paper_images).parameters
    return {"keypoint_mode": sig["keypoint_mode"].default,
            "low_texture_keypoints": sig["low_texture_keypoints"].default,
            "max_pairs": IA._MAX_TRANSFORM_PAIRS}


def recorded_constants() -> dict:
    """The gate constants a reader of a recall table needs beside it."""
    from . import image_analysis as IA
    from . import overlap_field as OF
    ia = ("_PHASH_MAX_HAMMING", "_ENTROPY_MIN_BITS", "_TOP_BIN_MAX", "_SIFT_RATIO", "_MIN_INLIERS",
          "_MIN_INLIER_RATIO", "_LARGE_CORE_INLIERS", "_MIN_INLIER_RATIO_LARGE_CORE",
          "_MIN_INLIERS_CORROBORATED", "_GRAIN_SAME_SOURCE_MIN", "_MIN_CLUSTER_PX", "_MIN_CLUSTER_FRAC",
          "_BAND_MIN_PX", "_SCALE_RANGE", "_MAX_SHEAR_DEG", "_MIN_SPREAD_FRACTION", "_RANSAC_REPROJ_PX",
          "_MAX_KEYPOINTS", "_LOW_CONTRAST_MIN_KEYPOINTS", "_LOW_CONTRAST_THRESHOLD",
          "_PARTIAL_MATCH_MAX_FRAC", "_PARTIAL_MIN_INLIERS", "_COLOUR_MAX_ANGLE_DEG", "_MAX_TRANSFORM_PAIRS")
    of = ("OVERLAP_MIN_FRAC", "OVERLAP_MAX_FRAC", "OVERLAP_MIN_SIDE_PX", "PEAK_MIN", "MARGIN_MIN",
          "SIDELOBE_RADIUS", "MIN_SIDE_PX", "ENTROPY_MIN_BITS", "TOP_BIN_MAX")
    engine = IA._make_detector()
    import cv2
    return {"image_analysis": {k: getattr(IA, k) for k in ia if hasattr(IA, k)},
            "overlap_field": {k: getattr(OF, k) for k in of if hasattr(OF, k)},
            "keypoint_engine": engine[0] if engine else None, "opencv": cv2.__version__}


# ---------------------------------------------------------------------------
# Pipeline layer: composites through analyze_paper_images
# ---------------------------------------------------------------------------

def shipped_pipeline_flags() -> dict:
    """The production sweep's detector flags, read from `run_sweep`."""
    from .sweep import run_sweep
    sig = inspect.signature(run_sweep).parameters
    keys = ("segment_montages", "panel_detector", "keypoint_mode", "low_texture_keypoints", "copy_move")
    return {k: sig[k].default for k in keys}


def select_pipeline(specs: list[dict], profile: str, seed: int = SEED) -> list[dict]:
    """A stratified subset for the end-to-end layer: positives round-robin
    over (family, level) cells, negatives split between the two families.
    The clone family is left out: its tier is opt-in and off in sweeps."""
    size = PROFILES[profile]
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for s in specs:
        if s["target"] and s["family"] != "clone":
            cells[(s["family"], str(s["level"]))].append(s)
    for key in cells:
        cells[key].sort(key=lambda s: _sha(f"{seed}:pipeline:{s['item_id']}"))
    chosen: list[dict] = []
    order = sorted(cells, key=lambda k: _sha(f"{seed}:pipeline-cell:{k}"))
    depth = 0
    while len(chosen) < size["pipeline_positives"] and any(len(cells[k]) > depth for k in order):
        for key in order:
            if len(chosen) >= size["pipeline_positives"]:
                break
            if len(cells[key]) > depth:
                chosen.append(cells[key][depth])
        depth += 1
    negatives = sorted((s for s in specs if not s["target"]), key=lambda s: _sha(f"{seed}:pipeline:{s['item_id']}"))
    per = size["pipeline_negatives"] // len(NEGATIVE_FAMILIES)
    for fam in NEGATIVE_FAMILIES:
        chosen.extend([s for s in negatives if s["family"] == fam][:per])
    return chosen


def build_composite(spec: dict, pool: dict, dataset_root: Path, out_png: Path, cv2) -> dict:
    """Paste one pair into a multi-panel figure with 2-4 distractors (same
    class, papers other than the pair's) and return the composite case."""
    from PIL import Image
    from .dataset_composites import compose
    made = materialize(spec, dataset_root, cv2)
    a, b = made["panels"]
    rng = _rng(spec["item_id"], "composite")
    used = {spec["source_sha256"], spec.get("partner_sha256")}
    papers = {s["paper"] for s in pool["sources"] if s["sha256"] in used}
    same = [s for s in pool["sources"] if s["class"] == spec["class"] and s["paper"] not in papers]
    distractors = _ordered(same, f"{spec['item_id']}:distractors")[:rng.randint(2, 4)]
    panels = [{"image": Image.fromarray(a[:, :, ::-1]), "class": spec["class"], "source": "bench:A"},
              {"image": Image.fromarray(b[:, :, ::-1]), "class": spec["class"], "source": "bench:B"}]
    for d in distractors:
        img = load_source(dataset_root, d["path"], d["sha256"], cv2)
        panels.append({"image": Image.fromarray(img[:, :, ::-1]), "class": d["class"], "source": f"distractor:{d['path']}"})
    rng.shuffle(panels)
    layout = PIPELINE_LAYOUTS[rng.randrange(len(PIPELINE_LAYOUTS))]
    im, placed = compose(panels, layout, rng)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_png, format="PNG")
    idx = {p["source"]: i for i, p in enumerate(placed)}
    return {"layout": layout, "size": list(im.size), "panel_boxes": [p["box"] for p in placed],
            "panel_sources": [p["source"] for p in placed],
            "positive_panels": [idx["bench:A"], idx["bench:B"]] if spec["target"] else [],
            "pair_panels": [idx["bench:A"], idx["bench:B"]], "scale": placed[0]["scale"] if placed else 1.0,
            "n_panels": len(placed), "distractors": [d["path"] for d in distractors]}


#: A crop LOCALIZES a placed panel when it holds at least this share of the
#: panel ... and the panel is at least this share of the crop. IoU >= 0.5
#: (`score_composite`'s rule) is kept beside it as `found_iou05`, but it is
#: the wrong instrument for a gutter crop that spans a half-empty grid row:
#: MEASURED 2026-10-01 on a three-panel 2 x 2 composite, the crop holding the
#: whole rotated copy was twice its width (white cell beside it), IoU 0.43,
#: and the detector's correct seg1-seg3 match scored as a miss (LESSONS §13).
#: The second share stops one crop spanning two panels from standing for both.
COVER_PANEL_MIN = 0.5
COVER_CROP_MIN = 0.25


def _covers(panel_box, crop_box) -> bool:
    ix0, iy0 = max(panel_box[0], crop_box[0]), max(panel_box[1], crop_box[1])
    ix1, iy1 = min(panel_box[2], crop_box[2]), min(panel_box[3], crop_box[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    pa = (panel_box[2] - panel_box[0]) * (panel_box[3] - panel_box[1])
    ca = (crop_box[2] - crop_box[0]) * (crop_box[3] - crop_box[1])
    return bool(pa and ca and inter / pa >= COVER_PANEL_MIN and inter / ca >= COVER_CROP_MIN)


def _score_pipeline(case: dict, result: dict) -> dict:
    """The pair verdict on one composite, and WHICH group found it.

    A group finds the pair when two DISTINCT member crops cover the two pair
    panels (`_covers`). `score_composite`'s IoU verdict is kept as
    `found_iou05` so the two instruments can be compared."""
    from .dataset_composites import score_composite
    sc = score_composite(case, result)
    index = result.get("benchmark_panel_index") or []
    boxes = {p["uid"]: (p["crop_box"][1], p["crop_box"][0], p["crop_box"][3], p["crop_box"][2])
             for p in index if p.get("acquisition") == "crop_segment" and p.get("crop_box")}
    pa, pb = (case["panel_boxes"][i] for i in case["pair_panels"])
    on_pair = []
    for g in result.get("duplicate_groups") or []:
        members = [u for u in (g.get("panels") or []) if u in boxes]
        hit = any(_covers(pa, boxes[x]) and _covers(pb, boxes[y])
                  for x in members for y in members if x != y)
        if hit:
            on_pair.append({"tier": g.get("tier"), "kind": g.get("kind"), "evidence": _evidence(g)})
    found = any(g["evidence"] for g in on_pair)
    first = next((g for g in on_pair if g["evidence"]), on_pair[0] if on_pair else None)
    outcome = ("miss" if first is None else
               f"hit_tier{first['tier']}" if first["evidence"] else f"demoted:{first['kind']}")
    localized = [any(_covers(case["panel_boxes"][i], x) for x in boxes.values()) for i in case["pair_panels"]]
    if first is None and not all(localized):
        outcome = "miss:pair_not_split"
    return {"found": found, "found_iou05": sc["pair_found"] if case["positive_panels"] else None,
            "outcome": outcome, "groups_on_pair": on_pair, "pair_localized": localized,
            "candidate_fired": sc["candidate_fired"], "localization": sc["localization"]}


#: The consumers whose eligibility decides a PAIR answer in this layer.
_PAIR_CONSUMERS = ("perceptual", "transformed", "overlap")


def _pipeline_verdict(case: dict, result: dict) -> dict:
    """Status and score of one composite from the detector's own output.

    A pair NOT found while text eligibility was incomplete for a pair
    consumer is `incomplete`, outside the denominator -- the same rule as
    `dataset_benchmark._text_incomplete`: an unexamined pair is not a miss
    (LESSONS §1). A pair found under incomplete eligibility still counts."""
    cov = result.get("text_exclusion_coverage") or {}
    out = _score_pipeline(case, result)
    incomplete = sorted(k for k in _PAIR_CONSUMERS if (cov.get(k) or {}).get("status") == "incomplete")
    out.update(status="completed",
               text_exclusion={k: {"policy": v.get("policy"), "status": v.get("status")} for k, v in cov.items()},
               text_localization_status=(result.get("text_localization") or {}).get("status"),
               panel_detector_mode=(result.get("panel_detector") or {}).get("mode"),
               n_eligible=result.get("n_eligible"))
    if incomplete and not out["found"]:
        out.update(status="incomplete", detail=f"text eligibility incomplete for {', '.join(incomplete)}")
    return out


def rescore_pipeline(run_dir: str | Path) -> dict:
    """Re-score every retained composite of a run from its saved detector
    answer (`case.json` + `detector.json`), rewrite `pipeline.jsonl` and the
    summaries. A change of SCORING never needs the detector re-run."""
    run_dir = Path(run_dir)
    old = {r["item_id"]: r for r in _read_jsonl(run_dir / "pipeline.jsonl")}
    rows = []
    for iid, row in sorted(old.items()):
        work = Path(row["artifact_dir"])
        case_f, det_f = work / "case.json", work / "detector.json"
        if row.get("status") in ("completed", "incomplete") and case_f.is_file() and det_f.is_file():
            result = json.loads(det_f.read_text(encoding="utf-8"))
            for k in list(row):
                if k not in ("item_id", "family", "factor", "level", "class", "target", "layout", "n_panels",
                             "composite_scale", "resumed", "wall_seconds", "artifact_dir"):
                    row.pop(k)
            row.update(_pipeline_verdict(json.loads(case_f.read_text(encoding="utf-8")), result))
        rows.append(row)
    _jsonl(run_dir / "pipeline.jsonl", rows)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    summary["pipeline"] = summarize(rows, layer="pipeline")
    if (run_dir / "items.jsonl").is_file():  # same scorer version for both layers
        summary["matcher"] = summarize(_read_jsonl(run_dir / "items.jsonl"), layer="matcher")
    _write_summaries(run_dir, summary)
    return summary


def _run_pipeline_case(spec: dict, case: dict, png: Path, flags: dict, onnx: str | None,
                       env: dict, timeout: float) -> dict:
    work = png.parent
    request = {"images": [str(png)], "variant": "original", "copy_move": bool(flags["copy_move"]),
               "segment_montages": bool(flags["segment_montages"]), "panel_detector": flags["panel_detector"],
               "panel_detector_onnx": onnx, "low_texture_keypoints": bool(flags["low_texture_keypoints"]),
               "keypoint_mode": flags["keypoint_mode"]}
    from .retain import detector_fingerprint
    # RESUME by stamp: a detector answer is reused only for the same request,
    # the same composite bytes and the same detector fingerprint.
    stamp = {"request": request, "composite_sha256": _file_sha256(png),
             "detector_fingerprint": detector_fingerprint(), "case": case}
    previous = work / "stamp.json"
    reuse = (previous.is_file() and (work / "detector.json").is_file()
             and json.loads(previous.read_text(encoding="utf-8")) == stamp)
    if not reuse:
        for stale in ("detector.json", "worker.log", "stamp.json"):
            (work / stale).unlink(missing_ok=True)
    (work / "request.json").write_text(json.dumps(request, indent=2), encoding="utf-8")
    row = {k: spec[k] for k in ("item_id", "family", "factor", "level", "class", "target")}
    row.update(layout=case["layout"], n_panels=case["n_panels"], composite_scale=case["scale"], resumed=reuse)
    started = time.monotonic()
    try:
        if not reuse:
            with (work / "worker.log").open("w") as log:
                proc = subprocess.run([sys.executable, "-m", "metascience_observatory_image_analysis.image_forensics.dataset_benchmark",
                                       "--worker", str(work / "request.json"), str(work / "detector.json")],
                                      stdout=log, stderr=subprocess.STDOUT, timeout=timeout, env=env)
            if not proc.returncode and (work / "detector.json").is_file():
                previous.write_text(json.dumps(stamp, sort_keys=True), encoding="utf-8")
        returncode = 0 if reuse else proc.returncode
        if returncode or not (work / "detector.json").is_file():
            row.update(status="failed", detail=f"worker exit {returncode}; see {work / 'worker.log'}")
        else:
            result = json.loads((work / "detector.json").read_text(encoding="utf-8"))
            if not result.get("success"):
                row.update(status="refused", detail=str(result.get("error"))[:300])
            else:
                row.update(_pipeline_verdict(case, result))
    except subprocess.TimeoutExpired:
        row.update(status="timeout", detail=f"worker exceeded {timeout} s")
    row["wall_seconds"] = round(time.monotonic() - started, 3)
    row["artifact_dir"] = str(work)
    return row


def craft_available() -> dict:
    """Whether the enforce policy can localize text on THIS machine."""
    from .text_regions import model_path
    try:
        import easyocr  # noqa: F401
        package = True
    except ImportError:
        package = False
    weights = model_path().is_file()
    return {"available": bool(package and weights), "easyocr_importable": package,
            "weights_present": weights, "weights_path": str(model_path())}


# ---------------------------------------------------------------------------
# Summaries and comparison
# ---------------------------------------------------------------------------

def _is_hit(row: dict) -> bool:
    return str(row.get("outcome") or "").startswith("hit_")


def summarize(rows: list[dict], *, layer: str) -> dict:
    """Recall per (family, level, class) on positives, the false-positive
    rate per (family, class) on negatives, outcome counts beside both.

    A failed item is counted in `n_not_completed` and kept OUT of the denominator,
    so a crash can never read as a miss, nor vanish."""
    cells: dict[tuple, dict] = {}

    def cell(key):
        return cells.setdefault(key, {"n": 0, "hits": 0, "n_not_completed": 0, "outcomes": Counter(), "located": Counter()})

    for r in rows:
        level = str(r["level"])
        for cls in (r["class"], "all"):
            c = cell((r["family"], r.get("factor"), level, cls))
            if r.get("status") != "completed":
                c["n_not_completed"] += 1
                continue
            c["n"] += 1
            c["hits"] += int(_is_hit(r) if layer == "matcher" else bool(r.get("found")))
            c["outcomes"][r.get("outcome") or "none"] += 1
            if r.get("located") is not None:
                c["located"][str(r["located"])] += 1
    out = []
    for (family, factor, level, cls), c in sorted(cells.items(), key=lambda kv: tuple(map(str, kv[0]))):
        target = family not in NEGATIVE_FAMILIES
        out.append({"family": family, "factor": factor, "level": level, "class": cls, "target": target,
                    "n": c["n"], "n_not_completed": c["n_not_completed"],
                    ("hits" if target else "false_positives"): c["hits"],
                    ("recall" if target else "fp_rate"): round(c["hits"] / c["n"], 4) if c["n"] else None,
                    "outcomes": dict(sorted(c["outcomes"].items())),
                    "located": dict(c["located"])})
    return {"layer": layer, "n_items": len(rows),
            "n_completed": sum(r.get("status") == "completed" for r in rows),
            "status_counts": dict(Counter(r.get("status") for r in rows)), "cells": out}


def _family_order() -> list[str]:
    return ([f for f, *_ in PAIR_FAMILIES] + ["region_reuse", "splice", "clone"] + list(NEGATIVE_FAMILIES))


def markdown_table(summary: dict) -> str:
    """Family x level rows; per-class k/n columns; outcome counts (all classes)."""
    by = defaultdict(dict)
    for c in summary["cells"]:
        by[(c["family"], c["level"])][c["class"]] = c
    lines = [f"### {summary['layer']} layer ({summary['n_completed']} of {summary['n_items']} items completed; "
             f"status {summary['status_counts']})", "",
             "| family | level | all | micrograph | blot_gel | other | outcomes (all classes) |",
             "|---|---|---|---|---|---|---|"]
    order = {f: i for i, f in enumerate(_family_order())}

    def level_key(v):
        try:
            return (0, float(v))
        except ValueError:
            return (1, v)

    for (family, level) in sorted(by, key=lambda k: (order.get(k[0], 99), level_key(k[1]))):
        row = by[(family, level)]
        cols = []
        for cls in ("all",) + CLASSES:
            c = row.get(cls)
            if not c:
                cols.append("-")
                continue
            k = c.get("hits", c.get("false_positives"))
            fail = f" (+{c['n_not_completed']} not completed)" if c["n_not_completed"] else ""
            cols.append(f"{k}/{c['n']}{fail}")
        tag = "" if row.get("all", {}).get("target", True) else " (FP)"
        outcomes = ", ".join(f"{k} {v}" for k, v in row.get("all", {}).get("outcomes", {}).items())
        lines.append(f"| {family}{tag} | {level} | " + " | ".join(cols) + f" | {outcomes} |")
    return "\n".join(lines) + "\n"


def compare(run_a: str | Path, run_b: str | Path) -> dict:
    """Per-cell item-set differences between two runs of ONE profile.

    For positives `lost` (hit in A, not in B) and `gained`; for negatives
    `new_false_positives` and `cleared_false_positives`. An item present in
    only one run is listed as such and never counted as lost or gained -- a
    difference in what was generated is not a difference in what was found."""
    out: dict[str, Any] = {"run_a": str(run_a), "run_b": str(run_b), "layers": {}}
    for layer, name in (("matcher", "items.jsonl"), ("pipeline", "pipeline.jsonl")):
        pa, pb = Path(run_a) / name, Path(run_b) / name
        if not (pa.is_file() and pb.is_file()):
            out["layers"][layer] = {"status": "not_comparable",
                                    "missing": [str(p) for p in (pa, pb) if not p.is_file()]}
            continue
        ra = {r["item_id"]: r for r in _read_jsonl(pa)}
        rb = {r["item_id"]: r for r in _read_jsonl(pb)}

        def hit(r):
            if r.get("status") != "completed":
                return None
            return _is_hit(r) if layer == "matcher" else bool(r.get("found"))

        cells: dict[str, dict] = defaultdict(lambda: defaultdict(list))
        for iid in sorted(set(ra) & set(rb)):
            a, b = ra[iid], rb[iid]
            key = f"{a['family']}|{a['level']}|{a['class']}"
            ha, hb = hit(a), hit(b)
            if ha is None or hb is None:
                cells[key]["not_completed_in_one_run"].append(iid)
            elif ha and not hb:
                cells[key]["lost" if a["target"] else "cleared_false_positives"].append(iid)
            elif hb and not ha:
                cells[key]["gained" if a["target"] else "new_false_positives"].append(iid)
            elif (a.get("outcome") != b.get("outcome")):
                cells[key]["outcome_changed"].append(iid)
        out["layers"][layer] = {"status": "compared", "n_common": len(set(ra) & set(rb)),
                                "only_in_a": sorted(set(ra) - set(rb)), "only_in_b": sorted(set(rb) - set(ra)),
                                "cells": {k: dict(v) for k, v in sorted(cells.items())},
                                "totals": {kind: sum(len(v.get(kind, [])) for v in cells.values())
                                           for kind in ("lost", "gained", "new_false_positives",
                                                        "cleared_false_positives", "outcome_changed",
                                                        "not_completed_in_one_run")}}
    return out


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

def _resolve_dataset_root(dataset_root: str | Path | None) -> Path:
    candidates = [dataset_root] if dataset_root else [
        os.environ.get("METASCIENCE_IMAGE_DATASETS"), str(DATASETS_DEFAULT)]
    for c in candidates:
        if c and (Path(c) / "biofors" / "biofors_images").is_dir():
            return Path(c).resolve()
    raise FileNotFoundError(
        "BioFors pixels not found under " + ", ".join(str(c) for c in candidates if c)
        + "; pass --dataset-root (the image-dataset-fetch root) or set METASCIENCE_IMAGE_DATASETS")


def run_key(fingerprint: str) -> str:
    """The run directory's name: the detector, and the recall experiments
    active in this process -- two runs differing only in a lever must never
    overwrite each other."""
    from .image_analysis import active_experiments
    experiments = active_experiments()
    return fingerprint[:12] + ("_x-" + "+".join(experiments) if experiments else "")


def run_profile(profile: str, out_dir: str | Path, workers: int = 2, *,
                dataset_root: str | Path | None = None, layers: tuple[str, ...] = ("matcher", "pipeline"),
                pool_path: str | Path | None = None, seed: int = SEED, log=print,
                share_host_ledger: bool = False) -> dict:
    """Generate, run and summarize one profile; the entry point the gate calls.

    Writes `<out_dir>/<fingerprint[:12]>/<profile>/` -- `items.jsonl`
    (matcher), `pipeline.jsonl`, `settings.json`, `summary.json`,
    `summary.md` -- and returns the summary. A rerun on the same fingerprint
    replaces that directory's files; two fingerprints never share one."""
    import cv2
    from .retain import detector_fingerprint
    if workers < 1:
        raise ValueError("workers must be >= 1")
    unknown = set(layers) - {"matcher", "pipeline"}
    if unknown:
        raise ValueError(f"unknown layers: {sorted(unknown)}")
    root = _resolve_dataset_root(dataset_root)
    pool = load_pool(pool_path)
    specs = generate(pool, profile, seed)
    fingerprint = detector_fingerprint()
    run_dir = Path(out_dir).resolve() / run_key(fingerprint) / profile
    run_dir.mkdir(parents=True, exist_ok=True)
    compute_cache = None if share_host_ledger else str(run_dir / "compute_cache")
    settings = {"schema_version": SCHEMA_VERSION, "generator_version": GENERATOR_VERSION,
                "profile": profile, "profile_size": PROFILES[profile], "seed": seed,
                "detector_fingerprint": fingerprint, "pool": POOL_NAME,
                "pool_sha256": _file_sha256(Path(pool_path or POOL_PATH)), "dataset_root": str(root),
                "started_at": datetime.now(timezone.utc).isoformat(), "workers": workers,
                "matcher": {"text_exclusion": "off (no CRAFT localization exists for a synthetic pair)",
                            "ocr_text_support": "disabled while text_support.POLICY == 'diagnostic' (cannot change an outcome)",
                            "context": "two crop siblings of one figure, one figure label (the within-figure case)",
                            "defaults": shipped_matcher_defaults(), "constants": recorded_constants(),
                            "host_lease_ledger": "shared" if share_host_ledger else f"run-private ({compute_cache})"},
                "n_items": len(specs)}
    log(f"overlap-bench {profile}: {len(specs)} items, detector {fingerprint[:12]}, out {run_dir}")
    summary: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "profile": profile,
                               "detector_fingerprint": fingerprint, "run_dir": str(run_dir)}
    if "matcher" in layers:
        rows = []
        workdir = tempfile.mkdtemp(prefix="overlap-bench-", dir=run_dir)
        import multiprocessing
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_matcher, initargs=(str(root), compute_cache, workdir)) as ex:
            futures = [ex.submit(_run_matcher_item, s) for s in specs]
            for i, fut in enumerate(as_completed(futures), 1):
                rows.append(fut.result())
                if i % 100 == 0 or i == len(futures):
                    log(f"  matcher {i}/{len(futures)}")
        import shutil
        shutil.rmtree(workdir, ignore_errors=True)
        rows.sort(key=lambda r: r["item_id"])
        _jsonl(run_dir / "items.jsonl", rows)
        summary["matcher"] = summarize(rows, layer="matcher")
    if "pipeline" in layers:
        flags = shipped_pipeline_flags()
        from .model_store import panel_detector_resolution
        resolution = panel_detector_resolution(flags["panel_detector"]) if flags["segment_montages"] else None
        onnx = (resolution or {}).get("weights_path")
        craft = craft_available()
        from .text_regions import rollout_status
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   METASCIENCE_IMAGE_CPU_BUDGET="1", METASCIENCE_DEVICE=os.environ.get("METASCIENCE_DEVICE", "cpu"))
        if compute_cache:
            env["METASCIENCE_COMPUTE_CACHE"] = compute_cache
        policy = rollout_status()["policies"]
        settings["pipeline"] = {"flags": flags, "panel_detector_resolution": resolution,
                                "text_exclusion_policies": policy, "craft": craft,
                                "text_exclusion_effective": ("enforce" if policy.get("transformed") == "enforce"
                                                             and craft["available"] else
                                                             f"{policy.get('transformed')} (CRAFT available: {craft['available']})"),
                                "device": env["METASCIENCE_DEVICE"], "layouts": PIPELINE_LAYOUTS,
                                "timeout_s": PIPELINE_TIMEOUT_S}
        chosen = select_pipeline(specs, profile, seed)
        jobs = []
        for spec in chosen:
            png = run_dir / "pipeline_cases" / spec["item_id"] / "composite.png"
            case = build_composite(spec, pool, root, png, cv2)
            (png.parent / "case.json").write_text(json.dumps(case, indent=1), encoding="utf-8")
            jobs.append((spec, case, png))
        rows = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_run_pipeline_case, spec, case, png, flags, onnx, env, PIPELINE_TIMEOUT_S)
                       for spec, case, png in jobs]
            for i, fut in enumerate(as_completed(futures), 1):
                rows.append(fut.result())
                if i % 10 == 0 or i == len(futures):
                    log(f"  pipeline {i}/{len(futures)}")
        rows.sort(key=lambda r: r["item_id"])
        _jsonl(run_dir / "pipeline.jsonl", rows)
        summary["pipeline"] = summarize(rows, layer="pipeline")
    settings["finished_at"] = datetime.now(timezone.utc).isoformat()
    # The fingerprint is cached per process; recompute it from the files.
    settings["code_unchanged_during_run"] = detector_fingerprint.__wrapped__() == fingerprint
    summary["code_unchanged_during_run"] = settings["code_unchanged_during_run"]
    (run_dir / "settings.json").write_text(json.dumps(settings, indent=2, sort_keys=True, default=str), encoding="utf-8")
    _write_summaries(run_dir, summary)
    log(f"summary: {run_dir / 'summary.md'}")
    return summary


def _write_summaries(run_dir: Path, summary: dict) -> None:
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    md = [f"# Overlap bench: {summary['profile']} profile, detector {summary['detector_fingerprint'][:12]}", "",
          f"Pool `{POOL_NAME}` (BioFors pristine panels, CC0); generator v{GENERATOR_VERSION}. "
          "A hit is a group with duplication evidence containing both panels; `demoted:<kind>` was found and "
          "explained away; FP rows are negatives. k/n per class; failed or incomplete items are outside n "
          "and shown beside it.", ""]
    for layer in ("matcher", "pipeline"):
        if layer in summary:
            md.append(markdown_table(summary[layer]))
    (run_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
