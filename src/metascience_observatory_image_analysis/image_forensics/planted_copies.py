"""Planted cross-paper copies: the known-answer set for the corpus re-use search.

The corpus-wide search (`corpus_identity`, then fingerprint and keypoint
shortlists) decides which panel pairs are ever compared, so its sensitivity
must be MEASURED per kind of copy before a full run: flipped, rotated at any
angle, cropped, zoomed, partly overlapping, re-toned, or sitting as one panel
of a larger figure. This module writes such copies from the frozen CC0 pool the
overlap bench uses (`data/overlap_pool_v1.json`; median long side 328 px, the
size of a panel inside a 700 px PMC figure), each saved as JPEG the way PMC
serves figures, with a manifest naming every positive pair and its parameters.

Pixels come from `overlap_bench`'s own helpers, so a level here means what the
same level means there. Evaluation data only: not fingerprinted, no stamp
flag, and nothing here is read by a detector.

    python -m metascience_observatory_image_analysis.image_forensics.planted_copies OUT
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np

from . import overlap_bench as ob

VERSION = 1
SEED = 0
JPEG_QUALITY = 85

#: (family, level, parameters). Every copy is one image paired with its
#: source's `original`; `overlap` < 1 pairs two crops of the source instead.
ANGLES = (7, 34, 61, 118)
FAMILIES: tuple[tuple[str, str, dict], ...] = (
    ("recompress", "q85", {}),
    ("zoom", "0.5", {"scale": 0.5}),
    ("zoom", "1.5", {"scale": 1.5}),
    ("flip", "h", {"flip": True}),
    ("rotation", "90", {"rotation": 90}),
    ("rotation", "180", {"rotation": 180}),
    *((("rotation_any", str(a), {"rotation": a})) for a in ANGLES),
    *((("rotation_any_flip", str(a), {"rotation": a, "flip": True})) for a in ANGLES),
    ("crop", "0.5", {"crop": 0.5}),
    ("crop", "0.25", {"crop": 0.25}),
    ("crop_zoom", "0.25x2", {"crop": 0.25, "scale": 2.0}),
    ("crop_rotation", "0.5@34", {"crop": 0.5, "rotation": 34}),
    ("overlap", "0.5", {"overlap": 0.5}),
    ("overlap", "0.25", {"overlap": 0.25}),
    ("overlap", "0.1", {"overlap": 0.1}),
    ("tone", "contrast_+30", {"photometric": "contrast_+30"}),
    ("tone", "gamma_0.7", {"photometric": "gamma_0.7"}),
    ("in_composite", "2x2", {"composite": True}),
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _item_id(seed: int, family: str, level: str, source_sha: str) -> str:
    return _sha(f"planted_copies:{VERSION}:{seed}:{family}:{level}:{source_sha}")[:16]


def rotate(img: np.ndarray, degrees: int, cv2) -> np.ndarray:
    """Counter-clockwise by any angle, with no fill: quarter turns exactly,
    the remainder as the largest inscribed rectangle (a rotated reuse is also
    a crop)."""
    quarter, rest = divmod(int(degrees) % 360, 90)
    out = np.ascontiguousarray(np.rot90(img, k=quarter))
    if rest:
        out, _ = ob._inscribed_rotation(out, float(rest), cv2)
    return out


def crop(img: np.ndarray, area: float, item_id: str) -> tuple[np.ndarray, list[int]]:
    """A window of `area` of the image, same aspect, at a seeded position."""
    h, w = img.shape[:2]
    side = area ** 0.5
    ch, cw = max(8, int(round(h * side))), max(8, int(round(w * side)))
    rng = ob._rng(item_id, "crop")
    x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
    return img[y0:y0 + ch, x0:x0 + cw].copy(), [x0, y0, x0 + cw, y0 + ch]


def composite(panel: np.ndarray, others: list[np.ndarray], item_id: str, cv2,
              gutter: int = 12) -> tuple[np.ndarray, list[int]]:
    """`panel` in a seeded cell of a 2x2 white-gutter figure of unrelated panels."""
    h, w = panel.shape[:2]
    cells = [cv2.resize(o, (w, h), interpolation=cv2.INTER_AREA) for o in others[:3]]
    slot = ob._rng(item_id, "slot").randint(0, 3)
    cells.insert(slot, panel)
    canvas = np.full((2 * h + 3 * gutter, 2 * w + 3 * gutter, 3), 255, np.uint8)
    box = [0, 0, 0, 0]
    for i, cell in enumerate(cells):
        y0, x0 = gutter + (i // 2) * (h + gutter), gutter + (i % 2) * (w + gutter)
        canvas[y0:y0 + h, x0:x0 + w] = cell
        if i == slot:
            box = [x0, y0, x0 + w, y0 + h]
    return canvas, box


def make_copy(src: np.ndarray, params: dict, item_id: str, cv2,
              others: Optional[list[np.ndarray]] = None) -> tuple[Optional[np.ndarray], np.ndarray, dict]:
    """(A or None, B, truth). A is None when the pair's first image is the
    source's whole `original`; partial overlaps return their own A crop."""
    truth: dict = {}
    a = None
    b = src
    if "overlap" in params:
        a, b, t = ob.make_pair(src, dict(ob.BASE, overlap=params["overlap"]), item_id, cv2)
        truth["achieved_overlap"] = t["geometry"]["achieved_overlap"]
    if "crop" in params:
        b, truth["crop_box"] = crop(b, float(params["crop"]), item_id)
    if params.get("rotation"):
        b = rotate(b, int(params["rotation"]), cv2)
    if params.get("flip"):
        b = np.ascontiguousarray(b[:, ::-1])
    scale = float(params.get("scale") or 1.0)
    if scale != 1.0:
        b = cv2.resize(b, (max(8, int(round(b.shape[1] * scale))), max(8, int(round(b.shape[0] * scale)))),
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    b = ob.photometric(b, params.get("photometric", "none"), item_id, cv2)
    if params.get("composite"):
        b, truth["panel_box"] = composite(b, others or [], item_id, cv2)
    return a, b, truth


def _write_jpeg(path: Path, img: np.ndarray, cv2) -> dict:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError(f"JPEG encode failed: {path}")
    data = buf.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "width": int(img.shape[1]), "height": int(img.shape[0])}


def build(out_dir: str | Path, *, pool: Optional[dict] = None, dataset_root: str | Path | None = None,
          seed: int = SEED, limit: int = 0) -> dict:
    """Write originals, copies and `manifest.json` under `out_dir`."""
    import cv2

    out_dir = Path(out_dir)
    pool = pool or ob.load_pool()
    root = Path(dataset_root) if dataset_root else ob._resolve_dataset_root(None)
    sources = sorted(pool["sources"], key=lambda s: s["sha256"])
    if limit:
        sources = sources[:limit]
    by_class: dict[str, list[dict]] = {}
    for s in pool["sources"]:
        by_class.setdefault(s["class"], []).append(s)
    cache: dict = {}

    def load(s: dict) -> np.ndarray:
        return ob.load_source(root, s["path"], s["sha256"], cv2, cache)

    files: dict[str, dict] = {}
    positives, negatives = [], []
    for s in sources:
        sid = s["sha256"][:12]
        src = load(s)
        original = f"originals/{sid}.jpg"
        files[original] = dict(_write_jpeg(out_dir / original, src, cv2), source=s["sha256"],
                               paper=s["paper"], **{"class": s["class"]})
        for family, level, params in FAMILIES:
            item = _item_id(seed, family, level, s["sha256"])
            others = None
            if params.get("composite"):
                picked: set[str] = set()
                for _ in range(3):
                    p = ob._partner(s, by_class[s["class"]], f"{item}:composite", picked)
                    picked.add(p["sha256"])
                others = [load(p) for p in sorted((x for x in by_class[s["class"]]
                                                   if x["sha256"] in picked), key=lambda x: x["sha256"])]
            a, b, truth = make_copy(src, params, item, cv2, others)
            name_b = f"copies/{family}/{sid}__{level}.jpg"
            files[name_b] = dict(_write_jpeg(out_dir / name_b, b, cv2), source=s["sha256"])
            name_a = original
            if a is not None:
                name_a = f"copies/{family}/{sid}__{level}__a.jpg"
                files[name_a] = dict(_write_jpeg(out_dir / name_a, a, cv2), source=s["sha256"])
            positives.append({"id": item, "a": name_a, "b": name_b, "family": family, "level": level,
                              "params": params, "class": s["class"], "truth": truth})
        partner = ob._partner(s, by_class[s["class"]], f"planted:{seed}:negative")
        negatives.append({"a": original, "b_source": partner["sha256"], "class": s["class"]})
    known = {f["source"]: name for name, f in files.items() if name.startswith("originals/")}
    negatives = [dict(n, b=known[n.pop("b_source")]) for n in negatives if n["b_source"] in known]

    by_family: dict[str, int] = {}
    for p in positives:
        by_family[p["family"]] = by_family.get(p["family"], 0) + 1
    manifest = {
        "version": VERSION, "seed": seed, "pool": pool.get("name"), "jpeg_quality": JPEG_QUALITY,
        "sources": len(sources), "positives_by_family": dict(sorted(by_family.items())),
        "n_positives": len(positives), "n_negatives": len(negatives),
        "bytes": sum(f["bytes"] for f in files.values()),
        "files": files, "positives": positives, "negatives": negatives,
    }
    tmp = out_dir / ".manifest.json.part"
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    tmp.replace(out_dir / "manifest.json")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--limit", type=int, default=0, help="first N pool sources (0 = all)")
    args = parser.parse_args(argv)
    m = build(args.out, dataset_root=args.dataset_root, seed=args.seed, limit=args.limit)
    print(json.dumps({k: m[k] for k in ("sources", "n_positives", "n_negatives", "bytes",
                                         "positives_by_family")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
