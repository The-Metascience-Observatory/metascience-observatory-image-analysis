"""Composite figures with KNOWN panel boxes and a KNOWN duplicate pair.

WHY THIS EXISTS. The question "does a better panel splitter improve the
duplication pipeline" is a WITHIN-figure question -- the Masliah allegations
are reuse between panels of one composite -- and nothing we hold labels it:
BioFors ships its panels pre-cropped, WIFS is single blots, the PubPeer
labels stop at a figure label and have no negatives. BioFors DOES give
labelled duplicate panel PAIRS (EDD) and true task negatives, so this module
pastes those pre-cropped panels back into composite figures whose panel
boxes, classes and positive pair are known by construction, and wraps them
for the existing `dataset_benchmark` harness. The result measures, per
layout family, box recall and precision against real boxes (the first
localization score in this harness), whether one-panel figures come back
unsplit, pair recall, and the false-positive rate on negatives.

WHAT IT IS NOT. The layouts are OURS, not publishers'. The gutter family is
what the gutter splitter was built for and the tight family is what defeats
it, so the scorecard reports BY family and never pools them; a pooled number
would be a statement about our layout mix. Panel pixels are BioFors's, at
native size (a duplicate pair keeps its released pixels), except in the
`grid_tight` family, where panels are resized to one cell so seams can be
flush -- recorded per panel as `resized`.

Layout families (`LAYOUTS`), one composite per case:
  grid_gutter  regular grid, white gutters, A/B/C labels   (gutter-friendly)
  grid_tight   panels resized to one cell, 2-px seams, no white  (gutter-hostile)
  row_chart    panels in a row plus one or two drawn bar charts  (typing: Graphs)
  banner_grid  grid_gutter under a coloured full-width banner  (breaks border-shade)
  inset        grid_gutter with a distractor pasted INSIDE panel A's corner
  single       one panel, margin and label -- must come back UNSPLIT
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DATASET = "composites"
LAYOUTS = ("grid_gutter", "grid_tight", "row_chart", "banner_grid", "inset", "single")
CATEGORIES = ("Blot/Gel", "Microscopy")
MARGIN = 32
GUTTER = 24
SEAM = 2
LABEL_BAND = 26
BANNER_H = 44
MAX_SIDE = 2400
#: Composites are scaled UP so their shorter side reaches this many pixels.
#: BioFors panels are small (blot strips ~275x79, micrographs ~430x323) and
#: an unscaled composite of them sits under the production montage gate
#: (`panels._SEG_MIN_MONTAGE_SIDE` = 400) -- MEASURED 2026-09-11: 168 of 300
#: first-cut composites were never segmented for that reason alone. Real
#: figures reach the harvest at 1,000-3,000 px; scaling every panel by the
#: same factor keeps a duplicate pair a duplicate pair and is recorded per
#: case as `scale` (> 1 here, < 1 only when the `MAX_SIDE` cap bites).
MIN_SHORT_SIDE = 700
MIN_DISTRACTORS, MAX_DISTRACTORS = 2, 6
CHART_CLASS = "chart"


def _slug(category: str) -> str:
    return category.lower().replace("/", "_").replace(" ", "_")


# ---------------------------------------------------------------------------
# BioFors pools
# ---------------------------------------------------------------------------

def biofors_pools(root: Path, category: str) -> dict[str, Any]:
    """Positive EDD pairs (with boxes), negative pairs, and per-paper distractor
    images for one category -- from the released JSON only."""
    base = Path(root) / "biofors"; ann = base / "annotation_files"
    classes = json.loads((ann / "classification.json").read_text())
    pairs = json.loads((ann / "edd_test_pairs.json").read_text())
    gt = json.loads((ann / "edd_gt.json").read_text())
    positives, negatives, in_positive = [], [], set()
    for paper, cats in sorted(pairs.items()):
        seen = set()
        for pair in cats.get(category, []):
            a, b = pair.split()
            key = tuple(sorted((a, b)))
            if key in seen:
                continue
            seen.add(key)
            g = gt.get(paper, {})
            boxes = g.get(pair)
            if boxes is None and f"{b} {a}" in g:
                boxes = list(reversed(g[f"{b} {a}"]))
            rec = {"paper": paper, "a": a, "b": b, "boxes": boxes}
            if boxes is not None:
                positives.append(rec); in_positive.update({(paper, a), (paper, b)})
            else:
                negatives.append(rec)
    distractors = {paper: sorted(n for n, c in imgs.items() if c == category and (paper, n) not in in_positive)
                   for paper, imgs in classes.items()}
    return {"positives": positives, "negatives": negatives, "distractors": distractors,
            "image_dir": base / "biofors_images"}


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow: bitmap default only
        return ImageFont.load_default()


def draw_bar_chart(width: int, height: int, rng: random.Random):
    """A plausible bar chart: axes, 3-6 bars with error bars, tick labels."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (width, height), "white"); d = ImageDraw.Draw(im)
    left, bottom, top, right = int(width * 0.15), int(height * 0.85), int(height * 0.08), int(width * 0.95)
    d.line([(left, top), (left, bottom)], fill="black", width=2)
    d.line([(left, bottom), (right, bottom)], fill="black", width=2)
    n = rng.randint(3, 6); slot = (right - left) / n
    for i in range(n):
        h = rng.uniform(0.15, 0.9) * (bottom - top)
        x0 = int(left + slot * i + slot * 0.2); x1 = int(left + slot * (i + 1) - slot * 0.2)
        y0 = int(bottom - h)
        d.rectangle([x0, y0, x1, bottom], fill=rng.choice(["black", "white", "#808080"]), outline="black", width=2)
        cx = (x0 + x1) // 2; err = int(h * 0.08) + 2
        d.line([(cx, y0 - err), (cx, y0 + err)], fill="black", width=2)
        d.line([(cx - 4, y0 - err), (cx + 4, y0 - err)], fill="black", width=2)
    f = _font(max(10, height // 22))
    for k in range(5):
        y = bottom - k * (bottom - top) // 4
        d.line([(left - 5, y), (left, y)], fill="black", width=2)
        d.text((max(0, left - 30), y - 6), str(k), fill="black", font=f)
    return im


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------

def _load(path: Path):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB")


def _grid_dims(n: int) -> tuple[int, int]:
    cols = int(math.ceil(math.sqrt(n))); rows = int(math.ceil(n / cols))
    return rows, cols


def compose(panels: list[dict], layout: str, rng: random.Random) -> tuple[Any, list[dict]]:
    """Place `panels` (each {"image": PIL, "class": str, "source": str}) in
    `layout`; returns (composite PIL image, placed records with xyxy boxes)."""
    from PIL import Image, ImageDraw
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}")
    placed: list[dict] = []
    items = list(panels)
    if layout == "row_chart":
        h = max(p["image"].height for p in items)
        for _ in range(rng.randint(1, 2)):
            w = int(h * rng.uniform(0.9, 1.4))
            items.append({"image": draw_bar_chart(w, h, rng), "class": CHART_CLASS, "source": "drawn:bar_chart"})
    if layout == "single":
        items = items[:1]
    n = len(items)
    cell_w = max(p["image"].width for p in items); cell_h = max(p["image"].height for p in items)
    if layout == "grid_tight":
        for p in items:
            if p["image"].size != (cell_w, cell_h):
                p["image"] = p["image"].resize((cell_w, cell_h), Image.Resampling.LANCZOS); p["resized"] = True
    rows, cols = (1, n) if layout == "row_chart" else _grid_dims(n)
    gutter = SEAM if layout == "grid_tight" else GUTTER
    band = 0 if layout == "grid_tight" else LABEL_BAND
    banner = BANNER_H if layout == "banner_grid" else 0
    # ROW PACKING at native size: each row is as tall as its tallest panel
    # and as wide as its panels plus gutters, like a real figure -- not a
    # grid of equal cells, which pads small panels with white until the
    # gutter splitter's coverage self-check refuses the figure (MEASURED
    # 2026-09-11: 18 of 24 microscopy grids refused at 40-53% coverage).
    row_items = [items[r * cols:(r + 1) * cols] for r in range(rows)]
    row_h = [max(p["image"].height for p in rr) for rr in row_items]
    row_w = [sum(p["image"].width for p in rr) + (len(rr) - 1) * gutter for rr in row_items]
    width = 2 * MARGIN + max(row_w)
    height = 2 * MARGIN + banner + sum(row_h) + rows * band + (rows - 1) * gutter
    bg = "black" if layout == "grid_tight" else "white"
    im = Image.new("RGB", (width, height), bg)
    d = ImageDraw.Draw(im)
    if layout == "grid_tight":
        d.rectangle([0, 0, width - 1, MARGIN - 1], fill="white"); d.rectangle([0, height - MARGIN, width - 1, height - 1], fill="white")
        d.rectangle([0, 0, MARGIN - 1, height - 1], fill="white"); d.rectangle([width - MARGIN, 0, width - 1, height - 1], fill="white")
    if banner:
        d.rectangle([0, 0, width - 1, banner + MARGIN // 2], fill=(20, 60, 140))
        d.text((MARGIN, MARGIN // 2), "Figure 1. Representative results", fill="white", font=_font(22))
    f = _font(22)
    y = MARGIN + banner
    i = 0
    for r, rr in enumerate(row_items):
        x = MARGIN
        y0 = y + band
        for p in rr:
            im.paste(p["image"], (x, y0))
            if band:
                d.text((x, y0 - band + 2), chr(ord("A") + i), fill="black", font=f)
            placed.append({"box": [x, y0, x + p["image"].width, y0 + p["image"].height],
                           "class": p["class"], "source": p["source"], "resized": bool(p.get("resized"))})
            x += p["image"].width + gutter; i += 1
        y = y0 + row_h[r] + gutter
    if layout == "inset" and len(items) >= 2:
        host = placed[0]; donor = items[-1]["image"]
        scale = min(0.4 * (host["box"][2] - host["box"][0]) / donor.width, 0.4 * (host["box"][3] - host["box"][1]) / donor.height, 1.0)
        small = donor.resize((max(8, int(donor.width * scale)), max(8, int(donor.height * scale))), Image.Resampling.LANCZOS)
        x0 = host["box"][2] - small.width - 6; y0 = host["box"][3] - small.height - 6
        d.rectangle([x0 - 3, y0 - 3, x0 + small.width + 2, y0 + small.height + 2], fill="white")
        im.paste(small, (x0, y0))
        placed.append({"box": [x0, y0, x0 + small.width, y0 + small.height], "class": items[-1]["class"],
                       "source": items[-1]["source"] + "#inset", "resized": True, "inset_of": 0})
    scale = max(1.0, MIN_SHORT_SIDE / min(im.size))
    scale = min(scale, MAX_SIDE / max(im.size))
    if abs(scale - 1.0) > 1e-9:
        im = im.resize((max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))), Image.Resampling.LANCZOS)
        for p in placed:
            p["box"] = [int(round(v * scale)) for v in p["box"]]
    for p in placed:
        p["scale"] = scale
    return im, placed


# ---------------------------------------------------------------------------
# Build the case set
# ---------------------------------------------------------------------------

def build(root: str | Path, *, categories: tuple[str, ...] = CATEGORIES, positives_per_category: int = 60,
          negatives_per_category: int = 60, singles_per_category: int = 30, seed: int = 0,
          log=print) -> dict:
    """Write composites under `<root>/composites/` and a manifest of cases the
    harness's `composites_cases` reads. Deterministic in `seed`."""
    root = Path(root).resolve(); out = root / DATASET
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    cases: list[dict] = []
    for category in categories:
        pools = biofors_pools(root, category); slug = _slug(category)
        (out / slug).mkdir(exist_ok=True)
        pos = sorted(pools["positives"], key=lambda r: hashlib.sha256(f"{seed}:{r['paper']}:{r['a']}:{r['b']}".encode()).hexdigest())
        neg = sorted(pools["negatives"], key=lambda r: hashlib.sha256(f"{seed}:{r['paper']}:{r['a']}:{r['b']}".encode()).hexdigest())
        multi = [lay for lay in LAYOUTS if lay != "single"]
        def emit(rec, target, index, layout):
            paper = rec["paper"]
            pool = [n for n in pools["distractors"].get(paper, []) if n not in (rec["a"], rec["b"])]
            rng.shuffle(pool)
            k = 1 if layout == "single" else min(len(pool), rng.randint(MIN_DISTRACTORS, MAX_DISTRACTORS))
            names = [rec["a"], rec["b"]] + pool[:k] if layout != "single" else [rec["a"]]
            if layout != "single" and len(names) < 3:
                return  # not enough distractors in this paper for a composite
            order = list(range(len(names))); rng.shuffle(order)
            names = [names[i] for i in order]
            panels = []
            for n in names:
                try:
                    img = _load(pools["image_dir"] / paper / n)
                except OSError as exc:
                    log(f"skip {paper}/{n}: {exc}"); return
                panels.append({"image": img, "class": category, "source": f"biofors/biofors_images/{paper}/{n}"})
            im, placed = compose(panels, layout, rng)
            cid = f"{slug}/{layout}/{paper}_{rec['a']}__{rec['b']}" if layout != "single" else f"{slug}/single/{paper}_{rec['a']}"
            rel = f"{DATASET}/{slug}/{cid.split('/')[-1]}_{layout}.png"
            im.save(root / rel, format="PNG")
            pos_idx = [i for i, p in enumerate(placed) if p["source"].endswith("/" + rec["a"]) or p["source"].endswith("/" + rec["b"])] if layout != "single" else []
            gt_boxes = []
            if target and rec.get("boxes") and layout != "single":
                # BioFors EDD region boxes, translated into composite pixels
                for which, regions in zip((rec["a"], rec["b"]), rec["boxes"]):
                    p = next(pp for pp in placed if pp["source"].endswith("/" + which))
                    sc = p["scale"]; ox, oy = p["box"][0], p["box"][1]
                    if p.get("resized"):
                        continue  # region coordinates no longer valid after a resize
                    for x0, y0, x1, y1 in regions:
                        gt_boxes.append([int(ox + x0 * sc), int(oy + y0 * sc), int(ox + x1 * sc), int(oy + y1 * sc)])
            cases.append({"id": f"{DATASET}:{cid}", "dataset": DATASET, "task": "external_duplication",
                          "images": [rel], "target": bool(target) and layout != "single", "method": layout,
                          "group": paper, "masks": [None], "boxes": [gt_boxes], "category": category, "split": "test",
                          "layout": layout, "panel_boxes": [p["box"] for p in placed],
                          "panel_classes": [p["class"] for p in placed], "panel_sources": [p["source"] for p in placed],
                          "positive_panels": pos_idx if target else [], "scale": placed[0]["scale"] if placed else 1.0,
                          "n_panels": len(placed), "size": list(im.size)})
        for i, rec in enumerate(pos[:positives_per_category]):
            emit(rec, True, i, multi[i % len(multi)])
        for i, rec in enumerate(neg[:negatives_per_category]):
            emit(rec, False, i, multi[i % len(multi)])
        for i, rec in enumerate(neg[negatives_per_category:negatives_per_category + singles_per_category]):
            emit(rec, False, i, "single")
        log(f"{category}: {sum(1 for c in cases if c['category'] == category)} composites")
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate composite case ids")
    manifest = {"schema_version": 1, "dataset": DATASET, "created_at": datetime.now(timezone.utc).isoformat(),
                "seed": seed, "categories": list(categories), "layouts": list(LAYOUTS),
                "strata": dict(sorted(Counter(f"{c['method']}/{'positive' if c['target'] else 'negative'}" for c in cases).items())),
                "cases": cases}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    log(f"wrote {len(cases)} composites to {out}")
    return manifest


def composites_cases(root: Path) -> list[dict]:
    """The harness adapter: cases from `<root>/composites/manifest.json`."""
    path = Path(root) / DATASET / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError("no composites manifest; run `image-dataset-compose` first")
    m = json.loads(path.read_text(encoding="utf-8"))
    return list(m.get("cases") or [])


# ---------------------------------------------------------------------------
# Scoring one composite from a detector result
# ---------------------------------------------------------------------------

def _iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1]); ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def score_composite(case: dict, result: dict, variant: str = "original") -> dict:
    """Localization and pair decision for one composite.

    Predicted panel boxes are the crops of the harvested composite (from the
    result's `benchmark_panel_index`, which the worker attaches); an unsplit
    composite predicts ONE box covering the image. The pair is FOUND when an
    evidence-bearing group has two members whose crop boxes overlap the two
    positive panels at IoU >= 0.5. `half` variants scale the truth by 0.5.
    """
    s = 0.5 if variant == "half" else 1.0
    gt = [[v * s for v in b] for b in case["panel_boxes"]]
    w, h = case["size"][0] * s, case["size"][1] * s
    index = result.get("benchmark_panel_index") or []
    crops = [p for p in index if p.get("acquisition") == "crop_segment" and p.get("crop_box")]
    def xyxy(cb):
        r0, c0, r1, c1 = cb; return (c0, r0, c1, r1)
    pred = [xyxy(p["crop_box"]) for p in crops] or [(0, 0, w, h)]
    matches = sorted(((_iou(g, p), gi, pi) for gi, g in enumerate(gt) for pi, p in enumerate(pred) if _iou(g, p) >= 0.5), reverse=True)
    ug, up, m = set(), set(), []
    for v, gi, pi in matches:
        if gi in ug or pi in up:
            continue
        ug.add(gi); up.add(pi); m.append((gi, pi))
    loc = {"status": "scored", "n_gt": len(gt), "n_pred": len(pred), "matched": len(m),
           "box_recall": len(m) / len(gt) if gt else None, "box_precision": len(m) / len(pred) if pred else None,
           "split": len(crops) >= 2, "n_crops": len(crops),
           "types": dict(Counter(p.get("panel_type") or "untyped" for p in crops))}
    if case.get("layout") == "single":
        loc["single_returned_unsplit"] = len(crops) == 0
    pair_found = None
    if case.get("positive_panels"):
        pa, pb = (gt[i] for i in case["positive_panels"][:2])
        uid_box = {p["uid"]: xyxy(p["crop_box"]) for p in crops}
        pair_found = False
        for g in result.get("duplicate_groups") or []:
            if g.get("duplication_evidence") is False:
                continue
            boxes = [uid_box[u] for u in (g.get("panels") or []) if u in uid_box]
            if any(_iou(pa, x) >= 0.5 for x in boxes) and any(_iou(pb, x) >= 0.5 for x in boxes):
                pair_found = True; break
    fired = any(g.get("duplication_evidence") is not False for g in result.get("duplicate_groups") or [])
    return {"localization": loc, "pair_found": pair_found, "candidate_fired": fired,
            "layout": case.get("layout"), "n_panels": case.get("n_panels")}
