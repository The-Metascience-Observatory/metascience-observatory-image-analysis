"""Panel BOUNDING-BOX benchmark: both splitters against real figure ground truth.

THE ONLY PANEL-BOX GROUND TRUTH WE HOLD is the ELIS panel-extractor's own
figure set (`dataset_fetch` source `panels600`): 601 test figures with
YOLO-format boxes in five classes, CC-licensed PMC figures annotated by the
model's author. Every other set on this machine (BioFors, WIFS) is already
cut into single panels, and the PubPeer labels stop at the figure label.

WHAT THIS MEASURES, AND WHAT IT CANNOT. For each figure, the gutter splitter
(`panels.segment_gray`) and the learned detector (`panel_detector`) each
produce boxes; both are scored against the annotated boxes at IoU 0.5 and
0.75: box precision, box recall, per class (the gutter splitter has no
classes, so its per-class rows are recall only), the fraction of ONE-BOX
figures each splitter returns unsplit (the single-image guarantee), the
Blots-omission rate (annotated blot boxes with no predicted box at all), and
self-check refusals with their reasons. The test split is the LEARNED
detector's own test split (Cardenuto et al. report mAP@0.5 0.95 on it), so
its numbers here are a check that the ONNX export and our decoding are
right -- never an estimate of how it does on a new corpus. The gutter
numbers are a first measurement.

Class indices follow the upstream `dataset.yaml` order
(`CLASS_NAMES`); `class_agreement` in the scorecard confirms the mapping by
comparing annotated indices with the model's own names on matched boxes --
a wrong order would show as systematic disagreement, never as a silent
success.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

#: Upstream `dataset.yaml` order; verified against the checkpoint's own
#: `names` on 2026-09-11 (identical list, same order).
CLASS_NAMES = ("Blots", "Graphs", "Microscopy", "Body Imaging", "Flow Cytometry")
IOU_THRESHOLDS = (0.5, 0.75)
#: Both splitters drop any box with a side under this many pixels
#: (`panels._SEG_MIN_PANEL_SIDE` == `panel_detector.MIN_PANEL_SIDE`), so recall
#: is reported for boxes above and below it separately. MEASURED 2026-09-11 on
#: the 600-figure test split (median width 630 px): 53.6% of annotated boxes
#: are under it, 93.9% of Blots -- the gate, not the model, bounds recall here.
SIZE_GATE_PX = 100


def _iou(a: tuple, b: tuple) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def read_yolo_labels(path: Path, width: int, height: int) -> list[dict]:
    """YOLO `cls cx cy w h` (normalised) -> pixel xyxy boxes with class names."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        k = int(float(parts[0])); cx, cy, w, h = (float(v) for v in parts[1:])
        x0, y0 = (cx - w / 2) * width, (cy - h / 2) * height
        x1, y1 = (cx + w / 2) * width, (cy + h / 2) * height
        out.append({"box": (max(0, x0), max(0, y0), min(width, x1), min(height, y1)),
                    "class_index": k,
                    "class": CLASS_NAMES[k] if 0 <= k < len(CLASS_NAMES) else str(k)})
    return out


def load_split(root: Path, split: str = "testset") -> list[dict]:
    """Figures of one split with their annotated boxes; missing labels are
    reported on the figure record, never silently treated as 'no panels'."""
    base = Path(root) / "panels600" / split
    images, labels = base / "images", base / "labels"
    if not images.is_dir():
        raise FileNotFoundError(f"{images} not found -- run `image-dataset-fetch --dataset panels600`")
    from PIL import Image
    figures = []
    for img in sorted(images.iterdir()):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        lab = labels / (img.stem + ".txt")
        with Image.open(img) as im:
            w, h = im.size
        rec = {"name": img.name, "path": str(img), "width": w, "height": h,
               "label_file": str(lab) if lab.is_file() else None,
               "gt": read_yolo_labels(lab, w, h) if lab.is_file() else []}
        figures.append(rec)
    return figures


def match_boxes(gt: list[tuple], pred: list[tuple], thr: float) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching by descending IoU; (gt_index, pred_index, iou)."""
    cands = sorted(((_iou(g, p), gi, pi) for gi, g in enumerate(gt) for pi, p in enumerate(pred)
                    if _iou(g, p) >= thr), reverse=True)
    used_g, used_p, out = set(), set(), []
    for v, gi, pi in cands:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi); used_p.add(pi); out.append((gi, pi, v))
    return out


def _rc_boxes(seg: dict, h: int, w: int) -> list[tuple]:
    """A splitter result's boxes as xyxy in pixels; an unsplit result is ONE
    box covering the image (that is the claim it makes)."""
    boxes = seg.get("boxes") or []
    if len(boxes) < 2:
        return [(0.0, 0.0, float(w), float(h))]
    return [(float(c0), float(r0), float(c1), float(r1)) for r0, c0, r1, c1 in boxes]


def evaluate_figure(fig: dict, onnx: str | None) -> dict:
    """Run both splitters on one figure and score them against its boxes."""
    from .panel_detector import detect_panels, load_rgb
    from .panels import segment_gray
    rgb, why = load_rgb(fig["path"])
    if rgb is None:
        return {"name": fig["name"], "status": "unreadable", "detail": why}
    h, w = rgb.shape[:2]
    gray = np.asarray(rgb, dtype=np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    gray = gray.astype(np.uint8)
    t0 = time.perf_counter(); gseg = segment_gray(gray); tg = time.perf_counter() - t0
    t0 = time.perf_counter(); lseg = detect_panels(rgb, onnx); tl = time.perf_counter() - t0
    gt_boxes = [g["box"] for g in fig["gt"]]
    gt_classes = [g["class"] for g in fig["gt"]]
    gt_min_side = [min(b[2] - b[0], b[3] - b[1]) for b in gt_boxes]
    row: dict[str, Any] = {"name": fig["name"], "status": "scored", "n_gt": len(gt_boxes),
                           "gt_classes": dict(Counter(gt_classes)), "size": [w, h],
                           "n_gt_small": sum(1 for m in gt_min_side if m < SIZE_GATE_PX),
                           "seconds": {"gutter": round(tg, 3), "learned": round(tl, 3)}}
    for key, seg in (("gutter", gseg), ("learned", lseg)):
        pred = _rc_boxes(seg, h, w)
        split = len(seg.get("boxes") or []) >= 2
        entry: dict[str, Any] = {"n_pred": len(pred), "split": split,
                                 "uncertain": bool(seg.get("segmentation_uncertain")),
                                 "reason": seg.get("reason", "")}
        if key == "learned":
            entry["unavailable"] = bool(seg.get("unavailable"))
            entry["classes"] = list(seg.get("classes") or [])
            entry["n_detections"] = len(seg.get("detections") or [])
        for thr in IOU_THRESHOLDS:
            m = match_boxes(gt_boxes, pred, thr)
            per_class_hit = Counter(gt_classes[gi] for gi, _, _ in m)
            e = {"matched": len(m), "per_class_matched": dict(per_class_hit),
                 "matched_small": sum(1 for gi, _, _ in m if gt_min_side[gi] < SIZE_GATE_PX)}
            if key == "learned" and seg.get("classes") and len(pred) == len(seg["classes"]):
                e["class_agree"] = sum(1 for gi, pi, _ in m if seg["classes"][pi] == gt_classes[gi])
                # THE PAIR, not the tally. `class_agree` alone cannot say
                # WHICH class was taken for which, and the only quantity the
                # chart demotion's risk depends on is P(gt=Blots | pred=Graphs)
                # -- unanswerable from a scalar. One row per matched box:
                # [annotated class, predicted class, iou, confidence, min side].
                conf = seg.get("confidences") or []
                e["class_pairs"] = [
                    [gt_classes[gi], seg["classes"][pi], round(v, 3),
                     (round(float(conf[pi]), 4) if pi < len(conf) else None),
                     round(gt_min_side[gi], 1)]
                    for gi, pi, v in m]
            entry[f"iou_{thr}"] = e
        row[key] = entry
    return row


def _rate(n: int, d: int) -> dict:
    return {"numerator": n, "denominator": d, "value": (n / d) if d else None}


#: The question every consumer of `panel_type` actually asks. Both demotions
#: gate on `Graphs` alone, so Blots/Microscopy/Body Imaging/Flow Cytometry all
#: collapse to one answer: "this is evidence imagery, not a chart". The binary
#: is strictly easier than the 5-way and is the number a gate should be judged
#: on -- a Microscopy panel called Body Imaging costs nothing downstream.
CHART_CLASSES = frozenset({"Graphs"})


def _binary(name: str) -> str:
    return "chart" if name in CHART_CLASSES else "image"


def typing_report(pairs: list[list]) -> dict:
    """Per-class precision/recall and the chart-vs-image binary, from the pairs.

    `pairs` is `[annotated, predicted, iou, confidence, min_side]` per matched
    box. Everything here is conditional on a box being MATCHED at this IoU --
    it measures the type call, not localisation, and the size gate has already
    removed most Blots upstream (`SIZE_GATE_PX`), which is why `blots_seen`
    is reported beside every blot-conditioned rate rather than left implicit.
    """
    matrix: dict[str, dict[str, int]] = {}
    by_conf: dict[str, list[list]] = {"graphs": []}
    for gt, pred, _iou, conf, _side in pairs:
        matrix.setdefault(str(gt), {}).setdefault(str(pred), 0)
        matrix[str(gt)][str(pred)] += 1
        if str(pred) in CHART_CLASSES:
            by_conf["graphs"].append([str(gt), conf])
    classes = sorted({c for c in matrix} | {p for row in matrix.values() for p in row})
    per_class = {}
    for c in classes:
        tp = matrix.get(c, {}).get(c, 0)
        gt_total = sum(matrix.get(c, {}).values())
        pred_total = sum(row.get(c, 0) for row in matrix.values())
        precision = _rate(tp, pred_total)
        recall = _rate(tp, gt_total)
        pv, rv = precision["value"], recall["value"]
        per_class[c] = {"precision": precision, "recall": recall,
                        "f1": (2 * pv * rv / (pv + rv) if pv and rv else None)}
    binary: dict[str, dict[str, int]] = {}
    for gt, row in matrix.items():
        for pred, n in row.items():
            b = binary.setdefault(_binary(gt), {})
            b[_binary(pred)] = b.get(_binary(pred), 0) + n
    chart_pred = sum(b.get("chart", 0) for b in binary.values())
    image_gt = sum(binary.get("image", {}).values())
    blots_pred_graphs = sum(n for gt, row in matrix.items() if gt == "Blots"
                            for pred, n in row.items() if pred in CHART_CLASSES)
    curve = {}
    for tau in (0.4, 0.5, 0.6, 0.7, 0.8):
        kept = [(gt, c) for gt, c in by_conf["graphs"] if c is None or c >= tau]
        right = sum(1 for gt, _ in kept if gt in CHART_CLASSES)
        curve[f"tau_{tau}"] = _rate(right, len(kept))
    return {
        "matched_boxes": len(pairs),
        "confusion": matrix,
        "per_class": per_class,
        "binary_confusion": binary,
        "binary_chart_precision": _rate(binary.get("chart", {}).get("chart", 0), chart_pred),
        "binary_chart_recall": _rate(binary.get("chart", {}).get("chart", 0),
                                     sum(binary.get("chart", {}).values())),
        # The demotion's recall risk, stated as the conditional it is.
        "p_image_given_pred_chart": _rate(
            sum(row.get(p, 0) for gt, row in matrix.items() if _binary(gt) == "image"
                for p in row if p in CHART_CLASSES), chart_pred),
        "p_pred_chart_given_image": _rate(
            sum(row.get(p, 0) for gt, row in matrix.items() if _binary(gt) == "image"
                for p in row if p in CHART_CLASSES), image_gt),
        "blots_typed_graphs": blots_pred_graphs,
        "blots_seen": sum(matrix.get("Blots", {}).values()),
        "graphs_precision_by_confidence": curve,
    }


#: Composites label panels in the vocabulary of their SOURCE datasets; the
#: model speaks the ELIS class names. Mapped explicitly rather than by string
#: munging, and a class with no mapping is scored as itself so it shows up as
#: an unmapped row instead of vanishing.
COMPOSITE_CLASS_MAP = {"Blot/Gel": "Blots", "Microscopy": "Microscopy",
                       "chart": "Graphs", "Macroscopy": "Body Imaging",
                       "FACS": "Flow Cytometry"}


def score_composites(root: Path, onnx: str | None = None, *, limit: int = 0,
                     log=print) -> dict:
    """Type the `composites` panels and score against their known classes.

    WHY THIS SET. panels600 is the ELIS model's own test split, so it cannot
    measure generalisation. `composites` is real BioFors pixels (761 Blot/Gel,
    767 Microscopy panels) plus 76 drawn charts, assembled by us into six
    layout families at recorded scales, and the model has never seen it. Its
    `panel_boxes` are exact by construction, so the type call can be scored
    without anyone drawing a box.

    Reported by layout family and by panel size, because both are what a
    scale-relative size gate would change. The 76 charts are OUR drawn charts,
    so chart PRECISION here is weak evidence -- the number this set is good for
    is the other direction: how often a real blot is typed `Graphs`.
    """
    from .panel_detector import detect_panels

    manifest = json.loads((Path(root) / "composites" / "manifest.json")
                          .read_text(encoding="utf-8"))
    cases = manifest.get("cases") or []
    if limit:
        cases = cases[:limit]
    pairs: list[list] = []
    by_layout: dict[str, list] = {}
    unreadable = 0
    unsplit = 0
    unmapped: Counter = Counter()
    for n, case in enumerate(cases, 1):
        images = case.get("images") or []
        boxes = case.get("panel_boxes") or []
        classes = case.get("panel_classes") or []
        if not images or not boxes or len(boxes) != len(classes):
            unreadable += 1
            continue
        path = Path(root) / str(images[0])
        try:
            from PIL import Image
            rgb = np.asarray(Image.open(path).convert("RGB"))
        except Exception:  # noqa: BLE001 -- a missing render is not a type error
            unreadable += 1
            continue
        seg = detect_panels(rgb, onnx)
        pred = _rc_boxes(seg, rgb.shape[0], rgb.shape[1])
        names = list(seg.get("classes") or [])
        conf = list(seg.get("confidences") or [])
        if not names or len(names) != len(pred):
            # Unsplit: `_rc_boxes` substitutes one whole-image box, which
            # carries no predicted class. COUNTED, because "the typer got
            # these wrong" and "the splitter never offered them" are different
            # facts and the second one silently shrinks the denominator.
            unsplit += 1
            continue
        gt_boxes = [(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in boxes]
        gt_names = []
        for c in classes:
            mapped = COMPOSITE_CLASS_MAP.get(str(c))
            if mapped is None:
                unmapped[str(c)] += 1
                mapped = str(c)
            gt_names.append(mapped)
        for gi, pi, iou in match_boxes(gt_boxes, pred, 0.5):
            side = min(gt_boxes[gi][2] - gt_boxes[gi][0], gt_boxes[gi][3] - gt_boxes[gi][1])
            row = [gt_names[gi], str(names[pi]), round(iou, 3),
                   (round(float(conf[pi]), 4) if pi < len(conf) else None), round(side, 1)]
            pairs.append(row)
            by_layout.setdefault(str(case.get("layout") or "unknown"), []).append(row)
        if n % 50 == 0:
            log(f"composites typing: {n}/{len(cases)} figures, {len(pairs)} matched panels")
    small = [r for r in pairs if r[4] < SIZE_GATE_PX]
    return {
        "dataset": "composites", "cases": len(cases), "unreadable": unreadable,
        # Coverage, stated: a figure the splitter returned whole has no typed
        # panels to score, and is not evidence either way about typing.
        "unsplit_not_scored": unsplit,
        "unmapped_gt_classes": dict(unmapped),
        "model": onnx, "weights_sha256_note": "see the scorecard's detector block",
        "typing": typing_report(pairs),
        "by_layout": {k: typing_report(v) for k, v in sorted(by_layout.items())},
        "panels_under_size_gate": {"n": len(small), "typing": typing_report(small)},
        "note": ("real BioFors panels in our layouts; the model has never seen "
                 "this set. The drawn `chart` panels make chart PRECISION weak "
                 "evidence here; the blot rows are the strong half."),
    }


def summarize(rows: list[dict]) -> dict:
    scored = [r for r in rows if r.get("status") == "scored"]
    out: dict[str, Any] = {"n_figures": len(rows), "n_scored": len(scored),
                           "n_unreadable": sum(1 for r in rows if r.get("status") == "unreadable"),
                           "n_gt_boxes": sum(r["n_gt"] for r in scored),
                           "gt_boxes_by_class": dict(sum((Counter(r["gt_classes"]) for r in scored), Counter()))}
    singles = [r for r in scored if r["n_gt"] == 1]
    multis = [r for r in scored if r["n_gt"] >= 2]
    out["n_single_box_figures"] = len(singles)
    for key in ("gutter", "learned"):
        s: dict[str, Any] = {}
        s["figures_split"] = _rate(sum(1 for r in scored if r[key]["split"]), len(scored))
        s["single_box_figures_returned_unsplit"] = _rate(
            sum(1 for r in singles if not r[key]["split"]), len(singles))
        s["multi_box_figures_split"] = _rate(sum(1 for r in multis if r[key]["split"]), len(multis))
        s["uncertain"] = _rate(sum(1 for r in scored if r[key]["uncertain"]), len(scored))
        s["reasons"] = dict(Counter(r[key]["reason"].split(";")[0][:70] for r in scored if r[key]["uncertain"]).most_common(8))
        for thr in IOU_THRESHOLDS:
            n_pred = sum(r[key]["n_pred"] for r in scored)
            matched = sum(r[key][f"iou_{thr}"]["matched"] for r in scored)
            e = {"box_recall": _rate(matched, out["n_gt_boxes"]), "box_precision": _rate(matched, n_pred)}
            by_class = defaultdict(int)
            for r in scored:
                for c, n in r[key][f"iou_{thr}"]["per_class_matched"].items():
                    by_class[c] += n
            e["recall_by_class"] = {c: _rate(by_class.get(c, 0), out["gt_boxes_by_class"].get(c, 0))
                                    for c in sorted(out["gt_boxes_by_class"])}
            if key == "learned":
                agree = sum(r[key][f"iou_{thr}"].get("class_agree", 0) for r in scored)
                e["class_agreement_on_matched"] = _rate(agree, matched)
                e["typing"] = typing_report(
                    [pair for r in scored
                     for pair in (r[key][f"iou_{thr}"].get("class_pairs") or [])])
            n_small = sum(r.get("n_gt_small", 0) for r in scored)
            m_small = sum(r[key][f"iou_{thr}"].get("matched_small", 0) for r in scored)
            e["box_recall_small_boxes"] = _rate(m_small, n_small)
            e["box_recall_large_boxes"] = _rate(matched - m_small, out["n_gt_boxes"] - n_small)
            s[f"iou_{thr}"] = e
        s["median_seconds"] = float(np.median([r["seconds"][key] for r in scored])) if scored else None
        out[key] = s
    if scored:
        out["learned"]["unavailable"] = sum(1 for r in scored if r["learned"].get("unavailable"))
    return out


def render_markdown(card: dict) -> str:
    s = card["summary"]
    def pct(r):
        return "n/a" if r["value"] is None else f"{r['numerator']}/{r['denominator']} ({100 * r['value']:.1f}%)"
    lines = [f"# Panel-box benchmark ({card['split']})", "", f"Generated {card['generated_at']}; model `{card.get('model_id')}` "
             f"(sha {card.get('weights_sha256', '')[:12]}); {s['n_scored']} of {s['n_figures']} figures scored, "
             f"{s['n_gt_boxes']} annotated boxes ({', '.join(f'{k} {v}' for k, v in sorted(s['gt_boxes_by_class'].items()))}).", "",
             "The test split is the learned detector's OWN test split: its rows check the export and decoding, "
             "they do not estimate performance on a new corpus. The gutter rows are a first measurement.", "",
             "| splitter | figures split | single-box figures returned unsplit | multi-box figures split | uncertain | box recall @0.5 | box precision @0.5 | box recall @0.75 | box precision @0.75 | class agreement @0.5 | median s |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in ("gutter", "learned"):
        k = s[key]
        agree = pct(k["iou_0.5"]["class_agreement_on_matched"]) if key == "learned" else "n/a"
        lines.append(f"| {key} | {pct(k['figures_split'])} | {pct(k['single_box_figures_returned_unsplit'])} | "
                     f"{pct(k['multi_box_figures_split'])} | {pct(k['uncertain'])} | {pct(k['iou_0.5']['box_recall'])} | "
                     f"{pct(k['iou_0.5']['box_precision'])} | {pct(k['iou_0.75']['box_recall'])} | "
                     f"{pct(k['iou_0.75']['box_precision'])} | {agree} | {k['median_seconds']:.2f} |")
    lines += ["", "## Box recall by annotated class (IoU 0.5)", "", "| class | annotated | gutter | learned |", "|---|---|---|---|"]
    for c in sorted(s["gt_boxes_by_class"]):
        lines.append(f"| {c} | {s['gt_boxes_by_class'][c]} | {pct(s['gutter']['iou_0.5']['recall_by_class'][c])} | "
                     f"{pct(s['learned']['iou_0.5']['recall_by_class'][c])} |")
    lines += ["", "An annotated box with no predicted box at IoU 0.5 is an OMISSION: the panel exists only inside "
              "its parent image and never as its own crop. The Blots row is the one to read first.", "",
              f"## Recall by box size (IoU 0.5), around the {SIZE_GATE_PX}-px minimum side both splitters apply", "",
              "| splitter | boxes with a side < gate | boxes with both sides >= gate |", "|---|---|---|"]
    for key in ("gutter", "learned"):
        e = s[key]["iou_0.5"]
        lines.append(f"| {key} | {pct(e['box_recall_small_boxes'])} | {pct(e['box_recall_large_boxes'])} |")
    lines += ["", "A box under the gate cannot be recovered by either splitter by construction; the right-hand column "
              "is the splitter's recall on the panels it is allowed to return.", ""]
    for key in ("gutter", "learned"):
        if s[key]["reasons"]:
            lines.append(f"Self-check refusals, {key}: " + "; ".join(f"{k} ({v})" for k, v in s[key]["reasons"].items()))
    if s["learned"].get("unavailable"):
        lines.append(f"\n**Learned detector unavailable on {s['learned']['unavailable']} figures** -- read the reasons above; "
                     "those rows are refusals, not misses.")
    lines.append("")
    return "\n".join(lines)


def run(root: str | Path, out: str | Path, *, split: str = "testset", onnx: str | None = None,
        limit: int = 0, seed: int = 0, log=print) -> dict:
    """Score both splitters on `split`; write a dated scorecard under `out`."""
    from .panel_detector import panel_detector_status
    root = Path(root).resolve(); out = Path(out).resolve()
    st = panel_detector_status(onnx)
    figures = load_split(root, split)
    if limit:
        figures = sorted(figures, key=lambda f: hashlib.sha256(f"{seed}:{f['name']}".encode()).hexdigest())[:limit]
    rows = []
    for i, fig in enumerate(figures, 1):
        rows.append(evaluate_figure(fig, onnx))
        if i % 50 == 0 or i == len(figures):
            log(f"[panel-box benchmark {i}/{len(figures)}]")
    summary = summarize(rows)
    card = {"schema_version": 1, "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "split": split, "root": str(root), "n_selected": len(figures), "limit": limit, "seed": seed,
            "detector_available": st["available"], "detector_reason": st["reason"],
            "weights_sha256": st.get("weights_sha256", ""),
            "model_id": (f"{Path(st['weights_path']).name}:{st['weights_sha256'][:12]}" if st.get("weights_sha256") else None),
            "class_names_assumed": list(CLASS_NAMES), "summary": summary,
            "caveats": ["test split is the learned detector's own test split",
                        "gutter splitter has no classes; its per-class rows are recall only",
                        "an unsplit result is scored as one box covering the figure"]}
    out.mkdir(parents=True, exist_ok=True)
    stamp = card["generated_at"].replace(":", "").replace("-", "")
    (out / f"panel_box_{split}_{stamp}.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    (out / f"panel_box_{split}_{stamp}.json").write_text(json.dumps(card, indent=2, sort_keys=True), encoding="utf-8")
    (out / f"panel_box_{split}_{stamp}.md").write_text(render_markdown(card), encoding="utf-8")
    (out / "panel_box_latest.json").write_text(json.dumps(card, indent=2, sort_keys=True), encoding="utf-8")
    card["written"] = str(out / f"panel_box_{split}_{stamp}.md")
    log(f"scorecard: {card['written']}")
    return card


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit("use `metascience image-panel-benchmark`")
