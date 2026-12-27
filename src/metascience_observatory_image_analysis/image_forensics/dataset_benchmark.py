"""Third-party image benchmark adapters and a retained deterministic test runner.

The unit is a labelled image pair (EDD) or image (IDD/editing). Ground truth
never enters the detector workspace. PDF wrappers exercise the production
harvest and gates; they are explicitly not the publishers' original PDFs.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from ..atomicio import atomic_write_text
from .dataset_fetch import sha256, write_json

SCHEMA_VERSION = 1
SUPPORTED_TASKS = {"external_duplication", "internal_duplication"}
VARIANTS = ("original", "jpeg75", "half")

#: Where each benchmark verb wrote before run outputs moved out of the
#: dataset root; still used when no runs directory is configured.
_LEGACY_RUN_SUBDIRS = {"dataset_benchmarks": "runs", "panel_box": "runs/panel_box",
                       "overlap_bench": "runs/overlap_bench"}


def default_runs_dir(root: Path, kind: str) -> Path:
    """Default --out for a benchmark verb: `$METASCIENCE_IMAGE_RUNS/<kind>`, then
    the runs store on the data disk (`local_paths.RUNS_DEFAULT`), then the
    historical `ROOT/runs...` layout. Run outputs are measurements, not ground
    truth, so a configured machine keeps them out of the dataset root."""
    from .local_paths import runs_root
    runs = runs_root()
    if runs is not None:
        return runs / kind
    return Path(root) / _LEGACY_RUN_SUBDIRS[kind]


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _case(dataset, identity, task, images, *, target=True, method="", group="",
          masks=None, boxes=None, category="Blot/Gel", split="test"):
    return {"id": f"{dataset}:{identity}", "dataset": dataset, "task": task,
            "images": images, "target": target, "method": method, "group": group,
            "masks": masks or [None] * len(images), "boxes": boxes or [[] for _ in images],
            "category": category, "split": split}


def wifs_cases(root: Path) -> list[dict]:
    base = root / "wifs2024" / "data"
    if not base.is_dir():
        raise FileNotFoundError(f"WIFS data missing: {base}")
    cases = []
    for method, folder in [("automatic", "automatically_tampered/tampered"),
                           ("cleanup", "tampered_blots/cleanup"),
                           ("gimp", "tampered_blots/gimp"),
                           ("dall_e", "tampered_blots/dall_e")]:
        paths = sorted((base / folder).glob("*.png"))
        if not paths:
            raise ValueError(f"no WIFS images in required collection {folder}")
        mask_dir = base / ("automatically_tampered/mask" if method == "automatic" else "tampered_blots/mask")
        for p in paths:
            name = p.name.removeprefix("lf_64x64_") if method == "automatic" else p.name
            mask = mask_dir / ("mask_" + name)
            # Several manipulations share one host image. Keep that lineage for
            # grouped train/tune/test partitioning instead of random file splits.
            match = re.match(r"(google|nlm|img)_\d+", name)
            group = match.group() if match else name
            cases.append(_case("wifs2024", f"{method}/{p.name}", "synthetic_edit",
                               [_relative(p, root)], method=method, group=group,
                               masks=[_relative(mask, root)], category="Western blot", split="released"))
    return cases


def biofors_cases(root: Path, category: str = "Blot/Gel") -> list[dict]:
    base = root / "biofors"
    annotations = base / "annotation_files"
    classes = _read(annotations / "classification.json")
    pairs = _read(annotations / "edd_test_pairs.json")
    edd = _read(annotations / "edd_gt.json")
    idd = _read(annotations / "idd_gt.json")
    cstd = _read(annotations / "cstd_gt.json")
    if not all(isinstance(x, dict) and x for x in (classes, pairs, edd, idd, cstd)):
        raise ValueError("BioFors requires nonempty classification, test-pair and all three GT dictionaries")
    cases = []
    def image(paper, name):
        return _relative(base / "biofors_images" / paper / name, root)
    # Use released JSON test pairs; no pickle deserialization or guessed split.
    for paper, categories in sorted(pairs.items()):
        seen = set()
        for pair in categories.get(category, []):
            a, b = pair.split()
            if classes[paper][a] != category or classes[paper][b] != category:
                raise ValueError(f"BioFors category mismatch: {paper}/{pair}")
            key = tuple(sorted((a, b)))
            if key in seen:
                continue
            seen.add(key)
            gt = edd.get(paper, {})
            boxes = gt.get(pair)
            if boxes is None and f"{b} {a}" in gt:
                boxes = list(reversed(gt[f"{b} {a}"]))
            cases.append(_case("biofors", f"EDD/{paper}/{a}__{b}", "external_duplication",
                               [image(paper, a), image(paper, b)], target=boxes is not None,
                               method="EDD", group=paper, boxes=boxes, category=category))
    # Official IDD/CSTD scoring treats other images in the task's annotated
    # papers as task negatives. They are NOT asserted free of all manipulation.
    # JSON GT paper keys avoid loading upstream executable pickle data.
    for method, gt, task in [("IDD", idd, "internal_duplication"), ("CSTD", cstd, "cut_transition")]:
        for paper in sorted(gt):
            if paper not in pairs:
                raise ValueError(f"BioFors {method} paper outside JSON test split: {paper}")
            for name, cls in sorted(classes[paper].items()):
                if cls != category:
                    continue
                boxes = gt[paper].get(name)
                cases.append(_case("biofors", f"{method}/{paper}/{name}", task,
                                   [image(paper, name)], target=boxes is not None,
                                   method=method, group=paper, boxes=[boxes or []], category=category))
    if not cases:
        raise ValueError(f"BioFors has no released test cases in category {category!r}")
    return cases


RSIID_FIGURE_VERSIONS = ("figure", "v1", "v2", "v3")


def _mask_bbox(path: Path) -> list[int] | None:
    """xyxy bounding box of a mask's nonzero pixels, or None for an empty/missing mask."""
    from PIL import Image
    import numpy as np
    if not path.is_file():
        return None
    with Image.open(path) as im:
        a = np.asarray(im.convert("L"))
    ys, xs = np.nonzero(a)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _panel_for_box(box: list[int] | None, panel_boxes: list[list[int]]) -> int | None:
    """Index of the panel whose box shares the most area with `box`; None if no overlap."""
    if not box:
        return None
    best, best_area = None, 0
    for i, pb in enumerate(panel_boxes):
        w = min(box[2], pb[2]) - max(box[0], pb[0]); h = min(box[3], pb[3]) - max(box[1], pb[1])
        if w > 0 and h > 0 and w * h > best_area:
            best, best_area = i, w * h
    return best


def _same_size(a: Path, b: Path) -> bool:
    """Do two image files have the same pixel size? (header read only)"""
    from PIL import Image
    try:
        with Image.open(a) as ia, Image.open(b) as ib:
            return ia.size == ib.size
    except OSError:
        return False


def _rsiid_method(parts: tuple[str, ...]) -> str:
    """Family name from the category path: drop the case id and the
    'duplication/copy-move/geometric_transformations' scaffolding."""
    fam = "/".join(parts[:-1])
    for old, new in (("duplication/copy-move/geometric_transformations", "copy-move"),
                     ("duplication/copy-move", "copy-move"), ("duplication/", "")):
        fam = fam.replace(old, new)
    return fam


def rsiid_cases(root: Path, figure_version: str = "v2") -> list[dict]:
    """The RSIID test set (Zenodo 15095089), validated against the release
    layout on 2026-09-11 (`docs/datasets/rsiid.md` has the category table).

    One case per `annotations.json`. Compound cases carry the authors' panel
    boxes and classes (`figure_annotations`), so they are scored through the
    known-boxes path like our composites; `figure_version` picks the bare
    composite (`figure`) or one of the three text-overlaid renders the authors
    evaluated on (`v1`..`v3`, increasing verbosity). Inter-panel duplication
    is a panel-pair positive whose two panels are located from the
    forgery/pristine masks; intra-panel copy-move is a clone-tier positive
    and a panel-pair NEGATIVE (`external_negative`); intra-panel
    retouching/cleaning has no duplication and is a negative that still
    carries a forgery (`contains_other_forgery`); simple pristine images are
    one-panel controls; simple forgeries are clone-tier positives (copy-move)
    or out of our tiers' scope (retouching, cleaning: unsupported,
    exploratory fires only). A case whose masks map to no panel, or both to
    one panel, is kept with a named `adapter_status` rather than guessed.
    """
    if figure_version not in RSIID_FIGURE_VERSIONS:
        raise ValueError(f"figure_version must be one of {RSIID_FIGURE_VERSIONS}")
    base = root / "rsiid" / "testset"
    if not base.is_dir():
        raise FileNotFoundError(f"RSIID testset is not extracted: {base}")
    anns = sorted(base.rglob("annotations.json"))
    if not anns:
        raise ValueError("RSIID testset has no annotations.json files; verify archive layout")
    cases = []
    for ann in anns:
        d = ann.parent; rel = d.relative_to(base); parts = rel.parts
        info = _read(ann); fi = info.get("forgery_info") or {}; fa = info.get("figure_annotations") or {}
        category = str(fi.get("class") or "mixed/unknown")
        method = _rsiid_method(parts)
        common = {"annotation_file": _relative(ann, root), "layout": method,
                  "forgery_info": {k: fi.get(k) for k in ("class", "modality", "submodality", "figure_type", "function_name")}}
        if parts[0] == "compound":
            img = d / ("figure.png" if figure_version == "figure" else f"figure_{figure_version}.png")
            panels = sorted(((k, v) for k, v in fa.items() if isinstance(v, dict) and isinstance(v.get("bbox"), dict)),
                            key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 10 ** 6)
            panel_boxes = [[int(v["bbox"]["x0"]), int(v["bbox"]["y0"]), int(v["bbox"]["x1"]), int(v["bbox"]["y1"])] for _, v in panels]
            panel_classes = [str(v.get("class") or "unknown") for _, v in panels]
            size = [int(fa.get("width") or 0), int(fa.get("height") or 0)]
            # Copy-move and overlap cases name their masks forgery/pristine;
            # inter-panel SPLICING names them host (the forged panel) and
            # donor (the source panel). Same two roles, different files.
            fg_mask, pr_mask = d / "figure_forgery_gt.png", d / "figure_pristine_gt.png"
            if not fg_mask.is_file() and (d / "figure_host_gt.png").is_file():
                fg_mask, pr_mask = d / "figure_host_gt.png", d / "figure_donor_gt.png"
            extra = {**common, "panel_boxes": panel_boxes, "panel_classes": panel_classes, "size": size,
                     "scale": 1.0, "n_panels": len(panel_boxes), "positive_panels": []}
            if len(parts) > 1 and parts[1] == "inter-panel":
                fg, pr = _mask_bbox(fg_mask), _mask_bbox(pr_mask)
                pf, pp = _panel_for_box(fg, panel_boxes), _panel_for_box(pr, panel_boxes)
                c = _case("rsiid", rel.as_posix(), "external_duplication", [_relative(img, root)], target=True,
                          method=method, group=rel.as_posix(), masks=[_relative(fg_mask, root)],
                          boxes=[[b for b in (fg, pr) if b]], category=category)
                c.update(extra)
                if fg is None or pr is None or pf is None or pp is None:
                    c["adapter_status"] = "mask_maps_to_no_panel"
                elif pf == pp:
                    c["adapter_status"] = "forgery_and_source_in_one_panel"
                else:
                    c["positive_panels"] = [pf, pp]
                cases.append(c)
            elif len(parts) > 1 and parts[1] == "intra-panel":
                if "copy-move" in parts:
                    c = _case("rsiid", rel.as_posix(), "internal_duplication", [_relative(img, root)], target=True,
                              method=method, group=rel.as_posix(), masks=[_relative(fg_mask, root)], category=category)
                    c.update(extra, external_negative=True)
                else:
                    c = _case("rsiid", rel.as_posix(), "external_duplication", [_relative(img, root)], target=False,
                              method=method, group=rel.as_posix(),
                              masks=[_relative(fg_mask, root) if fg_mask.is_file() else None], category=category)
                    c.update(extra, contains_other_forgery=True)
                cases.append(c)
            else:
                c = _case("rsiid", rel.as_posix(), "unknown", [_relative(img, root)], target=False, method=method,
                          group=rel.as_posix(), category=category)
                c.update(common, adapter_status="unrecognised_compound_family"); cases.append(c)
        elif parts[0] == "simple":
            if len(parts) > 1 and parts[1] == "pristine":
                img = d / "figure.png"; size = [int(fa.get("width") or 0), int(fa.get("height") or 0)]
                c = _case("rsiid", rel.as_posix(), "external_duplication", [_relative(img, root)], target=False,
                          method="simple/pristine", group=rel.as_posix(), category=category)
                c.update(common, layout="single", panel_boxes=[[0, 0, size[0], size[1]]], panel_classes=[category],
                         size=size, scale=1.0, n_panels=1, positive_panels=[])
                cases.append(c)
            else:
                img = d / "figure_forgery.png"; mask = d / "figure_forgery_map.png"
                if "copy-move" in parts:
                    c = _case("rsiid", rel.as_posix(), "internal_duplication", [_relative(img, root)], target=True,
                              method=method, group=rel.as_posix(), masks=[_relative(mask, root)], category=category)
                else:
                    modality = parts[2] if len(parts) > 2 else "other"
                    c = _case("rsiid", rel.as_posix(), modality, [_relative(img, root)], target=True,
                              method=method, group=rel.as_posix(), masks=[_relative(mask, root) if mask.is_file() else None],
                              category=category)
                c.update(common)
                # MEASURED 2026-09-11: the simple `overlap` maps are not the
                # figure's size (e.g. mask 871x768 on a 768x768 figure), so
                # validation refuses them as input errors. Name that here so
                # the run does not carry input errors for a known property
                # of the release; the family is out of our tiers anyway.
                if mask.is_file() and not _same_size(img, mask):
                    c["masks"] = [None]
                    c["adapter_status"] = "mask_dimensions_differ_from_image"
                cases.append(c)
        else:
            c = _case("rsiid", rel.as_posix(), "unknown", [], target=False, method=method, group=rel.as_posix())
            c.update(common, adapter_status="unrecognised_top_level"); cases.append(c)
    return cases


def stratum(case: dict) -> str:
    return "/".join((case["dataset"], case["method"], "positive" if case["target"] else "negative"))


def prepare(root: Path, dataset: str = "all", category: str = "Blot/Gel",
            rsiid_figure_version: str = "v2") -> dict:
    root = root.resolve()
    from .dataset_composites import composites_cases
    adapters = {"biofors": lambda: biofors_cases(root, category),
                "wifs2024": lambda: wifs_cases(root),
                "rsiid": lambda: rsiid_cases(root, rsiid_figure_version),
                # Composites exist only after `image-dataset-compose`; absent
                # reads as `unavailable` with the reason, never as zero cases.
                "composites": lambda: composites_cases(root)}
    names = list(adapters) if dataset == "all" else [dataset]
    if any(n not in adapters for n in names):
        raise ValueError(f"unknown dataset: {dataset}")
    cases, inventory = [], {}
    for name in names:
        try:
            rows = adapters[name]()
            errors = []
            for case in rows:
                for rel in case["images"] + [m for m in case["masks"] if m]:
                    p = root / rel
                    if not p.is_file():
                        errors.append({"case": case["id"], "missing": rel})
            cases.extend(rows)
            inventory[name] = {"status": "ready" if not errors else "incomplete",
                               "n_cases": len(rows), "missing_files": errors,
                               "strata": dict(sorted(Counter(stratum(c) for c in rows).items()))}
            if name == "rsiid":
                # Validated against the release on 2026-09-11; per-case
                # refusals (masks mapping to no panel, one panel, unknown
                # families) are counted here BY NAME, never silently dropped.
                inventory[name]["figure_version"] = rsiid_figure_version
                inventory[name]["adapter_refusals"] = dict(sorted(Counter(
                    c["adapter_status"] for c in rows if c.get("adapter_status")).items()))
        except (OSError, ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            inventory[name] = {"status": "unavailable", "detail": f"{type(exc).__name__}: {exc}", "n_cases": None}
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate benchmark case IDs")
    manifest = {"schema_version": SCHEMA_VERSION, "root": str(root),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "category": category, "inventory": inventory, "cases": cases}
    write_json(root / "manifest.json", manifest)
    write_json(root / "inventory.json", {k: v for k, v in manifest.items() if k != "cases"})
    return manifest


def select_cases(cases: list[dict], limit: int, seed: int) -> list[dict]:
    """Deterministic, independent sampling per dataset/method/label stratum."""
    if limit < 0:
        raise ValueError("limit must be nonnegative (0 means all)")
    groups = defaultdict(list)
    for case in cases:
        groups[stratum(case)].append(case)
    chosen = []
    for key in sorted(groups):
        rows = sorted(groups[key], key=lambda c: hashlib.sha256(f"{seed}:{c['id']}".encode()).hexdigest())
        chosen.extend(rows[:limit] if limit else rows)
    return chosen


def enabled_cases(cases: list[dict], copy_move: bool) -> list[dict]:
    """Filter by declared task support before sampling, never by detector outcome."""
    return [case for case in cases if not case.get("adapter_status")
            and case["task"] in SUPPORTED_TASKS
            and (copy_move or case["task"] != "internal_duplication")]


def execution_settings() -> dict:
    """Policy/backend requests belong in benchmark resume identities."""
    from .text_regions import CONSUMERS, policy
    return {"text_exclusion": {name: policy(name) for name in CONSUMERS},
            "device_requests": {name: os.environ.get(name) for name in (
                "METASCIENCE_DEVICE", "METASCIENCE_CRAFT_DEVICE", "METASCIENCE_PANEL_DEVICE",
                "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")}}


def _resolve(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()):
        raise ValueError(f"dataset path escapes root: {rel}")
    return p


def validate_case(root: Path, case: dict) -> dict:
    from PIL import Image
    import numpy as np
    errors, files, shapes, notes = [], {}, [], []
    if len(case["images"]) not in (1, 2) or len(case["masks"]) != len(case["images"]) or len(case["boxes"]) != len(case["images"]):
        return {"errors": ["image/annotation cardinality mismatch"], "files": {}, "shapes": []}
    for index, rel in enumerate(case["images"]):
        try:
            p = _resolve(root, rel)
            files[rel] = sha256(p)
            with Image.open(p) as im:
                im.load()
                size = im.size
            shapes.append(size)
            mask = case["masks"][index]
            if mask:
                mp = _resolve(root, mask)
                files[mask] = sha256(mp)
                with Image.open(mp) as im:
                    if im.size != size:
                        raise ValueError(f"mask dimensions {im.size} differ from image {size}: {mask}")
                    a = np.array(im.convert("L"))
                if not set(np.unique(a)).issubset({0, 1, 255}):
                    notes.append(f"mask has intermediate grayscale values/coloured edges; original retained without thresholding: {mask}")
                if case["target"] and not np.any(a):
                    raise ValueError(f"positive case has empty mask: {mask}")
            for box in case["boxes"][index]:
                if len(box) != 4 or not (0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1]):
                    raise ValueError(f"annotation box {box} is outside image {size}")
        except (OSError, ValueError) as exc:
            errors.append(f"{rel}: {type(exc).__name__}: {exc}")
    annotation = case.get("annotation_file")
    if annotation:
        try:
            files[annotation] = sha256(_resolve(root, annotation))
        except (OSError, ValueError) as exc:
            errors.append(f"annotation: {exc}")
    return {"errors": errors, "files": files, "shapes": shapes, "notes": notes}


def make_pdf(images: list[str], destination: Path, variant: str) -> None:
    """Lossless raster embedding, one image per page, neutral figure captions.

    JPEG and resize challenges are named transforms. No masks, source filenames,
    class labels, or pristine counterparts are inserted into this PDF.
    """
    import fitz
    from PIL import Image
    if variant not in VARIANTS:
        raise ValueError(f"unsupported variant: {variant}")
    doc = fitz.open()
    try:
        for index, path in enumerate(images):
            with Image.open(path) as source:
                im = source.convert("RGB")
                if variant == "half":
                    im = im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.Resampling.LANCZOS)
                out = io.BytesIO()
                im.save(out, format="JPEG" if variant == "jpeg75" else "PNG", **({"quality": 75} if variant == "jpeg75" else {}))
                width, height = im.size
            page = doc.new_page(width=max(300, width + 144), height=height + 180)
            page.insert_text((72, 55), f"Figure {index + 1}. Experimental image.", fontsize=10)
            page.insert_image(fitz.Rect(72, 90, width + 72, height + 90), stream=out.getvalue())
        doc.save(destination)
    finally:
        doc.close()


def detector_worker(spec: dict, output: Path) -> dict:
    """Invoke production detection in an isolated child; no ground truth input."""
    from .image_analysis import analyze_paper_images
    work = output.parent
    work.mkdir(parents=True, exist_ok=True)
    make_pdf(spec["images"], work / "input.pdf", spec["variant"])
    result = analyze_paper_images(work / "input.pdf", out_dir=work / "panels",
                                  copy_move=spec["copy_move"], segment_montages=spec["segment_montages"],
                                  panel_detector=spec.get("panel_detector", "gutter"),
                                  panel_detector_onnx=spec.get("panel_detector_onnx"),
                                  low_texture_keypoints=bool(spec.get("low_texture_keypoints")),
                                  keypoint_mode=spec.get("keypoint_mode", "plain"))
    # The per-panel index (crop boxes, types, segmenter) is what a composite's
    # localization score reads; it is written beside the PNGs, so carry it in
    # the result the assessor sees. Absent when the harvest refused.
    try:
        index = json.loads((work / "panels" / "panel_index.json").read_text(encoding="utf-8"))
        result["benchmark_panel_index"] = [
            {k: p.get(k) for k in ("uid", "panel_id", "acquisition", "parent_panel_id", "crop_box",
                                   "panel_type", "panel_type_confidence", "segmenter", "skip_reason")}
            for p in index.get("panels") or []]
    except (OSError, ValueError):
        result["benchmark_panel_index"] = None
    write_json(output, result)
    return result


def _text_incomplete(result: dict, task: str) -> bool:
    consumers = ("clones",) if task == "internal_duplication" else ("transformed", "perceptual", "overlap")
    coverage = result.get("text_exclusion_coverage") or {}
    return any((coverage.get(name) or {}).get("status") == "incomplete" for name in consumers)


def assess(case: dict, result: dict, copy_move: bool, variant: str = "original") -> dict:
    """Task-level decisions; other finding types cannot rescue a missed target."""
    if not result.get("success"):
        return {"status": "refused", "predicted": None, "detail": result.get("error", result.get("explanation", "detector refused"))}
    if not isinstance(result.get("duplicate_groups"), list):
        return {"status": "failed", "predicted": None, "detail": "detector output has no duplicate_groups list"}
    if case.get("panel_boxes"):
        return assess_known_boxes(case, result, variant, copy_move)
    groups = [g for g in result["duplicate_groups"] if g.get("duplication_evidence") is not False]
    task = case["task"]
    base = {"candidate_fired": bool(groups), "n_candidate_groups": len(groups),
            "coverage": {k: result.get(k) for k in ("n_panels", "n_eligible", "n_perceptual_eligible", "n_keypoint_eligible", "n_skipped", "excluded", "tiers_not_run", "caveats", "text_exclusion_coverage")},
            "localization": {"status": "not_scored", "reason": "production output is evidence groups/regions, not a complete pixel segmentation; GT masks retained"}}
    if case.get("adapter_status"):
        return {**base, "status": "unsupported", "predicted": None, "detail": case["adapter_status"]}
    if task not in SUPPORTED_TASKS or (task == "internal_duplication" and not copy_move):
        return {**base, "status": "unsupported", "predicted": None,
                "detail": "no enabled detector for this labelled mechanism; candidate fires are exploratory only"}
    relevant = [g for g in groups if (g.get("kind") == "intra_panel_clone") == (task == "internal_duplication")
                and (task != "external_duplication" or g.get("spans_figures") is True)]
    if relevant:
        return {**base, "status": "completed", "predicted": True}
    if _text_incomplete(result, task):
        return {**base, "status": "incomplete", "predicted": None, "detail": "required text eligibility incomplete"}
    if not result.get("n_eligible"):
        return {**base, "status": "excluded", "predicted": None, "detail": "no eligible panels after production harvest/gates"}
    if task == "external_duplication" and result.get("n_eligible", 0) < 2:
        return {**base, "status": "excluded", "predicted": None, "detail": "fewer than two eligible panels"}
    unavailable = result.get("tiers_not_run") or []
    if task == "external_duplication" and any(t.get("tier") == "transformed_match" for t in unavailable):
        return {**base, "status": "incomplete", "predicted": None, "detail": "transformed matching unavailable"}
    # The IDD result does not expose per-panel search/refusal counts. Preserve
    # that limit rather than claiming tier entry proves all bands were searched.
    if task == "internal_duplication":
        base["coverage"]["internal_search_detail"] = "tier invoked; per-panel search/refusal counts not exposed by production detector"
    return {**base, "status": "completed", "predicted": False}


def assess_known_boxes(case: dict, result: dict, variant: str, copy_move: bool = False) -> dict:
    """One figure with KNOWN panel boxes (our composites, RSIID compound
    figures, one-panel controls). The pair is found only through the crops of
    that figure, so `spans_figures` does not apply and an unsplit figure is a
    completed MISS (the failure the set exists to measure), not an exclusion.
    Localization is scored on every such row. For the pair tiers a negative
    fires only on non-clone groups; a clone-tier positive needs `copy_move`."""
    from .dataset_composites import score_composite
    sc = score_composite(case, result, variant)
    groups = [g for g in result["duplicate_groups"] if g.get("duplication_evidence") is not False]
    pair_groups = [g for g in groups if g.get("kind") != "intra_panel_clone"]
    clone_groups = [g for g in groups if g.get("kind") == "intra_panel_clone"]
    base = {"candidate_fired": sc["candidate_fired"], "n_candidate_groups": len(groups),
            "pair_tier_fired": bool(pair_groups), "clone_tier_fired": bool(clone_groups),
            "coverage": {k: result.get(k) for k in ("n_panels", "n_eligible", "n_perceptual_eligible", "n_keypoint_eligible", "n_skipped", "excluded", "tiers_not_run", "caveats", "text_exclusion_coverage")},
            "localization": sc["localization"], "layout": sc["layout"], "n_panels_truth": sc["n_panels"],
            "external_negative": bool(case.get("external_negative")),
            "contains_other_forgery": bool(case.get("contains_other_forgery"))}
    if case.get("adapter_status"):
        return {**base, "status": "unsupported", "predicted": None, "detail": case["adapter_status"]}
    if not result.get("n_panels"):
        return {**base, "status": "excluded", "predicted": None, "detail": "figure was not harvested as a raster"}
    task = case["task"]
    unavailable = result.get("tiers_not_run") or []
    if task == "external_duplication":
        if any(t.get("tier") == "transformed_match" for t in unavailable):
            return {**base, "status": "incomplete", "predicted": None, "detail": "transformed matching unavailable"}
        predicted = bool(sc["pair_found"]) if case.get("target") else bool(pair_groups)
        if not predicted and _text_incomplete(result, task):
            return {**base, "status": "incomplete", "predicted": None, "detail": "required text eligibility incomplete"}
        return {**base, "status": "completed", "predicted": predicted}
    if task == "internal_duplication":
        if not copy_move:
            return {**base, "status": "unsupported", "predicted": None,
                    "detail": "clone tier not enabled (--copy-move); localization scored, pair-tier fires exploratory"}
        if not clone_groups and _text_incomplete(result, task):
            return {**base, "status": "incomplete", "predicted": None, "detail": "required text eligibility incomplete"}
        return {**base, "status": "completed", "predicted": bool(clone_groups)}
    return {**base, "status": "unsupported", "predicted": None,
            "detail": "no enabled detector for this labelled mechanism; localization scored, candidate fires are exploratory only"}


#: The benchmark's own modules that decide a case's outcome: this file (PDF
#: assembly, the worker, `assess`) and the composite scorer it calls.
BENCHMARK_CODE_FILES = ("dataset_benchmark.py", "dataset_composites.py")


def _code_fingerprint() -> str:
    """The detector fingerprint (read fresh, so an edit DURING the run is
    seen) plus the benchmark modules actually executed. It used to hash
    every .py in the package, so a peer's edit to screening or the webapp
    bridge marked a 1,320-case RSIID lane `code changed during the run` and
    aborted the gate over code no case ever ran."""
    h = hashlib.sha256()
    h.update(_retain_fresh_fingerprint().encode())
    here = Path(__file__).resolve().parent
    for name in BENCHMARK_CODE_FILES:
        h.update(name.encode())
        h.update((here / name).read_bytes())
    return h.hexdigest()


def _retain_fresh_fingerprint() -> str:
    from .retain import fresh_detector_fingerprint
    return fresh_detector_fingerprint()


def _environment() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    versions = {"python": sys.version}
    for package in ("numpy", "scipy", "Pillow", "PyMuPDF", "opencv-python", "opencv-python-headless"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def execute_case(root: Path, case: dict, variant: str, config: dict, run_dir: Path) -> dict:
    started = time.monotonic()
    validation = validate_case(root, case)
    payload = {"case": case, "variant": variant, "config": config, "inputs": validation["files"]}
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    work = run_dir / "cases" / key
    record_file = work / "case.json"
    if not validation["errors"] and record_file.is_file():
        saved = _read(record_file)
        if saved.get("cache_key") == key and saved.get("status") in ("completed", "unsupported", "excluded") and (work / "detector.json").is_file():
            if saved.get("detector_sha256") == sha256(work / "detector.json"):
                return {**saved, "resumed": True}
    row = {"case_id": case["id"], "dataset": case["dataset"], "task": case["task"],
           "stratum": stratum(case), "variant": variant, "target": case["target"],
           "group": case["group"], "cache_key": key, "inputs": validation,
           # THE CLASS AXES, carried so the scorer can split on them. Every
           # adapter has set `category` since the harness was written and the
           # row dropped it, so `summarize` could only ever pool Microscopy
           # with WesternBlot -- and a per-class policy scored by a
           # class-pooling scorer is the scalar `class_agree` defect one layer
           # out. `figure_type` separates RSIID's intra-panel cases (the
           # clone-search target) from its inter-panel ones; `panel_classes`
           # is the only per-PANEL class truth we hold on a forgery set.
           "category": case.get("category"),
           "figure_type": (case.get("forgery_info") or {}).get("figure_type"),
           "panel_classes": case.get("panel_classes"),
           "artifact_dir": str(work), "resumed": False}
    if validation["errors"]:
        row.update(status="input_error", predicted=None, detail="; ".join(validation["errors"]))
    else:
        # Worker receives pixels and flags only: neither target nor mask paths.
        spec = {"images": [str(_resolve(root, p)) for p in case["images"]], "variant": variant,
                "copy_move": config["copy_move"], "segment_montages": config["segment_montages"],
                "panel_detector": config.get("panel_detector", "gutter"),
                "panel_detector_onnx": config.get("panel_detector_onnx"),
                "low_texture_keypoints": bool(config.get("low_texture_keypoints")),
                "keypoint_mode": config.get("keypoint_mode", "plain")}
        write_json(work / "request.json", spec)
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        try:
            with (work / "worker.log").open("w") as log:
                process = subprocess.run([sys.executable, "-m", __name__, "--worker", str(work / "request.json"), str(work / "detector.json")],
                                         stdout=log, stderr=subprocess.STDOUT, timeout=config["timeout"], env=env)
            if process.returncode:
                row.update(status="failed", predicted=None, detail=f"worker exit {process.returncode}; see worker.log")
            elif not (work / "detector.json").is_file():
                row.update(status="failed", predicted=None, detail="worker produced no detector.json")
            else:
                row.update(assess(case, _read(work / "detector.json"), config["copy_move"], variant))
                row["detector_sha256"] = sha256(work / "detector.json")
        except subprocess.TimeoutExpired:
            row.update(status="timeout", predicted=None, detail=f"worker exceeded {config['timeout']} seconds")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            row.update(status="failed", predicted=None, detail=f"{type(exc).__name__}: {exc}")
    row["wall_seconds"] = round(time.monotonic() - started, 3)
    write_json(record_file, row)
    return row


def _ratio(n: int, d: int) -> dict:
    return {"numerator": n, "denominator": d, "value": n / d if d else None}


def _one_summary(rows: list[dict]) -> dict:
    """The pooled block, for any set of rows. Split and pooled share this body
    so the two can never drift into two different ladders."""
    completed = [r for r in rows if r["status"] == "completed"]
    positives = [r for r in rows if r["target"]]
    tp = sum(r["target"] and r["predicted"] is True for r in completed)
    fp = sum(not r["target"] and r["predicted"] is True for r in completed)
    tn = sum(not r["target"] and r["predicted"] is False for r in completed)
    fn = sum(r["target"] and r["predicted"] is False for r in completed)
    unsupported = any(r["status"] == "unsupported" for r in rows)
    return {"n_selected": len(rows), "status_counts": dict(Counter(r["status"] for r in rows)),
            "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "recall_completed": _ratio(tp, tp + fn),
            "false_positive_rate_completed": _ratio(fp, fp + tn),
            "precision_completed": _ratio(tp, tp + fp),
            "recall_all_selected_positives": _ratio(tp, len(positives)) if not unsupported else None,
            "candidate_fire_rate": _ratio(sum(bool(r.get("candidate_fired")) for r in rows),
                                          sum("candidate_fired" in r for r in rows)),
            "localization": _localization_summary(rows)}


def _split(rows: list[dict], field: str) -> dict:
    """The same block per distinct value of `field`, plus a stated coverage row.

    `unknown` counts rows the field is absent from, and it is reported rather
    than dropped: rows cached by a run made before the field existed come back
    verbatim from the resume path, so a large `unknown` bucket is a CACHE
    ARTEFACT and must be visible as one instead of quietly shrinking a
    denominator. Run a per-class report into a fresh run directory.
    """
    buckets: dict[str, list[dict]] = {}
    for row in rows:
        value = row.get(field)
        buckets.setdefault(str(value) if value else "unknown", []).append(row)
    return {name: _one_summary(bucket) for name, bucket in sorted(buckets.items())}


def summarize(rows: list[dict]) -> dict:
    """Pooled numbers, and the same numbers split by content class.

    WHY THE SPLIT EXISTS. Every adapter has always set `category` -- for RSIID
    the figure-level class (Microscopy / WesternBlot), for BioFors the modality
    -- and this function could only ever pool them, so "recall 0.28" said
    nothing about whether blots or micrographs were carrying it. The keypoint
    tier's own per-class numbers differ by 5x (recall at 1% FPR: blot 0.12,
    microscopy 0.61), so the pooled figure is an average over populations that
    behave differently, and a per-class detection policy cannot be judged by it
    at all.

    The pooled block stays exactly where it was, and the splits sit beside it:
    a split that does not sum back to the pool is a bug in the split.
    """
    out = _one_summary(rows)
    out["by_category"] = _split(rows, "category")
    out["by_figure_type"] = _split(rows, "figure_type")
    out["note"] = ("Unsupported mechanisms have no recall. Refusals/errors are not true "
                   "negatives. Rates describe the selected sample. `by_category` and "
                   "`by_figure_type` partition the SAME rows as the pooled block; an "
                   "`unknown` bucket means the row predates the field, not that the case "
                   "has no class.")
    return out


def _localization_summary(rows: list[dict]) -> dict | None:
    """Box recall/precision against KNOWN boxes, for rows that carry them
    (composites); None when no row does, never zeros."""
    loc = [r["localization"] for r in rows if isinstance(r.get("localization"), dict) and r["localization"].get("status") == "scored"]
    if not loc:
        return None
    n_gt = sum(x["n_gt"] for x in loc); n_pred = sum(x["n_pred"] for x in loc); matched = sum(x["matched"] for x in loc)
    singles = [x for x in loc if "single_returned_unsplit" in x]
    return {"n_scored": len(loc), "box_recall": _ratio(matched, n_gt), "box_precision": _ratio(matched, n_pred),
            "figures_split": _ratio(sum(1 for x in loc if x["split"]), len(loc)),
            "single_returned_unsplit": _ratio(sum(1 for x in singles if x["single_returned_unsplit"]), len(singles)),
            "crops_by_type": dict(sum((Counter(x.get("types") or {}) for x in loc), Counter()))}


def markdown_report(card: dict) -> str:
    lines = ["# Image dataset benchmark", "", f"Generated: {card['generated_at']}", "",
             "Production deterministic image detection, through generated raster-in-PDF fixtures. "
             "AI screening/adjudication was not run; these are candidate detections, not published findings.", "",
             f"Configuration: `{json.dumps(card['settings'], sort_keys=True)}`", "",
             "Sampling is independent per dataset/method/label stratum. Counts refer to cases (EDD pairs or single images), not papers. "
             "Variants repeat the same cases; they are reported separately.", "",
             "| Collection | Variant | Selected / available | Completed | TP / FP / TN / FN | Recall on completed positives | Recall on all selected positives |",
             "|---|---|---:|---:|---|---|---|"]
    if not card.get("code_unchanged_during_run", True):
        lines[2:2] = ["**INVALID FOR COMPARISON: source code changed during this run. Rerun on stable code.**", ""]
    def rate(r):
        if r is None or r["value"] is None:
            return "not measured"
        return f"{r['numerator']}/{r['denominator']} ({r['value']:.1%})"
    for key, row in sorted(card["results"].items()):
        collection, variant = key.rsplit("|", 1)
        c = row["confusion"]
        lines.append(f"| {collection} | {variant} | {row['n_selected']} / {row['available_cases']} | {row['status_counts'].get('completed', 0)} | {c['tp']} / {c['fp']} / {c['tn']} / {c['fn']} | {rate(row['recall_completed'])} | {rate(row['recall_all_selected_positives'])} |")
    lines += ["", "## Coverage and limitations", ""]
    for name, inventory in card["inventory"].items():
        count = inventory.get('n_cases')
        lines.append(f"- {name}: {inventory['status']}; {count if count is not None else 'unknown'} manifest cases. {inventory.get('detail', '')}")
    for key, row in sorted(card["results"].items()):
        lines.append(f"- {key}: statuses `{json.dumps(row['status_counts'], sort_keys=True)}`; candidate fires {rate(row['candidate_fire_rate'])}; false-positive rate on completed task negatives {rate(row['false_positive_rate_completed'])}.")
        loc = row.get("localization")
        if loc:
            lines.append(f"  - localization against KNOWN panel boxes ({loc['n_scored']} composites): box recall {rate(loc['box_recall'])}, "
                         f"box precision {rate(loc['box_precision'])}, figures split {rate(loc['figures_split'])}, "
                         f"single-panel figures returned unsplit {rate(loc['single_returned_unsplit'])}; crops by type `{json.dumps(loc['crops_by_type'], sort_keys=True)}`.")
    # THE SPLIT, RENDERED. A scorecard key nobody prints is this repo's most
    # common defect shape: the per-class numbers exist to be read, and a table
    # in the JSON only is a measurement nobody makes.
    for field, title in (("by_category", "content class"), ("by_figure_type", "figure type")):
        split_rows = [(key, row) for key, row in sorted(card["results"].items())
                      if len(row.get(field) or {}) > 1]
        if not split_rows:
            continue
        lines += ["", f"## By {title}", "",
                  "The SAME rows as the table above, partitioned. An `unknown` bucket means "
                  "the row predates the field (a resumed cache), not that the case has no class.",
                  "", f"| Collection | Variant | {title.title()} | Selected | Completed | "
                  "TP / FP / TN / FN | Recall on completed positives | FP rate on negatives |",
                  "|---|---|---|---:|---:|---|---|---|"]
        for key, row in split_rows:
            collection, variant = key.rsplit("|", 1)
            for name, block in sorted((row.get(field) or {}).items()):
                c = block["confusion"]
                lines.append(
                    f"| {collection} | {variant} | {name} | {block['n_selected']} | "
                    f"{block['status_counts'].get('completed', 0)} | "
                    f"{c['tp']} / {c['fp']} / {c['tn']} / {c['fn']} | "
                    f"{rate(block['recall_completed'])} | "
                    f"{rate(block['false_positive_rate_completed'])} |")
    lines += ["", "Masks and boxes are retained and validated, but pixel localization is not scored: the production detector does not return a complete segmentation mask. "
              "A finding somewhere in an edited image is not evidence that it localized the annotated edit. "
              "BioFors negatives follow the released task annotations, not a claim that each paper is clean. "
              "Blot/Gel is broader than Western blots. WIFS has no pristine control collection in this release.", "",
              "See `results.jsonl` for each input hash, outcome, refusal, coverage, and artifact directory; "
              "each case retains `input.pdf`, `detector.json`, and `worker.log`.", ""]
    return "\n".join(lines)


def run_benchmark(root: Path, out: Path, *, dataset: str = "all", limit: int = 10, seed: int = 0,
                  variants: tuple[str, ...] = ("original",), workers: int = 2, timeout: float = 90,
                  copy_move: bool = True, segment_montages: bool = False,
                  panel_detector: str = "auto", panel_detector_onnx: str | None = None,
                  low_texture_keypoints: bool = True, keypoint_mode: str = "plain",
                  supported_only: bool = False) -> dict:
    from .panels import resolve_panel_detector
    if panel_detector not in ("auto", "gutter", "learned"):
        raise ValueError("panel_detector must be 'auto', 'gutter' or 'learned'")
    panel_detector, auto_note = resolve_panel_detector(panel_detector, panel_detector_onnx)
    if auto_note:
        print(auto_note, flush=True)
    weights_sha = ""
    if segment_montages and panel_detector == "learned":
        from .panel_detector import panel_detector_status
        st = panel_detector_status(panel_detector_onnx)
        if not st["available"]:
            raise ValueError(f"learned panel detector unavailable: {st['reason']}")
        weights_sha, panel_detector_onnx = st["weights_sha256"], st["weights_path"]
    if workers < 1 or timeout <= 0 or not variants or any(v not in VARIANTS for v in variants) or len(set(variants)) != len(variants):
        raise ValueError("invalid workers, timeout, or variants")
    manifest = _read(root / "manifest.json")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported dataset manifest schema")
    root = root.resolve()
    cases = [c for c in manifest["cases"] if dataset == "all" or c["dataset"] == dataset]
    if not cases:
        raise ValueError("no cases available for requested dataset; run image-dataset-prepare and inspect inventory.json")
    candidates = enabled_cases(cases, copy_move) if supported_only else cases
    if not candidates:
        raise ValueError("no cases supported by the enabled detector tasks")
    selected = select_cases(candidates, limit, seed)
    settings = {"dataset": dataset, "limit_per_stratum": limit, "seed": seed, "variants": list(variants),
                "workers": workers, "timeout": timeout, "copy_move": copy_move, "segment_montages": segment_montages,
                "panel_detector": panel_detector if segment_montages else "gutter",
                "panel_detector_weights_sha256": weights_sha,
                "low_texture_keypoints": bool(low_texture_keypoints), "keypoint_mode": keypoint_mode,
                "supported_only": supported_only, **execution_settings()}
    config = {**settings, "panel_detector_onnx": panel_detector_onnx, "code_sha256": _code_fingerprint(), "environment": _environment(),
              "manifest_sha256": hashlib.sha256(json.dumps({"inventory": manifest["inventory"], "cases": cases}, sort_keys=True).encode()).hexdigest(),
              "selection": {"available": len(cases), "supported_candidates": len(candidates),
                            "omitted_unsupported": len(cases) - len(candidates),
                            "selected_case_ids": [case["id"] for case in selected]}}
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:20]
    run_dir = out.resolve() / run_id
    write_json(run_dir / "run.json", config)
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(execute_case, root, case, variant, config, run_dir) for case in selected for variant in variants]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(f"[{len(rows)}/{len(futures)}] {row['case_id']} {row['variant']}: {row['status']}", flush=True)
    rows.sort(key=lambda r: (r["case_id"], r["variant"]))
    atomic_write_text(run_dir / "results.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    populations = Counter("/".join((c["dataset"], c["method"])) for c in cases)
    grouped = defaultdict(list)
    for row in rows:
        collection = row["stratum"].rsplit("/", 1)[0]
        grouped[f"{collection}|{row['variant']}"].append(row)
    summaries = {key: {**summarize(rs), "available_cases": populations[key.rsplit('|', 1)[0]]} for key, rs in grouped.items()}
    card = {"schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat(),
            "code_unchanged_during_run": _code_fingerprint() == config["code_sha256"],
            "settings": settings, "provenance": config, "run_dir": str(run_dir),
            "inventory": manifest["inventory"], "results": summaries}
    write_json(run_dir / "scorecard.json", card)
    atomic_write_text(run_dir / "scorecard.md", markdown_report(card))
    print(f"Scorecard: {run_dir / 'scorecard.md'}", flush=True)
    return card


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        detector_worker(_read(Path(sys.argv[2])), Path(sys.argv[3]))
    else:
        raise SystemExit("Use metascience image-dataset-prepare / image-dataset-run")
