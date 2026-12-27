"""Score every panel of a swept paper and keep the scores beside the run.

Writes `panels/types/panel_types.json` -- never directly under `panels/`,
whose `*.json` files are archived with the run. The sidecar holds RAW SCORES
per panel and a stamp naming the run it read, this code, and the model and how
it executed. No thresholds, no verdicts, no routing: those belong to whoever
reads the scores, and are measured before they change anything.

A sidecar is `current` only if this code, this model and this run would write
the same stamp; anything else is rescanned, never read. A paper the image
track has not finished is counted and left untouched. A missing model is
`ModelUnavailable`, raised before any paper is opened: nothing is written, and
an absent sidecar is never "no types".
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from . import model as M

SCHEMA = 1
SIDECAR_DIR = Path("panels") / "types"
SIDECAR = "panel_types.json"
CODE_FILES = ("__init__.py", "model.py", "scan.py")
DEFAULT_MIN_SIDE = 32
DEFAULT_BATCH = 32
_STALE_ORDER = (("derived_from", "stale:run"), ("schema", "stale:code"), ("code_sha", "stale:code"),
                ("model", "stale:model"), ("options", "stale:options"))


def code_sha() -> str:
    here = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update(name.encode() + b"\0" + (here / name).read_bytes() + b"\0")
    return digest.hexdigest()


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def run_identity(paper_dir: Path) -> tuple[Optional[dict], Optional[dict]]:
    """(derived_from, None) for a paper the image track finished, else
    (None, {"code", "detail"}) saying why there is nothing to read."""
    from ..retain import DONE_OUTCOMES, TRACK_FAILURES
    panels = Path(paper_dir) / "panels"
    try:
        status = json.loads((panels / "image_track_status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, {"code": "no_status", "detail": "no readable panels/image_track_status.json"}
    sweep = status.get("sweep") if isinstance(status, dict) else None
    if not isinstance(sweep, dict):
        return None, {"code": "no_status", "detail": "image_track_status.json has no sweep stamp"}
    outcome = sweep.get("outcome")
    if outcome in TRACK_FAILURES:
        return None, {"code": "run_failed", "detail": str(outcome)}
    if outcome == "refused":
        return None, {"code": "run_refused", "detail": str(status.get("refusal_subtype"))}
    if outcome not in DONE_OUTCOMES:
        return None, {"code": "run_unfinished", "detail": str(outcome)}
    index = panels / "panel_index.json"
    if not index.exists():
        return None, {"code": "no_panel_index", "detail": "the run left no panel_index.json"}
    return {"sweep_block_sha256": _digest(sweep), "sweep_id": sweep.get("sweep_id"),
            "execution_id": sweep.get("execution_id"),
            "detector_fingerprint": (sweep.get("detector") or {}).get("fingerprint"),
            "panel_index_sha256": M.sha256_file(index)}, None


def expected_stamp(paper_dir: Path, model_identity: dict, min_side: int = DEFAULT_MIN_SIDE) -> dict:
    derived, _ = run_identity(paper_dir)
    return {"schema": SCHEMA, "code_sha": code_sha(), "derived_from": derived,
            "model": model_identity, "options": {"min_side": min_side}}


def is_current(paper_dir: Path, model_identity: dict, min_side: int = DEFAULT_MIN_SIDE) -> str:
    """`current`, `no_sidecar`, or `stale:<run|code|model|options>`."""
    try:
        side = json.loads((Path(paper_dir) / SIDECAR_DIR / SIDECAR).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "no_sidecar"
    have, want = side.get("stamp") or {}, expected_stamp(paper_dir, model_identity, min_side)
    for key, verdict in _STALE_ORDER:
        if have.get(key) != want.get(key):
            return verdict
    return "current"


class StaleSidecar(RuntimeError):
    pass


def load_current(paper_dir: Path, model_identity: dict, min_side: int = DEFAULT_MIN_SIDE) -> dict:
    """The sidecar, only if it is what this code and model would write now."""
    state = is_current(paper_dir, model_identity, min_side)
    if state != "current":
        raise StaleSidecar(f"{paper_dir}: panel types are {state}")
    return json.loads((Path(paper_dir) / SIDECAR_DIR / SIDECAR).read_text(encoding="utf-8"))


def _source_file(paper_dir: Path, panel: dict) -> Optional[Path]:
    rel = panel.get("image_relpath") or os.path.join("panels", f"{panel.get('panel_id')}.png")
    path = Path(paper_dir) / rel
    return path if path.is_file() else None


def panel_units(paper_dir: Path, min_side: int) -> tuple[list[dict], Counter]:
    """Every panel of the index that has pixels on disk, and why the rest do
    not. A parent's size is checked when it is decoded (`scan_paper`). A crop is cut from its parent's file with the index's `crop_box`
    (r0, c0, r1, c1)."""
    index = json.loads((Path(paper_dir) / "panels" / "panel_index.json").read_text(encoding="utf-8"))
    panels = index.get("panels") or []
    by_id = {p.get("panel_id"): p for p in panels}
    parents = {p.get("parent_panel_id") for p in panels if p.get("parent_panel_id")}
    units, withheld = [], Counter()
    for panel in panels:
        parent_id = panel.get("parent_panel_id")
        role = "crop" if parent_id else ("split_parent" if panel.get("panel_id") in parents else "unsplit")
        source = by_id.get(parent_id) if parent_id else panel
        path = _source_file(paper_dir, source) if source else None
        if path is None or (parent_id and not panel.get("crop_box")):
            withheld["pixels_not_on_disk"] += 1
            continue
        # Size comes from the pixels, not the index: older indexes carry no
        # width/height, and reading an absent size as 0 withheld 5,258 real
        # panels of the Masliah subset as "below_min_side" (2026-11-19).
        if parent_id:
            r0, c0, r1, c1 = panel["crop_box"]
            if min(r1 - r0, c1 - c0) < min_side:
                withheld["below_min_side"] += 1
                continue
        units.append({"uid": panel.get("uid"), "panel_id": panel.get("panel_id"), "role": role,
                      "file": path, "crop_box": panel.get("crop_box") if parent_id else None})
    return units, withheld


def _open(unit: dict, cache: dict):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    path = unit["file"]
    if path not in cache:
        cache.clear()  # units arrive grouped by parent; keep one decoded parent at a time
        cache[path] = Image.open(path).convert("RGB")
    image = cache[path]
    if unit["crop_box"]:
        r0, c0, r1, c1 = unit["crop_box"]
        image = image.crop((c0, r0, c1, r1))
    return image


def scan_paper(paper_dir: Path, classifier: M.Classifier, *, min_side: int = DEFAULT_MIN_SIDE,
               batch: int = DEFAULT_BATCH) -> dict:
    """Score one paper and write its sidecar. Returns a one-line summary."""
    paper_dir = Path(paper_dir)
    derived, refusal = run_identity(paper_dir)
    if refusal:
        return {"paper": paper_dir.name, "outcome": "not_run", **refusal}
    started = time.monotonic()
    stamp = expected_stamp(paper_dir, classifier.identity(), min_side)
    units, withheld = panel_units(paper_dir, min_side)
    units.sort(key=lambda u: str(u["file"]))
    rows, cache = [], {}
    for start in range(0, len(units), batch):
        images, kept = [], []
        for unit in units[start:start + batch]:
            try:
                image = _open(unit, cache)
            except Exception:  # an undecodable panel is counted, not fatal
                withheld["undecodable"] += 1
                continue
            if min(image.size) < min_side:
                withheld["below_min_side"] += 1
                continue
            images.append(image)
            kept.append(unit)
        if not images:
            continue
        for unit, scores in zip(kept, classifier.scores(images)):
            rows.append({"uid": unit["uid"], "panel_id": unit["panel_id"], "role": unit["role"],
                         "scores": [round(float(x), 4) for x in scores]})
    if expected_stamp(paper_dir, classifier.identity(), min_side) != stamp:
        return {"paper": paper_dir.name, "outcome": "changed_while_scanning"}
    out_dir = paper_dir / SIDECAR_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    side = {"stamp": stamp, "classes": list(classifier.classes), "panels": rows,
            "n_panels_scored": len(rows), "not_scored": dict(sorted(withheld.items())),
            "note": "raw sigmoid scores per class, aligned with `classes`; no thresholds applied",
            "seconds": round(time.monotonic() - started, 2)}
    temporary = out_dir / (SIDECAR + ".tmp")
    temporary.write_text(json.dumps(side), encoding="utf-8")
    os.replace(temporary, out_dir / SIDECAR)
    return {"paper": paper_dir.name, "outcome": "ran", "panels": len(rows),
            "not_scored": sum(withheld.values())}


def corpus_papers(corpus: Path, names: Optional[set] = None) -> tuple[list[Path], list[str]]:
    """(swept paper directories, names of paper directories never swept)."""
    swept, unswept = [], []
    for directory in sorted(Path(corpus).iterdir()):
        if not directory.is_dir() or directory.name.startswith("."):
            continue
        if names is not None and directory.name not in names:
            continue
        (swept if (directory / "panels" / "image_track_status.json").exists() else unswept).append(directory.name)
    return [Path(corpus) / n for n in swept], unswept


def run_corpus(corpus: Path, *, names: Optional[set] = None, force: bool = False,
               onnx: Optional[str] = None, device: str = "auto", min_side: int = DEFAULT_MIN_SIDE,
               batch: int = DEFAULT_BATCH, progress: Optional[Callable[[str], None]] = None) -> dict:
    """Score every swept paper of `corpus` whose sidecar is not current.
    Raises `ModelUnavailable` before touching any paper when there is no model."""
    started = time.monotonic()
    classifier = M.load(onnx, device)
    identity = classifier.identity()
    papers, unswept = corpus_papers(corpus, names)
    rows = []
    for paper in papers:
        before = is_current(paper, identity, min_side)
        if before == "current" and not force:
            row = {"paper": paper.name, "outcome": "skipped_current"}
        else:
            try:
                row = scan_paper(paper, classifier, min_side=min_side, batch=batch)
            except Exception as exc:
                row = {"paper": paper.name, "outcome": "error", "detail": f"{type(exc).__name__}: {exc}"}
        row["before"] = before
        rows.append(row)
        if progress and row["outcome"] != "skipped_current":
            progress(" ".join(f"{k}={v}" for k, v in row.items()))
    return {"corpus": str(corpus), "papers_swept": len(papers), "papers_unswept": len(unswept),
            "before": dict(Counter(r["before"] for r in rows)),
            "outcomes": dict(Counter(r["outcome"] for r in rows)),
            "not_run_codes": dict(Counter(r["code"] for r in rows if r.get("code"))),
            "errors": [r for r in rows if r["outcome"] in ("error", "changed_while_scanning")],
            "panels_scored": sum(r.get("panels", 0) for r in rows),
            "panels_not_scored": sum(r.get("not_scored", 0) for r in rows),
            "model": identity, "model_path": str(classifier.path), "code_sha": code_sha(),
            "seconds": round(time.monotonic() - started, 1), "rows": rows}
