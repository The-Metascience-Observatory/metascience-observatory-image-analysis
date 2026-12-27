"""Where a supplement panel came from, and what the figure's labels say about it.

A panel that is a loose supplementary file (`supplement:media:<name>`) has no
PDF page, so the item page draws no box for it and the reviewer was left
asking where it came from (Dan, 2026-12-03: "where does image B actually come
from? I don't see it in the PDF!"). This reads, never computes:

- `source_file` on the panel: the original file name and the archive it was
  unpacked from, from the fetcher's `<paper>_supplementary_info.json`.
- `raw_label_check` on the item: the figure-vs-raw-file label reading that
  `image_forensics.raw_deposit` wrote to `panels/raw_deposit/labels.json`.
  Used only when its entry names the same two panels and the same crop box;
  an absent or mismatched entry is simply not shown (no OCR on a view).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

from ..image_forensics import raw_deposit

_CHECK_FIELDS = ("status", "sentence", "raw_name", "printed_tokens", "panel_tokens",
                 "n_same_label_files", "same_label_files", "ocr_engine", "code_sha256",
                 "extracted_from")


@lru_cache(maxsize=256)
def _manifest(paper_dir: str, mtime_ns: int) -> dict:
    return raw_deposit.supplement_manifest(Path(paper_dir))


@lru_cache(maxsize=256)
def _sidecar(path: str, mtime_ns: int) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _paper_dir(name: Optional[str], roots: Iterable[str]) -> Optional[Path]:
    if not name:
        return None
    for root in roots:
        p = Path(root) / name
        if p.is_dir():
            return p
    return None


def _mtime(path: Path) -> Optional[int]:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def annotate(item: dict, roots: Iterable[str]) -> dict:
    """Add `source_file` to loose-supplement panels and `raw_label_check` to
    a figure-panel x raw-file item. Mutates and returns `item`."""
    roots = list(roots)
    panels = item.get("panels") or []
    for p in panels:
        name = raw_deposit.loose_file(p.get("uid") or "")
        folder = _paper_dir(p.get("paper_dir"), roots) if name else None
        if folder is None:
            continue
        manifests = sorted(folder.glob("*_supplementary_info.json"))
        stamp = max((_mtime(m) or 0) for m in manifests) if manifests else None
        if stamp is None:
            continue
        manifest = _manifest(str(folder), stamp)
        rec = manifest.get(name)
        if rec:
            p["source_file"] = {
                "file": name,
                "original_name": rec.get("original_name") or name,
                "extracted_from": raw_deposit.container_name(manifest, rec.get("extracted_from")),
                "provider": rec.get("provider"),
            }
    loose = [p for p in panels if raw_deposit.loose_file(p.get("uid") or "")]
    if len(panels) == 2 and len(loose) == 1:
        raw = loose[0]
        fig = panels[1] if panels[0] is raw else panels[0]
        folder = _paper_dir(raw.get("paper_dir"), roots)
        side = folder / raw_deposit.SIDECAR if folder else None
        stamp = _mtime(side) if side else None
        if stamp is not None:
            entry = (_sidecar(str(side), stamp).get("pairs") or {}).get(
                raw_deposit.pair_key(raw["uid"], fig.get("uid") or ""))
            if entry and (entry.get("crop_box") or None) == (fig.get("crop_box") or None):
                item["raw_label_check"] = {k: entry.get(k) for k in _CHECK_FIELDS}
    return item
