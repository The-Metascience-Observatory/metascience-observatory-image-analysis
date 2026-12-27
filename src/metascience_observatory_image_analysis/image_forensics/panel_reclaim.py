"""Remove a paper's analysis pixel snapshots once a sealed run holds them.

A detection leaves two snapshot trees in `<paper>/panels/` (measured
2026-11-08 on the 203 Masliah papers: 6.1 GB of `panels/` against 597 MB of
PDFs, 22 MB of snapshots per paper on average):

- `text_regions/media/` -- the colour PNG and uncompressed gray `.npy` every
  analysed panel was prepared from. The sealed run already archives them
  (`analysis_runs.freeze_items` captures `panels/text_regions/media/*`), and
  nothing reads them from the paper folder afterwards.
- `inventory/` -- the shared cross-paper inventory. It is NOT archived, and
  `complete` needs it (manifest sha checked against the findings) until its
  cross-paper stage has frozen a copy under its own run root. It cannot be
  rebuilt byte-identically (its manifest carries a random audit generation),
  so clearing it writes `panels/inventory_cleared.json`, and `complete` reports
  such a paper as `cross_inventory: cleared` -- re-detection needed -- never as
  a paper with nothing to compare.

Levels (`METASCIENCE_SNAPSHOT_CLEANUP`, `--snapshot-cleanup`):

- `off`: keep everything.
- `media` (default): remove the snapshots above, keep the text-mask JSON in
  `text_regions/` (median 0.36 MB per paper; blot-scan reads it and would
  otherwise re-run CRAFT).
- `all`: also remove `text_regions/` entirely (masks, index, usage ledgers).

A `text_regions` file is removed only when a sealed run of this paper lists
the same path with the same sha256 and the archive object exists; anything
else is kept and named in `kept_unsealed`. Packaging only: no detector answer
depends on this module, so it is outside `retain.FINGERPRINT_FILES` and no
stamp flag records it.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

LEVELS = ("off", "media", "all")
DEFAULT_LEVEL = "media"
ENV = "METASCIENCE_SNAPSHOT_CLEANUP"
#: Set by `complete` for its own sweep: its cross-paper stage reads the
#: inventory after every paper has run, and clears it itself afterwards.
KEEP_INVENTORY_ENV = "METASCIENCE_SNAPSHOT_KEEP_INVENTORY"
TOMBSTONE = "inventory_cleared.json"
TOMBSTONE_SCHEMA = 1


def level_from_env(default: str = DEFAULT_LEVEL) -> str:
    value = (os.environ.get(ENV) or default).strip().lower()
    if value not in LEVELS:
        raise ValueError(f"{ENV}={value!r}: expected one of {', '.join(LEVELS)}")
    return value


def keep_inventory_from_env() -> bool:
    return (os.environ.get(KEEP_INVENTORY_ENV) or "").strip() in {"1", "true", "yes"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _files(root: Path) -> list[Path]:
    if not root.is_dir() or root.is_symlink():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink())


def sealed_artifacts(runs: list[dict]) -> dict[str, set[str]]:
    """original_path -> every sha256 a sealed run recorded for it."""
    out: dict[str, set[str]] = {}
    for run in runs:
        for art in (run.get("artifacts") or {}).values():
            rel, sha = art.get("original_path"), art.get("sha256")
            if rel and sha:
                out.setdefault(str(rel), set()).add(sha)
    return out


def plan_paper(paper: str | Path, sealed: dict[str, set[str]], objects_root: str | Path,
               *, level: str = DEFAULT_LEVEL, keep_inventory: bool = False) -> dict[str, Any]:
    """What `apply_paper` would remove from one paper. Deletes nothing."""
    if level not in LEVELS:
        raise ValueError(f"snapshot cleanup level {level!r}: expected one of {', '.join(LEVELS)}")
    paper = Path(paper)
    panels = paper / "panels"
    objects_root = Path(objects_root)
    plan: dict[str, Any] = {"paper": str(paper), "level": level, "remove": [],
                            "kept_unsealed": [], "bytes": {}, "inventory": None}
    if level == "off":
        return plan
    text_root = panels / "text_regions"
    text_files = _files(text_root / "media") if level == "media" else _files(text_root)
    for path in text_files:
        rel = path.relative_to(paper).as_posix()
        st = path.stat()
        sha = _sha256(path)
        if sha in sealed.get(rel, ()) and (objects_root / sha[:2] / sha).is_file():
            category = "text_media" if path.parent.name == "media" else "text_masks"
            plan["remove"].append({"path": rel, "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                   "category": category})
            plan["bytes"][category] = plan["bytes"].get(category, 0) + st.st_size
        else:
            plan["kept_unsealed"].append(rel)
    inventory = panels / "inventory"
    inv_files = _files(inventory)
    if inv_files and not keep_inventory:
        manifest = inventory / "manifest.json"
        manifest_sha = _sha256(manifest) if manifest.is_file() else None
        for path in inv_files:
            st = path.stat()
            plan["remove"].append({"path": path.relative_to(paper).as_posix(), "size": st.st_size,
                                   "mtime_ns": st.st_mtime_ns, "category": "inventory"})
            plan["bytes"]["inventory"] = plan["bytes"].get("inventory", 0) + st.st_size
        plan["inventory"] = {"manifest_sha256": manifest_sha, "files": len(inv_files)}
    plan["total_bytes"] = sum(plan["bytes"].values())
    return plan


def apply_paper(plan: dict[str, Any], *, run_id: str | None = None) -> dict[str, Any]:
    """Remove exactly what `plan` lists, or nothing if any listed file changed.

    The tombstone is written BEFORE the inventory goes, so an interrupted
    clear never leaves a missing inventory without its explanation.
    """
    paper = Path(plan["paper"])
    report = {k: plan[k] for k in ("level", "bytes", "kept_unsealed", "inventory")}
    report.update(removed=0, freed_bytes=0, status="applied")
    for row in plan["remove"]:
        path = paper / row["path"]
        try:
            st = path.stat()
        except FileNotFoundError:
            continue
        if (st.st_size, st.st_mtime_ns) != (row["size"], row["mtime_ns"]):
            report["status"] = "aborted_changed"
            report["changed"] = row["path"]
            return report
    if plan.get("inventory"):
        from ..atomicio import atomic_write_text
        atomic_write_text(paper / "panels" / TOMBSTONE, json.dumps({
            "schema": TOMBSTONE_SCHEMA, "run_id": run_id, "level": plan["level"],
            **plan["inventory"], "bytes": plan["bytes"].get("inventory", 0),
            "why": "inventory removed to save disk; re-detect this paper before "
                   "a new cross-paper run needs it"}, indent=1))
    for row in plan["remove"]:
        path = paper / row["path"]
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        report["removed"] += 1
        report["freed_bytes"] += row["size"]
    panels = paper / "panels"
    for root in (panels / "text_regions" / "media", panels / "text_regions", panels / "inventory"):
        if root.is_dir() and not root.is_symlink():
            for d in sorted((p for p in root.rglob("*") if p.is_dir()), reverse=True):
                _rmdir_empty(d)
            _rmdir_empty(root)
    return report


def _rmdir_empty(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass


def after_publication(paper: str | Path, sealed_run: dict, objects_root: str | Path,
                      *, level: str | None = None,
                      keep_inventory: bool | None = None) -> dict[str, Any]:
    """The per-paper hook: clean what this just-sealed run holds."""
    level = level or level_from_env()
    keep = keep_inventory_from_env() if keep_inventory is None else keep_inventory
    plan = plan_paper(paper, sealed_artifacts([sealed_run]), objects_root,
                      level=level, keep_inventory=keep)
    if level == "off":
        return {"level": "off", "status": "disabled"}
    report = apply_paper(plan, run_id=sealed_run.get("id"))
    report["keep_inventory"] = keep
    return report


def clear_inventory(paper: str | Path, *, run_id: str | None = None) -> dict[str, Any]:
    """Remove `panels/inventory/` with its tombstone (used by `complete` once
    its own frozen copy exists)."""
    plan = plan_paper(paper, {}, Path(paper), level="media")
    plan["remove"] = [r for r in plan["remove"] if r["category"] == "inventory"]
    plan["kept_unsealed"] = []
    plan["bytes"] = {k: v for k, v in plan["bytes"].items() if k == "inventory"}
    return apply_paper(plan, run_id=run_id)


def read_tombstone(paper: str | Path) -> dict | None:
    path = Path(paper) / "panels" / TOMBSTONE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---- the backfill verb ----------------------------------------------------

def _paper_runs(archive_base: Path, rel: str, index: dict) -> list[dict]:
    out = []
    for rid, row in index.items():
        if row.get("paper") != rel or row.get("status") == "running":
            continue
        try:
            out.append(json.loads((archive_base / "runs" / f"{rid}.json").read_text()))
        except (OSError, ValueError):
            continue
    return out


def plan_corpus(corpus: str | Path, *, level: str = DEFAULT_LEVEL,
                papers: list[str] | None = None) -> dict[str, Any]:
    """Every paper's plan under `corpus`, verified against its sealed runs."""
    from ..analysis_runs import ARCHIVE
    from .sweep import corpus_papers
    corpus = Path(corpus).resolve()
    base = corpus / ARCHIVE
    try:
        index = json.loads((base / "index.json").read_text())["runs"]
    except (OSError, ValueError, KeyError):
        index = {}
    by_paper: dict[str, list[str]] = {}
    for rid, row in index.items():
        by_paper.setdefault(row.get("paper") or "", []).append(rid)
    rows = []
    totals: dict[str, int] = {}
    for paper in corpus_papers(corpus):
        rel = paper.relative_to(corpus).as_posix()
        if papers is not None and rel not in papers and paper.name not in papers:
            continue
        runs = _paper_runs(base, rel, {r: index[r] for r in by_paper.get(rel, [])})
        plan = plan_paper(paper, sealed_artifacts(runs), base / "objects", level=level)
        if not plan["remove"] and not plan["kept_unsealed"]:
            continue
        plan["sealed_runs"] = len(runs)
        rows.append(plan)
        for k, v in plan["bytes"].items():
            totals[k] = totals.get(k, 0) + v
    return {"corpus": str(corpus), "level": level, "archive": str(base),
            "archive_runs_indexed": len(index), "papers": rows,
            "bytes": totals, "total_bytes": sum(totals.values()),
            "kept_unsealed": sum(len(p["kept_unsealed"]) for p in rows)}


def apply_corpus(plan: dict[str, Any]) -> dict[str, Any]:
    reports = []
    for row in plan["papers"]:
        if row["remove"]:
            reports.append({"paper": row["paper"], **apply_paper(row)})
    return {"papers": len(reports),
            "freed_bytes": sum(r["freed_bytes"] for r in reports),
            "aborted": [r["paper"] for r in reports if r["status"] != "applied"]}


def render(plan: dict[str, Any]) -> str:
    gb = lambda n: f"{n / 1e9:.2f} GB"  # noqa: E731
    lines = [f"snapshot cleanup ({plan['level']}) of {plan['corpus']}",
             f"  archive: {plan['archive']} ({plan['archive_runs_indexed']} indexed runs)",
             f"  papers with something to remove or keep: {len(plan['papers'])}"]
    for k, v in sorted(plan["bytes"].items()):
        lines.append(f"  {k:<12} {gb(v)}")
    lines.append(f"  total        {gb(plan['total_bytes'])}")
    if plan["kept_unsealed"]:
        lines.append(f"  kept: {plan['kept_unsealed']} text_regions file(s) no sealed run "
                     "holds (not removed)")
    return "\n".join(lines)


__all__ = ["LEVELS", "DEFAULT_LEVEL", "ENV", "KEEP_INVENTORY_ENV", "TOMBSTONE",
           "level_from_env", "keep_inventory_from_env", "plan_paper", "apply_paper",
           "after_publication", "clear_inventory", "read_tombstone", "plan_corpus",
           "apply_corpus", "render"]
