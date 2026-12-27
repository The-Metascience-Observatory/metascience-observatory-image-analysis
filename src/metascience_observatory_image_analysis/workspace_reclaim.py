"""Reclaim producer workspaces that no longer back anything.

WHAT LEAKED. `analysis_runs.workspace()` stages an isolated copy of a paper
directory per (run x paper) and, until 2026-09-13, removed it on NO path --
success, failure or cancellation. A grep for any removal of the work tree across
both packages returned nothing. Every re-sweep therefore left behind another
full copy of every paper it touched. MEASURED that day:

    corpus                          work/    staging dirs   corpus total
    embargoed corpus (2026-09)       90 GB          6,039         160 GB
    image_discovery_2026-09_batch2   51 GB          1,348          28 GB
    masliah_papers                   17 GB            902          32 GB

157.6 GB reclaimable, and note row two: the staging area was nearly twice the
size of the corpus it staged. `workspace()` now cleans up after itself; this
module is for everything that accumulated before it did.

WHY IT IS SAFE. Nothing reads `work/` once a run is sealed. Inside the `with
workspace(...)` block the order is: produce into the work dir ->
`capture_images(..., source=target)` copies the evidence into the
content-addressed `objects/` store -> `copytree(target/panels, paper/panels)`
publishes the output -> `finish_execution`. Afterwards every reference resolves
to `objects/<sha[:2]>/<sha>` or to a paper-relative path; no reader resolves a
`work/` path at all. The independent evidence is that
`image_discovery_2026-09` has **no `work/` directory whatsoever** alongside
2,151 sealed runs and a live `publication.json`.

WHAT IT WILL NOT TOUCH, and each for its own reason:

* `objects/` -- the authoritative payload store, content-addressed and
  DEDUPLICATED, so one object can back many runs. Deleting one is a permanent
  404: "Missing historical media is an error, never a reason to substitute
  current panels." A by-sha GC is a separate job needing
  `image_cleanup.disk_plan`'s protected/generated set arithmetic.
* `runs/*.json` (sealed, digest-verified), `executions/`,
  `retired_runs.json` (tombstones), `reviews.jsonl`. The ONE write outside
  `work/` (since 2026-10-01): an ORPHANED `pending/` run -- its producer gone,
  idle for `orphan_age_seconds` -- is sealed `failed` through
  `Archive.seal`, exactly as its producer would have done had it not been
  SIGKILLed, before its tree is removed; and `tmp/` staging files that a
  killed `Archive.object` left behind are removed.
* Anything outside `.analysis_runs/work` -- in particular no paper directory,
  no source, and nothing under `.image_track/`. This module never walks the
  corpus. That matters because `workbench/image_cleanup.py`, the only adjacent
  tool, DOES walk it and its `.image_track` branch targets the paid
  `ai_screening.json`, the cumulative `furniture.json`, the sweep manifests and
  any `.jsonl` not prefixed `pubpeer_` -- which includes the 1,980-decision
  review fixture. This module deliberately shares none of that reach.
* The database. Nothing here touches Postgres. A run whose payload is gone
  degrades to a 404 at the media boundary while its findings, reviews and
  publication state stand -- the documented contract.

THE RACE THIS GUARDS, which "sealed" alone does not. `capture_images` seals the
run (`analysis_runs.py:772`) and the caller copies panels OUT of the work dir
afterwards, so there is a real window in which a run is sealed and its work tree
is still being read. `min_age_seconds` therefore excludes any tree touched
recently, and `apply()` re-stats everything and aborts wholesale on drift.
Prefer running this with no sweep active regardless; the guards are a backstop
for the case where someone does not.

Two phases on purpose, copying `image_cleanup`'s shape: `plan()` decides and
deletes nothing, `apply()` re-verifies and then deletes only what the plan
enumerated. The mtime/size recheck is the guard against acting on a stale
snapshot -- "concurrent new analysis is not permission to erase files that
changed since this administrative snapshot."
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from .analysis_runs import now
from .atomicio import file_lock

#: A tree touched more recently than this is never a target. Sixty minutes is
#: far longer than a paper takes (the sweep runs ~8/min across 3 jobs) and costs
#: nothing to wait for, since this is an administrative command.
DEFAULT_MIN_AGE_SECONDS = 3600


def _measure(directory: Path) -> tuple[int, int, int]:
    """(bytes, newest mtime_ns, file count) over a whole tree.

    Symlinks are counted but never followed -- a staging tree should contain
    none, and following one would measure something outside the tree.
    """
    total = files = 0
    newest = 0
    for path in directory.rglob("*"):
        try:
            info = path.lstat()
        except OSError:
            continue
        newest = max(newest, info.st_mtime_ns)
        if path.is_file() and not path.is_symlink():
            total += info.st_size
            files += 1
    try:
        newest = max(newest, directory.lstat().st_mtime_ns)
    except OSError:
        pass
    return total, newest, files


#: An unsealed run whose tree and record have been idle this long, with no
#: live owner, is ORPHANED: its producer was killed before it could seal.
#: Six hours is far beyond any idle stretch of a live run (progress is
#: rewritten as work completes); a live owner recorded since 2026-10-01 is
#: also checked directly, so this bound matters only for older runs.
DEFAULT_ORPHAN_AGE_SECONDS = 6 * 3600


def _owner_alive(base: Path, run_id: str) -> bool | None:
    """True/False from the `pending/<run>.owner` sidecar; None if unknown."""
    import json
    import os
    import socket
    try:
        owner = json.loads((base / "pending" / f"{run_id}.owner").read_text())
    except (OSError, ValueError):
        return None
    if owner.get("host") != socket.gethostname():
        return True        # another machine's run: never ours to judge
    try:
        os.kill(int(owner["pid"]), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, KeyError, TypeError, ValueError):
        return True
    return True


def _completed_detection(directory: Path) -> bool:
    """Did the detector finish inside this workspace (its answer is on disk)?"""
    return any((paper / "image_duplication_findings.json").is_file()
               and (paper / "panels" / "image_track_status.json").is_file()
               for paper in directory.iterdir() if paper.is_dir())


def _mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def plan(root, *, min_age_seconds: int = DEFAULT_MIN_AGE_SECONDS,
         orphan_age_seconds: int = DEFAULT_ORPHAN_AGE_SECONDS) -> dict:
    """Enumerate reclaimable `work/<run_id>` trees. Deletes nothing.

    A tree is reclaimable when its run is SEALED -- `runs/<run_id>.json` exists,
    the same test `workspace()`'s own failure path uses to decide whether it
    still owes a seal -- and it is not `pending/` and not recently touched.
    Everything excluded is counted and named, because a reclaim that silently
    skipped most of its targets should not read as a reclaim that found little.

    ORPHANS (2026-10-01). A run still in `pending/` whose producer is gone --
    a timeout used to SIGKILL the image child, which skipped its seal -- is
    listed separately under `orphans`: `apply()` seals it `failed` (the
    detector's last progress snapshot kept IN the record) and then reclaims
    its tree. Two kinds are never targets: an orphan whose workspace holds a
    COMPLETED detection, and a sealed run marked `workspace_retained` -- both
    can be the only copy of a detector's answer.
    """
    import json
    root = Path(root).resolve()
    # RESOLVE the archive base. `.analysis_runs` is a SYMLINK in at least one
    # corpus on this machine (image_discovery_2026-09_batch2 points at
    # .../batch2_luna_v4/analysis_runs, set up 2026-09-10), so the archive can
    # legitimately live outside the corpus tree. An earlier version required
    # every target to sit under the CORPUS root, which refused that corpus
    # outright -- the guard was right to refuse on the invariant it was given,
    # and the invariant was wrong. What actually has to hold is that a target
    # sits under THIS archive's own `work/`, which is both narrower than a
    # name check and correct for a relocated archive.
    base = (root / ".analysis_runs").resolve()
    work = base / "work"
    now_ns = time.time() * 1_000_000_000
    cutoff_ns = now_ns - max(0, int(min_age_seconds)) * 1_000_000_000
    orphan_cutoff_ns = now_ns - max(0, int(orphan_age_seconds)) * 1_000_000_000

    entries: dict[str, dict] = {}
    orphans: dict[str, dict] = {}
    kinds = ("unsealed", "pending", "pending_live", "pending_with_detection",
             "retained_detection", "recently_active")
    skipped = dict.fromkeys(kinds, 0)
    skipped_bytes = dict.fromkeys(kinds, 0)

    def skip(kind, total):
        skipped[kind] += 1
        skipped_bytes[kind] += total

    seen = set()
    if work.is_dir():
        for directory in sorted(work.iterdir()):
            if not directory.is_dir():
                continue
            run_id = directory.name
            seen.add(run_id)
            total, newest, files = _measure(directory)
            pending = base / "pending" / f"{run_id}.json"
            # `pending/` is checked first and separately from `unsealed`: an
            # interrupted run's partial output was never frozen into objects/
            # nor copied out, so its tree can be the only copy of that work.
            if pending.exists():
                alive = _owner_alive(base, run_id)
                newest_any = max(newest, _mtime_ns(pending))
                if alive:
                    skip("pending_live", total)
                elif alive is None and newest_any >= orphan_cutoff_ns:
                    skip("pending", total)
                elif newest_any >= cutoff_ns:
                    skip("recently_active", total)
                elif _completed_detection(directory):
                    skip("pending_with_detection", total)
                else:
                    orphans[run_id] = {"bytes": total, "mtime_ns": newest, "files": files,
                                       "pending_mtime_ns": _mtime_ns(pending),
                                       "owner": "dead" if alive is False else "unrecorded"}
                continue
            sealed = base / "runs" / f"{run_id}.json"
            if not sealed.exists():
                skip("unsealed", total)
                continue
            try:
                retained = bool(json.loads(sealed.read_text()).get("workspace_retained"))
            except (OSError, ValueError):
                retained = True          # unreadable: assume it matters
            if retained:
                skip("retained_detection", total)
                continue
            if newest >= cutoff_ns:
                skip("recently_active", total)
                continue
            # Keyed by RUN ID, not by a path relative to the corpus: a path
            # was ambiguous once the archive could be elsewhere, and it let
            # plan() emit a plan that apply() then refused.
            entries[run_id] = {"bytes": total, "mtime_ns": newest, "files": files}

    # Pending records with no workspace at all: nothing to reclaim, but each
    # reads as "unfinished or still running" in every feed until sealed.
    stranded = {}
    for record in sorted((base / "pending").glob("*.json")) if (base / "pending").is_dir() else []:
        run_id = record.stem
        if run_id in seen or _owner_alive(base, run_id):
            continue
        if _mtime_ns(record) < orphan_cutoff_ns:
            stranded[run_id] = {"bytes": 0, "mtime_ns": 0, "files": 0,
                                "pending_mtime_ns": _mtime_ns(record), "owner": "unrecorded"}

    # Archive staging leftovers: `Archive.object` writes tmp/<uuid> and
    # removes it, unless its process was killed in between.
    staging: dict[str, dict] = {}
    if (base / "tmp").is_dir():
        for path in sorted((base / "tmp").iterdir()):
            if path.is_file() and not path.is_symlink() and _mtime_ns(path) < cutoff_ns:
                staging[path.name] = {"bytes": path.stat().st_size, "mtime_ns": _mtime_ns(path)}

    return {
        "root": str(root),
        "archive_base": str(base),
        "at": now(),
        "min_age_seconds": int(min_age_seconds),
        "orphan_age_seconds": int(orphan_age_seconds),
        "directories": entries,
        "bytes": sum(e["bytes"] for e in entries.values()),
        "files": sum(e["files"] for e in entries.values()),
        "orphans": {**orphans, **stranded},
        "orphan_bytes": sum(e["bytes"] for e in orphans.values()),
        "n_orphans_with_workspace": len(orphans),
        "n_orphans_without_workspace": len(stranded),
        "staging_files": staging,
        "staging_bytes": sum(e["bytes"] for e in staging.values()),
        "skipped": skipped,
        "skipped_bytes": skipped_bytes,
    }


def apply(plan_record: dict) -> dict:
    """Delete exactly what `plan_record` enumerated, or nothing at all.

    Re-measures every tree first and refuses the WHOLE operation if any has
    changed since the plan was taken -- a tree that grew is a tree something is
    using. Nothing is deleted before every check has passed. Orphans are
    sealed `failed` (reason named, progress kept) BEFORE their tree goes.
    """
    from .analysis_runs import Archive, failure_progress, owner_path, read

    base = Path(plan_record["archive_base"]).resolve()
    work = (base / "work").resolve()
    targets = []
    orphan_targets = []

    def inside(run_id):
        directory = (work / run_id).resolve()
        # The one invariant: a target lies inside THIS archive's work/. That is
        # stronger than the directory-name test it replaces, which would have
        # accepted any `<anything>/.analysis_runs/work/<x>` and would also have
        # rejected a relocated archive whose directory is named `analysis_runs`
        # with no leading dot. It also refuses a hand-edited plan whose key
        # traverses upward.
        if not directory.is_relative_to(work):
            raise ValueError(f"Not a producer workspace under {work}: {directory}")
        return directory

    for run_id, recorded in sorted(plan_record.get("directories", {}).items()):
        directory = inside(run_id)
        if not directory.is_dir():
            continue                      # already gone; not an error
        total, newest, files = _measure(directory)
        if (total, newest) != (recorded["bytes"], recorded["mtime_ns"]):
            raise ValueError(f"Workspace changed since the reclaim plan: {run_id}")
        targets.append((directory, total, files))
    for run_id, recorded in sorted(plan_record.get("orphans", {}).items()):
        directory = inside(run_id)
        pending = base / "pending" / f"{run_id}.json"
        if not pending.exists():
            continue                      # sealed meanwhile; nothing owed
        if _mtime_ns(pending) != recorded["pending_mtime_ns"] or _owner_alive(base, run_id):
            raise ValueError(f"Orphaned run changed since the reclaim plan: {run_id}")
        if directory.is_dir():
            total, newest, files = _measure(directory)
            if (total, newest) != (recorded["bytes"], recorded["mtime_ns"]):
                raise ValueError(f"Workspace changed since the reclaim plan: {run_id}")
        else:
            total = files = 0
        orphan_targets.append((run_id, directory, total, files))
    staging = []
    for name, recorded in sorted(plan_record.get("staging_files", {}).items()):
        path = (base / "tmp" / name).resolve()
        if not path.is_relative_to((base / "tmp").resolve()):
            raise ValueError(f"Not an archive staging file: {path}")
        if path.is_file():
            if _mtime_ns(path) != recorded["mtime_ns"]:
                raise ValueError(f"Staging file changed since the reclaim plan: {name}")
            staging.append((path, recorded["bytes"]))

    removed = {"directories": 0, "bytes": 0, "files": 0, "orphans_sealed": 0,
               "staging_files": 0, "staging_bytes": 0}
    # Seal first, outside the catalog lock (`seal` takes it itself).
    archive = Archive(Path(plan_record["root"]))
    for run_id, directory, total, files in orphan_targets:
        run = read(base / "pending" / f"{run_id}.json")
        paper_dirs = [p for p in directory.iterdir() if p.is_dir()] if directory.is_dir() else []
        run["failure_progress"] = failure_progress(paper_dirs[0]) if paper_dirs else None
        archive.seal(run, status="failed", completed_at=None,
                     detail=("orphaned: the producer stopped without sealing this run (a "
                             f"timeout used to SIGKILL it); sealed by workspace-reclaim at {now()}. "
                             "When it stopped is not known."))
        owner_path(base, run_id).unlink(missing_ok=True)
        removed["orphans_sealed"] += 1
    with file_lock(base / "catalog.lock"):
        for directory, total, files in targets + [(d, t, f) for _, d, t, f in orphan_targets]:
            if directory.is_dir():
                shutil.rmtree(directory)
                removed["directories"] += 1
                removed["bytes"] += total
                removed["files"] += files
        for path, size in staging:
            path.unlink(missing_ok=True)
            removed["staging_files"] += 1
            removed["staging_bytes"] += size
        if work.is_dir() and not any(work.iterdir()):
            # An empty work/ is tidier and is what `image_discovery_2026-09`
            # already looks like; its absence is a supported state.
            work.rmdir()
    return removed
