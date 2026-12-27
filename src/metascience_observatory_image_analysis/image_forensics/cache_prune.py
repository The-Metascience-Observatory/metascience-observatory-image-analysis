"""Inventory and prune the image track's machine-local caches.

WHY THIS EXISTS. Nothing evicted any of them. MEASURED 2026-10-01:
`image-search/within-clones.sqlite` was 26.9 GB -- 1,269 completed clone
searches stored as uncompressed JSON (64% of a sampled row was one
`search_coverage` dict repeated per hit) plus 972 progress rows -- on a
machine whose root disk was 99% full. Every cache here is keyed so that a
detector change makes older entries unreachable, and none of them was ever
removed, so every fingerprint change left another generation behind.

WHAT IT DOES NOT CHANGE. The cache FORMATS and KEYS live in fingerprinted
files (`search_checkpoint.py`, `feature_store.py`); this module only reads
them and deletes whole entries. Deleting a cache entry never changes an
answer -- these are caches, "never an authority" -- it only costs the
recomputation, so the policy below errs toward keeping what it cannot
attribute.

STORE BY STORE:

* `image-search/*.sqlite` (clone and pair searches). A key is
  sha256([detector fingerprint, opencv, numpy, scipy, identity]) and the
  fingerprint is NOT stored, so a row cannot be attributed to a fingerprint
  at all. Completed rows are therefore UNATTRIBUTABLE and are kept unless the
  operator passes `drop_unattributable`; the inventory reports the one fact
  that bears on that decision -- whether the database was last written
  before the newest commit to the fingerprinted files, in which case no row
  can come from committed current code. Progress rows are resumption hints,
  never results, and the writer never deletes them (its completion DELETE
  uses a different identity from its progress INSERT), so they are pruned.
* `pair-features/` (keypoint features). Each entry's manifest records the
  detector fingerprint, so entries outside the keep-list are pruned.
* `text-regions/` (CRAFT masks). Keyed by the text engine's signature, not
  the detector, so a detector keep-list says nothing about them: reported,
  never pruned here.
* `compute/`, `image-resources/`: broker and calibration state owned by the
  compute layer: reported only.
* `frozen_code/` (code snapshots for long runs): reported only; its own
  `frozen_code.evict` knows which snapshots live processes use.

COMPACTION. Deleting rows does not shrink an SQLite file. Compaction is a
`VACUUM INTO` a temporary file in the SAME directory (so the final rename is
atomic), only when the filesystem has room for the compacted copy, and the
swap happens only while this process holds the database exclusively: no
other process may have it open (checked in /proc, by name) and SQLite must
grant the switch out of WAL, which it refuses while any other connection
exists. Anything else refuses BY NAME and changes nothing.

ROOTS. `image-search` and `pair-features` are resolved inside fingerprinted
files from `XDG_CACHE_HOME` only, so they can be relocated only by that
variable (which moves every cache) or by a symlink -- which is how
`image-search` already lives on the data disk on this machine. `text-regions`
honours `METASCIENCE_TEXT_CACHE`, `compute` honours
`METASCIENCE_COMPUTE_CACHE`, `frozen_code` honours
`METASCIENCE_FROZEN_CODE_DIR`. `cache_roots()` mirrors those resolvers.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: Keep-list entries are fingerprint PREFIXES; shorter ones match too much.
MIN_KEEP_PREFIX = 8
#: A pair-feature entry created this recently is kept whatever its
#: fingerprint: several worktrees on one machine each run their own detector
#: fingerprint, and today's entries are most likely a live peer's.
DEFAULT_FEATURE_MIN_AGE_SECONDS = 24 * 3600
#: Room left free beyond the compacted copy itself.
SPACE_MARGIN_BYTES = 512 * 1024 ** 2


def _iso(ts: float | None) -> str | None:
    if not ts:
        return None
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _xdg() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")


def cache_roots() -> dict[str, dict[str, Any]]:
    """Every image cache root, resolved the way its owner resolves it."""
    from ..compute.devices import cache_root
    compute = cache_root()
    frozen = os.environ.get("METASCIENCE_FROZEN_CODE_DIR")
    return {
        "image_search": {"path": _xdg() / "metascience" / "image-search",
                         "relocate": "XDG_CACHE_HOME or a symlink (resolved in fingerprinted code)"},
        "pair_features": {"path": _xdg() / "metascience" / "pair-features",
                          "relocate": "XDG_CACHE_HOME or a symlink (resolved in fingerprinted code)"},
        "text_regions": {"path": Path(os.environ.get("METASCIENCE_TEXT_CACHE")
                                      or compute.parent / "text-regions"),
                         "relocate": "METASCIENCE_TEXT_CACHE"},
        "compute": {"path": compute, "relocate": "METASCIENCE_COMPUTE_CACHE"},
        "image_resources": {"path": _xdg() / "metascience" / "image-resources",
                            "relocate": "XDG_CACHE_HOME"},
        "frozen_code": {"path": Path(frozen).expanduser() if frozen
                        else _xdg() / "metascience" / "frozen_code",
                        "relocate": "METASCIENCE_FROZEN_CODE_DIR"},
    }


def _tree(path: Path) -> tuple[int, int, float | None, float | None]:
    """(bytes, files, oldest mtime, newest mtime) without following links."""
    total = files = 0
    oldest = newest = None
    if not path.exists():
        return 0, 0, None, None
    for entry in [path, *path.rglob("*")] if path.is_dir() else [path]:
        try:
            info = entry.lstat()
        except OSError:
            continue
        if entry.is_file() and not entry.is_symlink():
            total += info.st_size
            files += 1
            oldest = info.st_mtime if oldest is None else min(oldest, info.st_mtime)
            newest = info.st_mtime if newest is None else max(newest, info.st_mtime)
    return total, files, oldest, newest


def current_fingerprint() -> str:
    from .retain import detector_fingerprint
    return detector_fingerprint()


def _keeps(fingerprint: str | None, keep: list[str]) -> bool:
    return bool(fingerprint) and any(fingerprint.startswith(k) for k in keep)


def normalise_keep(keep: list[str] | None) -> list[str]:
    """The current fingerprint plus explicit prefixes, validated."""
    out = [current_fingerprint()]
    for k in keep or []:
        k = k.strip().lower()
        if len(k) < MIN_KEEP_PREFIX or any(c not in "0123456789abcdef" for c in k):
            raise ValueError(f"--keep {k!r}: need at least {MIN_KEEP_PREFIX} hex characters "
                             "of a detector fingerprint")
        out.append(k)
    return out


def fingerprint_birth() -> dict[str, Any]:
    """When the CURRENT fingerprinted code was last changed in git, if knowable.

    An advisory for unattributable rows, not a guard: content committed at T
    may have run uncommitted before T, so "written before T" means "not from
    committed current code", never "provably unreachable".
    """
    from .retain import FINGERPRINT_FILES
    here = Path(__file__).resolve().parent
    files = [str((here / name).resolve()) for name in FINGERPRINT_FILES]
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=here,
                             capture_output=True, text=True, timeout=10)
        if top.returncode:
            return {"known": False, "why": "not a git checkout"}
        log = subprocess.run(["git", "log", "-1", "--format=%H %ct", "--", *files],
                             cwd=here, capture_output=True, text=True, timeout=30)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", *files],
                               cwd=here, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"known": False, "why": f"{type(exc).__name__}: {exc}"}
    if log.returncode or not log.stdout.strip():
        return {"known": False, "why": "no commit touches the fingerprinted files"}
    sha, ts = log.stdout.split()
    return {"known": True, "commit": sha[:12], "committed_at": _iso(float(ts)),
            "committed_ts": float(ts), "dirty": bool(dirty.stdout.strip())}


# ---------------------------------------------------------------------------
# SQLite search checkpoints
# ---------------------------------------------------------------------------

def _connect_ro(path: Path) -> tuple[sqlite3.Connection, str]:
    """Open for reading without writing anything a reader can avoid.

    `mode=ro` alone still CREATES `-wal`/`-shm` beside a WAL database that
    has none, and maintains read marks in `-shm`. When no process holds the
    database and its WAL is empty there is nothing a lock or the WAL could
    add, so it is opened `immutable` -- no locks, no side files. Otherwise
    `mode=ro`, exactly what any concurrent reader does.
    """
    wal = path.with_name(path.name + "-wal")
    empty_wal = not wal.exists() or wal.stat().st_size == 0
    held = holders(_db_files(path))
    if empty_wal and held == []:
        return sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True), "immutable"
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=30), "mode=ro"


def _db_files(path: Path) -> list[Path]:
    return [path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")]


def holders(paths: list[Path]) -> list[int] | None:
    """PIDs that hold any of `paths` open (Linux /proc), or None if unknown."""
    proc = Path("/proc")
    if not proc.is_dir():
        return None
    wanted = set()
    for p in paths:
        try:
            wanted.add(str(p.resolve()))
        except OSError:
            continue
    found = set()
    me = os.getpid()
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            fds = list((entry / "fd").iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if target in wanted:
                found.add(int(entry.name))
                break
    return sorted(found)


def inspect_sqlite(path: Path, birth: dict | None = None) -> dict[str, Any]:
    """Read-only inventory of one search-checkpoint database."""
    files = {p.name: p.stat().st_size for p in _db_files(path) if p.exists()}
    # The database file's mtime, and the WAL's only when it HOLDS frames: a
    # writer opening the database truncates an empty WAL, which moves its
    # mtime without writing a row (measured 2026-10-01: an empty WAL dated
    # today beside a database last written five days earlier).
    wal = _db_files(path)[1]
    stamps = [path.stat().st_mtime]
    if wal.exists() and wal.stat().st_size > 0:
        stamps.append(wal.stat().st_mtime)
    last_write = max(stamps)
    out: dict[str, Any] = {"path": str(path), "files_bytes": files,
                           "bytes": sum(files.values()), "last_write_at": _iso(last_write),
                           "attribution": ("unattributable: a key is sha256 of [detector "
                                           "fingerprint, library versions, identity]; the "
                                           "fingerprint is not stored")}
    try:
        db, out["opened"] = _connect_ro(path)
    except sqlite3.Error as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    try:
        page = db.execute("PRAGMA page_size").fetchone()[0]
        out["page_size"] = page
        out["pages"] = db.execute("PRAGMA page_count").fetchone()[0]
        out["free_pages"] = db.execute("PRAGMA freelist_count").fetchone()[0]
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ("completed", "progress"):
            if table not in tables:
                out[table] = None
                continue
            n, body = db.execute(
                f"SELECT count(*), coalesce(sum(length(CAST(body AS BLOB))), 0) FROM {table}"
            ).fetchone()
            out[table] = {"rows": n, "body_bytes": body}
    except sqlite3.Error as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        db.close()
    if birth and birth.get("known") and last_write:
        out["written_before_current_code"] = last_write < birth["committed_ts"]
        out["advisory"] = (
            f"last written {out['last_write_at']}, BEFORE the newest commit to the "
            f"fingerprinted files ({birth['commit']}, {birth['committed_at']}): no row can "
            "come from committed current code (uncommitted runs of that code are possible)"
            if out["written_before_current_code"] else
            f"last written {out['last_write_at']}, after the newest commit to the "
            f"fingerprinted files ({birth['committed_at']}): rows may be current")
    return out


class Refused(RuntimeError):
    """A prune that would not be safe, refused by name; nothing was changed."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


def prune_sqlite(path: Path, *, drop_unattributable: bool = False,
                 compact: bool = True) -> dict[str, Any]:
    """Delete progress rows (and, if asked, every completed row) and compact.

    Holds the database EXCLUSIVELY from the first check to the swap; refuses
    by name if anyone else has it open, if SQLite will not grant exclusivity,
    or if the filesystem lacks room for the compacted copy.
    """
    path = Path(path)
    held = holders(_db_files(path))
    if held is None:
        raise Refused("holders_unknown", "cannot list open files on this platform; "
                      "refusing to modify a database that may be in use")
    if held:
        raise Refused("in_use", f"open in process(es) {held}; stop them and retry")
    db = sqlite3.connect(str(path), timeout=0, isolation_level=None)
    tmp = None
    try:
        db.execute("PRAGMA busy_timeout=0")
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        try:
            mode = db.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
        except sqlite3.OperationalError as exc:
            raise Refused("not_exclusive", f"SQLite refused to leave WAL mode ({exc}): "
                          "another connection holds the database")
        if str(mode).lower() != "delete":
            raise Refused("not_exclusive", f"journal mode stayed {mode!r}")
        db.execute("BEGIN EXCLUSIVE")
        removed = {"progress_rows": db.execute("DELETE FROM progress").rowcount
                   if _has_table(db, "progress") else 0,
                   "completed_rows": 0}
        if drop_unattributable and _has_table(db, "completed"):
            removed["completed_rows"] = db.execute("DELETE FROM completed").rowcount
        db.execute("COMMIT")
        out = {"path": str(path), "removed": removed, "compacted": False}
        if not compact:
            return out
        page = db.execute("PRAGMA page_size").fetchone()[0]
        live = (db.execute("PRAGMA page_count").fetchone()[0]
                - db.execute("PRAGMA freelist_count").fetchone()[0]) * page
        free = shutil.disk_usage(path.parent).free
        if free < live * 1.05 + SPACE_MARGIN_BYTES:
            out["compaction_refused"] = ("insufficient_space: the compacted copy needs "
                                         f"~{live:,} bytes plus margin; {free:,} free")
            return out
        before = path.stat().st_size
        tmp = path.with_name(f".{path.name}.compact-{uuid.uuid4().hex[:12]}")
        db.execute("VACUUM INTO ?", (str(tmp),))
        check = sqlite3.connect(str(tmp))
        try:
            verdict = check.execute("PRAGMA quick_check").fetchone()[0]
        finally:
            check.close()
        if verdict != "ok":
            raise Refused("compaction_unverified", f"quick_check on the copy said {verdict!r}")
        # Still exclusive (we hold the lock on the old inode): nobody can have
        # opened it, so the stale shared-memory file is ours to remove.
        path.with_name(path.name + "-shm").unlink(missing_ok=True)
        os.replace(tmp, path)
        tmp = None
        out.update(compacted=True, bytes_before=before, bytes_after=path.stat().st_size)
        return out
    finally:
        db.close()
        if tmp is not None:
            Path(tmp).unlink(missing_ok=True)


def _has_table(db, name: str) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                      (name,)).fetchone() is not None


# ---------------------------------------------------------------------------
# Feature store, text regions, the rest
# ---------------------------------------------------------------------------

def _feature_entries(root: Path):
    if not root.is_dir():
        return
    for shard in sorted(root.iterdir()):
        if not shard.is_dir() or len(shard.name) != 2:
            continue
        for entry in shard.iterdir():
            if entry.is_dir() and not entry.is_symlink() and "." not in entry.name:
                yield entry


def inspect_features(root: Path, keep: list[str],
                     min_age_seconds: float = DEFAULT_FEATURE_MIN_AGE_SECONDS) -> dict[str, Any]:
    by_fp: dict[str, dict] = {}
    cutoff = time.time() - min_age_seconds
    for entry in _feature_entries(root):
        try:
            fp = json.loads((entry / "manifest.json").read_text())["version"]["detector"]
        except (OSError, ValueError, KeyError, TypeError):
            fp = None
        size, files, oldest, newest = _tree(entry)
        key = fp[:12] if fp else "unattributable"
        row = by_fp.setdefault(key, {"entries": 0, "bytes": 0, "oldest": None, "newest": None,
                                     "kept": fp is None or _keeps(fp, keep),
                                     "recent_entries": 0, "prunable_entries": 0,
                                     "prunable_bytes": 0})
        row["entries"] += 1
        row["bytes"] += size
        if not row["kept"]:
            if newest is not None and newest >= cutoff:
                row["recent_entries"] += 1
            else:
                row["prunable_entries"] += 1
                row["prunable_bytes"] += size
        row["oldest"] = min(filter(None, [row["oldest"], oldest]), default=None)
        row["newest"] = max(filter(None, [row["newest"], newest]), default=None)
    for row in by_fp.values():
        row["oldest"], row["newest"] = _iso(row["oldest"]), _iso(row["newest"])
    return {"path": str(root), "by_fingerprint": by_fp, "min_age_seconds": min_age_seconds,
            "prunable_entries": sum(r["prunable_entries"] for r in by_fp.values()),
            "prunable_bytes": sum(r["prunable_bytes"] for r in by_fp.values()),
            "kept_as_recent": sum(r["recent_entries"] for r in by_fp.values())}


def prune_features(root: Path, keep: list[str],
                   min_age_seconds: float = DEFAULT_FEATURE_MIN_AGE_SECONDS) -> dict[str, Any]:
    removed = {"entries": 0, "bytes": 0, "kept_as_recent": 0}
    cutoff = time.time() - min_age_seconds
    for entry in list(_feature_entries(root)):
        try:
            fp = json.loads((entry / "manifest.json").read_text())["version"]["detector"]
        except (OSError, ValueError, KeyError, TypeError):
            continue                      # unattributable: kept
        if _keeps(fp, keep):
            continue
        size, _, _, newest = _tree(entry)
        if newest is not None and newest >= cutoff:
            removed["kept_as_recent"] += 1
            continue
        # Rename first: a reader holding the entry's lock sees it vanish whole.
        doomed = entry.with_name(f".prune-{entry.name}-{uuid.uuid4().hex[:6]}")
        try:
            os.replace(entry, doomed)
        except OSError:
            continue
        shutil.rmtree(doomed, ignore_errors=True)
        removed["entries"] += 1
        removed["bytes"] += size
    return removed


def inspect_text_regions(root: Path) -> dict[str, Any]:
    by_engine: dict[str, dict] = {}
    if root.is_dir():
        for path in root.glob("*/*.json"):
            try:
                record = json.loads(path.read_text())
                engine = json.dumps(record.get("provenance"), sort_keys=True)
            except (OSError, ValueError):
                engine = "unreadable"
            import hashlib
            key = hashlib.sha256(engine.encode()).hexdigest()[:12] if engine != "unreadable" \
                else engine
            row = by_engine.setdefault(key, {"entries": 0, "bytes": 0, "newest": 0.0})
            info = path.stat()
            row["entries"] += 1
            row["bytes"] += info.st_size
            row["newest"] = max(row["newest"], info.st_mtime)
    for row in by_engine.values():
        row["newest"] = _iso(row["newest"])
    return {"path": str(root), "by_engine_signature": by_engine,
            "policy": "keyed by the text engine, not the detector: reported, never pruned here"}


def inspect_frozen(root: Path) -> dict[str, Any]:
    snaps = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            try:
                meta = json.loads((d / "FROZEN.json").read_text())
            except (OSError, ValueError):
                meta = {}
            size, files, _, newest = _tree(d)
            snaps.append({"name": d.name, "bytes": size, "files": files,
                          "detector_fingerprint": (meta.get("detector_fingerprint") or "")[:12] or None,
                          "created_at": meta.get("created_at"), "newest": _iso(newest)})
    return {"path": str(root), "snapshots": snaps,
            "policy": "reported only; `frozen_code.evict` knows which snapshots are in use"}


# ---------------------------------------------------------------------------
# The verb
# ---------------------------------------------------------------------------

def inventory(keep: list[str] | None = None,
              feature_min_age_seconds: float = DEFAULT_FEATURE_MIN_AGE_SECONDS) -> dict[str, Any]:
    """Everything, read-only: sizes, entries, attribution, what a prune frees."""
    keep = normalise_keep(keep)
    roots = cache_roots()
    birth = fingerprint_birth()
    out: dict[str, Any] = {"at": _iso(time.time()), "keep": keep,
                           "current_fingerprint": keep[0][:12],
                           "fingerprint_birth": {k: v for k, v in birth.items()
                                                 if k != "committed_ts"},
                           "stores": {}}
    for name, root in roots.items():
        path = root["path"]
        store: dict[str, Any] = {"path": str(path), "exists": path.exists(),
                                 "resolved_path": str(path.resolve()) if path.exists() else None,
                                 "relocate_with": root["relocate"]}
        try:
            store["filesystem_free_bytes"] = shutil.disk_usage(path if path.exists()
                                                               else path.parent).free
        except OSError:
            store["filesystem_free_bytes"] = None
        if path.exists():
            if name == "image_search":
                store["databases"] = [inspect_sqlite(db, birth)
                                      for db in sorted(path.glob("*.sqlite"))]
                store["bytes"] = sum(d["bytes"] for d in store["databases"])
            elif name == "pair_features":
                store.update(inspect_features(path, keep, feature_min_age_seconds))
                store["bytes"] = sum(r["bytes"] for r in store["by_fingerprint"].values())
            elif name == "text_regions":
                store.update(inspect_text_regions(path))
                store["bytes"] = sum(r["bytes"] for r in store["by_engine_signature"].values())
            elif name == "frozen_code":
                store.update(inspect_frozen(path))
                store["bytes"] = sum(s["bytes"] for s in store["snapshots"])
            else:
                size, files, _, newest = _tree(path)
                store.update(bytes=size, files=files, newest=_iso(newest),
                             policy="reported only (owned by the compute layer)")
        out["stores"][name] = store
    out["would_free"] = would_free(out)
    return out


def would_free(inv: dict[str, Any]) -> dict[str, Any]:
    """Bytes each prune would release, by policy, from an inventory."""
    search = inv["stores"].get("image_search") or {}
    progress = unattributable = 0
    for db in search.get("databases") or []:
        progress += (db.get("progress") or {}).get("body_bytes", 0)
        unattributable += (db.get("completed") or {}).get("body_bytes", 0)
    features = (inv["stores"].get("pair_features") or {}).get("prunable_bytes", 0)
    return {"default": {"progress_rows_bytes": progress, "pair_features_bytes": features,
                        "total_bytes": progress + features},
            "with_drop_unattributable": {"completed_rows_bytes": unattributable,
                                         "total_bytes": progress + features + unattributable},
            "note": "row bytes are payload; compaction returns them to the filesystem"}


def prune(keep: list[str] | None = None, *, drop_unattributable: bool = False,
          compact: bool = True,
          feature_min_age_seconds: float = DEFAULT_FEATURE_MIN_AGE_SECONDS) -> dict[str, Any]:
    """Apply the policy. Each store is independent; a refusal is recorded by
    name and the next store is still pruned."""
    keep = normalise_keep(keep)
    roots = cache_roots()
    out: dict[str, Any] = {"keep": keep, "image_search": [], "pair_features": None}
    search = roots["image_search"]["path"]
    for db in sorted(search.glob("*.sqlite")) if search.is_dir() else []:
        try:
            out["image_search"].append(prune_sqlite(db, drop_unattributable=drop_unattributable,
                                                    compact=compact))
        except Refused as exc:
            out["image_search"].append({"path": str(db), "refused": exc.reason,
                                        "detail": exc.detail})
    features = roots["pair_features"]["path"]
    if features.is_dir():
        out["pair_features"] = prune_features(features, keep, feature_min_age_seconds)
    return out


def _gb(n) -> str:
    return "?" if n is None else f"{n / 1e9:.2f} GB"


def render(inv: dict[str, Any]) -> str:
    lines = [f"image caches, current detector fingerprint {inv['current_fingerprint']}; "
             f"keep-list {', '.join(k[:12] for k in inv['keep'])}"]
    for name, s in inv["stores"].items():
        head = f"  {name:16s} {_gb(s.get('bytes')) if s['exists'] else 'absent':>10s}  {s['path']}"
        if s.get("resolved_path") and s["resolved_path"] != s["path"]:
            head += f" -> {s['resolved_path']}"
        lines.append(head)
        for db in s.get("databases") or []:
            c, p = db.get("completed") or {}, db.get("progress") or {}
            lines.append(f"      {Path(db['path']).name}: {_gb(db['bytes'])}; completed "
                         f"{c.get('rows')} rows ({_gb(c.get('body_bytes'))}, unattributable); "
                         f"progress {p.get('rows')} rows ({_gb(p.get('body_bytes'))})")
            if db.get("advisory"):
                lines.append(f"        {db['advisory']}")
            if db.get("error"):
                lines.append(f"        ERROR {db['error']}")
        for fp, row in (s.get("by_fingerprint") or {}).items():
            state = "kept" if row["kept"] else (
                f"PRUNABLE {row['prunable_entries']}"
                + (f", {row['recent_entries']} kept as recent" if row["recent_entries"] else ""))
            lines.append(f"      fingerprint {fp}: {row['entries']} entries, {_gb(row['bytes'])}, "
                         f"newest {row['newest']} -- {state}")
        for key, row in (s.get("by_engine_signature") or {}).items():
            lines.append(f"      engine {key}: {row['entries']} masks, {_gb(row['bytes'])}, "
                         f"newest {row['newest']}")
        for snap in s.get("snapshots") or []:
            lines.append(f"      snapshot {snap['name']}: {_gb(snap['bytes'])}, detector "
                         f"{snap['detector_fingerprint']}, newest {snap['newest']}")
        if s["exists"]:
            lines.append(f"      relocate with {s['relocate_with']}; "
                         f"filesystem free {_gb(s.get('filesystem_free_bytes'))}")
    w = inv["would_free"]
    lines.append(f"would free by default: {_gb(w['default']['total_bytes'])} "
                 f"(progress rows {_gb(w['default']['progress_rows_bytes'])}, pair features "
                 f"{_gb(w['default']['pair_features_bytes'])}); with --drop-unattributable: "
                 f"{_gb(w['with_drop_unattributable']['total_bytes'])}")
    return "\n".join(lines)


if __name__ == "__main__":     # pragma: no cover -- the CLI verb is the entry point
    print(render(inventory(sys.argv[1:])))
