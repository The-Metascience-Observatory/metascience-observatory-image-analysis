"""Long image verbs execute a FROZEN copy of this package, never the live tree.

THE INCIDENT. 2026-09-30, the Yadong Huang author run launched on the gated
detector fingerprint be44f340f96f. Five minutes later another session edited
`panels.py`, `image_analysis.py` and `channel_overlay.py` in the shared
checkout. The sweep computes the fingerprint ONCE in the parent and stamps
every paper with it, while each per-paper child imports the detector from disk
when it starts -- so 19 papers ran ungated code under the gated stamp. It was
caught only by comparing file mtimes with the launch time. The workaround was
a hand-made `git archive` plus PYTHONPATH, which nothing enforced and nothing
recorded.

WHAT THIS DOES. `ensure_frozen` copies the importable package (whatever
`__file__` says is running, uncommitted hunks included -- that is the state a
gate measures) into `<root>/<tree_sha12>/metascience_observatory_image_analysis/`,
proves in a subprocess that the copy imports from where it should and computes
the same detector fingerprint as the tree it was taken from, then `execve`s the
SAME command with the copy first on PYTHONPATH. Every child the run starts --
per-paper image children, comparison workers, a compute broker it launches --
inherits that PYTHONPATH, which outranks the editable install's `.pth`. A peer's
edit to the checkout can no longer reach a running sweep.

WHAT IT DOES NOT FREEZE. The host package (`forensic_metascience_ai_toolkit`) and third-party
libraries still load from their installed locations. One toolkit file does
decide an answer: `retain.HOST_FINGERPRINT_FILES` (the OCR seam,
`extraction/ocr.py`) is part of the detector fingerprint but is NOT frozen, so
an edit to it in the toolkit checkout during a run is caught by
`track_launcher` as a code change, not prevented.

THE IDENTITY IS READ. `current()` is written into `sweep.json` and the
`complete` coverage report, so a run states which tree produced it -- or that it
was not frozen and why (`opted_out`, or `not_frozen` for a library call that no
freezing verb wrapped). Opting out (`--no-freeze` / `METASCIENCE_FREEZE=0`) is
LOUD and recorded, never silent.

This module is packaging, deliberately outside `retain.FINGERPRINT_FILES`:
where the code runs from does not change what it answers.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

PACKAGE = "metascience_observatory_image_analysis"
#: Snapshot root override; otherwise the platform cache directory.
ENV_ROOT = "METASCIENCE_FROZEN_CODE_DIR"
#: Set to the snapshot directory in a process re-executed from it.
ENV_ACTIVE = "METASCIENCE_FROZEN_CODE"
#: `0` opts out (loudly). Anything else, or unset, freezes.
ENV_OPT = "METASCIENCE_FREEZE"
#: The tree sha a process was re-executed into. A process that carries it but
#: is NOT running from the snapshot means the re-exec did not take (an
#: interpreter flag ignoring PYTHONPATH); exec'ing again would loop forever.
ENV_EXEC_GUARD = "METASCIENCE_FROZEN_CODE_EXEC"
META = "FROZEN.json"
LAST_USED = ".last_used"
#: Snapshots kept beyond the one in use; older ones are evicted only when no
#: live process of this user references them and they are older than a day.
KEEP = 20
MIN_EVICT_AGE_S = 24 * 3600
_EXCLUDED_DIRS = {"__pycache__"}
_EXCLUDED_SUFFIXES = (".pyc", ".pyo")


class FrozenCodeError(RuntimeError):
    """A freeze was required and could not be established. Never a fallback
    to the live tree: a run that cannot freeze refuses, by name."""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def package_dir() -> Path:
    """The package directory this process is importing from."""
    return Path(__file__).resolve().parents[1]


def root_dir() -> Path:
    """`$METASCIENCE_FROZEN_CODE_DIR`, else the platform cache directory."""
    if os.environ.get(ENV_ROOT):
        return Path(os.environ[ENV_ROOT]).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "metascience" / "frozen_code"


def _files(pkg: Path) -> list[str]:
    out = []
    for path in pkg.rglob("*"):
        rel = path.relative_to(pkg)
        if any(part in _EXCLUDED_DIRS for part in rel.parts):
            continue
        if path.is_file() and not path.name.endswith(_EXCLUDED_SUFFIXES):
            out.append(rel.as_posix())
    return sorted(out)


def _read_tree(pkg: Path) -> tuple[str, dict[str, bytes]]:
    """(tree sha256, {relative path: bytes}). The bytes hashed are the bytes
    copied, so a file edited between hashing and copying cannot slip in."""
    blobs = {rel: (pkg / rel).read_bytes() for rel in _files(pkg)}
    h = hashlib.sha256()
    for rel in sorted(blobs):
        h.update(rel.encode())
        h.update(b"\0")
        h.update(hashlib.sha256(blobs[rel]).hexdigest().encode())
        h.update(b"\n")
    return h.hexdigest(), blobs


def tree_sha256(pkg: Path | None = None) -> str:
    """sha256 over sorted (relative path, file sha256) of a package tree."""
    return _read_tree(Path(pkg or package_dir()))[0]


def _git(source: Path) -> dict[str, Any]:
    """{git_sha, git_dirty} for the checkout the snapshot was taken from.
    `git_dirty` is set to "unknown" BEFORE either probe and the probes are
    independent (LESSONS.md section 7): a failed sha probe must not take the
    dirty flag with it."""
    out: dict[str, Any] = {"git_sha": None, "git_dirty": "unknown"}
    try:
        sha = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=15)
        if sha.returncode == 0 and sha.stdout.strip():
            out["git_sha"] = sha.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        # Scoped to the frozen package: dirt elsewhere in the repository is
        # not part of what this snapshot runs.
        st = subprocess.run(["git", "-C", str(source), "status", "--porcelain", "--", "."],
                            capture_output=True, text=True, timeout=30)
        if st.returncode == 0:
            out["git_dirty"] = bool(st.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def fingerprint_files(pkg: Path | None = None, retain_source: bytes | None = None) -> tuple[str, ...]:
    """`retain.FINGERPRINT_FILES`, read from `retain.py`'s SOURCE without
    importing it. `retain` imports `image_track`, and a check whose purpose
    is to fingerprint the detector before the detector is imported cannot
    import the detector to find out what to fingerprint."""
    import ast
    src = retain_source if retain_source is not None else \
        (Path(pkg or package_dir()) / "image_forensics" / "retain.py").read_bytes()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "FINGERPRINT_FILES" for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    raise FrozenCodeError("retain.py defines no literal FINGERPRINT_FILES")


def disk_fingerprint(pkg: Path | None = None, blobs: dict[str, bytes] | None = None) -> str:
    """`retain.fresh_detector_fingerprint()` computed from files (or from the
    captured `blobs` of a tree) without importing the detector. Pinned equal
    to the real one by test."""
    pkg = Path(pkg or package_dir())

    def read(rel: str) -> bytes:
        rel = os.path.normpath("image_forensics/" + rel).replace(os.sep, "/")
        return blobs[rel] if blobs is not None else (pkg / rel).read_bytes()

    retain_src = read("retain.py")
    host_files = host_fingerprint_files(retain_src)
    h = hashlib.sha256()
    for name in fingerprint_files(pkg, retain_src):
        h.update(name.encode())
        if name in host_files:
            # Lives in the toolkit (`retain.HOST_FINGERPRINT_FILES`): read live,
            # as the frozen child reads it.
            import importlib.util
            spec = importlib.util.find_spec("forensic_metascience_ai_toolkit")
            host = Path(list(spec.submodule_search_locations)[0])
            h.update((host / host_files[name]).read_bytes())
        else:
            h.update(read(name))
    return h.hexdigest()


def host_fingerprint_files(retain_source: bytes) -> dict[str, str]:
    """`retain.HOST_FINGERPRINT_FILES`, read from source like `fingerprint_files`."""
    import ast
    for node in ast.parse(retain_source).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "HOST_FINGERPRINT_FILES" for t in node.targets):
            return dict(ast.literal_eval(node.value))
    return {}


_VERIFY = (
    "import json, {pkg} as p\n"
    "from {pkg}.image_forensics.retain import fresh_detector_fingerprint as f\n"
    "print(json.dumps({{'file': p.__file__, 'fingerprint': f()}}))\n"
)


def verify(dest: Path, expected_fingerprint: str, *, python: str | None = None) -> dict:
    """Import the snapshot in a FRESH interpreter and compare fingerprints.

    Raises `FrozenCodeError` if the snapshot does not import from `dest` (an
    install hook outranking PYTHONPATH would make the freeze a fiction) or if
    its detector fingerprint differs from the tree it was taken from."""
    dest = Path(dest)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(dest)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])}
    try:
        proc = subprocess.run([python or sys.executable, "-c", _VERIFY.format(pkg=PACKAGE)],
                              capture_output=True, text=True, timeout=300, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        raise FrozenCodeError(f"frozen-code verification could not run: {exc}") from exc
    if proc.returncode != 0:
        raise FrozenCodeError("frozen-code verification failed to import the snapshot: "
                              + proc.stderr[-1500:])
    try:
        got = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise FrozenCodeError(f"frozen-code verification printed no result: {proc.stdout[-400:]}") from exc
    if not Path(got["file"]).resolve().is_relative_to(dest.resolve()):
        raise FrozenCodeError(
            f"the snapshot did not shadow the installed package: a fresh interpreter "
            f"imported {got['file']}, not a file under {dest}")
    if got["fingerprint"] != expected_fingerprint:
        raise FrozenCodeError(
            f"snapshot fingerprint {got['fingerprint'][:12]} differs from the source "
            f"tree's {expected_fingerprint[:12]}: the tree changed while it was being "
            "copied. Nothing was run; launch again.")
    return got


def _write_tree(dest: Path, blobs: dict[str, bytes]) -> None:
    for rel, data in blobs.items():
        path = dest / PACKAGE / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        # Read-only files: an edit to a snapshot is a mistake, not a workflow.
        # Directories stay writable so Python can cache bytecode and eviction
        # can remove the tree.
        path.chmod(0o444)


def _touch(dest: Path) -> None:
    try:
        (dest / LAST_USED).write_text(_now())
    except OSError:
        pass


def _read_meta(dest: Path) -> dict | None:
    try:
        return json.loads((dest / META).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def snapshot(source: Path | None = None, root: Path | None = None, *,
             check: bool = True, python: str | None = None) -> dict[str, Any]:
    """Freeze `source` (default: the package now running) under `root`.

    Reuses an identical existing snapshot after re-hashing it. The new copy is
    written to a private temporary directory and renamed into place, so a
    reader never sees half a tree. Returns the snapshot's identity."""
    source = Path(source or package_dir()).resolve()
    root = Path(root or root_dir())
    root.mkdir(parents=True, exist_ok=True)
    tree, blobs = _read_tree(source)
    # The fingerprint of the bytes captured, and of the source tree as it is
    # NOW. They differ only if a fingerprinted file changed during the copy.
    fingerprint = disk_fingerprint(source, blobs)
    if check and disk_fingerprint(source) != fingerprint:
        raise FrozenCodeError(
            "a fingerprinted file changed while the package was being copied; "
            "nothing was run. Launch again once the tree is quiet.")
    dest = root / tree[:12]
    meta = _read_meta(dest)
    if meta is None or meta.get("tree_sha256") != tree or tree_sha256(dest / PACKAGE) != tree:
        if dest.exists():
            # An incomplete or altered snapshot under this name is not reused.
            stale = root / f".stale-{tree[:12]}-{secrets.token_hex(4)}"
            os.replace(dest, stale)
            shutil.rmtree(stale, ignore_errors=True)
        tmp = root / f".tmp-{tree[:12]}-{os.getpid()}-{secrets.token_hex(4)}"
        try:
            _write_tree(tmp, blobs)
            meta = {"tree_sha256": tree, "detector_fingerprint": fingerprint,
                    "created_at": _now(), "source": str(source),
                    "n_files": len(blobs), **_git(source)}
            (tmp / META).write_text(json.dumps(meta, indent=1), encoding="utf-8")
            try:
                os.rename(tmp, dest)
            except OSError:
                # A concurrent launch won the rename with the same tree.
                if tree_sha256(dest / PACKAGE) != tree:
                    raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        meta = _read_meta(dest) or meta
    if check:
        verify(dest, fingerprint, python=python)
    _touch(dest)
    return {"frozen": True, "state": "frozen", "path": str(dest),
            "tree_sha256": tree, "detector_fingerprint": meta.get("detector_fingerprint") or fingerprint,
            "git_sha": meta.get("git_sha"), "git_dirty": meta.get("git_dirty", "unknown"),
            "created_at": meta.get("created_at"), "source": meta.get("source", str(source))}


def _referenced_snapshots(root: Path) -> set[str] | None:
    """Snapshot names in use, or None when that cannot be established (then
    nothing is evicted). Two sources: the lease a process running from a
    snapshot writes into it (`users/<pid>`, checked for liveness), and a scan
    of this user's live processes for the root in their environment, command
    line or working directory. A process whose details the OS will not show
    us (setuid helpers, `systemd --user`) is skipped and counted; it cannot
    have been started from a snapshot by this package."""
    try:
        import psutil
    except ImportError:
        return None
    used: set[str] = set()
    for lease in root.glob("*/users/*"):
        try:
            pid, created = lease.name.split("-", 1)
            if psutil.pid_exists(int(pid)) and \
                    abs(psutil.Process(int(pid)).create_time() - float(created)) < 1:
                used.add(lease.parent.parent.name)
        except (ValueError, psutil.Error):
            continue
    uid = os.getuid() if hasattr(os, "getuid") else None
    markers = {str(root), str(root.resolve())}
    for proc in psutil.process_iter():
        try:
            if uid is not None and proc.uids().real != uid:
                continue
            haystack = " ".join([*proc.environ().values(), *proc.cmdline(), proc.cwd()])
        except psutil.Error:
            continue
        for marker in markers:
            start = 0
            while (i := haystack.find(marker, start)) >= 0:
                tail = haystack[i + len(marker):].lstrip("/\\")
                used.add(tail[:12])
                start = i + len(marker)
    return used


def _lease(dest: Path) -> None:
    """Mark `dest` as used by this process for as long as it lives."""
    try:
        import psutil
        users = dest / "users"
        users.mkdir(exist_ok=True)
        (users / f"{os.getpid()}-{psutil.Process().create_time()}").write_text(_now())
    except Exception as exc:  # noqa: BLE001 -- the process scan still protects it
        _say(f"frozen code: lease for {dest.name} not written ({type(exc).__name__}: {exc}); "
             "eviction falls back to the process scan")


def evict(root: Path | None = None, *, keep: int = KEEP, current: str | None = None,
          min_age_s: float = MIN_EVICT_AGE_S) -> dict[str, Any]:
    """Remove the oldest snapshots beyond `keep`. Conservative: the current
    snapshot, anything a live process references, anything used in the last
    `min_age_s`, and everything when references cannot be read, are kept."""
    root = Path(root or root_dir())
    snaps = []
    for d in root.iterdir() if root.is_dir() else ():
        if d.is_dir() and len(d.name) == 12 and (d / META).is_file():
            try:
                used = (d / LAST_USED).stat().st_mtime if (d / LAST_USED).exists() \
                    else (d / META).stat().st_mtime
            except OSError:
                continue
            snaps.append((used, d))
    snaps.sort(reverse=True)
    candidates = [(t, d) for t, d in snaps[keep:] if d.name != current
                  and time.time() - t >= min_age_s]
    if not candidates:
        return {"evicted": [], "kept": len(snaps)}
    referenced = _referenced_snapshots(root)
    if referenced is None:
        return {"evicted": [], "kept": len(snaps),
                "skipped": "live-process references could not be read; nothing evicted"}
    evicted = []
    for _t, d in candidates:
        if d.name in referenced:
            continue
        doomed = root / f".evict-{d.name}-{secrets.token_hex(4)}"
        try:
            os.replace(d, doomed)
        except OSError:
            continue
        shutil.rmtree(doomed, ignore_errors=True)
        evicted.append(d.name)
    return {"evicted": evicted, "kept": len(snaps) - len(evicted)}


def _running_from(dest: str | None) -> bool:
    if not dest:
        return False
    try:
        return package_dir().is_relative_to(Path(dest).resolve())
    except OSError:
        return False


def current() -> dict[str, Any]:
    """What this process is running, for the run record. Never raises."""
    active = os.environ.get(ENV_ACTIVE)
    if _running_from(active):
        meta = _read_meta(Path(active)) or {}
        return {"frozen": True, "state": "frozen", "path": str(Path(active)),
                "tree_sha256": meta.get("tree_sha256"),
                "detector_fingerprint": meta.get("detector_fingerprint"),
                "git_sha": meta.get("git_sha"), "git_dirty": meta.get("git_dirty", "unknown"),
                "created_at": meta.get("created_at"), "source": meta.get("source")}
    if os.environ.get(ENV_OPT) == "0":
        return {"frozen": False, "state": "opted_out", "path": str(package_dir()),
                "reason": f"{ENV_OPT}=0 or --no-freeze: the live tree was run, so a "
                          "concurrent edit to it could reach this run's children"}
    return {"frozen": False, "state": "not_frozen", "path": str(package_dir()),
            "reason": "this process was not started through a freezing verb "
                      "(library call or test); its children import the live tree"}


def _say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def ensure_frozen(verb: str, *, opt_out: bool = False,
                  exec_fn: Callable[[str, list[str], dict], Any] = os.execve,
                  root: Path | None = None) -> dict[str, Any]:
    """Return this process's frozen identity, re-executing it from a snapshot
    first if it is not running from one.

    Call at the top of a long-running verb, before any work: `execve` replaces
    the process, so everything after the call runs from the snapshot."""
    if opt_out:
        os.environ[ENV_OPT] = "0"
    if os.environ.get(ENV_OPT) == "0":
        _say(f"*** {verb}: FROZEN-CODE EXECUTION DISABLED ({ENV_OPT}=0 / --no-freeze). "
             "This run imports the LIVE tree at "
             f"{package_dir()}; an edit made there while it runs reaches its "
             "children under this run's stamp. Recorded as frozen_code.state=opted_out. ***")
        return current()
    active = os.environ.get(ENV_ACTIVE)
    if _running_from(active):
        ident = current()
        _lease(Path(active))
        if ident["tree_sha256"] and tree_sha256(Path(active) / PACKAGE) != ident["tree_sha256"]:
            raise FrozenCodeError(f"the frozen snapshot at {active} was modified after it "
                                  "was created; refusing to run from it")
        return ident
    if os.environ.get(ENV_EXEC_GUARD):
        raise FrozenCodeError(
            f"{verb} was re-executed from snapshot {os.environ[ENV_EXEC_GUARD][:12]} but "
            f"still imports {package_dir()}: something outranks PYTHONPATH (an "
            "interpreter flag such as -E/-I, or an import hook). Fix the launch, or "
            "pass --no-freeze to run the live tree on the record.")
    if sys.flags.ignore_environment or getattr(sys.flags, "isolated", 0):
        raise FrozenCodeError(
            f"{verb}: the interpreter ignores PYTHONPATH (-E/-I), so a frozen re-exec "
            "cannot take effect. Launch without those flags, or pass --no-freeze.")
    if exec_fn is os.execve and os.environ.get("PYTEST_CURRENT_TEST"):
        raise FrozenCodeError(f"{verb}: refusing to re-execute a test process; set "
                              f"{ENV_OPT}=0 in the test or inject exec_fn")
    argv = list(getattr(sys, "orig_argv", None) or [])
    if not argv:
        raise FrozenCodeError(f"{verb}: sys.orig_argv is unavailable, so the command "
                              "cannot be re-executed; pass --no-freeze to run unfrozen")
    ident = snapshot(root=root)
    try:
        ident["eviction"] = evict(Path(ident["path"]).parent, current=Path(ident["path"]).name)
    except OSError as exc:
        ident["eviction"] = {"evicted": [], "skipped": f"{type(exc).__name__}: {exc}"}
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [ident["path"]] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    env[ENV_ACTIVE] = ident["path"]
    env[ENV_EXEC_GUARD] = ident["tree_sha256"]
    _say(f"{verb}: running from frozen code {ident['path']} (tree "
         f"{ident['tree_sha256'][:12]}, detector {str(ident['detector_fingerprint'])[:12]}, "
         f"git {str(ident.get('git_sha'))[:12]} dirty={ident.get('git_dirty')})")
    sys.stdout.flush()
    sys.stderr.flush()
    exec_fn(sys.executable, argv, env)
    return ident  # only reached with an injected exec_fn
