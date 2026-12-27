"""Shared implementation extracted for independent image analysis."""
from __future__ import annotations


from .atomicio import file_lock



import json


import os


import shutil


from pathlib import Path


# CONTEXT and env are the toolkit's: one task-local context for every producer.
from forensic_metascience_ai_toolkit.history_runtime import CONTEXT, env  # noqa: F401

from .analysis_runs import (
    Archive,
    capture_images,
    digest,
    now,
    project_root,
    provenance,
    read,
    workspace,
)




def begin_screening_attempt(root, item, policy, routing):
    archive = Archive(root)
    context = CONTEXT.get()
    execution_id = context.get("execution_id")
    own_execution = not execution_id
    if own_execution:
        execution_id = archive.execution(
            "image_forensics",
            name="AI screening revision",
            components=["image_forensics"],
            configuration={"policy": policy, "routing": routing},
        )["id"]
    paper = item["paper"]["dir"] if item["kind"] == "within" else None
    previous = [
        r
        for r in read(archive.base / "index.json", {"runs": {}})["runs"].values()
        if r["component"] == "image_forensics" and r.get("paper") == paper
    ]
    previous.sort(key=lambda r: (r.get("completed_at") or r.get("started_at") or "", r["id"]))
    run = archive.start(
        execution_id,
        "image_forensics",
        paper,
        parent_run_id=context.get("run_id"),
        revision_of=previous[-1]["id"] if previous else None,
        provenance=provenance("image_forensics", screening_policy=policy, routing=routing),
    )
    if paper is None:
        run["scope_key"] = "cross"
    try:
        frozen, artifacts = archive.freeze_items(run, [item], verified=True)
    except BaseException as exc:
        archive.seal(run, status="failed", detail=str(exc), completed_at=now())
        if own_execution:
            archive.finish_execution(execution_id, "failed")
        raise
    return archive, run, frozen, artifacts, own_execution


def finish_screening_attempt(
    attempt, *, committed=False, status="failed", detail="", judgments=None
):
    archive, run, frozen, artifacts, own_execution = attempt
    if (archive.base / "runs" / f"{run['id']}.json").exists():
        return
    run["screening_attempts"] = judgments or []
    if committed and run.get("paper"):
        saved = capture_images(archive.root / run["paper"], archive=archive, run=run, verified=True)
    elif committed:
        from .image_review import _cross_items
        from .discovery import iter_paper_dirs
        from .image_forensics.screening import read_ledger, input_stamp

        items = _cross_items(iter_paper_dirs(archive.root), False, {}, [], archive.root)
        ledger = read_ledger(archive.root)
        for candidate in items:
            record = ledger.get("items", {}).get(candidate["id"])
            if record and record.get("inputs_stamp") == input_stamp(archive.root, candidate):
                candidate["screening"] = record
        frozen, artifacts = archive.freeze_items(run, items, verified=True)
        saved = archive.seal(run, frozen, artifacts=artifacts, completed_at=now())
    else:
        saved = archive.seal(
            run, frozen, artifacts=artifacts, status=status, detail=detail, completed_at=now()
        )
    if own_execution:
        archive.finish_execution(run["execution_id"], saved["status"])




def preserve_image(paper, event="saved", **extra):
    """Capture an on-disk image answer before a compatibility writer replaces it."""
    paper = Path(paper).resolve()
    result = read(paper / "image_duplication_findings.json")
    if result is None:
        return None
    archive = Archive(project_root(paper))
    rel = paper.relative_to(archive.root).as_posix()
    ledger = read(archive.root / ".image_track/ai_screening.json", {"items": {}})
    screens = {k: v for k, v in ledger.get("items", {}).items() if k.startswith(f"within:{rel}:")}
    key = digest([rel, result, screens])[:24]
    rid = "saved_" + key
    if (archive.base / "runs" / f"{rid}.json").exists():
        return archive.run(rid)
    sw = result.get("sweep") or {}
    version = sw.get("detector", {}).get("release")
    previous_uid = result.get("history_run_id")
    if not version and previous_uid and (archive.base / "runs" / f"{previous_uid}.json").exists():
        version = archive.run(previous_uid)["provenance"].get("version")
    context = CONTEXT.get()
    joined = context.get("execution_id") and event == "AI screening revision"
    e = (
        read(archive.base / "executions" / f"{context['execution_id']}.json")
        if joined
        else archive.execution(
            "image_forensics",
            name=event,
            components=["image_forensics"],
            provenance={"version": version, **extra},
        )
    )
    prior = [
        r
        for r in read(archive.base / "index.json", {"runs": {}})["runs"].values()
        if r["component"] == "image_forensics" and r.get("paper") == rel
    ]
    prior.sort(key=lambda r: r.get("completed_at") or r.get("started_at") or "")
    run = archive.start(
        e["id"],
        "image_forensics",
        rel,
        run_id=rid,
        parent_run_id=context.get("run_id") if joined else None,
        revision_of=prior[-1]["id"] if prior else None,
        provenance={"version": version, "detector": sw.get("detector"), **extra},
    )
    saved = capture_images(paper, archive=archive, run=run)
    if not joined:
        archive.finish_execution(e["id"], "completed")
    return saved


#: The image child's phase protocol with its parent (`runtime._run_forensic_track`).
#: The parent sets these; a child run without them (a library call) skips it.
PHASE_ENV = "METASCIENCE_IMAGE_PHASE_FILE"
COMPLETE_ENV = "METASCIENCE_IMAGE_DETECTION_COMPLETE"
REASON_ENV = "METASCIENCE_IMAGE_TERMINATE_REASON"


class TrackTerminated(BaseException):
    """The parent asked this child to stop (SIGTERM). A BaseException, like
    KeyboardInterrupt, so a broad `except Exception` inside the detector cannot
    swallow it and keep running; the workspace's failure path seals the run."""


def _announce(phase, **facts):
    """Tell the parent which deadline applies now. Never fails the run."""
    path = os.environ.get(PHASE_ENV)
    if not path:
        return
    from .atomicio import atomic_write_text
    try:
        atomic_write_text(Path(path), json.dumps(
            {"phase": phase, "at": now(), "pid": os.getpid(), **facts}, default=str))
    except OSError:
        pass


def _terminate_reason():
    path = os.environ.get(REASON_ENV)
    if path:
        try:
            return Path(path).read_text().strip() or None
        except OSError:
            return None
    return None


class _TerminateAsException:
    """SIGTERM raises TrackTerminated in the main thread, once.

    The parent's timeout used to SIGKILL the child outright, which skipped
    the workspace's failure seal: 41 embargoed-corpus and 186 Masliah runs were left
    `pending/` forever, with 29 GB and 19 GB of workspaces nobody reclaimed.
    Now the parent sends SIGTERM, waits a grace period, and only then kills.
    """

    def __enter__(self):
        import signal
        import threading
        self.previous = None
        if threading.current_thread() is not threading.main_thread():
            return self

        def handler(signum, frame):
            # Once: a second SIGTERM must not interrupt the seal itself.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            raise TrackTerminated(f"{_terminate_reason() or 'terminated'}: "
                                  "stopped by the parent (SIGTERM)")

        try:
            self.previous = signal.signal(signal.SIGTERM, handler)
        except (ValueError, OSError):
            self.previous = None
        return self

    def __exit__(self, *exc):
        import signal
        if self.previous is not None:
            try:
                signal.signal(signal.SIGTERM, self.previous)
            except (ValueError, OSError):
                pass
        return False


def _run_facts(archive, run, target, paper, own_execution):
    return {"run_id": run["id"], "archive_root": str(archive.root),
            "workspace": str(target), "paper": str(paper),
            "execution_id": run["execution_id"], "own_execution": own_execution}


#: What ONE image-track run owns inside the directories it publishes.
#: Publication replaces exactly this, and carries everything else over: a
#: separate verb writes `panels/panel_identity.json` and
#: `panels/figure_sources.json`, the cross-paper sweep writes
#: `panels/review/cross_paper_matches.json`, and explicit video renders
#: write `panels/review/<paper>_group*` files. Unknown files are kept.
_OWNED_PANEL_NAMES = frozenset({"panel_index.json", "panels.json", "image_track_status.json",
                                "analysis_progress.json"})
_OWNED_PANEL_DIRS = frozenset({"figmap", "inventory", "text_regions", "pmc", "publisher"})
_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".npy"})


def owned_by_track(tree, rel):
    """Is `rel` (relative to `tree` = 'panels' | 'figures') a track output?"""
    import fnmatch
    from pathlib import PurePosixPath
    parts = PurePosixPath(rel).parts
    if not parts:
        return False
    name = parts[-1]
    if tree == "figures":
        return len(parts) == 1 and (name == "figures.json"
                                    or PurePosixPath(name).suffix.lower() in _IMAGE_SUFFIXES)
    if tree != "panels":
        return False
    if len(parts) == 1:
        return name in _OWNED_PANEL_NAMES or PurePosixPath(name).suffix.lower() in _IMAGE_SUFFIXES
    if parts[0] in _OWNED_PANEL_DIRS:
        return True
    if parts[0] == "review" and len(parts) == 2:
        return name == "review_manifest.json" or fnmatch.fnmatch(name, "group[0-9]*_*")
    return False


def _exchange(a, b):
    """Atomically swap two paths (Linux renameat2 RENAME_EXCHANGE); False if
    the platform or filesystem cannot, so the caller falls back."""
    import ctypes
    import sys
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = libc.renameat2
    except (OSError, AttributeError):
        return False
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p,
                          ctypes.c_uint]
    at_fdcwd, rename_exchange = -100, 2
    return renameat2(at_fdcwd, os.fsencode(str(a)), at_fdcwd, os.fsencode(str(b)),
                     rename_exchange) == 0


def publish_tree(source, dest, tree):
    """Make `dest` hold this run's `source` tree, never a union with older runs.

    `copytree(dirs_exist_ok=True)` only ever ADDED: one paper's panels/ held
    45 orphan crops, 69 stale localization records and 984 usage ledgers from
    earlier runs, and the next pre-detection snapshot archived the whole pile
    (911 artifacts per paper on average, up to 5,374). The new tree is built
    complete in a hidden sibling -- this run's files plus every file the track
    does NOT own (`owned_by_track`) -- and swapped in by one rename. Copies are
    reflinks where the filesystem allows. Returns counts for the status file.
    """
    import uuid
    from .fsclone import clone_or_copy
    source, dest = Path(source), Path(dest)
    report = {"tree": tree, "mode": "replace", "carried_over": 0, "stale_removed": 0}
    if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
        # Not ours to swap out from under whoever made it a link. Old behaviour.
        if source.is_dir():
            shutil.copytree(source, dest, dirs_exist_ok=True, copy_function=clone_or_copy)
        report["mode"] = "overlay (destination is not a plain directory)"
        return report
    staging = dest.with_name(f".{dest.name}.publishing-{uuid.uuid4().hex[:12]}")
    old = dest.with_name(f".{dest.name}.replaced-{uuid.uuid4().hex[:12]}")
    try:
        if source.is_dir():
            shutil.copytree(source, staging, copy_function=clone_or_copy, symlinks=True)
        else:
            staging.mkdir()
        if dest.is_dir():
            for path in sorted(dest.rglob("*")):
                if path.is_dir() and not path.is_symlink():
                    continue
                rel = path.relative_to(dest)
                there = staging / rel
                if owned_by_track(tree, rel.as_posix()):
                    if not (there.exists() or there.is_symlink()):
                        report["stale_removed"] += 1
                    continue
                if there.exists() or there.is_symlink():
                    continue            # this run wrote the same name; the run wins
                there.parent.mkdir(parents=True, exist_ok=True)
                if path.is_symlink():
                    os.symlink(os.readlink(path), there)
                else:
                    clone_or_copy(path, there)
                report["carried_over"] += 1
            if _exchange(staging, dest):
                shutil.rmtree(staging, ignore_errors=True)
            else:
                report["mode"] = "replace (two renames)"
                dest.rename(old)
                staging.rename(dest)
                shutil.rmtree(old, ignore_errors=True)
        else:
            staging.rename(dest)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return report


def isolated_image_track(fn, paper, kwargs, stamp=None, *, render_media=None):
    """Run detection without letting panel extraction overwrite older evidence.

    THE DETECTION DEADLINE COVERS DETECTION ONLY. The parent's clock is
    driven by the phases announced here: `preparing` (the private workspace
    copy-in), `detecting` (the detector itself, under the detection
    deadline), and `packaging` (snapshotting the previous answer, rendering,
    archiving, publishing -- under its own `packaging_timeout`). The snapshot
    of the previous on-disk answer used to run first, inside the detection
    budget: on one paper it took 536 of 600 s and the detector was killed
    after 22 s of work. It runs after detection now; the paper directory is
    not touched while detection runs, so it snapshots the same answer.

    A failure after detection never loses the detection: the run is sealed
    failed with `workspace_retained` naming the workspace that holds the
    detector's output, and the reclaimer leaves that workspace alone.
    """
    from .atomicio import atomic_write_text

    paper = Path(paper).resolve()
    eid = (stamp or {}).get("execution_id") or env().get("METASCIENCE_EXECUTION_ID")
    _announce("preparing")
    facts = {}

    def started(archive, run, target):
        facts.update(_run_facts(archive, run, target, paper, not eid))
        _announce("preparing", **facts)

    with _TerminateAsException(), workspace(
        paper,
        execution_id=eid,
        configuration={k: v for k, v in kwargs.items() if k != "furniture_sha256"},
        on_start=started,
    ) as (archive, run, target):
        try:
            run["parent_run_id"] = env().get("METASCIENCE_PARENT_RUN_ID")
            _announce("detecting", **facts)
            result = fn(target, **kwargs)
            if result.get("result") is not None:
                atomic_write_text(
                    target / "image_duplication_findings.json",
                    json.dumps(result["result"], default=str),
                )
            (target / "panels").mkdir(exist_ok=True)
            atomic_write_text(
                target / "panels/image_track_status.json",
                json.dumps(result.get("status", {}), default=str),
            )
        except BaseException:
            reason = _terminate_reason()
            if reason:
                run["terminated_by_parent"] = reason
            raise
        # This module is packaging, deliberately outside the detector
        # fingerprint. Signal only after the detector output is checkpointed.
        marker = os.environ.get(COMPLETE_ENV)
        if marker:
            atomic_write_text(Path(marker), "complete")
        _announce("packaging", **facts)
        try:
            out = _package_detection(archive, run, target, paper, result, render_media)
        except BaseException as exc:
            reason = _terminate_reason()
            if reason:
                run["terminated_by_parent"] = reason
            run["workspace_retained"] = retained_detection(
                target, f"packaging failed after detection: {type(exc).__name__}: {exc}")
            raise
        if not eid:
            archive.finish_execution(run["execution_id"], "completed")
        return out


def retained_detection(target, why):
    """The record that keeps a completed detection's workspace from reclaim."""
    import hashlib
    findings = Path(target) / "image_duplication_findings.json"
    try:
        sha = hashlib.sha256(findings.read_bytes()).hexdigest()
    except OSError:
        sha = None
    return {"reason": why, "workspace": str(target),
            "findings": str(findings) if sha else None, "findings_sha256": sha}


def _package_detection(archive, run, target, paper, result, render_media):
    from .atomicio import atomic_write_text

    # The on-disk answer this run is about to replace, saved first. Run after
    # detection (not before it) so it is billed to packaging, not detection.
    preserve_image(paper, "Before new detection")
    if render_media is None:
        import sys
        # Honour the existing child CLI switch without moving packaging
        # into the fingerprinted detector driver. Library callers can
        # supply render_media explicitly.
        render_media = "--no-render-exhibits" not in sys.argv[1:]
    status = result.setdefault("status", {})
    if render_media and status.get("ran") and isinstance(result.get("result"), dict):
        from .image_forensics.review_media import render_after_detection
        media = render_after_detection(target, result["result"])
        status["review_media"] = media
        status["detail"] = (str(status.get("detail") or "") +
                            f"; review media {media['status']}: "
                            f"{media.get('n_exhibits', 0)} exhibit(s)" +
                            ("; " + "; ".join(media["errors"]) if media.get("errors") else ""))
    elif not render_media:
        status["review_media"] = {"status": "disabled"}
    atomic_write_text(target / "panels/image_track_status.json",
                      json.dumps(status, default=str))
    saved = capture_images(paper, archive=archive, run=run, source=target, verified=True)
    # Publish compatibility files only after the archive committed. Copy, no
    # links; REPLACE the track's own files rather than adding to them.
    publication = []
    with file_lock(paper / ".image_publish.lock"):
        for name in ("panels", "figures"):
            if (target / name).is_dir():
                publication.append(publish_tree(target / name, paper / name, name))
        for name in ("image_duplication_findings.json",):
            if (target / name).exists():
                shutil.copy2(target / name, paper / name)
        # Pixel snapshots the sealed run now holds leave the paper folder
        # (panel_reclaim). Still under the lock: a concurrent publisher must
        # not see a half-cleaned tree. A cleanup failure never fails the run.
        from .image_forensics.panel_reclaim import after_publication
        try:
            status["snapshot_cleanup"] = after_publication(paper, saved, archive.base / "objects")
        except Exception as exc:  # noqa: BLE001 -- packaging, said not swallowed
            status["snapshot_cleanup"] = {"status": "failed",
                                          "error": f"{type(exc).__name__}: {exc}"}
    status["publication"] = publication
    # Existing readers need original paper paths, not the private workspace.
    out = json.loads(json.dumps(result, default=str).replace(str(target), str(paper)))
    out["history_run_id"] = saved["id"]
    if isinstance(out.get("result"), dict):
        out["result"]["history_run_id"] = saved["id"]
    return out


def recover_stopped_child(phase_file, reason, *, detection_completed, group_gone,
                          reclaim=True):
    """PARENT side, after it stopped an image child: leave nothing unsealed.

    A child killed before it could seal left its run in `pending/` forever
    and its workspace on disk with nobody to reclaim it. Here the parent
    seals such a run `failed`, names why, keeps the detector's last progress
    snapshot IN the run record (the workspace holding it is about to go),
    and reclaims the workspace -- unless it holds a completed detection
    (kept, and marked so the reclaimer keeps it) or the child's process
    group may still be using it (left for `workspace-reclaim`, which takes
    sealed runs only). Never raises: it reports what it could not do.
    """
    from .analysis_runs import failure_progress, identifier, owner_path

    out = {"reason": reason, "run_id": None, "phase": None, "sealed_by": None,
           "workspace": None, "workspace_action": None, "progress": None, "errors": []}
    try:
        info = read(phase_file) or {}
    except (OSError, ValueError) as exc:
        out["errors"].append(f"phase file unreadable: {type(exc).__name__}: {exc}")
        info = {}
    out["phase"] = info.get("phase")
    if not info.get("run_id"):
        out["workspace_action"] = "none: the child had not started a run"
        return out
    try:
        rid = identifier(info["run_id"])
        archive = Archive(info["archive_root"])
        target = Path(info["workspace"])
        out.update(run_id=rid, workspace=str(target))
        out["progress"] = failure_progress(target)
        sealed = archive.base / "runs" / f"{rid}.json"
        pending = archive.base / "pending" / f"{rid}.json"
        retained = retained_detection(
            target, f"{reason} after detection completed; output unpublished") \
            if detection_completed else None
        if sealed.exists():
            out["sealed_by"] = "child"
            record = read(sealed) or {}
            retained = retained or record.get("workspace_retained")
        elif pending.exists():
            run = read(pending)
            run["failure_progress"] = out["progress"]
            run["terminated_by_parent"] = reason
            if retained:
                run["workspace_retained"] = retained
            where = {"preparing": "while preparing its workspace",
                     "detecting": "during detection",
                     "packaging": "while packaging a completed detection"}.get(
                         out["phase"], "in an unknown phase")
            archive.seal(run, status="failed",
                         detail=(f"{reason}: the image child was stopped by its parent {where} "
                                 "and could not seal its own run; sealed by the parent"),
                         completed_at=now())
            out["sealed_by"] = "parent"
        else:
            out["errors"].append("run is neither pending nor sealed")
        owner_path(archive.base, rid).unlink(missing_ok=True)
        if info.get("own_execution") and info.get("execution_id"):
            execution = read(archive.base / "executions" / f"{identifier(info['execution_id'])}.json")
            if execution and execution.get("status") == "running":
                archive.finish_execution(execution["id"], "failed")
        work = archive.base / "work" / rid
        if retained:
            out["workspace_action"] = "retained: it holds the completed detection output"
        elif not group_gone:
            out["workspace_action"] = ("registered for reclaim: the child's process group "
                                       "may still be running; `workspace-reclaim` takes it")
        elif not reclaim:
            out["workspace_action"] = ("kept for diagnosis; sealed, so `workspace-reclaim` "
                                       "takes it")
        elif os.environ.get("METASCIENCE_KEEP_WORKSPACE"):
            out["workspace_action"] = "kept (METASCIENCE_KEEP_WORKSPACE)"
        elif work.is_dir() and work.resolve().is_relative_to((archive.base / "work").resolve()):
            shutil.rmtree(work, ignore_errors=True)
            out["workspace_action"] = "reclaimed" if not work.exists() else \
                "registered for reclaim: removal was incomplete"
        else:
            out["workspace_action"] = "none: no workspace on disk"
    except Exception as exc:  # noqa: BLE001 -- recovery must not cost the record
        out["errors"].append(f"{type(exc).__name__}: {exc}")
    return out


async def isolated_image_adjudication(fn, paper, parameters):
    """A judgment revision owns private copies of the exact retained evidence."""
    from .atomicio import atomic_write_text, file_lock

    paper = Path(paper).resolve()
    previous = preserve_image(paper, "Before adjudication")
    original = read(paper / "image_duplication_findings.json")
    with workspace(paper, configuration=parameters) as (archive, run, target):
        run["revision_of"] = previous["id"] if previous else None
        # Copy-on-write clones INTO the private workspace: a real saving while
        # the run is live, since a paper's panels/ can be hundreds of MB and an
        # adjudication revision duplicated every byte of them. The clone is an
        # independent inode, so the adjudicator mutating its copy still cannot
        # reach the paper directory.
        from .fsclone import clone_or_copy
        for name in ("panels", "figures"):
            if (paper / name).is_dir():
                shutil.copytree(paper / name, target / name, dirs_exist_ok=True,
                                copy_function=clone_or_copy)
        for path in paper.glob("image_duplication*.json"):
            clone_or_copy(path, target / path.name)
        try:
            result = await fn(target, **parameters)
            with file_lock(paper / ".image_publish.lock"):
                unchanged = read(paper / "image_duplication_findings.json") == original
                if (
                    result.get("skipped")
                    and read(target / "image_duplication_findings.json") == original
                ):
                    archive.seal(
                        run, status="not_requested", detail=result["skipped"], completed_at=now()
                    )
                else:
                    run["provenance"]["models"] = result.get("models")
                    capture_images(paper, archive=archive, run=run, source=target, verified=True)
                    if unchanged:
                        for path in target.glob("image_duplication*.json"):
                            atomic_write_text(
                                paper / path.name, path.read_text().replace(str(target), str(paper))
                            )
                        for path in (target / "panels").rglob("*"):
                            if path.is_file() and (
                                path.suffix == ".json" or "review" in path.parts
                            ):
                                destination = paper / path.relative_to(target)
                                destination.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(path, destination)
            archive.finish_execution(run["execution_id"], "completed")
            from .history_db import try_sync

            result["history_run_id"] = run["id"]
            result["history_sync"] = try_sync(archive.root, [run["id"]])
            return result
        except BaseException:
            archive.finish_execution(run["execution_id"], "failed")
            raise


def capture_cross(corpus, event="Cross-paper analysis"):
    from .image_review import _cross_items, read_ledger
    from .discovery import iter_paper_dirs

    archive = Archive(corpus)
    items = _cross_items(
        iter_paper_dirs(archive.root), False, read_ledger(archive.root), [], archive.root
    )
    from .image_forensics.screening import read_ledger as screening_ledger, input_stamp

    ledger = screening_ledger(archive.root)
    for item in items:
        rec = ledger.get("items", {}).get(item["id"])
        if rec and rec.get("inputs_stamp") == input_stamp(archive.root, item):
            item["screening"] = rec
    # Human decisions are separate from the analysis identity.
    for i in items:
        i.pop("decision", None)
    rid = "cross_" + digest(items)[:24]
    if (archive.base / "runs" / f"{rid}.json").exists():
        return archive.run(rid)
    recorded_provenance = (
        {"version": None, "imported": True}
        if event.startswith("Before")
        else provenance("image_forensics")
    )
    context = CONTEXT.get()
    joined = context.get("execution_id") and "screening" in event.lower()
    e = (
        read(archive.base / "executions" / f"{context['execution_id']}.json")
        if joined
        else archive.execution(
            "image_forensics",
            name=event,
            components=["image_forensics"],
            provenance=recorded_provenance,
        )
    )
    run = archive.start(
        e["id"], "image_forensics", None, run_id=rid, provenance=recorded_provenance
    )
    run["scope_key"] = "cross"
    frozen, arts = archive.freeze_items(run, items, verified=not event.startswith("Before"))
    saved = archive.seal(run, frozen, artifacts=arts, completed_at=now())
    if not joined:
        archive.finish_execution(e["id"], "completed")
    return saved


def isolated_image_analysis(fn, pdf, *, paper_dir=None, out_dir=None, **kwargs):
    paper = Path(paper_dir or Path(pdf).parent).resolve()
    preserve_image(paper, "Before standalone image analysis")
    with workspace(paper, configuration=kwargs) as (archive, run, target):
        main = target / Path(pdf).name
        if not main.exists():
            shutil.copy2(pdf, main)
        sis = []
        for si in kwargs.pop("si_pdfs", None) or []:
            name = target / Path(si).name
            if not name.exists():
                shutil.copy2(si, name)
            sis.append(str(name))
        result = fn(
            str(main),
            paper_dir=str(target),
            out_dir=str(target / "panels"),
            si_pdfs=sis or None,
            **kwargs,
        )
        from .atomicio import atomic_write_text

        atomic_write_text(
            target / "image_duplication_findings.json", json.dumps(result, default=str)
        )
        from .image_forensics.review_media import render_after_detection

        media = render_after_detection(target, result)
        atomic_write_text(target / "panels/image_track_status.json", json.dumps({
            "review_media": media,
            "detail": f"review media {media['status']}: {media.get('n_exhibits', 0)} exhibit(s)"
                      + ("; " + "; ".join(media["errors"]) if media.get("errors") else ""),
        }))
        saved = capture_images(paper, archive=archive, run=run, source=target, verified=True)
        destination = Path(out_dir) if out_dir else paper / "panels"
        if (target / "panels").exists():
            shutil.copytree(target / "panels", destination, dirs_exist_ok=True)
        out = json.loads(json.dumps(result, default=str).replace(str(target), str(paper)))
        out["history_run_id"] = saved["id"]
        atomic_write_text(paper / "image_duplication_findings.json", json.dumps(out, default=str))
        archive.finish_execution(run["execution_id"], "completed")
        return out


def isolated_corpus_sweep(fn, corpus, parameters):
    """Cross-paper extraction and comparison use a private corpus workspace."""
    from .discovery import iter_paper_dirs
    from .image_forensics.image_corpus import write_cross_paper_matches
    from .image_review import _cross_items
    from .atomicio import file_lock

    archive = Archive(corpus)
    capture_cross(archive.root, "Before cross-paper detection")
    configuration = {k: str(v) for k, v in parameters.items() if k != "progress"}
    execution = archive.execution(
        "image_forensics",
        name="Cross-paper sweep",
        components=["image_forensics"],
        configuration=configuration,
        provenance=provenance("image_forensics"),
    )
    run = archive.start(
        execution["id"],
        "image_forensics",
        None,
        provenance=provenance("image_forensics", parameters=configuration),
    )
    run["scope_key"] = "cross"
    target = archive.base / "work" / run["id"] / "corpus"
    target.mkdir(parents=True)
    sources = {}
    try:
        for paper in iter_paper_dirs(archive.root):
            rel = paper.relative_to(archive.root).as_posix()
            destination = target / rel
            shutil.copytree(
                paper,
                destination,
                ignore=shutil.ignore_patterns(
                    ".analysis_runs", "forensic_review*", ".image_screening_history"
                ),
            )
            sources[rel] = destination
        result = fn(target, **parameters)
        write_cross_paper_matches(result, target)
        items = _cross_items(iter_paper_dirs(target), False, {}, [], target)
        frozen, artifacts = archive.freeze_items(run, items, sources=sources, verified=True)
        run["raw_result"] = result
        archive.seal(
            run,
            frozen,
            artifacts=artifacts,
            status="completed" if result.get("exhaustive", True) else "incomplete",
            completed_at=now(),
        )
        # Compatibility publication happens after immutable evidence commits.
        with file_lock(archive.base / "cross_publish.lock"):
            for rel, source in sources.items():
                for name in ("panels", "figures"):
                    if (source / name).is_dir():
                        shutil.copytree(
                            source / name, archive.root / rel / name, dirs_exist_ok=True
                        )
        result = json.loads(json.dumps(result, default=str).replace(str(target), str(archive.root)))
        result["history_run_id"] = run["id"]
        archive.finish_execution(execution["id"], "completed")
        return result
    except BaseException as exc:
        if not (archive.base / "runs" / f"{run['id']}.json").exists():
            archive.seal(run, status="failed", detail=str(exc), completed_at=now())
        archive.finish_execution(execution["id"], "failed")
        raise
