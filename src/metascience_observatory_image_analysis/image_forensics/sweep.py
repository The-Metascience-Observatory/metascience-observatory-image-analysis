"""`metascience image-sweep`: the image-duplication track over a corpus,
free, resumable, and with every answer KEPT.

What it replaces. `examples/calibrate_image_dup.py` and
`examples/run_image_track_on.py` ran the detector in pool workers, re-ran
every paper on every invocation, wrote their manifest once at the end, gave a
hung PDF no timeout, and left nothing a database could read. Measured on the
Masliah corpus (2026-08-19): 621 of 688 swept papers sat in the state the
workbench calls `ran_result_discarded`.

How it isolates. One CHILD SUBPROCESS per paper, through the same
`agent._run_forensic_track` the paid pipeline uses: a segfault in native
MuPDF/OpenCV code takes one paper, not a pool; a hung decode is killed as a
process group after `timeout_s`; and the parent gets the pipeline's own
outcome vocabulary (`ran_findings` / `ran_clean` / the child's refusals /
`track_timeout` / `track_crashed` / `track_output_invalid`).

How it resumes. Every artefact carries `retain.make_stamp`'s block; a paper is
skipped only when `retain.is_done` says the stored answer is the one this
sweep would produce, and the summary prints why each other paper was not
done (`stale:flags`, `stale:detector`, `stale:inputs`, `stale:furniture`,
`failed`, `no_status`).

Two passes, sharing the harvest. Corpus furniture (a stream in
`FURNITURE_MIN_PAPERS` or more unrelated papers) is only knowable
corpus-wide. Pass 1 runs with the furniture set F0 (from `--furniture-from`
or screened from the `panel_index.json` files already on disk); the screen is
then re-computed over the fresh indexes, and only papers whose panels
intersect the DELTA are re-run -- their per-paper furniture digest changed,
so `is_done` already says so.

Never spends. There is no adjudicator option here on purpose; paid
adjudication is a separate verb.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..atomicio import atomic_write_text
from . import FORMAT_ALARM_RATE
from . import retain as _retain

#: Capped at 6 since v1.52.0: each child holds the learned panel detector
#: (~1.3 GB) now that it is the default, and 19 children on this machine is
#: 25 GB -- the platform's memory guard killed two runs at that size on
#: 2026-09-11. Six children finish the 907-paper Masliah corpus in ~20 min.
DEFAULT_JOBS = max(1, min(6, (os.cpu_count() or 2) - 1))
DEFAULT_TIMEOUT_S = 600.0
SWEEPS_SUBDIR = Path(".image_track") / "sweeps"
#: The corpus-level furniture set, CUMULATIVE. A stream screened as
#: furniture is withheld from every re-run paper's pool, and the panel index
#: records the pool -- so after one furniture pass the indexes no longer
#: list the streams and re-screening them finds nothing (MEASURED
#: 2026-09-02: 22 streams at the end of one sweep, 0 at the start of the
#: next). A journal mark does not stop being one when we stop indexing it;
#: the set therefore lives here and only grows.
CORPUS_FURNITURE = Path(".image_track") / "furniture.json"

#: Below this many papers a fire RATE is not a measurement of the detector,
#: so the format alarm stays quiet and the summary says why. Two papers
#: firing is 100%; it tells you nothing about the file format.
MIN_RAN_FOR_ALARM = 20

#: Detector tiers, in the order the summary prints them. `intra_panel_clone`
#: is opt-in (`copy_move`), so its row reads 0 on a sweep that did not ask
#: for it -- the per-tier line is where its fire rate gets measured.
TIERS = ("same_xref_reused", "identical_stream", "near_duplicate_phash",
         "transformed_match", "intra_panel_clone", "shared_field_overlap")

#: Native-library thread pins for the children. The `cv2.setNumThreads(1)`
#: pin is passed as a child flag; these cover BLAS/OpenMP, which fight the
#: pool for the same cores exactly as OpenCV's threads did (181s -> 19.6s on
#: 20 cores, examples/calibrate_image_dup.py).
_CHILD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
              "MKL_NUM_THREADS": "1"}


def _rel(paper_dir: Path, corpus: Path) -> str:
    """A paper's corpus-relative path, as the manifest's `rel_dir`: a paper in
    a batch folder (`already_retracted/...`) is not its basename."""
    try:
        return Path(paper_dir).relative_to(corpus).as_posix()
    except ValueError:
        return Path(paper_dir).name


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_sweep_id(segment_montages: bool, panel_detector: str = "gutter",
                     weights_sha256: str = "", reassemble_tiles: bool = False,
                     keypoint_mode: str = "plain",
                     low_texture_keypoints: bool = False,
                     rendered_regions: bool = False,
                     hires_pixels: bool = False,
                     adjacent_caption_labels: bool = False,
                     stencil_art: bool = False,
                     clone_engine: str = "legacy", max_pairs: int | None = None,
                     panel_classifier_sha256: str = "") -> str:
    fp = _retain.detector_fingerprint()[:8]
    seg = "noseg"
    if segment_montages:
        seg = "seg" if panel_detector == "gutter" else f"seg-{panel_detector}"
        if weights_sha256:
            seg += f"-{weights_sha256[:6]}"
    if reassemble_tiles:
        # Two same-day sweeps differing only in this flag must not share a
        # directory: it changes which panels exist to be compared.
        seg += "_tiles"
    if keypoint_mode != "plain":
        # Same rule: a different matcher is a different answer.
        seg += f"_kp-{keypoint_mode}"
    if low_texture_keypoints:
        seg += "_lowtex"
    if hires_pixels:
        # Different pixels in the transformed tier: a different answer.
        seg += "_hires"
    if adjacent_caption_labels:
        # A different figure attribution for the pages it touches.
        seg += "_adjlabels"
    if stencil_art:
        # More panels in the pool: a different answer.
        seg += "_stencil"
    if panel_classifier_sha256:
        # Matches between charts become context: a different answer.
        seg += f"_types-{panel_classifier_sha256[:6]}"
    if clone_engine != "legacy":
        seg += f"_clone-{clone_engine}"
    if max_pairs is not None:
        seg += f"_pairs-{max_pairs}"
    from .image_analysis import active_experiments
    experiments = active_experiments()
    if experiments:
        # A recall lever under measurement is a different answer; two
        # same-day sweeps differing only in it must not share a directory.
        seg += "_x-" + "+".join(experiments)
    if rendered_regions:
        # A stamp flag that adds a whole channel of panels (the crops
        # `figures.py` renders from the PDF page). It was left out of the id
        # for a year while being in STAMP_FLAGS: two same-day sweeps
        # differing only in this flag shared a directory, and the resumed
        # one REFUSED 617 papers because their stamps carried the other flag.
        seg += "_regions"
    return f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')}_{fp}_{seg}"


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def corpus_papers(corpus: Path) -> list[Path]:
    """Every paper directory, including the one-level batch folders
    (`already_retracted/`, `grok_run/`) that a bare `iterdir()` misses --
    `10.1002--acn3.321`, a PubPeer positive, lives in one of them."""
    from ..discovery import iter_paper_dirs
    return iter_paper_dirs(corpus)


def read_names(path: Path) -> list[str]:
    """Paper directory names from a text file (one per line) or a JSONL with
    a `paper` key; corpus-relative paths disambiguate repeated basenames."""
    names: list[str] = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith("{"):
            try:
                ln = str(json.loads(ln).get("paper") or "")
            except ValueError:
                continue
        if ln:
            names.append(Path(ln).as_posix())
    return names


def corpus_furniture(dirs: list[Path]) -> dict[str, Any]:
    """The publisher-furniture screen over whatever `panel_index.json` files
    are on disk right now. Returns the calibrate-file shape."""
    from .image_corpus import FURNITURE_MIN_PAPERS, screen_corpus_furniture
    records = [{"paper": str(d.resolve()), "content_sha256": sha}
               for d in dirs for sha in _retain.panel_shas(d)]
    screen = screen_corpus_furniture(records)
    return {"min_papers": FURNITURE_MIN_PAPERS,
            "sha256": sorted(screen["sha256"]),
            "report": screen["report"],
            "n_papers_indexed": sum(1 for d in dirs if _retain.panel_shas(d))}


def load_furniture(path: Path) -> set[str]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        return set(obj.get("sha256") or [])
    return set(obj or [])


def load_corpus_furniture(corpus: Path) -> dict[str, Any]:
    path = Path(corpus) / CORPUS_FURNITURE
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"sha256": [], "n_papers": {}, "history": []}
    if not isinstance(obj, dict):
        return {"sha256": [], "n_papers": {}, "history": []}
    obj.setdefault("sha256", [])
    obj.setdefault("n_papers", {})
    obj.setdefault("history", [])
    return obj


def save_corpus_furniture(corpus: Path, shas: set[str], screen: dict,
                          sweep_id: str) -> Path:
    """Union the corpus set with a fresh screen; never shrink it."""
    cur = load_corpus_furniture(corpus)
    n_papers = dict(cur.get("n_papers") or {})
    for rec in screen.get("report") or []:
        n_papers[rec["sha256"]] = max(int(n_papers.get(rec["sha256"], 0)),
                                      int(rec.get("n_papers", 0)))
    merged = set(cur.get("sha256") or []) | set(shas)
    path = Path(corpus) / CORPUS_FURNITURE
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps({
        "sha256": sorted(merged), "n_papers": n_papers,
        "min_papers": screen.get("min_papers"),
        "updated_at": _now(),
        "history": (cur.get("history") or []) + [sweep_id],
    }, indent=1))
    return path


# ---------------------------------------------------------------------------
# One paper
# ---------------------------------------------------------------------------

def _child_args(flags: dict, furniture_file: Path | None, stamp: dict,
                render_exhibits: bool) -> tuple[str, ...]:
    args: list[str] = []
    # The child's own defaults are auto / plain / low-texture on (heq was
    # the default only in v1.52.0), so every stamped value is passed EXPLICITLY -- a sweep resolved to
    # gutter, plain or off must say so, or the child would run its default
    # under a stamp claiming otherwise.
    if flags["segment_montages"]:
        args.append("--segment-montages")
        args += ["--panel-detector", str(flags.get("panel_detector", "gutter"))]
        if flags.get("panel_detector_onnx"):
            args += ["--panel-detector-onnx", str(flags["panel_detector_onnx"])]
    if flags.get("rendered_regions"):
        args.append("--rendered-regions")
    if flags.get("copy_move"):
        args.append("--copy-move")
    args += ["--clone-engine", str(flags.get("clone_engine", "legacy"))]
    if flags.get("max_pairs") is not None:
        args += ["--max-pairs", str(flags["max_pairs"])]
    if flags.get("reassemble_tiles"):
        args.append("--reassemble-tiles")
    args += ["--keypoint-mode", str(flags.get("keypoint_mode", "plain"))]
    args.append("--low-texture-keypoints" if flags.get("low_texture_keypoints")
                else "--no-low-texture-keypoints")
    if flags.get("hires_pixels"):
        args.append("--hires-pixels")
    if flags.get("adjacent_caption_labels"):
        args.append("--adjacent-caption-labels")
    if flags.get("stencil_art"):
        args.append("--stencil-art")
    args += ["--panel-classifier", str(flags.get("panel_classifier", "off"))]
    if flags.get("panel_classifier_onnx"):
        args += ["--panel-classifier-onnx", str(flags["panel_classifier_onnx"])]
    if flags["include_supplements"]:
        args.append("--include-supplements")
    args += ["--max-panels", str(int(flags["max_panels"]))]
    if flags["emit_v2"]:
        args.append("--emit-v2")
    if furniture_file is not None:
        args += ["--furniture-from", str(furniture_file)]
    args += ["--cv2-threads", "1", "--retain", "--stamp-json",
             json.dumps(stamp, separators=(",", ":"))]
    if not render_exhibits:
        args.append("--no-render-exhibits")
    return tuple(args)


def _row_from_record(paper_dir: Path, corpus: Path, record: dict,
                     stamp: dict, furniture: set[str],
                     rerun_for_furniture: bool) -> dict[str, Any]:
    """One manifest row. `excluded_by_reason` is READ by the benchmark's
    miss attribution; `tiers` by the summary's per-tier fire rate."""
    subtype = record.get("error_subtype")
    try:
        rel = str(paper_dir.relative_to(corpus))
    except ValueError:
        rel = paper_dir.name
    row: dict[str, Any] = {
        "paper": paper_dir.name, "rel_dir": rel,
        "outcome": None, "refusal_subtype": None,
        "n_panels": None, "n_eligible": None,
        "n_duplicate_groups": 0, "n_context_groups": 0,
        "tiers": {}, "excluded_by_reason": {},
        "severity_before_quarantine": None, "truncated_by_budget": False,
        "wall_seconds": record.get("wall_seconds"),
        "retained": [], "errors": [], "detail": str(record.get("detail") or "")[:400],
        "rerun_for_furniture": rerun_for_furniture,
    }
    if subtype in _retain.TRACK_FAILURES:
        row["outcome"] = subtype
        row["refusal_subtype"] = subtype
        kept = _retain.retain_failure(paper_dir, stamp, subtype,
                                      row["detail"], furniture,
                                      record.get("wall_seconds"))
        row["retained"] = kept["wrote"]
        row["errors"] = kept["errors"]
        row["stamp"] = _retain.read_status(paper_dir).get("sweep") \
            if _retain.read_status(paper_dir) else None
        # Which run was sealed and by whom, the workspace's fate, and the
        # detector's last progress snapshot (`runtime._run_forensic_track`).
        row["failure_record"] = record.get("failure_record")
        return row
    env = record.get("output") or {}
    status = env.get("status") or {}
    result = env.get("result") or {}
    retained = env.get("retained") or {}
    row["outcome"] = "ran" if status.get("ran") else "refused"
    row["refusal_subtype"] = status.get("refusal_subtype")
    row["n_panels"] = status.get("n_panels", result.get("n_panels"))
    row["n_eligible"] = status.get("n_eligible", result.get("n_eligible"))
    row["truncated_by_budget"] = bool(status.get("truncated_by_budget"))
    groups = [g for g in (result.get("duplicate_groups") or [])
              if isinstance(g, dict)]
    evidence = [g for g in groups if g.get("duplication_evidence") is not False]
    row["n_duplicate_groups"] = int(result.get("n_duplicate_groups") or 0)
    row["n_context_groups"] = len(groups) - len(evidence)
    row["tiers"] = dict(Counter(str(g.get("kind")) for g in evidence))
    reasons: Counter = Counter()
    for r_, n in (result.get("n_skipped") or {}).items():
        if n:
            reasons[str(r_)] += int(n)
    for e in (result.get("excluded") or []):
        if isinstance(e, dict) and e.get("reason"):
            reasons[str(e["reason"])] += 1
    row["excluded_by_reason"] = dict(reasons)
    row["severity_before_quarantine"] = result.get("severity_before_quarantine")
    row.update(_coverage_facts(result, status))
    cleanup = status.get("snapshot_cleanup")
    row["snapshot_cleanup"] = ({k: cleanup.get(k) for k in ("level", "status", "freed_bytes", "error")}
                               | {"kept_unsealed": len(cleanup.get("kept_unsealed") or [])}
                               if isinstance(cleanup, dict) else None)
    row["retained"] = list(retained.get("wrote") or [])
    row["errors"] = list(retained.get("errors") or [])
    if not retained:
        row["errors"].append("child returned no `retained` block; nothing "
                             "was written for this paper")
    st = _retain.read_status(paper_dir)
    row["stamp"] = (st or {}).get("sweep")
    return row


#: The caveat `image_analysis` writes when the transformed tier's pair budget
#: dropped candidate pairs. It is the ONLY record of that truncation:
#: `truncated_by_budget` covers the harvest's panel budget, not this one.
PAIR_BUDGET_CAVEAT = "transformed-match budget:"


def _coverage_facts(result: dict, status: dict) -> dict[str, Any]:
    """Per-paper incompleteness the sweep summary must count.

    Each fact is None when the paper's output does not RECORD it (an older
    detector), never False: "not recorded" and "complete" are different.
    """
    cov = result.get("text_exclusion_coverage", status.get("text_exclusion_coverage"))
    text_incomplete = None
    if isinstance(cov, dict):
        text_incomplete = sorted(str(k) for k, v in cov.items()
                                 if isinstance(v, dict) and v.get("status") == "incomplete")
    pair_budget = None
    if isinstance(result.get("caveats"), list):
        pair_budget = any(str(c).startswith(PAIR_BUDGET_CAVEAT) for c in result["caveats"])
    tiers = result.get("tiers_not_run", status.get("tiers_not_run"))
    not_run = None
    if isinstance(tiers, list):
        not_run = sorted({str(t.get("tier") or "unknown") for t in tiers if isinstance(t, dict)})
    return {"text_exclusion_incomplete": text_incomplete,
            "pair_budget_truncated": pair_budget,
            "tiers_not_run": not_run}


def _source_bytes(paper_dir: Path) -> int:
    """Bytes of a paper's own source files (PDFs, XML, supplements, fetched
    figure renders), skipping everything the track writes, so an earlier run
    does not make a paper look bigger. Unreadable entries count zero."""
    total = 0
    for root, dirs, files in os.walk(paper_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")
                   and d not in ("panels", "figures", "forensic_review_image")]
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


async def _run_papers(jobs_: list[tuple[Path, tuple[str, ...]]], *,
                      jobs: int, timeout_s: float,
                      on_done: Callable[[Path, dict], None]) -> None:
    from .pipeline import run_image_child

    sem = asyncio.Semaphore(max(1, jobs))

    total = len(jobs_)

    async def one(index: int, paper_dir: Path, args: tuple[str, ...]):
        async with sem:
            # Each forwarded stage line names its paper, so the terminal shows
            # where the sweep is (and which paper a line belongs to when
            # several run at once).
            rec = await run_image_child(paper_dir, args, timeout_s,
                                        stderr_prefix=f"[{index}/{total} {paper_dir.name}] ")
            return paper_dir, rec

    # Tasks are created in list order so the semaphore admits papers in that
    # order: `as_completed` over bare coroutines wraps them through a set,
    # which started them in arbitrary order.
    tasks = [asyncio.ensure_future(one(i, d, a)) for i, (d, a) in enumerate(jobs_, 1)]
    for coro in asyncio.as_completed(tasks):
        paper_dir, rec = await coro
        on_done(paper_dir, rec)


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------

from .image_resources import managed_run


@managed_run
def run_sweep(corpus: str | Path, **options) -> dict[str, Any]:
    """Sweep a corpus (`_run_sweep_body` holds the whole procedure).

    This wrapper owns two things the body could not guarantee on its own
    (2026-12-02 review): the process environment the body sets for its
    children (thread caps, snapshot cleanup) is RESTORED afterwards, so a
    later sweep or gate lane in the same process does not inherit it; and if
    the body raises -- a bad option, Ctrl-C, a failing callback -- the archive
    execution it opened is closed as failed instead of staying `running`."""
    from . import panel_reclaim
    keys = (*_CHILD_ENV, panel_reclaim.ENV, panel_reclaim.KEEP_INVENTORY_ENV)
    saved = {k: os.environ.get(k) for k in keys}
    state: dict[str, Any] = {}
    try:
        return _run_sweep_body(corpus, _state=state, **options)
    except BaseException:
        if state.get("execution_id") and not state.get("finished"):
            try:
                state["history"].finish_execution(state["execution_id"], "failed")
            except Exception:  # noqa: BLE001 -- the original error is the one to raise
                pass
        raise
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _run_sweep_body(corpus: str | Path, *, _state: dict | None = None, sweep_id: str | None = None,
              segment_montages: bool = True, include_supplements: bool = False,
              rendered_regions: bool = False, copy_move: bool = False,
              clone_engine: str = "legacy", max_pairs: int | None = None,
              max_panels: int = 200, furniture_from: str | Path | None = None,
              furniture_pass: bool = True, emit_v2: bool = True,
              render_exhibits: bool = True, jobs: int | None = None,
              timeout_s: float = DEFAULT_TIMEOUT_S,
              papers: list[str] | None = None, limit: int | None = None,
              force: bool = False, only_unrun: bool = False,
              retry_failed: bool = True, skip_sha: tuple[str, ...] = (),
              progress: bool = True, log=None, image_workers: int = 0,
              panel_detector: str = "auto",
              panel_detector_onnx: str | Path | None = None,
              reassemble_tiles: bool = False,
              keypoint_mode: str = "plain",
              low_texture_keypoints: bool = True,
              hires_pixels: bool = False,
              adjacent_caption_labels: bool = False,
              stencil_art: bool = False,
              panel_classifier: str = "off",
              panel_classifier_onnx: str | Path | None = None,
              snapshot_cleanup: str | None = None,
              keep_inventory: bool = False,
              reclaim_workspaces: bool = True,
              fetch_pmc_figures: bool = False) -> dict[str, Any]:
    """Run the track over a corpus and return the summary that is also
    written to `<corpus>/.image_track/sweeps/<sweep_id>/sweep.json`.

    `panel_detector="learned"` resolves the ONNX model ONCE here, stamps its
    sha256 into every paper's flags, and hands the path to each child; a
    sweep asked for the learned detector on a machine without it raises
    before spawning anything -- 900 children each refusing the same way is
    not a measurement."""
    corpus = Path(corpus).resolve()
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    jobs = jobs or DEFAULT_JOBS
    if image_workers < 0:
        raise ValueError("image_workers must be zero or positive")
    weights_sha = ""
    onnx_path = ""
    # FIND THE INSTALLED MODEL. `auto` used to resolve to `gutter` on a machine
    # with both exports sitting in the documented install directory, because
    # nothing looked there -- so `panel_type` was null for the whole corpus and
    # both chart gates were inert while ~90% of the review queue was charts.
    # Discovery decides only WHERE the file is; the resolved mode and the
    # weights sha256 are the stamp flags, and `model_store` is deliberately
    # outside `retain.FINGERPRINT_FILES` so finding a file is not an answer
    # change.
    from .model_store import panel_detector_resolution
    resolution = panel_detector_resolution(str(panel_detector), panel_detector_onnx)
    panel_detector_onnx = resolution["weights_path"] or panel_detector_onnx
    from .panels import resolve_panel_detector
    panel_detector, auto_note = resolve_panel_detector(panel_detector, panel_detector_onnx)
    resolution["resolved"] = panel_detector if segment_montages else "gutter"
    if segment_montages:
        if resolution["note"]:
            log(f"panel_detector: {resolution['note']}")
        log(auto_note or f"panel_detector: {panel_detector}")
    if segment_montages and panel_detector != "gutter":
        from .panel_detector import panel_detector_status
        st = panel_detector_status(panel_detector_onnx)
        if panel_detector != "learned":
            raise ValueError(f"panel_detector must be 'gutter' or 'learned', got {panel_detector!r}")
        if not st["available"]:
            raise RuntimeError(
                "--panel-detector learned was requested but the learned panel "
                f"detector is unavailable here: {st['reason']}. Nothing was swept. "
                f"Install: {st['install']}")
        weights_sha, onnx_path = st["weights_sha256"], st["weights_path"]
    resolution["weights_sha256"] = weights_sha
    # The typed-chart demotion. `off` is the default and loads nothing;
    # `auto` turns it on only when an installed model is found, and says so;
    # `learned` without a model raises before any child is spawned.
    from .panel_types import model as _type_model
    if panel_classifier not in ("off", "auto", "learned"):
        raise ValueError(f"panel_classifier must be 'off', 'auto' or 'learned', got {panel_classifier!r}")
    classifier_resolution = {"requested": panel_classifier, "resolved": "off",
                             "weights_path": None, "weights_sha256": "", "note": ""}
    if panel_classifier != "off":
        found, note = _type_model.discover(panel_classifier_onnx)
        usable = found is not None and found.is_file()
        classifier_resolution["note"] = note or ("" if usable else f"no model: {found} is not a file")
        if usable:
            classifier_resolution.update(resolved="learned", weights_path=str(found),
                                         weights_sha256=_type_model.sha256_file(found))
        elif panel_classifier == "learned":
            raise RuntimeError(
                "--panel-classifier learned was requested but no classifier is usable here: "
                f"{classifier_resolution['note']}. Nothing was swept. See docs/panel_types.md.")
        log(f"panel_classifier: {classifier_resolution['resolved']}"
            + (f" ({classifier_resolution['note']})" if classifier_resolution["note"] else ""))
    flags = {"segment_montages": bool(segment_montages),
             "rendered_regions": bool(rendered_regions),
             "copy_move": bool(copy_move),
             "clone_engine": clone_engine, "max_pairs": max_pairs,
             "include_supplements": bool(include_supplements),
             "max_panels": int(max_panels), "emit_v2": bool(emit_v2),
             "panel_detector": panel_detector if segment_montages else "gutter",
             "panel_detector_weights_sha256": weights_sha,
             "reassemble_tiles": bool(reassemble_tiles),
             "keypoint_mode": str(keypoint_mode),
             "low_texture_keypoints": bool(low_texture_keypoints),
             "hires_pixels": bool(hires_pixels),
             "adjacent_caption_labels": bool(adjacent_caption_labels),
             "stencil_art": bool(stencil_art),
             "panel_classifier": classifier_resolution["resolved"],
             "panel_classifier_weights_sha256": classifier_resolution["weights_sha256"]}
    from .image_analysis import _check_keypoint_mode
    _check_keypoint_mode(str(keypoint_mode))
    resume_existing = bool(sweep_id) and not force
    sweep_id = sweep_id or default_sweep_id(
        segment_montages, panel_detector, weights_sha, reassemble_tiles,
        str(keypoint_mode), bool(low_texture_keypoints), bool(rendered_regions),
        hires_pixels=bool(hires_pixels),
        adjacent_caption_labels=bool(adjacent_caption_labels),
        stencil_art=bool(stencil_art), clone_engine=clone_engine, max_pairs=max_pairs,
        panel_classifier_sha256=classifier_resolution["weights_sha256"])
    from ..analysis_runs import Archive, digest, provenance
    history = Archive(corpus)
    eid = "sweep_" + digest([sweep_id, flags, _retain.detector_fingerprint()])[:24] if resume_existing else None
    execution = history.execution("image_forensics", execution_id=eid, name=sweep_id,
                      components=["image_forensics"], configuration=flags, provenance=provenance("image_forensics"), started_at=_now())
    eid = execution["id"]
    if _state is not None:
        _state.update(execution_id=eid, history=history)
    stamp = {**_retain.make_stamp(sweep_id, flags), "execution_id": eid}
    # WHICH TREE RAN, beside (never inside) the stamp: the stamp decides
    # whether a stored answer is reusable, and a snapshot path is not an
    # answer. Written to sweep.json so a run months later still says whether
    # a concurrent edit could have reached its children (2026-09-30: 19
    # papers of an author run did, under the gated fingerprint's stamp).
    from .frozen_code import current as _frozen_code
    frozen_code = _frozen_code()
    if not frozen_code["frozen"]:
        log(f"frozen code: NOT FROZEN ({frozen_code['state']}) -- {frozen_code['reason']}")
    # Where text localization resolved, and WHY. A device probe that timed
    # out on a loaded machine used to read as "no qualified accelerator" and
    # silently move the run to CPU; it is now its own reason, said here.
    from ..compute.devices import PROBE_TIMEOUT, resolve as _resolve_device
    craft = _resolve_device("craft")
    compute_resolution = {"craft": {"device": craft.device, "reason": craft.reason,
                                    "qualified": craft.qualified}}
    if craft.reason == PROBE_TIMEOUT:
        log("compute: text localization runs on CPU because the accelerator probe "
            "TIMED OUT, not because none qualified; masks carry the CPU identity")
    sweep_dir = corpus / SWEEPS_SUBDIR / sweep_id
    sweep_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = sweep_dir / "manifest.jsonl"
    furniture_path = sweep_dir / "furniture.json"
    t_start = time.monotonic()
    started_at = _now()
    for k, v in _CHILD_ENV.items():
        os.environ.setdefault(k, v)
    # Packaging, not an answer: each child removes the pixel snapshots its
    # sealed run holds (`panel_reclaim`). Children inherit this environment.
    from . import panel_reclaim
    snapshot_level = snapshot_cleanup or panel_reclaim.level_from_env()
    if snapshot_level not in panel_reclaim.LEVELS:
        raise ValueError(f"snapshot_cleanup {snapshot_level!r}: expected one of "
                         f"{', '.join(panel_reclaim.LEVELS)}")
    os.environ[panel_reclaim.ENV] = snapshot_level
    if keep_inventory:
        os.environ[panel_reclaim.KEEP_INVENTORY_ENV] = "1"
    snapshot_policy = {"level": snapshot_level, "keep_inventory": bool(keep_inventory)}

    # ---- selection --------------------------------------------------------
    all_dirs = corpus_papers(corpus)
    selection: dict[str, Any] = {"corpus_papers": len(all_dirs)}
    dirs = list(all_dirs)
    if papers is not None:
        want = set(papers)
        chosen = set()
        missing = []
        for name in sorted(want):
            exact = [d for d in dirs if d.relative_to(corpus).as_posix() == name]
            matches = exact or [d for d in dirs if d.name == name]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous paper selector {name!r}; use a corpus-relative directory")
            if matches:
                chosen.add(matches[0])
            else:
                missing.append(name)
        dirs = [d for d in dirs if d in chosen]
        selection["named"] = len(want)
        selection["named_missing"] = missing
    if skip_sha:
        from .image_track import _file_sha256, _find_pdfs
        keep, skipped = [], []
        for d in dirs:
            main, _si, _id = _find_pdfs(d)
            if main is not None and _file_sha256(main) in set(skip_sha):
                skipped.append(d.name)
            else:
                keep.append(d)
        dirs = keep
        selection["skipped_by_sha"] = skipped

    # ---- acquisition: PMC figures for XML-only papers ---------------------
    # Before done-ness, so a paper whose figures just arrived has new inputs
    # (the PMC manifest joins `retain.inputs_digest`) and runs in this sweep.
    # NETWORK, so off in `run_sweep` itself (gate, complete, tests) and on by
    # default only in the `sweep` verb.
    if fetch_pmc_figures:
        from .pmc_figures import auto_fetch_missing
        selection["pmc_figure_fetch"] = auto_fetch_missing(dirs, log=log)

    # ---- furniture F0 -----------------------------------------------------
    # The corpus file (cumulative) plus whatever the indexes on disk still
    # show, plus an explicit file if given. See CORPUS_FURNITURE for why the
    # indexes alone are not enough after the first furniture pass.
    screen0 = corpus_furniture(all_dirs)
    f0 = set(load_corpus_furniture(corpus).get("sha256") or []) | set(screen0["sha256"])
    furniture_source = (f"corpus furniture file + screen of panel indexes "
                        f"({len(screen0['sha256'])} on disk)")
    if furniture_from:
        f0 |= load_furniture(Path(furniture_from))
        furniture_source += f" + {furniture_from}"
    atomic_write_text(furniture_path, json.dumps(
        {"min_papers": None, "sha256": sorted(f0), "source": furniture_source,
         "pass": 0}, indent=1))

    # ---- done-ness --------------------------------------------------------
    todo: list[Path] = []
    skipped_done = 0
    skipped_names: list[str] = []
    not_done_reasons: Counter = Counter()
    for d in dirs:
        if only_unrun and _retain.read_status(d) is not None:
            from ..history_runtime import preserve_image
            previous = preserve_image(d, "Reused detector output")
            if previous:
                history.reuse(eid, previous["id"])
            skipped_done += 1
            skipped_names.append(_rel(d, corpus))
            continue
        if force:
            todo.append(d)
            not_done_reasons["forced"] += 1
            continue
        done, reason = _retain.is_done(d, stamp, f0, retry_failed=retry_failed)
        if done:
            from ..history_runtime import preserve_image
            previous = preserve_image(d, "Reused detector output")
            if previous:
                history.reuse(eid, previous["id"])
            skipped_done += 1
            skipped_names.append(_rel(d, corpus))
        else:
            not_done_reasons[reason] += 1
            todo.append(d)
    if limit is not None:
        todo = todo[:max(0, int(limit))]
    # Largest first (longest-processing-time scheduling). A paper's source
    # bytes predict its child wall time (Spearman 0.73 on 602 internal collection
    # papers, 2026-10-13; the top size decile was 28% of all wall time), and
    # starting the big ones last left one job slot grinding while the rest
    # sat idle at the end of a run. Order of execution only: no answer and
    # no stamp depends on it.
    todo.sort(key=lambda d: (-_source_bytes(d), d.name))
    selection.update(selected=len(dirs), skipped_done=skipped_done,
                     # Named, so a benchmark can prove a skipped paper's
                     # stamped answer is the one this sweep stands behind.
                     skipped_done_papers=skipped_names,
                     not_done_reasons=dict(not_done_reasons),
                     to_run=len(todo))
    atomic_write_text(sweep_dir / "sweep.json", json.dumps(
        {"sweep_id": sweep_id, "started_at": started_at, "finished_at": None,
         "corpus": str(corpus), "flags": flags, "stamp": stamp,
         "panel_detector_resolution": resolution,
         "panel_classifier_resolution": classifier_resolution,
         "frozen_code": frozen_code,
         "compute_resolution": compute_resolution,
         "snapshot_cleanup": snapshot_policy,
         "selection": selection}, indent=1))
    log(f"image-sweep {sweep_id}: {len(all_dirs)} paper dir(s) in corpus, "
        f"{len(dirs)} selected, {skipped_done} already done, "
        f"{len(todo)} to run ({', '.join(f'{k} {v}' for k, v in sorted(not_done_reasons.items())) or 'nothing'})"
        f"; furniture F0 = {len(f0)} stream(s), {furniture_source}")

    # ---- run --------------------------------------------------------------
    rows: dict[str, dict] = {}
    # The model PATH is machine-local and not a stamp flag (the sha is); it
    # rides beside the flags only as far as the child's argv.
    from .within_parallel import available_cpus
    paper_jobs = min(jobs, max(1, len(todo)))
    # Every paper may ask for the whole budget: the run coordinator divides
    # slots between papers that are actually using them
    # (image_resources.FairShare). A static `cpus // paper_jobs` split left a
    # 180-panel paper's clone stage on one core while small papers finished
    # and their cores sat idle. Execution only; no stamp flag changes.
    per_paper_workers = image_workers or available_cpus()
    execution_resources = {"paper_jobs": paper_jobs, "image_workers": per_paper_workers,
                           "available_cpus": available_cpus(),
                           "sharing": "fair_share"}
    log(f"image execution: {paper_jobs} paper worker(s), up to {per_paper_workers} "
        f"within-paper CPU slots each, shared fairly between active papers")
    child_args = _child_args(dict(flags, panel_detector_onnx=onnx_path,
                                  panel_classifier_onnx=classifier_resolution["weights_path"]),
                             furniture_path, stamp, render_exhibits) + ("--image-workers", str(per_paper_workers))
    resource_path = sweep_dir / "execution_resources.json"
    atomic_write_text(resource_path, json.dumps(execution_resources, indent=2))
    bar = None
    if progress and todo:
        from ..progress import Progress
        bar = Progress(todo, desc="image sweep", every_s=20.0)
        bar.__enter__()

    def _append(row: dict) -> None:
        with manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()

    def _on_done(paper_dir: Path, rec: dict, *, rerun: bool = False) -> None:
        row = _row_from_record(paper_dir, corpus, rec, stamp, current_f,
                               rerun_for_furniture=rerun)
        rows[paper_dir.relative_to(corpus).as_posix()] = row
        _append(row)
        if bar is not None:
            bar.advance(paper_dir.name)

    current_f = f0
    if todo:
        asyncio.run(_run_papers([(d, child_args) for d in todo], jobs=jobs,
                                timeout_s=timeout_s, on_done=_on_done))
    if bar is not None:
        bar.__exit__(None, None, None)
        bar = None

    # ---- furniture pass 2 -------------------------------------------------
    furniture_summary: dict[str, Any] = {"f0": len(f0), "f1": None,
                                        "delta": 0, "reran": 0,
                                        "pass_ran": False}
    if furniture_pass:
        screen = corpus_furniture(all_dirs)
        f1 = f0 | set(screen["sha256"])
        delta = f1 - f0
        save_corpus_furniture(corpus, f1, screen, sweep_id)
        affected = [d for d in dirs if _retain.panel_shas(d) & delta]
        atomic_write_text(furniture_path, json.dumps(
            {**screen, "sha256": sorted(f1), "source": "screened after pass 1", "pass": 1},
            indent=1))
        furniture_summary.update(f1=len(f1), delta=len(delta),
                                 reran=len(affected), pass_ran=True)
        if affected:
            log(f"furniture pass: {len(delta)} new stream(s) in "
                f">= {screen['min_papers']} papers; re-running "
                f"{len(affected)} affected paper(s)")
            current_f = f1
            if progress:
                from ..progress import Progress
                bar = Progress(affected, desc="furniture re-run", every_s=20.0)
                bar.__enter__()
            asyncio.run(_run_papers(
                [(d, child_args) for d in affected], jobs=jobs,
                timeout_s=timeout_s,
                on_done=lambda d, r: _on_done(d, r, rerun=True)))
            if bar is not None:
                bar.__exit__(None, None, None)
                bar = None

    # ---- summary ----------------------------------------------------------
    summary = summarise(rows.values(), selection, furniture_summary,
                        wall_seconds=round(time.monotonic() - t_start, 1))
    summary.update(sweep_id=sweep_id, corpus=str(corpus), flags=flags,
                   stamp=stamp, started_at=started_at, finished_at=_now(),
                   # WHY this run typed panels, or did not. Recorded because
                   # the note used to be logged and nothing kept it, so a
                   # corpus swept without a typer could not say so afterwards.
                   panel_detector_resolution=resolution,
                   panel_classifier_resolution=classifier_resolution,
                   frozen_code=frozen_code,
                   compute_resolution=compute_resolution,
                   manifest=str(manifest_path), furniture_file=str(furniture_path))
    summary["snapshot_cleanup"] = {**snapshot_policy, **_snapshot_totals(rows.values())}
    if reclaim_workspaces:
        summary["workspace_reclaim"] = _reclaim_workspaces(corpus)
    log(render_summary(summary))
    log(_render_disk(summary))
    history.finish_execution(eid, "completed")
    if _state is not None:
        _state["finished"] = True
    # SYNC BEFORE WRITING sweep.json, AND SAY WHAT HAPPENED. This used to run
    # after the file was written, so `history_sync` was null in every
    # sweep.json ever produced and the log printed nothing -- a sweep whose
    # results never reached the database was indistinguishable from one whose
    # results did. That is exactly how the 2026-09-13 and 09-14 sweeps of
    # the embargoed 2026-09 corpus stayed invisible in the viewer while a stale run was
    # displayed as current: the push had failed (a NUL byte, then the jsonb
    # size cap) and the only record was .analysis_runs/sync_error.json.
    # "Finalization progress and shared-sync results must reach the CLI log."
    from ..history_db import try_sync
    summary["history_sync"] = sync_result = try_sync(corpus)
    state = sync_result.get("state")
    if state == "synced":
        log(f"database sync: SYNCED -- runs {sync_result.get('runs')}, "
            f"items {sync_result.get('items')}, reviews {sync_result.get('reviews')}"
            + (f"; publication: {sync_result['publication']}"
               if sync_result.get("publication") else ""))
    elif state in ("not_configured", "disabled"):
        log(f"database sync: NOT RUN ({state}) -- results are on disk only; the "
            "viewer will keep showing the previous run until `history-sync` is run")
    else:
        log(f"database sync: FAILED ({state}) -- {sync_result.get('error')}\n"
            "  results are on disk only; the viewer will keep showing the PREVIOUS "
            "run. Fix the cause and run `metascience history-sync <corpus>`.")
    # THIS MACHINE HAS THE CORPUS. The workbench resolves a paper's folder only
    # through a registered local root, and the only thing that registered one
    # was the full-pipeline path (`image_integration._notify`), so a corpus
    # swept from here synced its runs and then told its reviewer "Paper files
    # unavailable on this computer; register a local folder" (Dan, 2026-09-14,
    # on the Dickendesher thesis). Whatever the database sync did, the
    # directory we just read exists here: say so to the workbench.
    from .. import integration
    summary["local_root_notice"] = notice = integration.published(corpus)
    log(f"local root: {notice.get('state')} -- {corpus}"
        + (f" ({notice['detail']})" if notice.get("detail") else ""))
    atomic_write_text(sweep_dir / "sweep.json", json.dumps(summary, indent=1,
                                                           default=str))
    return summary



def _public_signature():
    """`run_sweep` presents the body's own parameters (minus the internal
    `_state`): callers and tests read its defaults with `inspect.signature`."""
    import inspect
    sig = inspect.signature(_run_sweep_body)
    return sig.replace(parameters=[p for name, p in sig.parameters.items() if name != "_state"])


run_sweep.__signature__ = _public_signature()

def _snapshot_totals(rows) -> dict[str, Any]:
    """Bytes the children's snapshot cleanup freed, and where it did not run."""
    freed, by_status, kept = 0, Counter(), 0
    for r in rows:
        c = r.get("snapshot_cleanup")
        if not isinstance(c, dict):
            if r.get("outcome") == "ran":
                by_status["not_recorded"] += 1
            continue
        by_status[str(c.get("status"))] += 1
        freed += int(c.get("freed_bytes") or 0)
        kept += int(c.get("kept_unsealed") or 0)
    return {"freed_bytes": freed, "papers_by_status": dict(by_status),
            "kept_unsealed_files": kept}


def _reclaim_workspaces(corpus: Path) -> dict[str, Any]:
    """Remove `.analysis_runs/work/` trees of sealed runs (`workspace_reclaim`,
    its default age floor). A failure is reported, never raised."""
    from ..analysis_runs import ARCHIVE
    from .. import workspace_reclaim
    root = corpus / ARCHIVE
    if not root.is_dir():
        return {"status": "no_archive"}
    try:
        plan = workspace_reclaim.plan(corpus)
        done = workspace_reclaim.apply(plan)
        return {"status": "applied", **{k: v for k, v in done.items() if not isinstance(v, list)}}
    except Exception as exc:  # noqa: BLE001 -- disk housekeeping must not fail a sweep
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def _render_disk(summary: dict) -> str:
    c = summary.get("snapshot_cleanup") or {}
    line = (f"snapshot cleanup ({c.get('level')}"
            + (", inventory kept" if c.get("keep_inventory") else "")
            + f"): {int(c.get('freed_bytes') or 0) / 1e9:.2f} GB freed; "
            + ", ".join(f"{k} {v}" for k, v in sorted((c.get("papers_by_status") or {}).items()))
            + (f"; {c['kept_unsealed_files']} unsealed file(s) kept" if c.get("kept_unsealed_files") else ""))
    w = summary.get("workspace_reclaim")
    if w:
        line += f"\nworkspace reclaim: {json.dumps(w, default=str)}"
    return line


def summarise(rows, selection: dict, furniture: dict,
              wall_seconds: float) -> dict[str, Any]:
    rows = list(rows)
    outcomes = Counter(str(r.get("outcome")) for r in rows)
    refused = Counter(str(r.get("refusal_subtype")) for r in rows
                      if r.get("outcome") == "refused")
    # Every outcome that is neither an answer nor the child's own refusal is a
    # failure, BY NAME -- including subtypes added after this was written, so
    # a new failure mode cannot fall out of the count by being unlisted.
    failed = Counter(str(r.get("refusal_subtype") or r.get("outcome")) for r in rows
                     if r.get("outcome") not in _retain.DONE_OUTCOMES)
    ran = [r for r in rows if r.get("outcome") == "ran"]
    fired = [r for r in ran if (r.get("n_duplicate_groups") or 0) > 0]
    per_tier: dict[str, dict] = {}
    for t in TIERS:
        papers_t = sum(1 for r in ran if (r.get("tiers") or {}).get(t))
        groups_t = sum(int((r.get("tiers") or {}).get(t) or 0) for r in ran)
        rate = papers_t / len(ran) if ran else None
        per_tier[t] = {"papers": papers_t, "groups": groups_t, "rate": rate,
                       "format_alarm": bool(rate is not None
                                            and len(ran) >= MIN_RAN_FOR_ALARM
                                            and rate > FORMAT_ALARM_RATE)}
    excluded: Counter = Counter()
    for r in rows:
        for k, v in (r.get("excluded_by_reason") or {}).items():
            excluded[k] += int(v)
    walls = sorted(float(r["wall_seconds"]) for r in rows
                   if isinstance(r.get("wall_seconds"), (int, float)))

    def _pct(p: float) -> float | None:
        if not walls:
            return None
        return walls[min(len(walls) - 1, int(p * len(walls)))]

    retained = Counter()
    for r in rows:
        for w in (r.get("retained") or []):
            retained[w] += 1
    coverage = _coverage_summary(ran)
    return {
        "selection": selection,
        "n_rows": len(rows),
        "outcomes": dict(outcomes),
        "refused_by_subtype": dict(refused),
        "failed_by_subtype": dict(failed),
        "fire_rate": {"denominator": "papers where the detector ran in this sweep",
                      "ran": len(ran), "fired": len(fired),
                      "rate": (len(fired) / len(ran)) if ran else None,
                      "per_tier": per_tier,
                      "format_alarm_threshold": FORMAT_ALARM_RATE,
                      "min_ran_for_alarm": MIN_RAN_FOR_ALARM,
                      "alarm_evaluable": len(ran) >= MIN_RAN_FOR_ALARM,
                      "any_alarm": any(v["format_alarm"] for v in per_tier.values())},
        "panels": {"harvested": sum(int(r.get("n_panels") or 0) for r in ran),
                   "eligible": sum(int(r.get("n_eligible") or 0) for r in ran),
                   "excluded_by_reason": dict(excluded)},
        "coverage": coverage,
        "retained": dict(retained),
        "retain_errors": sum(1 for r in rows if r.get("errors")),
        "furniture": furniture,
        "wall_seconds": wall_seconds,
        "per_paper_wall_s": {"p50": _pct(0.5), "p95": _pct(0.95)},
    }


def _coverage_summary(ran: list[dict]) -> dict[str, Any]:
    """Papers that RAN but did not examine everything, counted per cause.

    These were visible only inside each paper's output -- a sweep could read
    as complete while half its papers ran with an incomplete text-eligibility
    mask (MEASURED on gate f372b968: 297 of 572 embargoed-corpus papers, 74 of 157
    Masliah). `not_recorded` counts papers whose output predates the field.
    """
    def tally(key):
        recorded = [r for r in ran if r.get(key) is not None]
        return recorded, len(ran) - len(recorded)

    text, text_unrecorded = tally("text_exclusion_incomplete")
    by_consumer: Counter = Counter()
    for r in text:
        for consumer in r["text_exclusion_incomplete"]:
            by_consumer[consumer] += 1
    pairs, pairs_unrecorded = tally("pair_budget_truncated")
    tiers, tiers_unrecorded = tally("tiers_not_run")
    not_run: Counter = Counter()
    for r in tiers:
        for tier in r["tiers_not_run"]:
            not_run[tier] += 1
    return {
        "denominator": "papers where the detector ran in this sweep",
        "ran": len(ran),
        "text_exclusion_incomplete": {
            "papers": sum(1 for r in text if r["text_exclusion_incomplete"]),
            "by_consumer": dict(by_consumer), "not_recorded": text_unrecorded},
        "pair_budget_truncated": {
            "papers": sum(1 for r in pairs if r["pair_budget_truncated"]),
            "not_recorded": pairs_unrecorded},
        "harvest_truncated_by_budget": {
            "papers": sum(1 for r in ran if r.get("truncated_by_budget"))},
        "tiers_not_run": {
            "papers_by_tier": dict(not_run), "not_recorded": tiers_unrecorded,
            "note": "includes opt-in tiers this sweep did not request"},
    }


def _render_coverage(c: dict | None) -> list[str]:
    if not c:
        return []
    t, p = c["text_exclusion_incomplete"], c["pair_budget_truncated"]
    h, tiers = c["harvest_truncated_by_budget"], c["tiers_not_run"]
    incomplete = t["papers"] or p["papers"] or h["papers"]
    line = (f"coverage{' INCOMPLETE' if incomplete else ''}, denominator = {c['denominator']} "
            f"({c['ran']}): text-exclusion incomplete {t['papers']}"
            + (f" ({', '.join(f'{k} {v}' for k, v in sorted(t['by_consumer'].items()))})"
               if t["by_consumer"] else "")
            + f"; pair budget truncated {p['papers']}; harvest truncated {h['papers']}")
    unrecorded = {k: v for k, v in (("text exclusion", t["not_recorded"]),
                                    ("pair budget", p["not_recorded"]),
                                    ("tiers", tiers["not_recorded"])) if v}
    if unrecorded:
        line += ("; NOT RECORDED (older output, not complete): "
                 + ", ".join(f"{k} {v}" for k, v in unrecorded.items()))
    lines = [line]
    if tiers["papers_by_tier"]:
        lines.append("    tiers not run: " + ", ".join(
            f"{k} {v}" for k, v in sorted(tiers["papers_by_tier"].items()))
            + f" ({tiers['note']})")
    return lines


def render_summary(s: dict) -> str:
    sel = s["selection"]
    fr = s["fire_rate"]
    lines = [
        f"image-sweep {s.get('sweep_id', '')}: selected {sel.get('selected')} "
        f"paper(s); {sel.get('skipped_done')} skipped as done; "
        f"{s['n_rows']} row(s) this sweep"
        + (f" (not done: {', '.join(f'{k} {v}' for k, v in sorted((sel.get('not_done_reasons') or {}).items()))})"
           if sel.get("not_done_reasons") else ""),
        "outcomes: " + (", ".join(f"{k} {v}" for k, v in sorted(s["outcomes"].items())) or "none")
        + (f"; refused: {', '.join(f'{k} {v}' for k, v in sorted(s['refused_by_subtype'].items()))}"
           if s["refused_by_subtype"] else "")
        + (f"; FAILED: {', '.join(f'{k} {v}' for k, v in sorted(s['failed_by_subtype'].items()))}"
           if s["failed_by_subtype"] else ""),
        f"fire rate, denominator = {fr['denominator']}: "
        f"{fr['fired']} of {fr['ran']}"
        + (f" = {100 * fr['rate']:.1f}%" if fr["rate"] is not None else "")
        + ("" if fr.get("alarm_evaluable") else
           f"   (fewer than {fr.get('min_ran_for_alarm')} ran: a rate this "
           "small says nothing about the detector; no alarm evaluated)"),
    ]
    for t, v in fr["per_tier"].items():
        if v["papers"] or v["rate"] is not None:
            lines.append(f"    {t:22s} {v['papers']:5d} paper(s), {v['groups']:5d} group(s)"
                         + (f" = {100 * v['rate']:.1f}%" if v["rate"] is not None else "")
                         + ("   <-- FORMAT ALARM (> "
                            f"{100 * fr['format_alarm_threshold']:.0f}%)" if v["format_alarm"] else ""))
    lines.extend(_render_coverage(s.get("coverage")))
    p = s["panels"]
    lines.append(f"panels: {p['harvested']} harvested stream(s), {p['eligible']} eligible "
                 f"(sub-panels after segmentation count separately); excluded: "
                 + (", ".join(f"{k} {v}" for k, v in sorted(p["excluded_by_reason"].items(), key=lambda kv: -kv[1])[:8]) or "none"))
    lines.append("retained: " + (", ".join(f"{k} x{v}" for k, v in sorted(s["retained"].items())) or "nothing")
                 + (f"; {s['retain_errors']} paper(s) with retain errors" if s["retain_errors"] else ""))
    f = s["furniture"]
    lines.append(f"furniture: F0 {f.get('f0')} stream(s)"
                 + (f" -> F1 {f.get('f1')}; {f.get('reran')} paper(s) re-run for {f.get('delta')} new stream(s)"
                    if f.get("pass_ran") else " (second pass skipped)"))
    w = s["per_paper_wall_s"]
    lines.append(f"wall {s['wall_seconds']} s; per paper p50 {w['p50']} s / p95 {w['p95']} s; "
                 f"manifest -> {s.get('manifest', '')}")
    return "\n".join(lines)
