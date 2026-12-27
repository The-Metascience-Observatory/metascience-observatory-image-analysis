"""The ONE writer of per-paper image-track artefacts, and the stamp that says
what produced them.

Why a stamp. Nothing on disk used to record which flags or which detector
produced a given `image_duplication_findings.json`; the Masliah corpus mixed
results from segmented and unsegmented runs and nobody could tell them apart
without re-running. Every artefact written here carries a `sweep` block --
sweep id, detector fingerprint, flags, the furniture set AS IT APPLIED TO THIS
PAPER, and a digest of the inputs -- and `is_done` compares all of it, so a
resume re-runs exactly the papers whose answer could have changed and names
the reason for each.

Why the furniture digest is per paper. `furniture_sha256` acts only through
membership of a panel's `content_sha256` (image_analysis), so two furniture
sets that agree on THIS paper's panels are provably equivalent for it. That
is what makes the second furniture pass cheap: only papers that gained or
lost a furniture stream are re-run.

Why refusals delete. A result file or a review manifest that outlives the
run that produced it is a claim nobody is making any more --
`webapp_index.image_channel` reads the manifest BEFORE the status file, so a
stale manifest beside a fresh refusal reported the paper as `ran`.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..atomicio import atomic_write_text
from ..version import __version__
from .image_track import _file_sha256

#: The file `webapp_index.image_channel` reads to call a paper `ran`.
RESULT_NAME = "image_duplication_findings.json"
#: Written ALWAYS (ran or refused), under panels/, with the stamp.
STATUS_NAME = "image_track_status.json"
STATUS_REL = Path("panels") / STATUS_NAME
MANIFEST_REL = Path("panels") / "review" / "review_manifest.json"
#: The findings-v2 document of an image-only run lives in its own review
#: directory, so `db_push.push_paper` and `webapp_index.review_dirs` (both
#: glob `forensic_review*`) find it without special-casing.
V2_DIRNAME = "forensic_review_image"
V2_DOC = "findings.v2.json"
V2_META = "run_meta.json"
#: A fetched PMC figure set changes the inputs; its manifest is hashed.
PMC_MANIFEST_REL = Path("pmc_figures") / "manifest.json"
#: The adjudicator's copy of the detector's UNJUDGED answer. Derived from
#: the result file and valid only for the run that wrote it -- so the
#: writer deletes it whenever it writes a new answer. MEASURED 2026-09-02:
#: a detector change re-ran 907 papers, the pristine copies from the
#: earlier run survived, the next adjudication judged those stale groups
#: and wrote them BACK over the fresh result on 176 papers.
PRISTINE_NAME = "image_duplication_findings.pre_adjudication.json"

#: The parent's failure outcomes, recorded as `refusal_subtype` in the
#: status file beside the child's own refusal enum. Disjoint from it by test.
#: The two packaging outcomes (2026-10-01) are failures of the work AROUND
#: detection -- snapshot, render, archive, publish -- under its own watchdog.
TRACK_FAILURES = ("track_timeout", "track_crashed", "track_output_invalid",
                  # The detector on disk changed while the child ran
                  # (`track_launcher.py`): its answer was never published.
                  "code_changed",
                  "packaging_timeout", "packaging_failed")
DONE_OUTCOMES = ("ran", "refused")

#: What the detector fingerprint covers: the harvest, the detector, the
#: masks and the driver -- the code that decides a paper's ANSWER. NOT this
#: writer: a change to how the answer is packaged does not change the
#: answer, and including retain.py here turned a one-line writer fix into a
#: 907-paper re-run plus a 200-paper re-adjudication (2026-09-02). Consumers
#: tolerate a missing field in an older file instead.
FINGERPRINT_FILES = ("pdf_occurrences.py", "pdf_deliveries.py", "source_staging.py", "panels.py", "figure_identity.py",
                     "image_analysis.py", "chrome_mask.py", "text_support.py",
                     "text_regions.py", "prepared_images.py", "sample_validity.py", "../extraction/ocr.py", "source_identity.py", "figure_sources.py",
                     "constants.py", "image_track.py",
                     # The rendered-region channel compares the crops this
                     # module produces, so its geometry decides an answer.
                     "../extraction/figures.py",
                     # The intra-panel clone tier. A detector change IS an
                     # answer change, whether or not the flag is on.
                     "copy_move.py", "copy_move_hybrid.py", "clone_regions.py", "clone_identity.py", "clone_gate.py", "search_checkpoint.py", "within_parallel.py", "copy_move_dense.py", "zoom_context.py", "shared_inventory.py", "feature_store.py", "exhaustive_pairs.py", "comparison_worker.py",
                     # Measured identities and document-scoped passages decide
                     # whether a pair remains evidence or explained context.
                     "evidence.py", "figure_context.py", "panel_identity.py",
                     # The learned panel splitter/typer (same rule). The MODEL
                     # FILE is data, not code: its sha256 is a stamp FLAG
                     # (`panel_detector_weights_sha256`), not part of this.
                     "panel_detector.py",
                     # The channel/overlay measurement behind the
                     # `channel_overlay_reshow` demotion: a detector answer.
                     "channel_overlay.py",
                     # With `adjacent_caption_labels` on, its pointer regex
                     # decides figure labels (2026-09-14).
                     "caption_context.py",
                     # Tier 6: masked-NCC translation search between
                     # siblings (`shared_field_overlap`).
                     "overlap_field.py",
                     # The exact cross-paper descriptor gate decides which
                     # pairs reach the verifier (2026-10-01).
                     "pair_prefilter.py", "../compute/match.py", "../compute/overlap.py",
                     # Which supplements are peer-review or source-data
                     # files decides the `supplement_reshow` demotion.
                     "document_role.py",
                     # The typed-chart demotion and the preprocessing that
                     # decides the classifier's scores (2026-11-24). The MODEL
                     # FILE is data: `panel_classifier_weights_sha256`.
                     "panel_types/gate.py", "panel_types/model.py")
#: Fingerprinted files that live in the toolkit since the general modules
#: moved there (2026-10-16): the OCR seam serves the statistical pipeline too.
#: The NAME key is unchanged and the bytes are the same, so the fingerprint
#: value is unchanged; only where the bytes are read from differs. A literal,
#: because `frozen_code.disk_fingerprint` reads it from this file's source.
HOST_FINGERPRINT_FILES = {"../extraction/ocr.py": "extraction/ocr.py"}


def host_source_root() -> Path:
    """`src/forensic_metascience_ai_toolkit` of the installed toolkit, found without
    importing anything beyond its (import-light) package `__init__`."""
    import importlib.util
    spec = importlib.util.find_spec("forensic_metascience_ai_toolkit")
    return Path(list(spec.submodule_search_locations)[0]).resolve()


def fingerprint_source(name: str, here: Path | None = None) -> Path:
    """The file whose bytes a `FINGERPRINT_FILES` entry stands for."""
    if name in HOST_FINGERPRINT_FILES:
        return host_source_root() / HOST_FINGERPRINT_FILES[name]
    return (here or Path(__file__).resolve().parent) / name


#: The flags that change a paper's answer. `render_exhibits` is not one.
#: `panel_detector` is "gutter" or "learned"; the weights sha is "" unless
#: learned, so a gutter stamp never depends on which model file is around.
#: `reassemble_tiles` adds `tile_composite` panels to the pool, so a sweep
#: with it on and one with it off are different answers. `keypoint_mode`
#: changes which correspondences the transformed tier verifies
#: (`image_analysis.KEYPOINT_MODES`), so two sweeps differing only in it
#: are different answers too.
STAMP_FLAGS = ("segment_montages", "include_supplements", "max_panels",
               "emit_v2", "rendered_regions", "copy_move", "clone_engine", "max_pairs",
               "panel_detector", "panel_detector_weights_sha256",
               "reassemble_tiles", "keypoint_mode",
               # Low-texture panels reaching the keypoint tier changes which
               # pairs exist to be compared (Dan's recall-first policy,
               # 2026-09-11); measured on RSIID: pairs found 66 -> 80 of 440.
               "low_texture_keypoints",
               # A verified larger rendition supplying pixels to the
               # transformed/clone tiers changes what those tiers see; the
               # byte tiers and identity are untouched (2026-09-14).
               "hires_pixels",
               # A figure label licensed by a "(see figure on previous page)"
               # caption on the next page changes which figure a placement
               # belongs to, hence figure attribution and spans_figures.
               "adjacent_caption_labels",
               # 1-bit /ImageMask streams of figure size harvested as
               # `stencil_art` panels: more panels in the pool (2026-09-14).
               "stencil_art",
               # The typed-chart demotion (`panel_types/gate.py`, 2026-11-24):
               # `learned` turns standing matches between charts into context,
               # and a different model file can decide differently.
               "panel_classifier", "panel_classifier_weights_sha256")

_EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _mint_run_uid(paper_id: str, analysed_at: str) -> str:
    """Identical to `parallel._mint_run_uid` (pinned by test); copied so the
    child never imports the paid pipeline."""
    h = hashlib.sha256(f"{paper_id}\x1f{analysed_at}".encode()).hexdigest()
    return f"r_{h[:16]}"


@lru_cache(maxsize=None)
def detector_fingerprint() -> str:
    """sha256 over the source of the files that decide a paper's answer.
    The release number moves monthly; the detector moves daily."""
    return fresh_detector_fingerprint()


def fresh_detector_fingerprint() -> str:
    """Read source bytes now, for detecting edits during a long-running gate."""
    h = hashlib.sha256()
    here = Path(__file__).resolve().parent
    for name in FINGERPRINT_FILES:
        h.update(name.encode())
        h.update(fingerprint_source(name, here).read_bytes())
    return h.hexdigest()


def inputs_digest(paper_dir: Path) -> str:
    """Hash source documents, supplement containers and delivered figure bytes.
    Any change re-runs the paper; a file that cannot be read hashes as the
    literal string 'unreadable', never as equal to another unreadable one."""
    paper_dir = Path(paper_dir)
    h = hashlib.sha256()
    for p in sorted(paper_dir.glob("*.pdf")):
        try:
            size = p.stat().st_size
        except OSError:
            size = -1
        h.update(f"{p.name}\x1f{size}\x1f{_file_sha256(p) or 'unreadable:' + p.name}\n".encode())
    pm = paper_dir / PMC_MANIFEST_REL
    if pm.is_file():
        h.update(b"pmc\x1f")
        h.update(_file_sha256(pm).encode() if _file_sha256(pm) else b"unreadable")
    # The publisher manifest joins the digest with the harvest that consumes
    # it (2026-09-14): a fetch that adds renders re-runs the paper, exactly
    # as a PMC fetch does. Papers without one hash as before.
    pub = paper_dir / "publisher_figures" / "manifest.json"
    if pub.is_file():
        h.update(b"publisher\x1f")
        h.update(_file_sha256(pub).encode() if _file_sha256(pub) else b"unreadable")
    # Manifests are claims, not proof that their image bytes stayed unchanged.
    # Hash the actual deliveries and every supplement file the harvester reads;
    # never walk panels/ or re-ingest our own generated image inventory.
    from .shared_inventory import source_files
    extras = source_files(paper_dir) - set(paper_dir.glob("*.pdf"))
    extras.discard(pm)
    extras.discard(pub)
    for path in sorted(extras):
        if path.is_file():
            relative = path.relative_to(paper_dir).as_posix()
            h.update(f"source\x1f{relative}\x1f{_file_sha256(path) or 'unreadable'}\n".encode())
    return h.hexdigest()


def panel_shas(paper_dir: Path) -> set[str]:
    """Hashes eligible for comparison, excluding preserved diagnostic parents/aliases."""
    idx = Path(paper_dir) / "panels" / "panel_index.json"
    try:
        obj = json.loads(idx.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return {str(p.get("content_sha256")) for p in (obj.get("panels") or [])
            if isinstance(p, dict) and p.get("content_sha256") and not p.get("skip_reason")}


def furniture_effective_digest(furniture: set[str] | None,
                               shas: set[str]) -> str:
    hit = sorted((furniture or set()) & shas)
    if not hit:
        return _EMPTY_SHA
    return hashlib.sha256("\n".join(hit).encode()).hexdigest()


def _active_experiments() -> list[str]:
    from .image_analysis import active_experiments
    return list(active_experiments())


def make_stamp(sweep_id: str, flags: dict[str, Any]) -> dict[str, Any]:
    """The part of the stamp that is the same for every paper of a sweep."""
    # Older API callers explicitly retain the historical engine and pair budget.
    flags = {"clone_engine": "legacy", "max_pairs": None,
             "panel_classifier": "off", "panel_classifier_weights_sha256": "", **flags}
    missing = [k for k in STAMP_FLAGS if k not in flags]
    if missing:
        raise ValueError(f"stamp flags missing {missing}")
    from .text_support import signature
    from .text_regions import signature as localization_signature, policy as localization_policy, CONSUMERS
    from ..compute.devices import resolve
    return {
        "panel_execution": resolve('panel').identity() if flags.get('panel_detector') == 'learned' else None,
        "text_support": signature(),
        "text_localization": {"signature": localization_signature(), "policies": {name: localization_policy(name) for name in CONSUMERS}},
        "sweep_id": sweep_id,
        "detector": {"release": __version__,
                     "fingerprint": detector_fingerprint(),
                     "files": list(FINGERPRINT_FILES)},
        "flags": {k: flags[k] for k in STAMP_FLAGS},
        # Recall levers under measurement (`image_analysis.EXPERIMENTS`),
        # read from the environment the children inherit. Empty for the
        # shipped defaults.
        "experiments": _active_experiments(),
    }


def complete_stamp(stamp: dict, paper_dir: Path, furniture: set[str] | None,
                   outcome: str, wall_seconds: float | None) -> dict[str, Any]:
    """The per-paper half: what the inputs and the furniture were, and how
    it ended."""
    return {
        **stamp,
        "furniture_effective_digest": furniture_effective_digest(
            furniture, panel_shas(paper_dir)),
        "inputs_digest": inputs_digest(paper_dir),
        "outcome": outcome,
        "completed_at": _now(),
        "wall_seconds": wall_seconds,
    }


def read_status(paper_dir: Path) -> dict | None:
    try:
        obj = json.loads((Path(paper_dir) / STATUS_REL).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _without_driver(obj):
    """`obj` with every execution `runtime.driver` removed, for the stale check.

    A GPU driver update (an unattended NVIDIA point release, 580.196.07 ->
    580.196.11 on 2026-11-25) changed no package, model, device or code, yet
    made every retained paper `stale:text_localization`. The driver stays in
    the stamp as a record, and the compute qualifications still key on it, so
    a new driver must re-qualify before `auto` uses the GPU at all. Only the
    resume decision ignores it.
    """
    if isinstance(obj, dict):
        out = {}
        for key, val in obj.items():
            if key == "runtime" and isinstance(val, dict):
                val = {k: v for k, v in val.items() if k != "driver"}
            out[key] = _without_driver(val)
        return out
    if isinstance(obj, list):
        return [_without_driver(v) for v in obj]
    return obj


def is_done(paper_dir: Path, stamp: dict, furniture: set[str] | None,
            retry_failed: bool = True) -> tuple[bool, str]:
    """Is this paper's retained answer the one THIS sweep would produce?

    Returns (done, reason). Every False carries the reason the sweep prints
    as a count -- `no_status`, `unstamped`, `failed`, `unfinished`,
    `stale:detector`, `stale:text_localization`, `stale:panel_execution`,
    `stale:text_support`, `stale:flags`, `stale:experiments`, `stale:inputs`,
    `stale:furniture`, `result_missing`, `result_mismatch`.
    """
    paper_dir = Path(paper_dir)
    st = read_status(paper_dir)
    if st is None:
        return False, "no_status"
    sw = st.get("sweep")
    if not isinstance(sw, dict):
        return False, "unstamped"
    outcome = sw.get("outcome")
    if outcome in TRACK_FAILURES:
        return (not retry_failed), "failed"
    if outcome not in DONE_OUTCOMES:
        return False, "unfinished"
    if (sw.get("detector") or {}).get("fingerprint") != stamp["detector"]["fingerprint"]:
        return False, "stale:detector"
    if _without_driver(sw.get("text_localization")) != _without_driver(
            stamp.get("text_localization")):
        return False, "stale:text_localization"
    if _without_driver(sw.get("panel_execution")) != _without_driver(
            stamp.get("panel_execution")):
        return False, "stale:panel_execution"
    if sw.get("text_support") != stamp.get("text_support"):
        return False, "stale:text_support"
    if sw.get("flags") != stamp["flags"]:
        return False, "stale:flags"
    if (sw.get("experiments") or []) != (stamp.get("experiments") or []):
        return False, "stale:experiments"
    if sw.get("inputs_digest") != inputs_digest(paper_dir):
        return False, "stale:inputs"
    if sw.get("furniture_effective_digest") != furniture_effective_digest(
            furniture, panel_shas(paper_dir)):
        return False, "stale:furniture"
    if outcome == "ran":
        try:
            res = json.loads((paper_dir / RESULT_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False, "result_missing"
        if (res.get("sweep") or {}).get("sweep_id") != sw.get("sweep_id"):
            return False, "result_mismatch"
    return True, "done"


def _unlink(path: Path, errors: list[str]) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        errors.append(f"unlink {path.name}: {type(exc).__name__}: {exc}")


def _drop_stale(paper_dir: Path, errors: list[str], *, result: bool = True,
                manifest: bool = True, v2: bool = True,
                pristine: bool = True) -> None:
    if pristine:
        # A new answer (or refusal) makes every judgement of the old one
        # moot; the copy the adjudicator judges must go with it.
        _unlink(paper_dir / PRISTINE_NAME, errors)
    if result:
        _unlink(paper_dir / RESULT_NAME, errors)
    if manifest:
        _unlink(paper_dir / MANIFEST_REL, errors)
    if v2:
        _unlink(paper_dir / V2_DIRNAME / V2_DOC, errors)
        _unlink(paper_dir / V2_DIRNAME / V2_META, errors)


def _write_json(path: Path, obj: Any, errors: list[str], wrote: list[str],
                rel: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(obj, indent=1, default=str))
        wrote.append(rel)
    except OSError as exc:
        errors.append(f"write {rel}: {type(exc).__name__}: {exc}")


def retain_paper(paper_dir: Path, envelope: dict, stamp: dict,
                 furniture: set[str] | None,
                 render_exhibits: bool = True) -> dict[str, Any]:
    """Write everything a completed child run leaves behind. Called INSIDE
    the child (under `--retain`), so a crash while writing is the child's.

    Returns {"outcome", "wrote": [...], "errors": [...]} -- an error is
    recorded, never raised, and never silently absent.
    """
    paper_dir = Path(paper_dir)
    status = dict(envelope.get("status") or {})
    result = envelope.get("result") or {}
    ran = bool(status.get("ran"))
    outcome = "ran" if ran else "refused"
    full = complete_stamp(stamp, paper_dir, furniture, outcome,
                          status.get("wall_seconds"))
    wrote: list[str] = []
    errors: list[str] = []
    (paper_dir / "panels").mkdir(parents=True, exist_ok=True)

    if ran:
        _unlink(paper_dir / PRISTINE_NAME, errors)
        _write_json(paper_dir / RESULT_NAME, {**result, "sweep": full},
                    errors, wrote, RESULT_NAME)
        n_groups = int(result.get("n_duplicate_groups") or 0)
        if render_exhibits and n_groups:
            try:
                from .review_media import render_review_media
                # The isolated new-run path already rendered before archiving.
                # Compatibility retention must not repeat that work.
                if not (status.get("review_media") and (paper_dir / MANIFEST_REL).is_file()):
                    render_review_media(paper_dir, result, render_videos=False)
                wrote.append(str(MANIFEST_REL))
            except Exception as exc:  # noqa: BLE001 -- recorded, not raised
                errors.append(f"review_manifest: {type(exc).__name__}: {exc}")
        else:
            # No fired group (or exhibits not asked for): a manifest from an
            # earlier run would otherwise still say there were.
            _drop_stale(paper_dir, errors, result=False, manifest=True, v2=False)
        if stamp["flags"].get("emit_v2") and "findings_rows_v2" in envelope:
            try:
                write_v2_document(paper_dir, envelope, full)
                wrote.append(f"{V2_DIRNAME}/{V2_DOC}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"findings.v2: {type(exc).__name__}: {exc}")
                _drop_stale(paper_dir, errors, result=False, manifest=False)
        else:
            _drop_stale(paper_dir, errors, result=False, manifest=False)
    else:
        _drop_stale(paper_dir, errors)

    _write_json(paper_dir / STATUS_REL, {**status, "sweep": full},
                errors, wrote, str(STATUS_REL))
    return {"outcome": outcome, "wrote": wrote, "errors": errors}


def retain_failure(paper_dir: Path, stamp: dict, outcome: str, detail: str,
                   furniture: set[str] | None,
                   wall_seconds: float | None) -> dict[str, Any]:
    """The PARENT's record of a child that timed out, crashed, or returned
    garbage. There is no envelope; the status says so and every artefact a
    previous run left is removed, because none of it is this run's answer."""
    if outcome not in TRACK_FAILURES:
        raise ValueError(f"not a track failure: {outcome!r}")
    paper_dir = Path(paper_dir)
    full = complete_stamp(stamp, paper_dir, furniture, outcome, wall_seconds)
    wrote: list[str] = []
    errors: list[str] = []
    (paper_dir / "panels").mkdir(parents=True, exist_ok=True)
    _drop_stale(paper_dir, errors)
    _write_json(paper_dir / STATUS_REL,
                {"ran": False, "refusal_subtype": outcome, "detail": detail,
                 "wall_seconds": wall_seconds, "sweep": full},
                errors, wrote, str(STATUS_REL))
    return {"outcome": outcome, "wrote": wrote, "errors": errors}


def write_v2_document(paper_dir: Path, envelope: dict, stamp_full: dict) -> Path:
    """The minimal valid findings-v2 document of an image-only run, in its
    own `forensic_review_image/` directory, beside a `run_meta.json` whose
    `stages.image_forensics` is what `webapp_index.image_channel` reads
    first and whose `analysed_at` is what `corpus_stats` orders by.

    `db_push.push_run` derives `kind="image_track"` from the channels block
    (tool_expert did not run, image_forensics ran); `adjudication.ran` is
    False, so the run pushes as `partial` with provisional, quarantined
    severities -- which is what it is.
    """
    from .. import findings_v2 as fv2

    paper_dir = Path(paper_dir)
    paper_id = paper_dir.name
    status = envelope.get("status") or {}
    rows = [r for r in (envelope.get("findings_rows_v2") or [])
            if isinstance(r, dict)]
    analysed_at = str(stamp_full.get("completed_at") or _now())
    run_id = _mint_run_uid(paper_id, analysed_at)
    try:
        metadata = json.loads((paper_dir / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        metadata = None
    absent = ("did_not_run",
              "image-only sweep: the numeric pipeline was not run on this paper")
    doc = {
        "schema_version": "2.0",
        "paper_id": paper_id,
        "run_id": run_id,
        "paper_metadata": fv2.paper_metadata_projection(metadata),
        "channels": fv2.channels_block(
            tool_expert=absent, science_error=absent,
            image_forensics=("ran", str(status.get("detail") or "")),
            tortured_phrases=absent),
        "findings": rows,
        "adjudication": {
            "ran": False,
            "skipped_reason": ("image-only sweep: no adjudicator ran; every "
                               "severity is provisional and quarantined"),
        },
    }
    # No `producer_constraint_problems`: the v2 schema is closed
    # (additionalProperties: false) and does not list it, and this document
    # is validated against that schema by test. Rows here are builder-written
    # (`_findings_rows_v2`), so the constraint check has nothing to catch.
    stage = {
        "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0,
        "ran": True, "is_error": False,
        "error_subtype": "ran_findings" if rows else "ran_clean",
        "return_code": 0, "wall_seconds": status.get("wall_seconds"),
        "n_findings_injected": len(rows), "detail": status.get("detail", ""),
        "refusal_subtype": None,
        "truncated_by_budget": bool(status.get("truncated_by_budget")),
        "n_panels": status.get("n_panels"), "n_eligible": status.get("n_eligible"),
        "tiers_run": status.get("tiers_run"),
        "tiers_not_run": status.get("tiers_not_run"),
    }
    pipeline_record = envelope.get("pipeline_record")
    if pipeline_record is not None:
        # Retain the screened execution contract, including incomplete coverage.
        # Deterministic sweep callers continue to use the original envelope.
        for key in ("ran", "is_error", "error_subtype", "execution_status", "detail",
                    "coverage", "limitations", "cost_usd", "input_tokens",
                    "output_tokens", "wall_seconds", "n_findings_injected"):
            if key in pipeline_record:
                stage[key] = pipeline_record[key]
        doc["channels"]["image_forensics"]["detail"] = stage["detail"]
    run_meta = {
        "paper_id": paper_id, "mode": "image_sweep", "schema_version": "2.0",
        "run_id": run_id, "analysed_at": analysed_at, "version": __version__,
        "stages": {"image_forensics": stage},
        "total_cost_usd": 0.0,
        "sweep": stamp_full,
    }
    out = paper_dir / V2_DIRNAME
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out / V2_DOC, json.dumps(doc, indent=1, default=str))
    atomic_write_text(out / V2_META, json.dumps(run_meta, indent=1, default=str))
    return out / V2_DOC
