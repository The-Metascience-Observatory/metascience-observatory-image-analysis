"""Independent per-paper image pipeline: detection, screening, and handoff.

`run` is also usable without the numeric/science analysts. Existing detector
artifacts and the evidence-versioned screening ledger remain authoritative.
Shared subprocess/model execution and its guards stay in the common runtime.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_IMAGE_TRACK_TIMEOUT_DEFAULT = 600.0


def image_track_command(paper_dir: Path,
                        extra_args: tuple[str, ...] = ()) -> list[str]:
    """The child invocation. `METASCIENCE_IMAGE_PYTHON` may point at an
    interpreter that carries the image dependencies (pyproject's `images`
    extra) when the pipeline's own interpreter does not. `extra_args` is how
    the corpus sweep (and, once gated, `analyze --segment-montages`) reach
    the child's additive flags; the default invocation is unchanged."""
    py = os.environ.get("METASCIENCE_IMAGE_PYTHON") or sys.executable
    # The launcher runs `image_track.main` with these exact arguments, behind
    # a check that the detector on disk is the one the stamp names, before,
    # during and after the paper (`track_launcher.py`).
    return [py, "-m", "metascience_observatory_image_analysis.image_forensics.track_launcher",
            str(paper_dir), "--json", *extra_args]


def classify_code_change(record: dict) -> dict:
    """A child the launcher stopped because the detector changed under it is
    the named failure `code_changed`, not a generic crash: the remedy differs
    (freeze the code; the paper itself is fine), and `retain.TRACK_FAILURES`
    makes the next run redo it."""
    from .track_launcher import CODE_CHANGED_EXIT, CODE_CHANGED_MARKER, SUBTYPE
    # `packaging_failed` too: the launcher's guards around publishing run
    # AFTER the detection-complete marker, so the toolkit files that exit as a
    # packaging failure (2026-12-02 review) -- it is still a code change.
    if (record.get("error_subtype") in ("track_crashed", "packaging_failed")
            and record.get("return_code") == CODE_CHANGED_EXIT
            and CODE_CHANGED_MARKER in str(record.get("detail") or "")):
        record["error_subtype"] = SUBTYPE
        record["detail"] = ("detector code changed while this paper ran; its answer was "
                            "not published under the stamp. " + str(record["detail"]))
    return record


def validate_image_track_output(obj) -> tuple[dict, list[dict]]:
    from ..runtime import _validate_track_output
    return _validate_track_output(obj, technique="image_duplication",
                                  label="image_track")


async def run_image_child(paper_dir: Path, extra_args: tuple[str, ...],
                          timeout_s: float, **kwargs) -> dict:
    """One image child, with a deadline covering detection rather than encoding."""
    import tempfile
    from ..runtime import _run_forensic_track

    with tempfile.TemporaryDirectory(prefix="image-detection-phase-") as tmp:
        return classify_code_change(await _run_forensic_track(
            image_track_command(paper_dir, extra_args), timeout_s,
            validate_image_track_output, label="image track",
            unexamined="The paper's panels are UNEXAMINED",
            detection_complete=Path(tmp) / "complete",
            stream_stderr="--image-workers" in extra_args, **kwargs))


from .image_resources import managed_run


@managed_run
async def run_detection(paper_dir: Path, timeout_s: float | None = None,
                        verbose: bool = False, on_progress=None,
                        segment_montages: bool = True,
                        panel_detector: str = "auto",
                        panel_detector_onnx: str | None = None,
                        reassemble_tiles: bool = False,
                        keypoint_mode: str = "plain",
                        low_texture_keypoints: bool = True) -> dict:
    """The image-track client: `_run_forensic_track` with the image
    constants. See that function and `image_forensics/image_track.py` for the contract.

    `segment_montages` splits multi-panel figures so a duplication BETWEEN
    panels of one composite is visible. Default ON since v1.52.0 under the
    recall-first policy (Dan, 2026-09-11): a look-alike is cheap to skim in
    the workbench, a missed duplication is never seen. The earlier OFF
    rested on the 20% transformed_match alarm (23.8% measured 2026-09-02),
    a format-detection alarm, not the decision rule. The flags are recorded
    on the stage record so run_meta says which configuration produced the
    rows."""
    from ..runtime import _track_timeout

    if timeout_s is None:
        timeout_s = _track_timeout("METASCIENCE_IMAGE_TIMEOUT",
                                   _IMAGE_TRACK_TIMEOUT_DEFAULT)
    extra: tuple[str, ...] = ("--segment-montages",) if segment_montages else ()
    if segment_montages:
        extra += ("--panel-detector", str(panel_detector))
        if panel_detector_onnx:
            extra += ("--panel-detector-onnx", str(panel_detector_onnx))
    if reassemble_tiles:
        extra += ("--reassemble-tiles",)
    extra += ("--keypoint-mode", str(keypoint_mode))
    extra += ("--low-texture-keypoints" if low_texture_keypoints else "--no-low-texture-keypoints",)
    record = await run_image_child(paper_dir, extra, timeout_s,
                                   verbose=verbose, on_progress=on_progress)
    record["flags"] = {"segment_montages": bool(segment_montages),
                       "panel_detector": panel_detector if segment_montages else "gutter",
                       "reassemble_tiles": bool(reassemble_tiles),
                       "keypoint_mode": str(keypoint_mode),
                       "low_texture_keypoints": bool(low_texture_keypoints)}
    return record


def coverage_limitations(status: dict) -> list[str]:
    """The detector's own coverage gaps, as report limitations. Shared by
    `run` and by a host that runs detection without AI review, so the two
    cannot describe one detector differently."""
    out: list[str] = []
    for consumer, coverage in (status.get('text_exclusion_coverage') or {}).items():
        if coverage.get('status') == 'incomplete':
            out.append(
                f"Image {consumer} processing incomplete: required text eligibility unavailable "
                f"for {len(coverage.get('incomplete') or [])} panel(s).")
    if status.get("visibility_unresolved"):
        out.append(
            f"Image detection coverage is partial: visibility could not be verified for "
            f"{status['visibility_unresolved']} resource record(s); those images were not compared.")
    if status.get("truncated_by_budget"):
        out.append("Image detection coverage is partial: harvest truncated by budget.")
    if status.get("supplements_not_compared"):
        out.append("Image detection coverage is partial: supplements not compared.")
    for tier in status.get("tiers_not_run") or []:
        if tier.get("tier") == "transformed_match":
            out.append(
                "Image detection coverage is partial: transformed matches could not be checked. "
                + str(tier.get("reason") or "engine unavailable"))
    return out


def disabled_record() -> dict:
    return {
        "ran": False, "is_error": False, "execution_status": "disabled",
        "error_subtype": "disabled", "detail": "image pipeline disabled",
        "findings": [], "findings_rows": [], "output": None,
        "coverage": {}, "limitations": [], "n_findings_injected": 0,
        "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0,
        "wall_seconds": 0.0,
    }


async def run(paper_dir: str | Path, timeout_s: float | None = None,
              verbose: bool = False, on_progress=None,
              segment_montages: bool = True,
              panel_detector: str = "auto",
              panel_detector_onnx: str | None = None,
              reassemble_tiles: bool = False,
              keypoint_mode: str = "plain",
              low_texture_keypoints: bool = True) -> dict:
    """Return screened v2 findings plus explicit execution/coverage facts.

    Detector failures and incomplete screens do not erase other analysts' work.
    Cancellation propagates to the active child through the shared runtime.
    The detector timeout and screening policy retain their existing defaults.
    """
    started = time.monotonic()
    record = disabled_record()
    record.update(execution_status="failed", error_subtype="image_pipeline_failed", detail="")
    paper_dir = Path(paper_dir)
    try:
        from .screening import screen_paper_result

        record.update(await run_detection(
            paper_dir, timeout_s=timeout_s, verbose=verbose,
            on_progress=on_progress, segment_montages=segment_montages,
            panel_detector=panel_detector,
            panel_detector_onnx=panel_detector_onnx,
            reassemble_tiles=reassemble_tiles,
            keypoint_mode=keypoint_mode,
            low_texture_keypoints=low_texture_keypoints))
        status = (record.get("output") or {}).get("status") or {}
        record["coverage"] = {"detection": status, "screening": {}}
        if not record.get("ran"):
            record["limitations"].append(
                "Image analysis failed or could not run: "
                + str(record.get("detail") or record.get("error_subtype")))
            return record
        record["execution_status"] = "incomplete"
        result = (record.get("output") or {}).get("result")
        if not isinstance(result, dict):
            raise ValueError("image detector returned no result object")
        record["findings"] = await screen_paper_result(
            paper_dir, result, coverage=record["coverage"]["screening"])
        record["n_findings_injected"] = len(record["findings"])
        unresolved = record["coverage"]["screening"]["n_unresolved"]
        if unresolved:
            record["limitations"].append(
                f"Image AI screening incomplete: {unresolved} of "
                f"{record['coverage']['screening']['n_candidates']} candidate(s) "
                "remain unresolved and unpublished.")
        record["limitations"].extend(coverage_limitations(status))
        if not record["limitations"]:
            record["execution_status"] = "completed"
        return record
    except Exception as exc:  # noqa: BLE001 -- preserve the other analysis branches
        record.update(is_error=True, error_subtype="image_pipeline_failed")
        record["limitations"].append(
            f"Image analysis {record['execution_status']}; image candidates unpublished: "
            f"{type(exc).__name__}: {exc}")
        return record
    finally:
        record["wall_seconds"] = round(time.monotonic() - started, 2)
        screening = record["coverage"].get("screening", {})
        detail = [f"Image pipeline {record['execution_status']}", record.get("detail", "")]
        if "n_candidates" in screening:
            detail.append(f"{screening['n_candidates']} candidate(s); "
                          f"{screening['n_unresolved']} unresolved; "
                          f"{record['n_findings_injected']} publishable finding(s)")
        detail.extend(record["limitations"])
        tiers = record["coverage"].get("detection", {}).get("tiers_not_run")
        if tiers:
            detail.append("Image tiers not run: " + "; ".join(
                f"{tier.get('tier', 'unknown')} ({tier.get('reason', 'reason not recorded')})"
                for tier in tiers))
        record["detail"] = "; ".join(x for x in detail if x)
