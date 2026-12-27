"""
The deterministic image-forensics track, run as an ISOLATED CHILD PROCESS.

Invoked as `python -m metascience_observatory_image_analysis.image_forensics.track_launcher
<paper_dir> --json` (the launcher runs this module's `main`) by `analyze_paper`, concurrently with the stage-1 sweep. It is a subprocess and
not a thread ON PURPOSE: the harvest runs native code (MuPDF, OpenCV) against
untrusted PDFs, and native code segfaults and hangs. In-process, a segfault
kills the parent and the in-flight PAID sweep with it; a hung thread cannot be
cancelled, only abandoned. A child dies alone, and a timeout actually kills.

The contract with the parent is `prompts/schema/image_track.schema.json`: one
JSON object on stdout. The parent validates it structurally and injects
`findings_rows` only from a valid object -- malformed output becomes
`track_output_invalid` with zero findings injected, never an exception in the
pipeline. Every row leaves here QUARANTINED (`severity` is `indeterminate` or
`consistent`); the raw signal rides in `severity_before_quarantine`.

REFUSAL SUBTYPES ARE DISTINCT FACTS (the house invariant, again):
`engine_missing` is a property of the installation; `pdf_unreadable` of the
file; `no_rasters` of the paper (vector-only figures -- the check had nothing
to compare, which is COVERAGE ABSENCE, not cleanliness); `no_pdf` of the
directory. Only when the harvest and the byte-identity tiers actually executed
does `status.ran` become True -- and only then does the report swap its
blanket "no image forensics were performed" note for the narrower scope note.

The interpreter running this child may differ from the pipeline's:
`METASCIENCE_IMAGE_PYTHON` lets the parent point at one that carries the image
dependencies (see pyproject's `images` extra).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"

#: Injecting every group as its own row is bounded: a pathological PDF with
#: hundreds of firing groups would otherwise balloon the paid editorial
#: prompt. Overflow is announced in the last row, never silent.
_MAX_FINDINGS_ROWS = 10


def _file_sha256(path: Path) -> str | None:
    """A file's digest, or None when it could not be read.

    None is a THIRD state, not a hash: it must never compare equal to another
    unreadable file, or two documents nobody could open would be declared the
    same document.
    """
    import hashlib
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _find_pdfs(paper_dir: Path) -> tuple[Path | None, list[Path], bool]:
    """(main PDF, SI PDFs) by the same convention the corpus uses.

    The main PDF is the one named after the directory when present; otherwise
    the largest PDF (supplements are usually the smaller files). Everything
    else is swept as SI -- the pool is combined anyway, so a wrong main/SI
    split changes labels, not coverage.

    THE FALLBACK PICK IS NOT ASSERTED AS THE MAIN DOCUMENT. It used to be, on
    the reasoning that a wrong split is "cosmetic" -- true while nothing read
    the label, and false now that `doc_role` reaches a reviewer. MEASURED on
    `10.1001--jamaneurol.2023.2560`: the paper ships its main text as XML and
    only its three supplements as PDFs, so the largest SUPPLEMENT became
    "main" and all 33 of its panels -- every one carrying an `eFigure` label
    -- were stamped as main-document panels. A reviewer weighing "one panel in
    the paper, one in the SI, which can be perfectly proper" would have been
    reading the opposite of the truth.

    `main_identified` says which happened: True when the directory-named PDF
    was found, False when the size heuristic chose. The caller stamps
    `unknown` rather than `main` in the second case, on the same principle as
    `version.git_dirty`'s third state -- the check that could not run must not
    publish its guess as a fact.

    BYTE-IDENTICAL DUPLICATES ARE DROPPED, and that is not a nicety.
    MEASURED on the cerebrolysin corpus: two directories hold a Dropbox
    "(Case Conflict)" copy of the article alongside the article, differing
    only in filename case. Sweeping the copy as SI compares a document
    against ITSELF, so every figure in it is byte-identical to a figure in
    the main PDF -- 29 of the corpus's 40 `identical_stream` groups came from
    those two papers alone. Hashing catches any duplicate-delivery naming
    ("copy of", "(1)", a re-download), not just this one.
    """
    pdfs = sorted(p for p in paper_dir.glob("*.pdf") if p.is_file())
    if not pdfs:
        return None, [], False
    named = paper_dir / f"{paper_dir.name}.pdf"
    main_identified = named in pdfs
    main = named if main_identified else max(
        pdfs, key=lambda p: p.stat().st_size)

    si: list[Path] = []
    seen = {_file_sha256(main)}
    for p in pdfs:
        if p == main:
            continue
        digest = _file_sha256(p)
        # An UNREADABLE file keeps its place in the sweep: it is a document we
        # failed to hash, not a document we know to be a duplicate, and the
        # harvest downstream will report its own refusal by name.
        if digest is not None and digest in seen:
            continue
        seen.add(digest)
        si.append(p)
    return main, si, main_identified


def _figure_map_for(figure_map: dict | None, pdf: Path, target_dir: Path) -> dict | None:
    """The figure map the panel harvest already built for `pdf`, re-homed
    from the harvest's `figmap/` directory to `target_dir`, or None when
    there is none to reuse (the caller then extracts as before).

    `extract_figures` is deterministic for a given PDF, `dpi` and
    `render_pages`, and its `out_dir` enters the result only as the crop
    files' directory -- so copying the crops it wrote and rewriting that
    directory in every path reproduces what a second call into `target_dir`
    would have returned. One thing a second call also did is drain MuPDF's
    process-wide message store at its end; that drain is repeated here, so
    notes left behind by the stages in between still land where they did.
    """
    if not figure_map or not isinstance(figure_map.get("result"), dict):
        return None
    result = figure_map["result"]
    src = figure_map.get("out_dir")
    if not result.get("success") or not src or result.get("pdf") != str(pdf):
        return None
    import copy
    import shutil
    src_dir, old, new = Path(src), str(src), str(target_dir)

    def rehome(value):
        if isinstance(value, str):
            if value == old:
                return new
            return value.replace(old + os.sep, new + os.sep)
        if isinstance(value, list):
            return [rehome(v) for v in value]
        if isinstance(value, dict):
            return {k: rehome(v) for k, v in value.items()}
        return value

    crops = []
    for fig in result.get("figures") or []:
        path = str(fig.get("image_path") or "")
        if path.startswith(old + os.sep):
            crops.append(Path(path).name)
    if any(not (src_dir / name).is_file() for name in crops):
        return None
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in crops:
        shutil.copyfile(src_dir / name, target_dir / name)
    out = rehome(copy.deepcopy(result))
    from .panels import _attach_mupdf_notes
    _attach_mupdf_notes(out.setdefault("warnings", []))
    return out


def _write_figure_captions(paper_dir: Path, pdf: Path,
                           figure_map: dict | None = None) -> str | None:
    """Write `figures/figures.json` so the adjudicator can read a caption.

    `write_figures_json` was only ever called from the CLI, so a track run
    left none behind. MEASURED 2026-08-18: 0 of 909 Masliah papers carried
    one, which means EVERY adjudication verdict on that corpus was reached
    without a single figure caption -- while the adjudicator's catalogue
    needs a caption to reach `stated_representative_image`,
    `overview_and_detail` and most of the other innocuous readings. The
    verdicts were not wrong so much as starved.

    Generating them for 82 papers took 33 seconds and moved 12 whole papers
    out of the review queue, so the cost is negligible against what it buys.

    Best-effort, but NOT silent. Returns None on success and a REASON on
    failure, which the caller records as a warning. The first version of this
    swallowed the exception, and the inert-code ratchet was right to catch it:
    "the caption pass failed" and "this paper has no captions" would then be
    the same observable state, and that is exactly the distinction that moved
    12 papers out of the review queue when captions arrived. A model told
    "no figure captions were available" when in fact extraction crashed is
    being handed our fault as a fact about the paper.
    """
    target = paper_dir / "figures" / "figures.json"
    if target.exists():
        return None
    try:
        from ..extraction.figures import extract_figures, write_figures_json
        # The panel harvest ran `extract_figures` on this PDF moments ago;
        # reuse it (`figure_map`, from `analyze_paper_images`) rather than
        # walking and rendering the document again.
        figs = _figure_map_for(figure_map, pdf, paper_dir / "figures")
        if figs is None:
            figs = extract_figures(str(pdf), out_dir=str(paper_dir / "figures"),
                                   render_pages=False)
        if not figs.get("success"):
            return (f"figure extraction did not succeed for {pdf.name} "
                    f"({figs.get('error') or 'no reason given'}); this "
                    "paper's captions are UNKNOWN, not absent")
        write_figures_json(figs, figs.get("output_dir")
                           or paper_dir / "figures")
        return None
    except Exception as exc:  # noqa: BLE001 -- named, never swallowed
        return (f"figure captions could not be written "
                f"({type(exc).__name__}: {exc}); the adjudicator will be told "
                "none were available, which is OUR gap and not a property of "
                "the paper")


def _iter_group_placements(group: dict):
    """Every placement dict in a group, whatever shape the tier used.

    Tier 1 records `placements` as the one panel's LIST; tiers 2-4 record a
    DICT keyed by panel uid. One consumer, both shapes -- the first CLI run
    of the transformed tier crashed on exactly this asymmetry.
    """
    placements = group.get("placements") or []
    if isinstance(placements, dict):
        for pls in placements.values():
            yield from (pl for pl in pls if isinstance(pl, dict))
    else:
        yield from (pl for pl in placements if isinstance(pl, dict))


def _group_location(group: dict) -> str:
    """A human-locatable address for one duplicate group."""
    labels = [str(lb) for lb in (group.get("figure_labels") or []) if lb]
    pages: list[int] = []
    for pl in _iter_group_placements(group):
        if pl.get("page") and pl["page"] not in pages:
            pages.append(pl["page"])
    where = " / ".join(labels) if labels else "unlabelled figure region(s)"
    if pages:
        where += f" (page {', '.join(str(p) for p in sorted(pages))})"
    return where


def _row_explanation(sentence: str, group: dict, before: Any,
                     quarantine_reason: str) -> str:
    """The prose the editorial stage reads for one image group.

    THE QUARANTINE SENTENCE IS CONDITIONAL, and it was not. Every row asserted

        QUARANTINED: ... the uncalibrated signal was 'n/a'. ...

    including on papers where nothing was withheld. `tools/quarantine.py` only
    stamps `severity_before_quarantine` / `quarantine_reason` when the severity
    was ACCUSATORY; a `consistent` or already-`indeterminate` result carries
    neither, so `before` is empty and the row announced a withheld accusation
    about nothing -- the literal string `'n/a'` reaching a paid model as the
    strength of the evidence against a paper.

    A reader, or a model, cannot distinguish "we found something and are not
    allowed to say how strong" from "we found nothing" when both print the same
    sentence.
    """
    signal = group.get("severity_before_quarantine") or before or ""
    if not signal:
        return (
            f"{sentence} This image check is quarantined -- it is not yet "
            "calibrated against ground truth and may not accuse -- but nothing "
            "was withheld here: the detector's own severity for this group was "
            "not accusatory. Treat it as context for human review of the named "
            "panels, never as a finding of record, and never in the headline.")
    return (
        f"{sentence} QUARANTINED: this image check is not yet calibrated "
        f"against ground truth, so it may not accuse -- the uncalibrated "
        f"signal was '{signal}'. {quarantine_reason} Report this as an "
        f"unvalidated signal for human side-by-side review of the named "
        f"panels, never as a finding of record, and never in the headline.")


def _readable_body_chars(pdf: Path | None) -> tuple[int | None, str]:
    """`(body_chars, why_not)` -- characters of real body text, or None and a
    reason.

    NONE IS NOT ZERO, and the caller depends on the difference: zero means the
    file has no readable body and is therefore an un-OCR'd scan; None means the
    probe did not run, and a paper must never be called anything on the strength
    of our own failure to look.

    The reason is RETURNED rather than swallowed. An earlier cut had two bare
    `except: return None` arms, which the inert-code ratchet flagged on sight --
    "an exception is discarded and nothing records that it happened, so a caller
    cannot tell failure from a clean result". That is the same conflation this
    whole branch exists to remove, one level down.

    `extraction.pdf.readable_body_chars` does the real work: it discards lines
    repeating across pages, so a publisher stamp or running head on a scanned
    page contributes nothing. Measured over a 300-PDF sweep, all ten known scans
    came back at exactly 0.0 body chars per page and the sparsest genuinely
    readable document at 163.7, which is why the threshold can be a bare zero.
    It lived in the text path and no image-track code had ever called it.
    """
    if not pdf:
        return None, "no main PDF to read"
    try:
        import fitz                                   # noqa: PLC0415

        from ..extraction.pdf import readable_body_chars
    except ImportError as exc:
        return None, f"text probe unavailable: {exc}"
    try:
        with fitz.open(str(pdf)) as doc:
            texts = [page.get_text() or "" for page in doc]
        return int(readable_body_chars(texts)), ""
    except Exception as exc:                          # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def _findings_rows(result: dict, pdf: Path, paper_dir: Path) -> list[dict]:
    """Shape the detector's duplicate groups as findings.schema.json rows.

    Summary-only on purpose: the pixel evidence stays in the run directory
    (`panels/`), because every byte here is re-read by the PAID editorial
    stage. Severity at this boundary is whatever quarantine left -- the parent
    re-checks that it is non-accusatory before injecting.
    """
    rows: list[dict] = []
    all_groups = result.get("duplicate_groups") or result.get("groups") or []
    quarantine_reason = result.get("quarantine_reason", "")
    before = result.get("severity_before_quarantine")

    # EVIDENCE ONLY. This read every group, including those carrying
    # `duplication_evidence: False` -- `chart_furniture`, `repeated_element`,
    # `same_field_independent_capture` -- and shipped each to the paid
    # editorial stage as an `IMGDUP-n` row with `"consistent": false`.
    #
    # That contradicts the counting doctrine in `image_analysis.py` directly:
    # "COUNT DUPLICATION, NOT CONTEXT. Groups carrying `duplication_evidence:
    # False` ... are reported so the reader can see what was considered and set
    # aside, but they are not duplication and must not be counted as it." The
    # detector is careful to keep them out of `n_duplicate_groups`; the
    # injection put them back, relabelled as inconsistencies.
    #
    # They also consumed the row budget, so on a paper with several furniture
    # matches the real duplications could be pushed into the unitemised
    # remainder by matches the detector had already dismissed.
    #
    # `enumerate` over ALL groups first, so `group_index` addresses the
    # detector's own list -- see the join key below.
    groups = [(i, g) for i, g in enumerate(all_groups)
              if g.get("duplication_evidence") is not False]

    # Total rows never exceed the budget: when the groups overflow it, the
    # last row is the announced remainder rather than an eleventh item.
    itemised = (groups if len(groups) <= _MAX_FINDINGS_ROWS
                else groups[:_MAX_FINDINGS_ROWS - 1])
    for i, (group_index, group) in enumerate(itemised, start=1):
        panel_ids = [p if isinstance(p, str) else p.get("panel_id")
                     for p in group.get("panels", [])]
        sentence = group.get("sentence") or group.get("explanation") or (
            f"{group.get('kind', 'duplicate')} match across "
            f"{len(panel_ids)} panel(s)")
        rows.append({
            "id": f"IMGDUP-{i}",
            "location": _group_location(group),
            "technique": "image_duplication",
            "consistent": False,
            "severity": "indeterminate",
            "reproduction": f"metascience image-analysis {pdf} --paper-dir {paper_dir}",
            "inputs": {
                "pdf_path": str(pdf),
                "kind": group.get("kind"),
                "panel_ids": panel_ids,
                # THE JOIN KEY. `_readjudicate_image_rows` used to re-pair rows
                # with groups by POSITION -- it rebuilt `{IMGDUP-1 ..
                # IMGDUP-len(remaining)}` and zipped that slice against the
                # evidence-only subset. With the row list including context
                # groups, the two orders were different lists: on
                # `[chart_furniture, transformed_match]` the transformed
                # match's adjudication text was appended to the chart_furniture
                # row and the real finding was dropped entirely. Filtering
                # context out above fixes that instance; addressing the
                # detector's own index makes the join independent of both
                # lists' contents.
                "group_index": group_index,
            },
            "explanation": _row_explanation(
                sentence, group, before, quarantine_reason),
            "severity_before_quarantine": (
                group.get("severity_before_quarantine") or before or ""),
            "quarantine_reason": quarantine_reason,
        })
    if len(groups) > len(itemised):
        rows.append({
            "id": f"IMGDUP-{len(itemised) + 1}",
            "location": "whole paper",
            "technique": "image_duplication",
            "consistent": False,
            "severity": "indeterminate",
            "reproduction": f"metascience image-analysis {pdf} --paper-dir {paper_dir}",
            # No `group_index`: the remainder stands for several groups, so
            # there is no single one to address, and the adjudication join
            # must skip it rather than pair it with an arbitrary member.
            "inputs": {"pdf_path": str(pdf), "remainder": True},
            "explanation": (
                f"{len(groups) - len(itemised)} further duplicate group(s) "
                "were found but not itemised here (row budget). The full "
                "list is in panels/ and the tool output; this row is the "
                "remainder, so nothing above under-counts."),
        })
    return rows


#: Fallback `quarantine_reason` for a v2 row when the detector's result
#: carries an empty one. The v2 contract forbids a bare cap with no reason
#: (findings_v2.md section 1: "a bare cap with no reason is forbidden"), and
#: the v1 rows legitimately ship `""` there, so the v2 builder must supply the
#: sentence rather than emit a row the validator refuses.
_V2_IMAGE_QUARANTINE_REASON = (
    "The image-duplication detector is not yet calibrated against ground "
    "truth, so it may not accuse; every row it emits is quarantined by "
    "design.")

#: Provisional rung for a v2 row whose RAW signal was not accusatory (no
#: `severity9.FIVE_TO_NINE` mapping). Rung 2 sits below
#: `severity9.ACCUSATORY_MIN`: levels 1-2 are record-keeping, not
#: accusations, which is what a nothing-was-withheld context row is.
_V2_NON_ACCUSATORY_PROVISIONAL = 2


def _iter_group_placements_with_uids(group: dict):
    """`(panel_uid | None, placement)` pairs, whatever shape the tier used.

    `_iter_group_placements`' both-shapes contract (tier 1 a LIST, tiers 2-4
    a DICT by uid), but keeping the uid: a v2 anchor names WHICH panel a bbox
    belongs to. For the list shape the uid is recoverable only when the group
    names exactly one panel -- otherwise None, never a guessed attribution.
    """
    placements = group.get("placements") or []
    if isinstance(placements, dict):
        for uid, pls in placements.items():
            for pl in pls or []:
                if isinstance(pl, dict):
                    yield uid, pl
        return
    panels = [p for p in group.get("panels", []) if isinstance(p, str)]
    uid = panels[0] if len(panels) == 1 else None
    for pl in placements:
        if isinstance(pl, dict):
            yield uid, pl


def _group_anchors_v2(group: dict, pdf: Path) -> list[dict]:
    """Minimal `page_bbox` anchor records for one duplicate group.

    Page and bbox are copied VERBATIM from the placements (spec section 3:
    never re-derived). Both `file` and `doc` carry the document name: `file`
    is what the spec-5 anchor hasher reads, `doc` what the workbench joins on
    -- emitting only `doc` would silently drop every image anchor out of the
    id hash. The doc comes from the panel uid's `{doc}:{id}` prefix when a
    uid is known, else the main PDF's name.
    """
    anchors: list[dict] = []
    for uid, pl in _iter_group_placements_with_uids(group):
        page = pl.get("page")
        if not isinstance(page, int):
            continue
        doc = uid.rsplit(":", 1)[0] if isinstance(uid, str) and ":" in uid \
            else pdf.name
        anchor: dict[str, Any] = {"kind": "page_bbox", "file": doc,
                                  "doc": doc, "page": page}
        bbox = pl.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            anchor["bbox"] = [float(v) for v in bbox]
        if isinstance(uid, str):
            anchor["panel_id"] = uid
        anchors.append(anchor)
    return anchors


def _findings_rows_v2(result: dict, pdf: Path, paper_dir: Path) -> list[dict]:
    """The detector's duplicate groups as findings_v2 records (ADDITIVE:
    emitted only under `run_track(..., emit_v2=True)`, beside the v1 rows --
    dual emission per findings_v2.md).

    DERIVED FROM THE V1 ROWS, not from a second pass over the groups, so the
    group selection, row budget and announced remainder cannot drift from
    what stage 2 was shown; `inputs.group_index` joins each row back to the
    detector's own list, and the remainder row deliberately lacks it.
    `tool_verdict` is builder-written here (this track has no ledger to join
    and no prose to distrust): delivered severity `indeterminate`, raw
    signal in `quarantined_raw` (v1's `severity_before_quarantine`).
    `impossible` is False structurally -- duplication is improbable, never a
    math violation (rulebook 3/9/11).
    """
    from .. import findings_v2, severity9

    all_groups = result.get("duplicate_groups") or result.get("groups") or []
    before = result.get("severity_before_quarantine")
    quarantine_reason = (result.get("quarantine_reason", "")
                         or _V2_IMAGE_QUARANTINE_REASON)
    rows: list[dict] = []
    for v1 in _findings_rows(result, pdf, paper_dir):
        inputs = dict(v1["inputs"])
        group_index = inputs.get("group_index")
        location = v1["location"]
        if group_index is not None:
            # THE ONE MEASURED PRIOR, on the v2 row only (the v1 contract is
            # pinned byte-identical). On the Masliah PubPeer labels
            # (2026-08-17) 63% of groups on flagged papers spanned two
            # figures against 36% on undiscussed papers; as a GATE it cost
            # recall 61% -> 20%, so it is carried as data for the reader and
            # the workbench to ORDER by, never to withhold.
            inputs["spans_figures"] = bool(
                all_groups[group_index].get("spans_figures"))
        if group_index is None:
            # The announced remainder: it stands for several groups, so it
            # anchors nothing and keeps no join key -- a named absence, not
            # a silent one.
            raw = before or ""
            title = ("Image duplication signal: further groups "
                     "beyond the row budget")
            anchors: list[dict] = []
        else:
            group = all_groups[group_index]
            raw = group.get("severity_before_quarantine") or before or ""
            title = findings_v2.clip(
                f"Image duplication signal "
                f"({group.get('kind') or 'match'}"
                f"{', across figures' if group.get('spans_figures') else ''}): "
                f"{location}", 90)
            anchors = _group_anchors_v2(group, pdf)
        provisional = severity9.FIVE_TO_NINE.get(
            raw, _V2_NON_ACCUSATORY_PROVISIONAL)
        row: dict[str, Any] = {
            "slug": v1["id"],
            "producer": "image_track",
            # The registry-exact tool name (findings_v2.md section 1.2), not
            # v1's `image_duplication` label -- v2 fire-rate joins are
            # equality joins on registry names.
            "technique": "analyze_paper_images",
            "title": title,
            "description": findings_v2.clip(v1["explanation"], 700),
            "location": location,
            "outcome": "problem",
            "provisional_severity": provisional,
            "severity_is_provisional": True,
            "impossible": False,
            "quarantined": True,
            "quarantine_reason": quarantine_reason,
            "computed_by": "deterministic_track",
            "tool_verdict": {
                "severity": "indeterminate",
                "tool": "analyze_paper_images",
                "validated": True,
                "quarantined_raw":
                    raw if raw in severity9.OUTCOME_FROM_FIVE else None,
            },
            "inputs": inputs,
            "anchors": anchors,
            "reproduction": v1["reproduction"],
        }
        if group_index is None:
            row["anchor_problem"] = (
                "remainder row standing for several un-itemised groups; no "
                "single placement anchors it -- the full list is in panels/")
        elif not anchors:
            # A PMC render has no page: the figure file is the anchor a
            # reader can open, and the row says so rather than anchoring to
            # nothing in silence.
            docs = sorted({str(pl.get("doc")) for _u, pl in
                           _iter_group_placements_with_uids(all_groups[group_index])
                           if pl.get("doc")})
            row["anchor_problem"] = (
                "no page placement: the matched panels are PMC figure renders "
                + (f"({', '.join(docs[:4])})" if docs else "")
                + "; open those files under the paper directory")
        rows.append(row)
    findings_v2.assign_finding_ids(rows, paper_dir.name)
    # The quarantine cap (probabilistic evidence class, quarantined=True):
    # FIVE_TO_NINE's ceiling of 5 clamps to severity9.QUARANTINE_CAP here,
    # with every clamp listed in the (discarded) summary rather than silent
    # in the rows themselves.
    findings_v2.clamp_provisionals(rows)
    return rows


def run_track(paper_dir: str | Path, segment_montages: bool = False,
              max_panels: int = 200,
              furniture_sha256: set | None = None,
              include_supplements: bool = False,
              emit_v2: bool = False,
              rendered_regions: bool = False,
              copy_move: bool = False,
              clone_engine: str = "legacy",
              max_pairs: int | None = None,
              image_workers: int = 1,
              panel_detector: str = "auto",
              panel_detector_onnx: str | None = None,
              reassemble_tiles: bool = False,
              keypoint_mode: str = "plain",
              low_texture_keypoints: bool = True,
              hires_pixels: bool = False,
              adjacent_caption_labels: bool = False,
              stencil_art: bool = False,
              panel_classifier: str = "off",
              panel_classifier_onnx: str | None = None) -> dict[str, Any]:
    """Run the whole track for one paper directory.

    `furniture_sha256` is the corpus-wide publisher-furniture screen (see
    `image_corpus.screen_corpus_furniture`), passed straight through: a
    stream present in several unrelated papers is a journal mark, and no
    within-paper evidence can be built out of one.

    `emit_v2=True` adds a `findings_rows_v2` key to the envelope (empty on
    every refusal path) carrying `_findings_rows_v2` records BESIDE the v1
    rows -- dual emission per findings_v2.md. The default is False and the
    `__main__` path never passes it, so the live subprocess contract is
    byte-identical until the v2 cutover.

    Anticipated failures (no engine, no PDF, unreadable file, no rasters)
    become structured refusal statuses. Anything unanticipated is allowed to
    crash THE CHILD -- containment of exactly that is why this runs as a
    subprocess, and the parent records it as `track_crashed` without the text
    review noticing.
    """
    t0 = time.monotonic()
    paper_dir = Path(paper_dir)

    def _status(ran: bool, subtype: str | None, detail: str = "",
                **extra: Any) -> dict[str, Any]:
        return {"ran": ran, "refusal_subtype": subtype,
                "wall_seconds": round(time.monotonic() - t0, 2),
                "detail": detail, **extra}

    def _out(status: dict, result: dict | None = None,
             rows: list[dict] | None = None,
             rows_v2: list[dict] | None = None) -> dict[str, Any]:
        out = {"schema_version": SCHEMA_VERSION, "paper_id": paper_dir.name,
               "status": status, "result": result or {},
               "findings_rows": rows or []}
        # The key EXISTS only under emit_v2, so the live envelope stays
        # byte-identical; under emit_v2 it exists on refusal paths too --
        # an absent key would read as "v2 was not asked for" on exactly the
        # runs where the answer is "asked for, and there was nothing".
        if emit_v2:
            out["findings_rows_v2"] = rows_v2 or []
        return out

    from .panels import panel_engine_status
    # Probed for the model THIS run was given, so the status file cannot say
    # "no model configured" beside a learned run (2026-10-01).
    engines = panel_engine_status(panel_detector_onnx)
    if not engines["available"]:
        return _out(_status(
            False, "engine_missing",
            "PyMuPDF is absent in the image-track interpreter; the paper's "
            "panels are UNEXAMINED, which is a property of this installation "
            "and says nothing about the paper.",
            engine_status=engines))

    main_pdf, si_pdfs, main_identified = _find_pdfs(paper_dir)
    from .pmc_figures import read_manifest as _pmc_manifest
    pmc = _pmc_manifest(paper_dir)
    pmc_ok = bool(pmc and pmc.get("n_ok"))
    if main_pdf is None and not pmc_ok:
        return _out(_status(
            False, "no_pdf",
            "no PDF in the paper directory and no fetched PMC figure renders; "
            "there is nothing for the panel harvest to read (an XML/HTML-only "
            "paper). Its images, if any, were not examined -- `metascience "
            "image-fetch-pmc-figures` can supply the figures when the paper "
            "has a PMCID"
            + (f" (a fetch was attempted and refused: "
               f"{(pmc.get('refusal') or {}).get('kind')})" if pmc else "")
            + ".",
            engine_status=engines))

    from .image_analysis import analyze_paper_images
    figure_map: dict = {}
    result = analyze_paper_images(
        str(main_pdf) if main_pdf is not None else None,
        si_pdfs=[str(p) for p in si_pdfs],
        # False when the size heuristic picked, so the caller stamps `unknown`
        # instead of asserting `main` on what may be a supplement.
        main_identified=main_identified,
        paper_dir=str(paper_dir),
        max_panels=max_panels,
        furniture_sha256=furniture_sha256,
        segment_montages=segment_montages,
        include_supplements=include_supplements,
        rendered_regions=rendered_regions,
        copy_move=copy_move,
        clone_engine=clone_engine, max_pairs=max_pairs, image_workers=image_workers,
        panel_detector=panel_detector,
        panel_detector_onnx=panel_detector_onnx,
        reassemble_tiles=reassemble_tiles,
        keypoint_mode=keypoint_mode,
        low_texture_keypoints=low_texture_keypoints,
        hires_pixels=hires_pixels,
        adjacent_caption_labels=adjacent_caption_labels,
        stencil_art=stencil_art,
        panel_classifier=panel_classifier,
        panel_classifier_onnx=panel_classifier_onnx,
        figure_map_sink=figure_map,
    )

    caption_gap = _write_figure_captions(paper_dir, main_pdf, figure_map) \
        if main_pdf is not None else None
    if caption_gap:
        result.setdefault("warnings", []).append(caption_gap)
    # The document the rows point at: the PDF, or the renders' directory
    # when there is none (reproduction strings name it; anchors say so).
    doc_path = main_pdf if main_pdf is not None else paper_dir / "pmc_figures"

    if result.get("panels_unavailable"):
        return _out(_status(False, "engine_missing",
                            result.get("error", ""), engine_status=engines),
                    result)
    if result.get("unreadable"):
        return _out(_status(False, "pdf_unreadable",
                            result.get("error", ""), engine_status=engines),
                    result)
    if not result.get("n_panels"):
        return _out(_status(
            False, "no_rasters",
            "this paper embeds no raster images (vector-only figures); "
            "nothing was compared and nothing is cleared -- coverage of the "
            "image check is zero for this paper.",
            engine_status=engines, n_panels=0), result)

    # HARVESTED IS NOT ELIGIBLE, and this branch tested the wrong one.
    #
    # `n_panels` counts what came out of the PDF; `n_eligible` counts what
    # survived the screens and was actually compared. A scan sliced into 132
    # horizontal strips harvests 132 panels, has every one withheld as
    # `tile_member`, and returned `ran: True` with "0 duplicate group(s) across
    # 132 harvested panel(s)" -- the detector compared NOTHING and it reads as
    # examined and clean. MEASURED on the last masliah sweep: 44 of 486 papers
    # that "ran" had `n_eligible == 0`.
    #
    # Which absence it is matters, so it is named rather than lumped:
    #   * scanned_pages -- the rasters ARE the pages (full-page plates, strips,
    #     1-bit stencils) and the PDF has no readable body text. A raster panel
    #     detector cannot see the figures inside a page image, and the remedy
    #     is OCR or a better copy, not a re-run.
    #   * all_panels_withheld -- rasters were harvested and every one was
    #     screened out. The paper may genuinely carry only publisher furniture,
    #     which is a fact about the PDF we hold.
    if not result.get("n_eligible"):
        skipped = dict(result.get("n_skipped") or {})
        # CORPUS FURNITURE IS COUNTED SEPARATELY, and it is the reason 46 of
        # the masliah zero-panel papers reported "none recorded": the screen
        # lives in `analyze_paper_images`, not in `extract_panels`, so it never
        # reaches `n_skipped`. Those 46 are the LWW interstitial download --
        # every stream is publisher chrome shared across 28 papers -- and
        # "every panel withheld, no reason given" is the least useful sentence
        # we could print about them.
        #
        # ONE REASON PER PANEL. `excluded` carries a record for EVERY panel
        # withheld from all tiers -- including the ones `n_skipped` already
        # counted -- and they used to be added on top, so a reason with a
        # record was printed twice ("11 raster(s) ... 22 page_furniture",
        # 2026-10-01). Where a reason has per-panel records they are the
        # count (one per uid); `n_skipped` supplies only the reasons no
        # record carries (inline images, codec tallies, legacy results).
        per_panel: dict[str, set] = {}
        for e in (result.get("excluded") or []):
            if (isinstance(e, dict) and e.get("reason")
                    and e.get("scope") in ("all_tiers", "all_detection_tiers")):
                per_panel.setdefault(e["reason"], set()).add(e.get("panel"))
        for reason, uids in per_panel.items():
            skipped[reason] = len(uids)
        top = sorted((kv for kv in skipped.items() if kv[1]),
                     key=lambda kv: -kv[1])
        named = ", ".join(f"{n} {r}" for r, n in top[:4]) or "no reason recorded"
        dominant_reason = top[0][0] if top else ""
        # SCAN-SHAPED IS A FACT ABOUT THE RASTERS, NOT ABOUT THE TEXT LAYER.
        # The first cut required no readable body text and so never fired: the
        # scans in this corpus are OCR'd and carry 2,000-6,000 characters a
        # page. `10.1385--0-89603-612-x~201` is a real Masliah chapter whose
        # pages arrive as 132 horizontal strips of 3907x312 px, and it has a
        # perfectly good text layer.
        #
        # `tile_member` (a page sliced into strips) and `stencil` (a 1-bit
        # ImageMask page) are unambiguous: the rasters ARE the pages, so the
        # figures are pixels inside a page image and no panel detector can
        # reach them whatever the text says. The body-char count is reported as
        # context rather than used as a gate -- it distinguishes a scan someone
        # has OCR'd from one nobody has, which changes what a human can do next.
        #
        # `scanned_page` (2026-10-01) is the third shape: one picture covering
        # the whole sheet on most pages. Those were filed `page_furniture` by
        # a full-page rule that had lost its page count, and so read as "a
        # paper of publisher furniture" -- 10 of masliah_subset's 26
        # `all_panels_withheld` papers. A tie with another reason (a scanned
        # one-page abstract also carries one tiny mark) is still a scan.
        top_count = top[0][1] if top else 0
        dominant = next((r for r, n in top if n == top_count
                         and r in ("tile_member", "stencil", "scanned_page")),
                        dominant_reason)
        body_chars, body_note = _readable_body_chars(main_pdf)
        if dominant in ("tile_member", "stencil", "scanned_page"):
            shape = {"tile_member": "sliced into horizontal strips",
                     "stencil": "stored as 1-bit page masks",
                     "scanned_page": "stored as one picture covering each "
                                     "page"}[dominant]
            ocr = ("it does carry a text layer, so it has been OCR'd"
                   if body_chars else
                   "it carries no readable body text either" if body_chars == 0
                   else f"whether it carries a text layer was not determined "
                        f"({body_note})")
            # `scan_crops` experiment: say what the page-image detector did,
            # because "a panel detector cannot reach them" is false once it
            # ran -- it then found nothing comparable, or could not run here.
            scan = next((d.get("scan_crops") for d in (result.get("documents") or [])
                         if isinstance(d, dict) and d.get("scan_crops")), None)
            scan_note = ""
            if scan and scan.get("status") == "detector_unavailable":
                scan_note = (" The scan_crops experiment could not run: the learned "
                             f"panel detector is unavailable here ({scan.get('reason')}).")
            elif scan and scan.get("status") == "ran":
                scan_note = (f" The scan_crops experiment ran the panel detector on "
                             f"{scan.get('n_pages_run')} page image(s) and kept "
                             f"{scan.get('n_eligible', 0)} comparable crop(s).")
            return _out(_status(
                False, "scanned_pages",
                f"the pages themselves are the rasters ({named}) -- this PDF is "
                f"a SCAN, {shape}. The figures are pixels inside page images, so "
                f"a panel detector cannot reach them; {ocr}. Nothing was "
                f"compared and nothing is cleared.{scan_note}",
                engine_status=engines,
                n_panels=result.get("n_panels", 0), n_eligible=0,
                readable_body_chars=body_chars), result)
        return _out(_status(
            False, "all_panels_withheld",
            f"{result.get('n_panels', 0)} raster(s) were harvested and every "
            f"one was screened out ({named}), so no pair was ever compared. "
            f"This is not a clean result -- coverage of the image check is "
            f"zero for this paper.",
            engine_status=engines,
            n_panels=result.get("n_panels", 0), n_eligible=0), result)

    rows = _findings_rows(result, doc_path, paper_dir)
    rows_v2 = _findings_rows_v2(result, doc_path, paper_dir) if emit_v2 \
        else None
    tiers_not_run = result.get("tiers_not_run") or []
    # TRUNCATION IS NOT A REFUSAL, and it was filed as one. The schema listed
    # `truncated_by_budget` among the `refusal_subtype` values and `run_track`
    # never emitted it -- an enum value nothing could produce, promising a
    # reader that the pipeline distinguished a case it did not.
    #
    # It cannot be a refusal_subtype: those accompany `ran: False`, and a
    # budget-truncated harvest RAN, on part of the paper. It is the same fact
    # `_stage_meta` records for the sweep under this exact name, so it is
    # recorded the same way -- a boolean beside the coverage counts, not a
    # value in a field that means "we did nothing".
    #
    # Until now the only trace was a caveat string inside `result`, which the
    # editorial stage never sees: `findings_rows` are summary-only by contract.
    # So a paper whose panels were half-harvested reached stage 2 looking
    # exactly like a paper harvested in full, which is the failure CLAUDE.md's
    # "a budget-truncated run must announce itself" invariant exists to stop.
    visibility_unresolved = sum(
        e.get("reason") == "visibility_unresolved" for e in result.get("excluded", [])
        if isinstance(e, dict))
    truncated = any(bool(d.get("truncated")) for d in (result.get("documents") or [])
                    if isinstance(d, dict))
    return _out(_status(
        True,
        None,
        (f"{result.get('n_duplicate_groups', 0)} duplicate group(s) across "
         f"{result.get('n_panels', 0)} harvested panel(s)"
         + ("" if main_pdf is not None else
            " -- PMC FIGURE RENDERS ONLY (no PDF): perceptual and keypoint "
            "tiers, no byte identity, no page placements")
         + ("; HARVEST TRUNCATED BY BUDGET -- coverage is partial and the "
            "panels beyond the budget were not compared" if truncated else "")
         + (f"; VISIBILITY UNRESOLVED for {visibility_unresolved} resource record(s) -- "
            "coverage is partial" if visibility_unresolved else "")),
        engine_status=engines,
        n_panels=result.get("n_panels", 0),
        n_eligible=result.get("n_eligible", 0),
        truncated_by_budget=truncated,
        visibility_unresolved=visibility_unresolved,
        tiers_run=result.get("tiers_run", []),
        tiers_not_run=tiers_not_run,
        supplements_not_compared=bool(result.get("supplements_not_compared")),
        panel_detector=result.get("panel_detector"),
        text_exclusion_coverage=result.get("text_exclusion_coverage", {}),
        text_localization=result.get("text_localization", {}),
    ), result, rows, rows_v2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic image-duplication track (child process).")
    parser.add_argument("paper_dir")
    parser.add_argument("--json", action="store_true",
                        help="emit the machine contract on stdout (what the "
                             "pipeline consumes)")
    parser.add_argument("--max-panels", type=int, default=200)
    parser.add_argument("--clone-engine", choices=("legacy", "hybrid", "hybrid_core", "hybrid_fast"), default="legacy")
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--segment-montages", action="store_true")
    parser.add_argument("--panel-detector", default="auto",
                        choices=("auto", "gutter", "learned"),
                        help="splitter for --segment-montages: auto (default; "
                             "learned when a model is installed, else gutter), "
                             "projection-profile gutters, or the learned ONNX "
                             "panel detector, which also types every panel; "
                             "learned mode without a model REFUSES the paper")
    parser.add_argument("--panel-detector-onnx", default=None,
                        help="path to the exported ONNX model (default: "
                             "$METASCIENCE_PANEL_DETECTOR_ONNX)")
    parser.add_argument("--panel-classifier", default="off", choices=("off", "learned"),
                        help="typed-chart demotion: 'learned' scores the members of "
                             "standing matches with the panel-type ONNX classifier and "
                             "keeps a match between charts as context")
    parser.add_argument("--panel-classifier-onnx", default=None,
                        help="path to the classifier (default: "
                             "$METASCIENCE_PANEL_CLASSIFIER_ONNX or the install directory)")
    parser.add_argument("--reassemble-tiles", action="store_true",
                        help="paste each strip-sliced photograph back into "
                             "one tile_composite panel (perceptual tiers "
                             "only) instead of withholding its strips; "
                             "opt-in, changes the stamp")
    parser.add_argument("--include-supplements", action="store_true",
                        help="harvest SI PDFs and loose supplement media "
                             "(default: main document only)")
    parser.add_argument("--copy-move", action="store_true",
                        help="Also search INSIDE each panel for a region "
                             "pasted from elsewhere in the same panel "
                             "(intra-panel clone tier; opt-in until the "
                             "adjudicated fire rate is measured)")
    parser.add_argument("--keypoint-mode", default="plain",
                        choices=("plain", "rootsift_g2nn", "heq_rootsift_g2nn"),
                        help="transformed-tier descriptor/matching mode: "
                             "plain (default), rootsift_g2nn (RootSIFT, G2NN) "
                             "or heq_rootsift_g2nn (the same after histogram "
                             "equalisation); a stamp flag")
    parser.add_argument("--low-texture-keypoints", action=argparse.BooleanOptionalAction, default=True,
                        help="let low-texture (blot-like) panels into the "
                             "keypoint tier instead of withholding them from "
                             "every tier; pHash still refuses them; matches are "
                             "tagged low_texture_pair (default on; a stamp flag)")
    parser.add_argument("--rendered-regions", action="store_true",
                        help="also compare the caption-anchored whole-figure "
                             "renders, for figures with no eligible embedded "
                             "panel (keypoint tier only)")
    parser.add_argument("--hires-pixels", action="store_true",
                        help="build the figure source ledger and let a "
                             "keypoint-verified, larger publisher/PMC rendition "
                             "supply the PIXELS of an embedded stream to the "
                             "transformed and clone tiers; identity and byte "
                             "tiers unchanged (opt-in, changes the stamp)")
    parser.add_argument("--adjacent-caption-labels", action="store_true",
                        help="let a '(see figure on previous page)' caption on "
                             "the next page label the previous page's one "
                             "unlabelled figure (label_basis "
                             "adjacent_page_pointer; opt-in, changes the stamp)")
    parser.add_argument("--stencil-art", action="store_true",
                        help="harvest 1-bit /ImageMask streams of figure size "
                             "(>= 600 px shorter side) as stencil_art panels, "
                             "perceptual/keypoint tiers only -- the line-art "
                             "figures of 1990s-2000s JBC/AJP papers (opt-in, "
                             "changes the stamp)")
    # The corpus sweep's flags. Each is ADDITIVE: without them the envelope
    # is byte-identical to the pre-sweep contract the paid pipeline reads.
    parser.add_argument("--furniture-from", default=None,
                        help="a furniture.json ({'sha256': [...]}) from a "
                             "corpus sweep; those streams are journal marks")
    parser.add_argument("--emit-v2", action="store_true",
                        help="add findings_rows_v2 to the envelope")
    parser.add_argument("--image-workers", type=int, default=0,
                        help="Within-paper processes: 0 uses available CPUs with memory headroom; 1 is serial")
    parser.add_argument("--cv2-threads", type=int, default=None,
                        help="pin OpenCV's thread count (1 under a pool: N "
                             "children x N OpenCV threads is slower than serial)")
    parser.add_argument("--retain", action="store_true",
                        help="write the per-paper artefacts (retain.py) from "
                             "inside this child; requires --stamp-json")
    parser.add_argument("--stamp-json", default=None,
                        help="the sweep stamp (retain.make_stamp) as JSON")
    parser.add_argument("--no-render-exhibits", action="store_true",
                        help="with --retain: skip the review manifest")
    args = parser.parse_args(argv)

    if args.cv2_threads is not None:
        try:
            import cv2
            cv2.setNumThreads(args.cv2_threads)
        except Exception as exc:  # noqa: BLE001 -- absent cv2 is reported by the track itself
            # SAID, not swallowed: a pin that did not take is why a 19-way
            # sweep can run slower than a serial one.
            print(f"image_track: cv2 thread pin not applied "
                  f"({type(exc).__name__}: {exc})", file=sys.stderr)
    furniture: set[str] | None = None
    if args.furniture_from:
        obj = json.loads(Path(args.furniture_from).read_text(encoding="utf-8"))
        furniture = set(obj.get("sha256") or []) if isinstance(obj, dict) \
            else set(obj or [])
    if args.retain and not args.stamp_json:
        parser.error("--retain requires --stamp-json")
    if args.stamp_json and args.segment_montages and args.panel_detector == "learned":
        # The stamp names the model the sweep resolved; a child that would
        # answer with a DIFFERENT file must not file that answer under the
        # sweep's stamp (LESSONS.md entry 10: derived state carries the
        # identity of what produced it, and is checked against it).
        from .panel_detector import panel_detector_status
        st = panel_detector_status(args.panel_detector_onnx)
        want = (json.loads(args.stamp_json).get("flags") or {}).get(
            "panel_detector_weights_sha256")
        if want and st["weights_sha256"] and st["weights_sha256"] != want:
            print(f"image_track: panel-detector model sha256 {st['weights_sha256'][:12]} "
                  f"differs from the sweep stamp's {want[:12]}; refusing to run "
                  "under this stamp", file=sys.stderr)
            return 3

    if args.stamp_json and args.panel_classifier == "learned":
        # Same rule for the classifier: never answer under a stamp that names
        # a different model file.
        from .panel_types import model as _type_model
        want = (json.loads(args.stamp_json).get("flags") or {}).get(
            "panel_classifier_weights_sha256")
        path, _ = _type_model.discover(args.panel_classifier_onnx)
        have = _type_model.sha256_file(path) if path is not None and path.is_file() else ""
        if want and have != want:
            print(f"image_track: panel-classifier model sha256 {have[:12] or 'absent'} "
                  f"differs from the sweep stamp's {want[:12]}; refusing to run "
                  "under this stamp", file=sys.stderr)
            return 3

    # STDOUT IS THE CONTRACT, so nothing else may write to it. The exhibit
    # renderer prints "wrote <png>" as it goes, and on the first real sweep
    # (2026-09-01) that line landed in front of the JSON: the parent read
    # "Expecting value: line 1 column 1" and filed a paper that had run
    # perfectly well as `track_output_invalid`. Under --json every print in
    # the harvest, the detector and the writer goes to stderr; the envelope
    # alone reaches the real stdout.
    import contextlib
    real_stdout = sys.stdout
    quiet = contextlib.redirect_stdout(sys.stderr) if args.json \
        else contextlib.nullcontext()
    try:
        with quiet:
            from ..history_runtime import isolated_image_track
            out = isolated_image_track(run_track, args.paper_dir, dict(
                            segment_montages=args.segment_montages,
                            max_panels=args.max_panels,
                            furniture_sha256=furniture,
                            include_supplements=args.include_supplements,
                            emit_v2=args.emit_v2,
                            rendered_regions=args.rendered_regions,
                            copy_move=args.copy_move,
                            clone_engine=args.clone_engine, max_pairs=args.max_pairs,
                            image_workers=args.image_workers,
                            panel_detector=args.panel_detector,
                            panel_detector_onnx=args.panel_detector_onnx,
                            reassemble_tiles=args.reassemble_tiles,
                            keypoint_mode=args.keypoint_mode,
                            low_texture_keypoints=args.low_texture_keypoints,
                            hires_pixels=args.hires_pixels,
                            adjacent_caption_labels=args.adjacent_caption_labels,
                            stencil_art=args.stencil_art,
                            panel_classifier=args.panel_classifier,
                            panel_classifier_onnx=args.panel_classifier_onnx),
                            stamp=json.loads(args.stamp_json) if args.stamp_json else None)
            if args.retain:
                from .retain import retain_paper
                out["retained"] = retain_paper(
                    Path(args.paper_dir), out, json.loads(args.stamp_json),
                    furniture, render_exhibits=not args.no_render_exhibits)
    except Exception as exc:  # noqa: BLE001 -- crash the child loudly, alone
        print(f"image_track crashed: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 3
    if args.json:
        json.dump(out, real_stdout)
        real_stdout.write("\n")
    else:
        st = out["status"]
        print(f"paper: {out['paper_id']}")
        print(f"ran: {st['ran']}  refusal: {st['refusal_subtype']}  "
              f"({st['wall_seconds']}s)")
        print(st.get("detail", ""))
        for row in out["findings_rows"]:
            print(f"- {row['location']}: {row['explanation']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
