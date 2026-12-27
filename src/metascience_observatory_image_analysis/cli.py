"""Shared implementation extracted for independent image analysis."""
import asyncio


import json
import os


from pathlib import Path


from typing import List, Optional


import typer


from rich.console import Console


from .image_forensics.screening_config import DEFAULT_SCREEN_SELECTOR, DEFAULT_CONFIRM_SELECTOR


from .tools.severity import SEVERITY_COLORS, normalize_severity


from .cli_compat import McpFriendlyGroup


app = typer.Typer(
    name="metascience-observatory-image-analysis",
    help="Scientific image analysis, screening, evidence, and synchronization",
    add_completion=False,
    cls=McpFriendlyGroup,
)


from .resource_options import resource_options
from .image_forensics.local_paths import datasets_root as _datasets_root

app.callback()(resource_options)
from .compute.cli import register as _register_compute
_register_compute(app)

console = Console()

#: Shared by every verb that runs for hours and starts per-paper children.
_NO_FREEZE_HELP = ("Run the LIVE package tree instead of a frozen snapshot of it. Loud, "
                   "and recorded as frozen_code.state=opted_out: an edit made to the tree "
                   "while the run is going reaches its children (also METASCIENCE_FREEZE=0)")


_CLONE_ENGINE_HELP = (
    "Within-panel engine for --copy-move: hybrid_fast (default since 2026-12-04; "
    "hybrid's search cut to what clone_gate_v3 keeps, and that gate is turned on "
    "with it), hybrid, hybrid_core or legacy. Changes the stamp and the sweep id")


def _resolve_clone_engine(clone_engine: Optional[str], copy_move: bool) -> str:
    """The --clone-engine default: `hybrid_fast` when --copy-move is on, and
    `legacy` when it is off, so a run without the clone tier keeps the stamp
    and sweep id it always had. `hybrid_fast` is only defined behind the
    `clone_gate_v3` experiment, so selecting it adds that experiment to the
    environment the children inherit; it is recorded in the stamp and the
    sweep id like any experiment."""
    engine = clone_engine or ("hybrid_fast" if copy_move else "legacy")
    if copy_move and engine == "hybrid_fast":
        import os
        from .image_forensics.clone_gate import EXPERIMENT
        from .image_forensics.image_analysis import active_experiments
        active = active_experiments()
        if EXPERIMENT not in active:
            os.environ["METASCIENCE_IMAGE_EXPERIMENTS"] = ",".join((*active, EXPERIMENT))
            console.print(f"clone engine hybrid_fast: experiment {EXPERIMENT} turned on "
                          "(the search omits what that gate refuses)", markup=False)
    return engine


def _freeze(verb: str, no_freeze: bool) -> None:
    """Re-execute this command from a frozen copy of the package before any
    work (`image_forensics/frozen_code.py`). The host's re-registered verbs
    (`metascience image-sweep`, ...) are these same functions, so they freeze
    too. A freeze that cannot be established refuses; it never falls back."""
    from .image_forensics.frozen_code import FrozenCodeError, ensure_frozen
    try:
        ensure_frozen(verb, opt_out=no_freeze)
    except FrozenCodeError as exc:
        console.print(f"{verb}: {exc}", markup=False)
        raise typer.Exit(2) from exc


def _severity_color(severity: str | None) -> str:
    return SEVERITY_COLORS.get(normalize_severity(severity), "white")


def print_severity(result: dict, message: str | None = None) -> None:
    """Print a tool result's severity verdict with the canonical color."""
    sev = normalize_severity(result.get("severity"))
    color = _severity_color(sev)
    # Applicability guards carry their reason in `error`, not `explanation`;
    # falling back keeps a refusal from printing as a bare severity with no cause.
    text = message or result.get("explanation") or result.get("error") or ""
    console.print(f"[{color}]{sev.upper()}[/{color}]: {text}")


def bail_on_error(result: dict) -> None:
    """Exit with an error message if a tool returned a structured error."""
    if result.get("error"):
        console.print(f"[red]Error: {result['error']}[/red]")
        raise typer.Exit(1)


def _panel_detector_onnx(explicit) -> str | None:
    """The model path for a verb, discovering the installed one when unset.

    Every verb that takes `--panel-detector-onnx` resolves through here, so
    the sweep, a single paper and the benchmarks cannot disagree about where a
    model lives -- the disagreement that left `auto` on `gutter` for a whole
    corpus while two exports sat installed. Discovery is a path lookup only;
    the resolved mode and the weights sha256 remain the stamp flags.
    """
    if explicit:
        return str(explicit)
    from .image_forensics.model_store import discover_panel_detector_onnx
    path, note = discover_panel_detector_onnx()
    if note and not path:
        console.print(f"[dim]panel detector: {note}[/dim]")
    return str(path) if path else None


@app.command("detect")
def image_analysis_cmd(
    pdf_path: Path = typer.Argument(..., help="The paper's main PDF"),
    paper_dir: Optional[Path] = typer.Option(
        None, "--paper-dir",
        help="Paper directory: enables the supplement-container media harvest "
             "(.docx/.epub zip media, loose image files)"),
    si_pdf: Optional[List[Path]] = typer.Option(
        None, "--si-pdf", help="Supplement PDF harvested into the same pool. Repeatable."),
    include_supplements: bool = typer.Option(
        False, "--include-supplements",
        help="Harvest SI PDFs and loose supplement media. Default is main "
             "document only -- two copies of the same SI are not findings."),
    stated_reuse: bool = typer.Option(
        False, "--stated-reuse",
        help="The paper states these panels re-show earlier ones; the result "
             "is capped at indeterminate (a stated representative image is "
             "not duplication evidence)"),
    out_dir: Optional[Path] = typer.Option(
        None, "--out-dir", help="Where panel PNGs + panels.json land (default <paper_dir>/panels/)"),
    max_panels: Optional[int] = typer.Option(
        None, "--max-panels",
        help="Panel harvest budget (default 200)."),
    montage: bool = typer.Option(
        False, "--montage",
        help="Write side-by-side composites of each fired group into "
             "<out_dir>/review/ for human side-by-side verification"),
    clone_engine: Optional[str] = typer.Option(None, "--clone-engine", help=_CLONE_ENGINE_HELP),
    image_workers: int = typer.Option(0, "--image-workers", min=0, help="Within-paper processes; 0 uses available CPUs with memory headroom."),
    max_pairs: Optional[int] = typer.Option(None, "--max-within-pairs", help="Within-paper transform comparisons; 0 means unlimited"),
    copy_move: bool = typer.Option(
        False, "--copy-move",
        help="Also search INSIDE each panel for a region pasted from "
             "elsewhere in the same panel (intra-panel clone tier; opt-in)"),
    reassemble_tiles: bool = typer.Option(
        False, "--reassemble-tiles",
        help="Paste each strip-sliced photograph back into one panel "
             "(perceptual tiers only) instead of withholding its strips; opt-in"),
    keypoint_mode: str = typer.Option(
        "plain", "--keypoint-mode",
        help="Transformed-tier descriptors/matching: 'plain' (raw SIFT, 2-NN ratio; default), 'rootsift_g2nn' (RootSIFT + G2NN, no equalisation; kept or raised inliers on every real Masliah pair walked, BioFors blot recall@1%FPR 0.12->0.31) or 'heq_rootsift_g2nn' (adds global equalisation: best on tight BioFors crops, LOSES on assembled Masliah figures 14->7 of 43). Opt-in; changes the stamp and the sweep id"),
    low_texture_keypoints: bool = typer.Option(
        True, "--low-texture-keypoints/--no-low-texture-keypoints",
        help="Let low-texture (blot-like) panels into the keypoint tier instead "
             "of withholding them from every tier; matches are tagged "
             "low_texture_pair. Default on since v1.52.0"),
    hires_pixels: bool = typer.Option(
        False, "--hires-pixels",
        help="Build the figure source ledger and let a keypoint-verified, larger "
             "publisher/PMC rendition supply the PIXELS of an embedded stream to the "
             "transformed and clone tiers (identity and byte tiers unchanged). "
             "Opt-in; changes the stamp and the sweep id"),
    adjacent_caption_labels: bool = typer.Option(
        False, "--adjacent-caption-labels",
        help="Let a '(see figure on previous page)' caption on the next page label "
             "the previous page's one unlabelled figure (label_basis "
             "adjacent_page_pointer). Opt-in; changes the stamp and the sweep id"),
    stencil_art: bool = typer.Option(
        False, "--stencil-art",
        help="Harvest 1-bit /ImageMask streams of figure size as stencil_art panels "
             "(perceptual/keypoint tiers only): the line-art figures of 1990s-2000s "
             "JBC/AJP papers. Opt-in; changes the stamp and the sweep id"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output JSON file"),
):
    """Detect duplicated image panels within one paper (QUARANTINED).

    The delivered severity is always `indeterminate` while the detector is
    unvalidated on ground truth; the uncalibrated signal is printed as
    `severity_before_quarantine`. Release criteria live in the tool's module
    docstring; `metascience image-sweep` + `image-benchmark` produce the evidence.
    """
    from .image_forensics.image_analysis import analyze_paper_images

    if not pdf_path.exists():
        console.print(f"[red]File not found: {pdf_path}[/red]")
        raise typer.Exit(1)

    extra = {} if max_panels is None else {"max_panels": max_panels}
    # An explicit --si-pdf list is an opt-in to harvest those files.
    want_si = include_supplements or bool(si_pdf)
    from .history_runtime import isolated_image_analysis
    result = isolated_image_analysis(analyze_paper_images,
        str(pdf_path),
        out_dir=str(out_dir) if out_dir else None,
        stated_reuse=stated_reuse,
        si_pdfs=[str(p) for p in (si_pdf or [])] or None,
        paper_dir=str(paper_dir) if paper_dir else None,
        include_supplements=want_si,
        copy_move=copy_move, clone_engine=_resolve_clone_engine(clone_engine, copy_move),
        max_pairs=max_pairs, image_workers=image_workers,
        reassemble_tiles=reassemble_tiles,
        keypoint_mode=keypoint_mode,
        low_texture_keypoints=low_texture_keypoints,
        hires_pixels=hires_pixels,
        adjacent_caption_labels=adjacent_caption_labels,
        stencil_art=stencil_art,
        **extra,
    )
    bail_on_error(result)
    print_severity(result)
    if result.get("quarantined"):
        console.print(
            f"[yellow]QUARANTINED[/yellow] — uncalibrated signal: "
            f"[bold]{result.get('severity_before_quarantine')}[/bold] "
            f"({result.get('quarantine_reason', '')})")
    console.print(
        f"[bold]Panels:[/bold] {result.get('n_panels', 0)}  "
        f"[bold]Eligible:[/bold] {result.get('n_eligible', 0)}  "
        f"[bold]Groups:[/bold] {result.get('n_duplicate_groups', 0)}  "
        f"[bold]Pairs:[/bold] {result.get('n_duplicate_pairs', 0)}  "
        f"[bold]Panels implicated:[/bold] {result.get('n_panels_implicated', 0)}"
    )
    for note in result.get("tiers_not_run") or []:
        console.print(f"[yellow]tier not run:[/yellow] {note}")
    for g in result.get("duplicate_groups") or []:
        sbq = g.get("severity_before_quarantine", "")
        color = _severity_color(sbq) if sbq else "cyan"
        console.print(f"  [{color}]{g.get('kind')}[/{color}] "
                      f"([dim]{sbq}[/dim]) "
                      f"{g.get('sentence', '')}")
        # Group `panels` is a list of panel uid STRINGS; `placements` is a
        # dict keyed by uid for tiers 2-4 and the one panel's list for tier 1.
        placements = g.get("placements") or {}
        for uid in g.get("panels", []):
            pls = placements.get(uid, []) if isinstance(placements, dict) \
                else placements
            places = ", ".join(
                f"p{pl.get('page')}"
                + (f"/{pl['figure_label']}" if pl.get("figure_label") else "")
                for pl in pls if isinstance(pl, dict))
            console.print(f"      [dim]{uid} @ {places}[/dim]")
    for c in result.get("caveats") or []:
        console.print(f"[dim]caveat: {c}[/dim]")

    if montage and result.get("duplicate_groups"):
        # Best-effort composites for the human check the quarantine demands.
        try:
            import cv2
            import numpy as np
            review_dir = Path(result.get("output_dir") or
                              (out_dir or pdf_path.parent / "panels")) / "review"
            review_dir.mkdir(parents=True, exist_ok=True)
            # Group `panels` holds "<document>:<panel_id>" uid strings; the
            # normalized PNGs live under the harvest out-dir named by
            # panel_id (main harvest at the root, SI under si_<stem>/).
            panels_root = Path(str(out_dir)) if out_dir \
                else pdf_path.parent / "panels"

            def _panel_png(uid: str):
                pid = uid.split(":", 1)[1] if ":" in uid else uid
                hits = sorted(panels_root.rglob(f"{pid}.png")) or \
                    sorted(panels_root.rglob(f"*{pid}*.png"))
                return hits[0] if hits else None

            for i, g in enumerate(result["duplicate_groups"], 1):
                imgs = []
                for uid in g.get("panels", []):
                    ip = _panel_png(uid) if isinstance(uid, str) else None
                    if ip is not None:
                        img = cv2.imread(str(ip))
                        if img is not None:
                            imgs.append(img)
                if len(imgs) < 2:
                    continue
                h = max(im.shape[0] for im in imgs)
                pad = [cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 8,
                                          cv2.BORDER_CONSTANT,
                                          value=(0, 0, 255)) for im in imgs]
                path = review_dir / f"group_{i}_{g.get('kind')}.png"
                cv2.imwrite(str(path), cv2.hconcat(pad) if len(
                    {p.shape[0] for p in pad}) == 1 else np.hstack(pad))
                console.print(f"[green]montage:[/green] {path}")
        except Exception as exc:  # noqa: BLE001 -- a convenience, never a failure
            console.print(f"[dim]montage skipped: {exc}[/dim]")

    if output:
        output.write_text(json.dumps(result, indent=2, default=str))
        console.print(f"[green]Written: {output}[/green]")


@app.command("corpus")
def image_corpus_cmd(
    corpus: Path = typer.Argument(..., help="Directory of paper subdirectories"),
    workers: Optional[int] = typer.Option(
        None, "--workers",
        help="Parallel worker processes (default: cores-1). Each worker pins "
             "its own BLAS/OpenCV thread pool to one thread; without that, "
             "N workers x N threads is oversubscription that runs slower "
             "than serial."),
    max_descriptors: int = typer.Option(
        800, "--max-descriptors-per-panel",
        help="Keypoint cap per panel, strongest first. Bounds both RAM and "
             "the quadratic verification cost."),
    include_reviews: bool = typer.Option(
        False, "--include-reviews",
        help="Sweep review articles too. Off by default: a review reusing "
             "figures from the primary literature is normal, attributed "
             "practice and would bury the interesting signal."),
    adjudicate: bool = typer.Option(
        True, "--adjudicate/--no-adjudicate",
        help="Have an LLM triage every surviving match against a catalogue of "
             "innocuous explanations (preprint/postprint, shared atlas, stock "
             "art, publisher furniture). One call per PAPER PAIR. It may only "
             "downgrade -- it can never escalate a match or add one."),
    backend: Optional[str] = typer.Option(
        None, "--backend",
        help="LLM CLI for the adjudication pass: claude (default), grok, or codex."),
    model: Optional[str] = typer.Option(
        None, "--model", help="Model for the adjudication pass. Default follows --backend."),
    budget_usd: Optional[float] = typer.Option(
        None, "--budget-usd", help="Cap for the adjudication pass"),
    offline: bool = typer.Option(
        False, "--offline",
        help="Skip the CrossRef bibliography fetch. Every paper then "
             "classifies as type-undetermined and is INCLUDED, and no "
             "publication year is available to say which paper is later."),
    limit: Optional[int] = typer.Option(
        None, "--limit", help="Sweep only the first N papers (for a smoke run)"),
    furniture_from: Optional[Path] = typer.Option(
        None, "--furniture-from",
        help="A furniture.json (default: the corpus's own "
             ".image_track/furniture.json when present). A small paper set "
             "cannot see its publisher's badges and logos; the corpus-wide "
             "sweep already did"),
    papers: Optional[Path] = typer.Option(
        None, "--papers",
        help="Restrict to these paper dir names (file, one per line) -- e.g. "
             "one author's set, small enough to verify every pair exhaustively"),
    max_pairs: Optional[int] = typer.Option(
        None, "--max-pairs",
        help="Cap on cross-paper panel pairs to verify (default 4,000,000). "
             "Above the cap the sweep takes a UNIFORM RANDOM sample and says "
             "so -- raise it to buy exhaustive coverage at ~0.6 ms/pair, "
             "which is the only way a 'no matches' result means the corpus "
             "was actually screened end to end."),
):
    """Find the same image in two DIFFERENT papers, across a whole corpus.

    Mode 2 of the image analysis module. Harvests and describes every paper in
    parallel (cached on the source PDF's own sha256, so a re-sweep costs
    seconds), screens publisher furniture corpus-wide, verifies every
    cross-paper pair geometrically, and triages what survives.

    Everything it reports is a QUARANTINED signal: reuse between a preprint
    and its own journal version, or between a paper and its corrigendum, is
    expected and legitimate.
    """
    from .image_forensics.image_corpus import (sweep, write_reports,
                               write_cross_paper_matches)
    from .llm_backend import resolve_backend

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)

    be = resolve_backend(backend)
    model = model or be.default_model
    if budget_usd is not None and not be.supports_budget:
        console.print(
            f"[red]{be.name} has no spend cap; re-run without --budget-usd "
            f"or use --backend claude.[/red]")
        raise typer.Exit(2)

    from .image_forensics.sweep import read_names
    names = read_names(papers) if papers else None
    furn = furniture_from
    if furn is None:
        default_furn = corpus / ".image_track" / "furniture.json"
        furn = default_furn if default_furn.is_file() else None
    res = sweep(corpus, workers=workers, max_descriptors=max_descriptors,
                include_reviews=include_reviews, offline=offline, limit=limit,
                adjudicate=adjudicate, model=model, budget_usd=budget_usd,
                max_pairs=max_pairs, backend=be.name, papers=names,
                furniture_from=furn,
                progress=lambda m: console.print(m))

    matches = res["matches"]
    cleared = [h for h in matches if h.get("reuse_evidence") is False]
    console.print(
        f"\n[bold]{len(matches)}[/bold] reportable match(es) across "
        f"{res['n_papers_swept']} papers; "
        f"[bold]{len(matches) - len(cleared)}[/bold] without an innocuous "
        f"explanation")
    for h in matches:
        adj = h.get("adjudication") or {}
        colour = "green" if h.get("reuse_evidence") is False else "yellow"
        console.print(f"  [{colour}]{h['a_paper']}[/{colour}]  ~  "
                      f"[{colour}]{h['b_paper']}[/{colour}]")
        s = h.get("match_stats") or {}
        console.print(f"      rotation {s.get('rotation_deg', 0):.1f} deg, "
                      f"scale {s.get('scale', 0):.2f}, "
                      f"{s.get('n_inliers', 0)} keypoints"
                      + (f"  [dim]{adj.get('category')}: "
                         f"{adj.get('explanation', '')[:90]}[/dim]"
                         if adj else ""))
    written = write_reports(res, corpus)
    # The markdown is for a human reading a corpus; this is for the
    # review workbench rendering ONE paper's findings. Without it a
    # panel shared with a DIFFERENT paper never reaches the reviewer,
    # because prose is not a surface a UI can draw boxes from.
    studio = write_cross_paper_matches(res, corpus)
    if studio:
        console.print(f"[dim]cross_paper_matches.json written for "
                      f"{len(studio)} paper(s)[/dim]")
    console.print(f"\n[green]Report:[/green] {written['corpus_report']}")
    console.print(f"[dim]{len(written) - 1} per-paper report(s) written into "
                  f"the later paper's own directory[/dim]")


_SNAPSHOT_HELP = ("After each paper's run is sealed, remove pixel snapshots from its panels/ "
                  "folder: 'media' (default) removes text_regions/media and inventory/, keeps "
                  "the text-mask JSON; 'all' also removes text_regions/ (masks); 'off' keeps "
                  "everything. The sealed run keeps the text_regions files; inventory/ is not "
                  "archived and needs a re-detection before a new cross-paper run.")


def _snapshot_level(level: Optional[str]) -> Optional[str]:
    """Validate --snapshot-cleanup and hand it to every child via the environment."""
    from .image_forensics import panel_reclaim
    if level is None:
        return None
    level = level.strip().lower()
    if level not in panel_reclaim.LEVELS:
        raise typer.BadParameter(f"--snapshot-cleanup must be one of {', '.join(panel_reclaim.LEVELS)}")
    os.environ[panel_reclaim.ENV] = level
    return level


@app.command("sweep")
def image_sweep_cmd(
    corpus: Path = typer.Argument(
        ..., help="Directory of paper subdirectories (one level of batch "
                  "folders such as grok_run/ is descended)"),
    papers: Optional[Path] = typer.Option(
        None, "--papers",
        help="Text or JSONL file of paper directory names; only these are swept"),
    limit: Optional[int] = typer.Option(
        None, "--limit",
        help="Run at most N of the papers NOT yet done -- a count of work, "
             "not a prefix of the corpus"),
    only_unrun: bool = typer.Option(
        False, "--only-unrun",
        help="Skip any paper that already has a status file, whatever it says"),
    force: bool = typer.Option(
        False, "--force", help="Re-run every selected paper, ignoring the stamp"),
    segment_montages: bool = typer.Option(
        True, "--segment-montages/--no-segment-montages",
        help="Split multi-panel figures so duplication BETWEEN panels of one "
             "composite is visible (default on in `sweep` and `analyze`)"),
    panel_detector: str = typer.Option(
        "auto", "--panel-detector",
        help="Splitter for --segment-montages: 'auto' (default since v1.52.0: "
             "'learned' when $METASCIENCE_PANEL_DETECTOR_ONNX or "
             "--panel-detector-onnx names a usable model, else 'gutter', said "
             "in the log), 'gutter' (projection profiles) or 'learned' (refuses "
             "when the model is unavailable). The RESOLVED value is stamped"),
    panel_detector_onnx: Optional[Path] = typer.Option(
        None, "--panel-detector-onnx",
        help="Exported ONNX model for --panel-detector learned"),
    panel_classifier: str = typer.Option(
        "off", "--panel-classifier",
        help="Typed-chart demotion: 'off' (default), 'learned' (score the members of "
             "standing matches with the panel-type classifier and keep a match "
             "between charts as context; refuses without a model) or 'auto' "
             "('learned' when an installed model is found). The RESOLVED value "
             "and the model sha256 are stamped"),
    panel_classifier_onnx: Optional[Path] = typer.Option(
        None, "--panel-classifier-onnx",
        help="The classifier ONNX (default: $METASCIENCE_PANEL_CLASSIFIER_ONNX or the install directory)"),
    reassemble_tiles: bool = typer.Option(
        False, "--reassemble-tiles",
        help="Paste each strip-sliced photograph back into one tile_composite "
             "panel (perceptual tiers only) instead of withholding its strips. "
             "Opt-in; changes the stamp and the sweep id"),
    keypoint_mode: str = typer.Option(
        "plain", "--keypoint-mode",
        help="Transformed-tier descriptors/matching: 'plain' (raw SIFT, 2-NN ratio; default), 'rootsift_g2nn' (RootSIFT + G2NN, no equalisation; kept or raised inliers on every real Masliah pair walked, BioFors blot recall@1%FPR 0.12->0.31) or 'heq_rootsift_g2nn' (adds global equalisation: best on tight BioFors crops, LOSES on assembled Masliah figures 14->7 of 43). Opt-in; changes the stamp and the sweep id"),
    low_texture_keypoints: bool = typer.Option(
        True, "--low-texture-keypoints/--no-low-texture-keypoints",
        help="Let low-texture (blot-like) panels into the keypoint tier instead "
             "of withholding them from every tier (pHash still refuses them; "
             "matches tagged low_texture_pair). Default on since v1.52.0"),
    hires_pixels: bool = typer.Option(
        False, "--hires-pixels",
        help="Build the figure source ledger and let a keypoint-verified, larger "
             "publisher/PMC rendition supply the PIXELS of an embedded stream to the "
             "transformed and clone tiers (identity and byte tiers unchanged). "
             "Opt-in; changes the stamp and the sweep id"),
    adjacent_caption_labels: bool = typer.Option(
        False, "--adjacent-caption-labels",
        help="Let a '(see figure on previous page)' caption on the next page label "
             "the previous page's one unlabelled figure (label_basis "
             "adjacent_page_pointer). Opt-in; changes the stamp and the sweep id"),
    stencil_art: bool = typer.Option(
        False, "--stencil-art",
        help="Harvest 1-bit /ImageMask streams of figure size as stencil_art panels "
             "(perceptual/keypoint tiers only): the line-art figures of 1990s-2000s "
             "JBC/AJP papers. Opt-in; changes the stamp and the sweep id"),
    include_supplements: bool = typer.Option(
        False, "--include-supplements",
        help="Harvest SI PDFs and loose supplement media too"),
    rendered_regions: bool = typer.Option(
        False, "--rendered-regions",
        help="Also compare the caption-anchored whole-figure renders, for "
             "figures with no eligible embedded panel -- vector figures, "
             "strip-sliced photographs, low-texture-only figures. Keypoint "
             "tier only; default off until measured"),
    clone_engine: Optional[str] = typer.Option(None, "--clone-engine", help=_CLONE_ENGINE_HELP),
    max_pairs: Optional[int] = typer.Option(None, "--max-within-pairs", help="Within-paper transform comparisons; 0 means unlimited"),
    copy_move: bool = typer.Option(
        False, "--copy-move",
        help="Also search INSIDE each panel for a region pasted from "
             "elsewhere in the same panel (intra-panel clone tier). Opt-in "
             "until its adjudicated fire rate is measured; changes the stamp"),
    max_panels: int = typer.Option(200, "--max-panels", help="Harvest budget per paper"),
    furniture_from: Optional[Path] = typer.Option(
        None, "--furniture-from",
        help="A furniture.json from an earlier sweep (else screened from the "
             "panel indexes already on disk)"),
    furniture_pass: bool = typer.Option(
        True, "--furniture-pass/--no-furniture-pass",
        help="After the run, re-screen corpus furniture and re-run only the "
             "papers it touches"),
    emit_v2: bool = typer.Option(
        True, "--emit-v2/--no-emit-v2",
        help="Write forensic_review_image/findings.v2.json per paper so "
             "db-push and the workbench see the run"),
    render_exhibits: bool = typer.Option(
        True, "--render-exhibits/--no-render-exhibits",
        help="Write panels/review/review_manifest.json for fired papers"),
    fetch_pmc_figures: bool = typer.Option(
        True, "--fetch-pmc-figures/--no-fetch-pmc-figures",
        help="NETWORK: before running, fetch PMC figure images for papers with "
             "no PDF and a JATS XML that were never fetched (serial, 1.5 s "
             "apart), so they are analysed instead of refused no_pdf. Failed "
             "fetches are retried only by `fetch-pmc-figures`"),
    image_workers: int = typer.Option(0, "--image-workers", min=0, help="Within-paper CPU budget; 0 auto-divides available cores among active papers. Memory limits apply."),
    jobs: Optional[int] = typer.Option(
        None, "--jobs", help="Concurrent child processes (default cores-1; "
                             "each holds MuPDF+OpenCV, ~300 MB)"),
    timeout_s: float = typer.Option(
        600.0, "--timeout-s", help="Per-paper child timeout; the process group is killed"),
    sweep_id: Optional[str] = typer.Option(
        None, "--sweep-id", help="Name of this sweep (default date_fingerprint_seg)"),
    retry_failed: bool = typer.Option(
        True, "--retry-failed/--skip-failed",
        help="Re-run papers whose last child timed out / crashed / returned garbage"),
    skip_sha: Optional[List[str]] = typer.Option(
        None, "--skip-sha",
        help="Skip papers whose MAIN pdf has this sha256 (repeatable) -- "
             "known interstitial downloads"),
    adjudicate: bool = typer.Option(
        False, "--adjudicate/--no-adjudicate",
        help="After the sweep, run the image adjudicator over every fired "
             "paper (SPENDS): the whole isolated pipeline in one command"),
    adjudicate_models: str = typer.Option(
        "claude:sonnet", "--adjudicate-models",
        help="backend:model list for --adjudicate (see image-adjudicate)"),
    adjudicate_concurrency: int = typer.Option(4, "--adjudicate-concurrency"),
    no_freeze: bool = typer.Option(False, "--no-freeze", help=_NO_FREEZE_HELP),
    snapshot_cleanup: Optional[str] = typer.Option(None, "--snapshot-cleanup", help=_SNAPSHOT_HELP),
):
    """Run the image-duplication track over a corpus: free, resumable, retained.

    One child subprocess per paper (a hung or crashing PDF costs one paper,
    not the run). Every paper gets panels/image_track_status.json with a
    stamp naming the sweep, the detector fingerprint, the flags, the
    furniture set as it applied, and the inputs; a re-run skips papers whose
    stamped answer is the one this sweep would produce and prints why each
    other paper is not done. Fired papers keep image_duplication_findings.json,
    a review manifest, and a findings-v2 document in forensic_review_image/.

    The sweep itself never spends; --adjudicate is the one paid step, and
    it is off unless asked for.
    """
    from .image_forensics.sweep import read_names, run_sweep

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)
    _snapshot_level(snapshot_cleanup)
    _freeze("image sweep", no_freeze)
    names = read_names(papers) if papers else None
    clone_engine = _resolve_clone_engine(clone_engine, copy_move)
    summary = run_sweep(
        corpus, sweep_id=sweep_id, segment_montages=segment_montages,
        include_supplements=include_supplements, max_panels=max_panels,
        rendered_regions=rendered_regions, copy_move=copy_move,
        clone_engine=clone_engine, max_pairs=max_pairs,
        furniture_from=furniture_from, furniture_pass=furniture_pass,
        emit_v2=emit_v2, render_exhibits=render_exhibits, jobs=jobs, image_workers=image_workers,
        timeout_s=timeout_s, papers=names, limit=limit, force=force,
        only_unrun=only_unrun, retry_failed=retry_failed,
        skip_sha=tuple(skip_sha or ()),
        panel_detector=panel_detector,
        panel_detector_onnx=_panel_detector_onnx(panel_detector_onnx),
        panel_classifier=panel_classifier,
        panel_classifier_onnx=str(panel_classifier_onnx) if panel_classifier_onnx else None,
        reassemble_tiles=reassemble_tiles,
        keypoint_mode=keypoint_mode,
        low_texture_keypoints=low_texture_keypoints,
        hires_pixels=hires_pixels,
        adjacent_caption_labels=adjacent_caption_labels,
        stencil_art=stencil_art,
        fetch_pmc_figures=fetch_pmc_figures,
        log=lambda s: console.print(s, markup=False, highlight=False))
    fr = summary["fire_rate"]
    if fr.get("any_alarm"):
        console.print("[red]FORMAT ALARM[/red]: a tier fired on more than "
                      f"{100 * fr['format_alarm_threshold']:.0f}% of the papers "
                      "that ran. A detector firing that often is describing "
                      "the file format, not the data; do not read per-paper "
                      "results as findings until it is gated.")
    if summary.get("failed_by_subtype"):
        console.print("[yellow]child failures[/yellow]: "
                      + ", ".join(f"{k} {v}" for k, v in
                                  sorted(summary["failed_by_subtype"].items()))
                      + " -- these papers are UNEXAMINED and will be retried "
                        "by the next run")
    if adjudicate:
        from .image_forensics.adjudicate import run_adjudication
        console.print("[bold]adjudicating fired papers -- this SPENDS[/bold]")
        run_adjudication(
            corpus, sweep_id=summary.get("sweep_id"),
            models=_parse_models(adjudicate_models), require_all=True,
            papers=names, concurrency=adjudicate_concurrency,
            log=lambda s: console.print(s, markup=False, highlight=False))


@app.command("dataset-fetch")
def image_dataset_fetch_cmd(
    root: Path = typer.Option(_datasets_root(), "--root", help="Local dataset storage, outside Git"),
    dataset: str = typer.Option("all", "--dataset", help="all, biofors, wifs2024, or rsiid"),
    rsiid_train: bool = typer.Option(False, "--rsiid-train", help="Also fetch the 36.9 GB training archive"),
):
    """Download pinned image benchmarks; retain checksums and acquisition failures."""
    from .image_forensics.dataset_fetch import fetch_datasets
    try:
        receipt = fetch_datasets(root, dataset, rsiid_train=rsiid_train)
    except (OSError, ValueError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    console.print(f"Download receipts: {root / 'downloads.json'}", markup=False)
    if any(r["status"] == "unavailable" for r in receipt["files"].values()
           if dataset == "all" or r["dataset"] == dataset):
        raise typer.Exit(1)


@app.command("dataset-prepare")
def image_dataset_prepare_cmd(
    root: Path = typer.Option(_datasets_root(), "--root"),
    dataset: str = typer.Option("all", "--dataset"),
    category: str = typer.Option("Blot/Gel", "--category", help="BioFors modality; Blot/Gel includes more than Western blots"),
):
    """Normalize released annotations without treating missing images as clean."""
    from .image_forensics.dataset_benchmark import prepare
    try:
        manifest = prepare(root, dataset, category)
    except (OSError, ValueError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    for name, row in manifest["inventory"].items():
        console.print(f"{name}: {row['status']}, cases={row['n_cases']} {row.get('detail', '')}", markup=False)
    console.print(f"Manifest: {root / 'manifest.json'}", markup=False)
    if any(row["status"] != "ready" for row in manifest["inventory"].values()):
        raise typer.Exit(1)


@app.command("dataset-run")
def image_dataset_run_cmd(
    root: Path = typer.Option(_datasets_root(), "--root"),
    out: Optional[Path] = typer.Option(None, "--out", help="Default $METASCIENCE_IMAGE_RUNS/dataset_benchmarks, then the data-disk runs store /dataset_benchmarks, then ROOT/runs"),
    dataset: str = typer.Option("all", "--dataset"),
    limit: int = typer.Option(10, "--limit", min=0, help="Cases per dataset/method/label stratum; 0 selects all"),
    seed: int = typer.Option(0, "--seed"),
    supported_only: bool = typer.Option(False, "--supported-only", help="Sample only mechanisms supported by the enabled detector tasks; report omitted cases"),
    variants: str = typer.Option("original", "--variants", help="Comma-separated original,jpeg75,half"),
    workers: int = typer.Option(2, "--workers", min=1),
    timeout: float = typer.Option(90, "--timeout", min=1),
    copy_move: bool = typer.Option(True, "--copy-move/--no-copy-move", help="Enable opt-in within-panel detector in this benchmark"),
    segment_montages: bool = typer.Option(False, "--segment-montages/--no-segment-montages"),
    panel_detector: str = typer.Option("auto", "--panel-detector",
                                       help="Splitter for --segment-montages: auto (default), gutter or learned (ONNX; refuses when unavailable)"),
    panel_detector_onnx: Optional[Path] = typer.Option(None, "--panel-detector-onnx"),
    low_texture_keypoints: bool = typer.Option(True, "--low-texture-keypoints/--no-low-texture-keypoints",
                                               help="Route low-texture (blot-like) panels to the keypoint tier instead of withholding them from every tier (default on)"),
    keypoint_mode: str = typer.Option(
        "plain", "--keypoint-mode",
        help="Transformed-tier descriptors/matching: 'plain' (raw SIFT, 2-NN ratio; default), 'rootsift_g2nn' (RootSIFT + G2NN, no equalisation; kept or raised inliers on every real Masliah pair walked, BioFors blot recall@1%FPR 0.12->0.31) or 'heq_rootsift_g2nn' (adds global equalisation: best on tight BioFors crops, LOSES on assembled Masliah figures 14->7 of 43). Opt-in; changes the stamp and the sweep id"),
    no_freeze: bool = typer.Option(False, "--no-freeze", help=_NO_FREEZE_HELP),
):
    """Stress-test production deterministic detection; retain cases and a Markdown scorecard."""
    from .image_forensics.dataset_benchmark import default_runs_dir, run_benchmark
    _freeze("image dataset-run", no_freeze)
    try:
        card = run_benchmark(root, out or default_runs_dir(root, "dataset_benchmarks"), dataset=dataset, limit=limit, seed=seed,
                             variants=tuple(v.strip() for v in variants.split(",")), workers=workers,
                             timeout=timeout, copy_move=copy_move, segment_montages=segment_montages,
                             panel_detector=panel_detector,
                             panel_detector_onnx=_panel_detector_onnx(panel_detector_onnx),
                             low_texture_keypoints=low_texture_keypoints, keypoint_mode=keypoint_mode,
                             supported_only=supported_only)
    except (OSError, ValueError, KeyError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    console.print(f"Results: {card['run_dir']}", markup=False)
    if not card["code_unchanged_during_run"] or any(any(v.get("status_counts", {}).get(s, 0) for s in ("input_error", "failed", "timeout"))
           for v in card["results"].values()):
        raise typer.Exit(1)


@app.command("dataset-compose")
def image_dataset_compose_cmd(
    root: Path = typer.Option(_datasets_root(), "--root"),
    positives: int = typer.Option(60, "--positives", min=1, help="EDD positive pairs per category"),
    negatives: int = typer.Option(60, "--negatives", min=0, help="EDD negative pairs per category"),
    singles: int = typer.Option(30, "--singles", min=0, help="one-panel composites per category (must come back unsplit)"),
    categories: str = typer.Option("Blot/Gel,Microscopy", "--categories", help="Comma-separated BioFors categories"),
    seed: int = typer.Option(0, "--seed"),
    prepare_all: bool = typer.Option(True, "--prepare/--no-prepare", help="Rebuild the harness manifest for ALL datasets afterwards"),
):
    """Compose BioFors panels into figures with KNOWN boxes and a KNOWN duplicate pair, per layout family."""
    from .image_forensics.dataset_composites import build
    from .image_forensics.dataset_benchmark import prepare
    try:
        build(root, categories=tuple(c.strip() for c in categories.split(",") if c.strip()),
              positives_per_category=positives, negatives_per_category=negatives, singles_per_category=singles,
              seed=seed, log=lambda s: console.print(s, markup=False))
        if prepare_all:
            prepare(root, "all")
    except (OSError, ValueError, KeyError, FileNotFoundError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)


@app.command("overlap-bench")
def image_overlap_bench_cmd(
    profile: str = typer.Option("dev", "--profile", help="dev (~715 pairs, ~60 composites) or full (~2,340 pairs, ~100 composites)"),
    root: Optional[Path] = typer.Option(None, "--dataset-root", help="Image-dataset root holding biofors/ (default: $METASCIENCE_IMAGE_DATASETS, then the data-disk public_datasets store)"),
    out: Optional[Path] = typer.Option(None, "--out", help="Results go to OUT/<fingerprint[:12]>/<profile>/ (default: $METASCIENCE_IMAGE_RUNS/overlap_bench, then the data-disk runs store /overlap_bench, then <dataset root>/runs/overlap_bench)"),
    workers: int = typer.Option(2, "--workers", min=1, max=16),
    layers: str = typer.Option("matcher,pipeline", "--layers", help="Comma-separated: matcher (tiers on pairs), pipeline (composites end to end)"),
    compare: Optional[list[Path]] = typer.Option(None, "--compare", help="Give twice (RUN_A RUN_B run dirs) to diff two runs item by item instead of running"),
    build_pool: bool = typer.Option(False, "--build-pool", help="Rebuild the source pool from the dataset and report whether it is byte-identical to the frozen manifest"),
    rescore: Optional[Path] = typer.Option(None, "--rescore", help="Re-score a finished run's pipeline layer from its saved detector answers (no detector re-run)"),
):
    """Recall by overlap, scale, rotation and photometric change, on real panel pixels, one factor at a time."""
    import json as _json

    from .image_forensics import overlap_bench as OB
    try:
        if compare:
            if len(compare) != 2:
                raise ValueError("--compare takes exactly two run directories")
            diff = OB.compare(compare[0], compare[1])
            console.print(_json.dumps(diff, indent=1), markup=False, highlight=False)
            return
        if rescore:
            summary = OB.rescore_pipeline(rescore)
            console.print(OB.markdown_table(summary["pipeline"]), markup=False, highlight=False)
            return
        if build_pool:
            pool = OB.build_pool(OB._resolve_dataset_root(root))
            text = _json.dumps(pool, indent=1, sort_keys=True) + "\n"
            same = OB.POOL_PATH.is_file() and OB.POOL_PATH.read_text(encoding="utf-8") == text
            console.print(f"pool rebuilt: {len(pool['sources'])} sources; byte-identical to {OB.POOL_PATH}: {same}", markup=False)
            if not same:
                raise typer.Exit(1)
            return
        if out is None:
            from .image_forensics.dataset_benchmark import default_runs_dir
            out = default_runs_dir(OB._resolve_dataset_root(root), "overlap_bench")
        summary = OB.run_profile(profile, out, workers=workers, dataset_root=root,
                                 layers=tuple(x.strip() for x in layers.split(",") if x.strip()),
                                 log=lambda s: console.print(s, markup=False))
    except (OSError, ValueError, KeyError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)
    if not summary.get("code_unchanged_during_run"):
        console.print("detector files changed during the run: results are not attributable to one fingerprint", markup=False)
        raise typer.Exit(1)


@app.command("panel-benchmark")
def image_panel_benchmark_cmd(
    root: Path = typer.Option(_datasets_root(), "--root"),
    out: Optional[Path] = typer.Option(None, "--out", help="Default $METASCIENCE_IMAGE_RUNS/panel_box, then the data-disk runs store /panel_box, then ROOT/runs/panel_box"),
    split: str = typer.Option("testset", "--split", help="testset or trainset of the panels600 set"),
    limit: int = typer.Option(0, "--limit", min=0, help="Figures to score (0 = all), sampled by seed"),
    seed: int = typer.Option(0, "--seed"),
    panel_detector_onnx: Optional[Path] = typer.Option(None, "--panel-detector-onnx"),
    composites: bool = typer.Option(
        False, "--composites",
        help="Score the TYPE call on the `composites` set instead of panels600 "
             "boxes. panels600 is the model's own test split; composites is "
             "real BioFors panels in our layouts, which it has never seen, so "
             "this is the off-split number"),
):
    """Score the gutter splitter and the learned detector against real panel BOXES (panels600)."""
    from .image_forensics.panel_box_benchmark import run, score_composites
    from .image_forensics.dataset_benchmark import default_runs_dir
    try:
        if composites:
            import json as _json

            from .atomicio import atomic_write_text
            card = score_composites(root, _panel_detector_onnx(panel_detector_onnx),
                                    limit=limit,
                                    log=lambda s: console.print(s, markup=False))
            target = (out or default_runs_dir(root, "panel_box")) / "composites_typing.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(target, _json.dumps(card, indent=1, default=str))
            console.print(_json.dumps(card["typing"], indent=1), markup=False,
                          highlight=False)
            console.print(f"[green]typing card:[/green] {target}")
            return
        run(root, out or default_runs_dir(root, "panel_box"), split=split, limit=limit, seed=seed,
            onnx=_panel_detector_onnx(panel_detector_onnx),
            log=lambda s: console.print(s, markup=False))
    except (OSError, ValueError, FileNotFoundError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(1)


@app.command("benchmark")
def image_benchmark_cmd(
    corpus: Path = typer.Argument(..., help="Corpus root that image-sweep ran over"),
    labels: Path = typer.Option(
        ..., "--labels", help="pubpeer_labels.json written by image-labels"),
    sweep_id: Optional[str] = typer.Option(
        None, "--sweep-id",
        help="Score only papers stamped by this sweep; others count as "
             "not_run_this_sweep. Without it the scorecard says MIXED STAMPS "
             "when results from several sweeps are being scored together"),
    papers: Optional[Path] = typer.Option(
        None, "--papers", help="Restrict scoring to these paper dir names"),
    out: Optional[Path] = typer.Option(
        None, "--out",
        help="Scorecard directory (default eval/runs/image_<corpus name>)"),
    reviews: bool = typer.Option(
        False, "--reviews/--no-reviews",
        help="Read workbench review.json image decisions for a PRECISION block"),
    reviews_from: Optional[Path] = typer.Option(
        None, "--reviews-from",
        help="A frozen review fixture from `image-reviews-export`, joined BY "
             "CONTENT (member uids, then splitter-independent parent keys) "
             "rather than by IMGDUP-n. This is the only source for a corpus "
             "reviewed in the webapp, where decisions live in the database "
             "and no review.json exists"),
    figure_kinds: Optional[Path] = typer.Option(
        None, "--figure-kinds",
        help="Human {doi: {figure: blot|micrograph|graph|unknown}} sidecar, "
             "merged over the heuristic kinds"),
    image_review: Optional[Path] = typer.Option(
        None, "--image-review",
        help="Directory of per-paper VISUAL review files (one JSON per "
             "paper_dir) recording, for each alleged figure, what the "
             "sleuths' own annotated image shows: kind and MECHANISM "
             "(cross_panel_within_paper / intra_panel_clone / cross_paper / "
             "other_integrity). Only the first is reachable by a detector "
             "comparing pairs of distinct panels, so this is what makes an "
             "IN-SCOPE recall possible."),
    show: int = typer.Option(25, "--show", help="Missed papers to list"),
):
    """Score a retained image sweep against PubPeer labels; write a dated scorecard.

    Figure-level recall is the primary number; every rate is printed beside
    its numerator and both denominators (examined positives, ALL positives).
    One attribution bucket per positive, summing to the number of positives.
    Reads files only -- never launches the detector, never spends.
    """
    from .image_forensics.benchmark import score, write_scorecard
    from .image_forensics.sweep import read_names

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)
    if not labels.is_file():
        console.print(f"[red]No labels file: {labels}[/red] -- run "
                      "`metascience image-labels` first")
        raise typer.Exit(1)
    names = read_names(papers) if papers else None
    if reviews_from and not reviews_from.is_file():
        console.print(f"[red]No review fixture: {reviews_from}[/red] -- run "
                      "`metascience image-reviews-export` first")
        raise typer.Exit(1)
    card = score(corpus, labels, sweep_id=sweep_id, papers=names,
                 reviews=reviews, reviews_from=reviews_from,
                 figure_kinds=figure_kinds,
                 image_review=image_review, show=show)
    out_dir = out or Path("eval") / "runs" / f"image_{corpus.resolve().name}"
    paths = write_scorecard(card, out_dir)
    console.print(paths["md"].read_text(encoding="utf-8"), markup=False,
                  highlight=False)
    console.print(f"[green]scorecard:[/green] {paths['json']}  "
                  f"[dim]({paths['dated'].name})[/dim]")


@app.command("reviews-export")
def image_reviews_export_cmd(
    corpus: Path = typer.Argument(..., help="Corpus root the decisions were recorded against"),
    out: Path = typer.Option(..., "--out", help="Fixture path to write (.jsonl)"),
    name: Optional[str] = typer.Option(
        None, "--corpus-name", help="Corpus name in the database (default: the dir name)"),
    db_url: Optional[str] = typer.Option(None, "--db-url"),
    local_db: Optional[Path] = typer.Option(None, "--local-db", help="Read local image-review SQLite events against sealed runs"),
    archive_root: Optional[List[Path]] = typer.Option(None, "--archive-root", help="Additional root containing exact sealed runs for this project; repeatable, requires --local-db"),
    since: str = typer.Option("", "--since", help="Local review timestamp lower bound (ISO 8601)"),
    missed_out: Optional[Path] = typer.Option(None, "--missed-out", help="Also write reviewer-recorded MISSED duplications as ground-truth JSON files (one per paper) into this folder; requires --local-db"),
):
    """Freeze the shared database's review decisions into a content-keyed fixture.

    `IMGDUP-n` is an INDEX into a paper's group list, so a re-sweep re-points
    every decision recorded against it. This writes each standing decision
    (the latest per run/issue/reviewer) beside the member uids and parent
    streams it was recorded against, which is what `image-benchmark
    --reviews-from` joins on. Read-only: it touches neither the corpus nor the
    decisions.
    """
    from .image_forensics.review_fixture import export

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)
    if missed_out is not None and local_db is None:
        console.print("[red]--missed-out reads the local review database; pass --local-db[/red]")
        raise typer.Exit(1)
    try:
        export(corpus, out, corpus=name, db_url=db_url, local_database=local_db, since=since, archive_roots=archive_root,
               log=lambda s: console.print(s, markup=False, highlight=False))
        if missed_out is not None:
            from .image_forensics.review_fixture import export_missed
            export_missed(local_db, name or corpus.resolve().name, missed_out,
                          log=lambda s: console.print(s, markup=False, highlight=False))
    except (OSError, ValueError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc


# --- image-gate ---------------------------------------------------------------

@app.command("gate")
def image_gate_cmd(
    profile: str = typer.Option("targeted", "--profile", help="targeted (default, what a detector edit runs before push): every hard per-item check -- the papers holding the reviewed Masliah fixture's true issues, an 8-per-stratum RSIID subsample, audits, ground truth; quick: adds the full 203-paper Masliah sweep and the 40-per-stratum RSIID sample (full-corpus recall and fire rate, on demand); full: also reviewed-581 negatives; dev: two RSIID cases per stratum, no corpus sweeps"),
    config: Optional[Path] = typer.Option(None, "--config", help="Default eval/gate/config.json"),
    out: Optional[Path] = typer.Option(None, "--out", help="Default eval/gate"),
    jobs: Optional[int] = typer.Option(None, "--jobs", help="Concurrent sweep children"),
    force: bool = typer.Option(False, "--force", help="Re-run even if this fingerprint is already recorded"),
    accept: Optional[str] = typer.Option(None, "--accept", help="Make the recorded JSON for this 12-char fingerprint the baseline; add a CHANGELOG line saying why"),
    note: str = typer.Option("", "--note", help="Recorded in the baseline with --accept"),
    compare_only: bool = typer.Option(False, "--compare-only", help="Do not run; compare the recorded JSON for the code on disk against the baseline"),
    no_freeze: bool = typer.Option(False, "--no-freeze", help=_NO_FREEZE_HELP),
):
    """The detector regression gate: sweep the SCRATCH corpora and synthetic sets
    for the code on disk (by default only the items the hard gates read; the
    full-corpus profiles run on demand, and a baseline is accepted only from
    one of them), write eval/gate/<fingerprint>.json, and FAIL if a
    lane did not run (papers not run after one serial retry) or a per-item hard
    gate moves against the baseline: a reviewed true issue that fired no longer
    fires, an RSIID true-positive case lost or abstained, a new false-positive
    case, a ground-truth issue no longer caught. Figure-level hit sets are
    reported beside their chance expectation, never as a hard gate. Never
    spends: there is no adjudication here. Never touches a live corpus: every
    configured corpus must carry a SCRATCH marker.
    """
    from .image_forensics import gate as G
    if not accept and not compare_only:
        # Only a measuring run freezes; --accept/--compare-only read files.
        # The gate's sweeps record the snapshot in their sweep.json.
        _freeze("image gate", no_freeze)
    try:
        if accept:
            dst = G.accept(accept, out=out, note=note)
            console.print(f"baseline: {dst}", markup=False)
            return
        baseline = G.load_baseline(out)
        if compare_only:
            rec_path = G.recorded_for(G.fingerprint(), out, profile=profile)
            if rec_path is None:
                console.print(f"no gate record for fingerprint {G.short_fp()}; run `metascience image-gate`", markup=False)
                raise typer.Exit(2)
            import json as _json
            record = _json.loads(rec_path.read_text(encoding="utf-8"))
        else:
            record = G.run(profile, config=config, out=out, jobs=jobs, force=force,
                           log=lambda s: console.print(s, markup=False))
        comparison = G.compare(record, baseline)
        console.print(G.render(record, comparison), markup=False, highlight=False)
        if comparison["hard_failures"]:
            raise typer.Exit(1)
    except (OSError, ValueError, KeyError, FileNotFoundError) as exc:
        console.print(f"image-gate: {exc}", markup=False)
        raise typer.Exit(2)


# --- image-benchmark-compare -------------------------------------------------
@app.command("benchmark-compare")
def image_benchmark_compare_cmd(
    a: Path = typer.Argument(..., help="Baseline scorecard JSON (A)"),
    b: Path = typer.Argument(..., help="Candidate scorecard JSON (B)"),
    markdown: Optional[Path] = typer.Option(
        None, "--markdown", help="Also write the comparison markdown here"),
):
    """Compare two image-benchmark scorecards over the SAME corpus and labels.

    Refuses when corpus or labels sha256 differ. Every rate is printed beside
    its numerator and denominator; per-paper gained/lost lists are read only
    inside the window both (possibly `--show`-truncated) miss lists cover.
    Reads two files; launches nothing, spends nothing.
    """
    from .image_forensics.benchmark import compare_scorecards, render_comparison

    for path in (a, b):
        if not path.is_file():
            console.print(f"[red]No scorecard file: {path}[/red]")
            raise typer.Exit(1)
    try:
        cmp = compare_scorecards(json.loads(a.read_text(encoding="utf-8")),
                                 json.loads(b.read_text(encoding="utf-8")))
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]", markup=False)
        raise typer.Exit(1)
    text = render_comparison(cmp)
    console.print(text, markup=False, highlight=False, soft_wrap=True)
    if markdown is not None:
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(text, encoding="utf-8")
        console.print(f"[green]comparison:[/green] {markdown}")
# ----------------------------------------------------------------------------


@app.command("labels")
def image_labels_cmd(
    corpus: Path = typer.Argument(..., help="Corpus root (DOI-named paper dirs)"),
    cache: Optional[Path] = typer.Option(
        None, "--cache", help="PubPeer page/image cache (default <corpus>/.pubpeer_cache)"),
    out: Optional[Path] = typer.Option(
        None, "--out",
        help="Where to write the labels (default <corpus>/.image_track/pubpeer_labels.json)"),
    limit: Optional[int] = typer.Option(None, "--limit"),
    images: bool = typer.Option(
        True, "--images/--no-images",
        help="Also cache the marked-up figures sleuths attached"),
):
    """Build the PubPeer image-integrity label set for a corpus (NETWORK).

    The only benchmark verb that goes online: serial, rate-limited, cached.
    A paper whose PubPeer status could not be determined is recorded as
    UNKNOWN and excluded from every denominator, never scored as clean.
    """
    from .image_forensics.labels import build_labels

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)
    build_labels(corpus, cache_dir=cache, out=out, limit=limit, images=images,
                 log=lambda s: console.print(s, markup=False, highlight=False))


@app.command("fetch-pmc-figures")
def image_fetch_pmc_figures_cmd(
    corpus: Path = typer.Argument(..., help="Corpus root"),
    papers: Optional[Path] = typer.Option(
        None, "--papers", help="Restrict to these paper dir names (file)"),
    only_positives: Optional[Path] = typer.Option(
        None, "--only-positives",
        help="A pubpeer_labels.json: fetch only its image-integrity positives"),
    limit: Optional[int] = typer.Option(None, "--limit"),
    delay_s: float = typer.Option(
        1.5, "--delay-s", help="Pause after every request (serial by design)"),
    force: bool = typer.Option(
        False, "--force",
        help="Fetch even for papers that have a PDF or a manifest already"),
    all_papers: bool = typer.Option(
        False, "--all",
        help="Every paper, PDF or not: fetch the figure images as images "
             "(not only the PDF-less fallback)"),
    resolve_pmcids: bool = typer.Option(
        False, "--resolve-pmcids",
        help="First convert PMID -> PMCID via NCBI for papers lacking one "
             "(written to metadata.json), so `no_pmcid` means NCBI has no "
             "PMC version, not that the fetcher never recorded it"),
):
    """Fetch PMC figure renders for papers that have no PDF (NETWORK).

    One page request plus one per figure, serial, `--delay-s` apart. Writes
    <paper>/pmc_figures/ with a manifest; the image track then examines the
    renders through the `pmc_render` channel (perceptual and keypoint tiers
    only -- a render is not the authors' bytes). The `sweep` verb fetches
    for never-attempted XML-only papers itself; use this verb to retry
    refusals or to fetch for papers that have a PDF (`--all`).
    """
    from .image_forensics.pmc_figures import run_fetch
    from .image_forensics.sweep import read_names

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)
    names = read_names(papers) if papers else None
    summary = run_fetch(corpus, papers=names, only_positives=only_positives, all_papers=all_papers,
                        limit=limit, delay_s=delay_s, force=force,
                        resolve=resolve_pmcids,
                        log=lambda s: console.print(s, markup=False, highlight=False))
    if summary.get("pmcid_resolution"):
        console.print("pmcid resolution: " + ", ".join(
            f"{k} {v}" for k, v in summary["pmcid_resolution"].items()))
    console.print(f"selected {summary['selected']}, attempted "
                  f"{summary['attempted']}; outcomes: "
                  + (", ".join(f"{k} {v}" for k, v in sorted(summary["outcomes"].items()))
                     or "none"))


@app.command("pmc-oa-mirror")
def pmc_oa_mirror_cmd(
    root: Path = typer.Argument(..., help="Local PMC OA mirror directory"),
    phases: str = typer.Option(
        "metadata,figures,xml", "--phases",
        help="Comma list, run in canonical order: metadata, figures, xml, sheets, pdfs, tiffs"),
    pmcids: Optional[Path] = typer.Option(
        None, "--pmcids", help="Only these PMCIDs (one per line; PMC123 or PMC123.2)"),
    sample: Optional[int] = typer.Option(
        None, "--sample", help="A uniform random sample of N articles (after --pmcids)"),
    seed: int = typer.Option(0, "--seed"),
    workers: int = typer.Option(32, "--workers", help="Concurrent downloads"),
    floor_tb: float = typer.Option(2.2, "--floor-tb", help="Every phase stops below this free space"),
    reserve_tb: float = typer.Option(
        3.0, "--reserve-tb", help="pdfs/tiffs also leave this much for image-analysis data"),
    sheet_max_mb: float = typer.Option(50.0, "--sheet-max-mb"),
    all_versions: bool = typer.Option(False, "--all-versions",
                                      help="Every article version, not only the latest"),
    inventory_date: Optional[str] = typer.Option(None, "--inventory-date"),
    refresh_inventory: bool = typer.Option(False, "--refresh-inventory",
                                           help="Fetch the bucket's newest inventory"),
):
    """Mirror NCBI's PMC Open Access bucket s3://pmc-oa-opendata (NETWORK).

    The shared copy every detector reads: md5-verified, atomic, resumable,
    with a space floor that ends a phase as `stopped:space_floor`. The layout
    and stop states are in the README written at ROOT. Never called by a sweep.
    """
    from .image_forensics.pmc_oa_mirror import TB, run_mirror

    ids = pmcids.read_text().splitlines() if pmcids else None
    summary = run_mirror(
        root, [p.strip() for p in phases.split(",") if p.strip()], pmcids=ids, sample=sample,
        seed=seed, all_versions=all_versions, inventory_date=inventory_date,
        refresh_inventory=refresh_inventory, workers=workers, floor=int(floor_tb * TB),
        reserve=int(reserve_tb * TB), sheet_max=int(sheet_max_mb * 1e6),
        log=lambda s: console.print(s, markup=False, highlight=False))
    console.print(f"run {summary['run_id']}: "
                  + ", ".join(f"{p['phase']} {p['state']}" for p in summary["phases"]))
    if any(p["state"] != "complete" for p in summary["phases"]):
        raise typer.Exit(2)


@app.command("fetch-publisher-figures")
def image_fetch_publisher_figures_cmd(
    corpus: Path = typer.Argument(..., help="Corpus root"),
    publisher: str = typer.Option(
        "auto", "--publisher",
        help="auto (every adapter that detects the paper) | elsevier | springer | silverchair | wiley"),
    papers: Optional[Path] = typer.Option(
        None, "--papers", help="Restrict to these paper dir names (file)"),
    only_positives: Optional[Path] = typer.Option(
        None, "--only-positives",
        help="A pubpeer_labels.json: fetch only its image-integrity positives"),
    limit: Optional[int] = typer.Option(None, "--limit"),
    delay_s: float = typer.Option(
        1.5, "--delay-s", help="Pause after every request (serial by design)"),
    force: bool = typer.Option(
        False, "--force", help="Re-fetch papers that already have a manifest"),
):
    """Fetch a publisher's full-resolution figure renders (NETWORK).

    Adapters: elsevier (`<xocs:attachment>` renders named by the XML, or the
    public `gr<n>_lrg.jpg` CDN by PII), springer (media.springernature.com
    `full/` from the article HTML), silverchair (signed page URLs refetched
    over IPv4; refuses `network_route_unavailable` off an entitled route --
    this machine is NOT always on the VPN), wiley (enumerated only; every
    download refused `entitlement:403` until measured). `auto` runs every
    adapter whose detection fires. Writes <paper>/publisher_figures/ with a
    manifest (schema 1.1: publisher, route, declared and DECODED pixel size,
    a dated measured note per adapter). Which copy of a figure holds the
    most pixels is then decided per figure by `image-figure-sources`, never
    by publisher. Its own verb, not a flag on `image-fetch-pmc-figures`:
    that one selects papers WITHOUT a PDF.
    """
    from .image_forensics.publisher_figures import run_fetch
    from .image_forensics.sweep import read_names

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)
    from .image_forensics.publisher_figures import PUBLISHER_CHOICES
    publisher = publisher.strip().lower()
    if publisher not in PUBLISHER_CHOICES:
        console.print(f"[red]Unsupported publisher: {publisher}. Choices: "
                      f"{', '.join(PUBLISHER_CHOICES)}[/red]")
        raise typer.Exit(1)
    names = read_names(papers) if papers else None
    summary = run_fetch(corpus, publisher=publisher, papers=names, only_positives=only_positives,
                        limit=limit, delay_s=delay_s, force=force,
                        log=lambda s: console.print(s, markup=False, highlight=False))
    console.print(f"selected {summary['selected']}, attempted "
                  f"{summary['attempted']}; outcomes: "
                  + (", ".join(f"{k} {v}" for k, v in sorted(summary["outcomes"].items()))
                     or "none"))


def _parse_models(spec: str) -> list[tuple[str, str]]:
    """`claude:sonnet,codex:gpt-5.6-luna` -> [(backend, model), ...]; a bare
    model name means the claude backend."""
    out: list[tuple[str, str]] = []
    for item in (spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        backend, _, model = item.partition(":")
        if not model:
            backend, model = "claude", backend
        out.append((backend.strip(), model.strip()))
    if not out:
        raise typer.BadParameter("at least one backend:model is required")
    return out


@app.command("adjudicate")
def image_adjudicate_cmd(
    corpus: Path = typer.Argument(..., help="Corpus root that image-sweep ran over"),
    sweep_id: Optional[str] = typer.Option(
        None, "--sweep-id", help="Sweep whose directory receives adjudication.jsonl"),
    models: str = typer.Option(
        "claude:sonnet", "--models",
        help="Comma-separated backend:model list, e.g. "
             "'claude:sonnet,codex:gpt-5.6-luna'. With several, a group is "
             "cleared only when EVERY model clears it (--require-all)."),
    require_all: bool = typer.Option(
        True, "--require-all/--any-clears",
        help="Require every model to clear a group (measured: haiku and "
             "sonnet agreed on 65% of groups; requiring both cut the "
             "false-clear rate to 1 in 30)"),
    papers: Optional[Path] = typer.Option(None, "--papers", help="Restrict to these paper dir names"),
    limit: Optional[int] = typer.Option(None, "--limit", help="At most N papers"),
    concurrency: int = typer.Option(4, "--concurrency"),
    effort: str = typer.Option("medium", "--effort"),
    timeout: Optional[int] = typer.Option(None, "--timeout", help="Per-call seconds"),
    force: bool = typer.Option(False, "--force", help="Re-adjudicate papers already judged by this model set"),
    render_exhibits: bool = typer.Option(True, "--render-exhibits/--no-render-exhibits"),
):
    """Adjudicate every fired paper of a retained sweep (SPENDS MONEY).

    Downgrade-only: a model can release a group from the severity ladder and
    nothing else. Judges the detector's PRISTINE answer (kept beside the live
    file), writes the combined verdict back, records the pass on the status
    file, and appends one row per paper to the sweep's adjudication.jsonl.
    Claude backend = the Claude Code CLI; codex backend = the Codex CLI with
    image viewing enabled for this stage only.
    """
    from .image_forensics.adjudicate import run_adjudication
    from .image_forensics.sweep import read_names

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)
    names = read_names(papers) if papers else None
    summary = run_adjudication(
        corpus, sweep_id=sweep_id, models=_parse_models(models),
        require_all=require_all, papers=names, limit=limit,
        concurrency=concurrency, effort=effort, timeout=timeout, force=force,
        render_media=render_exhibits,
        log=lambda s: console.print(s, markup=False, highlight=False))
    if summary.get("papers_with_errors"):
        console.print(f"[yellow]{summary['papers_with_errors']} paper(s) had a "
                      "model error; their groups stand as the detector left them[/yellow]")


@app.command("screen")
def image_screen_cmd(
    corpus: Path = typer.Argument(..., help="Corpus with retained within/cross-paper image candidates"),
    screen: str = typer.Option(DEFAULT_SCREEN_SELECTOR, help="Initial backend:model; e.g. codex:gpt-5.6-luna"),
    confirm: str = typer.Option(DEFAULT_CONFIRM_SELECTOR, help="Escalation backend:model"),
    # Ten, not two: each judgment is a 1-2 minute CLI call, and Dan
    # (2026-09-14) asked that adjudication always run ten-wide for speed.
    workers: int = typer.Option(10, "--workers", min=1, help="Concurrent screening workers (default 10)"),
    limit: Optional[int] = typer.Option(None, min=1),
    timeout: int = typer.Option(300, min=1),
    max_model_calls: Optional[int] = typer.Option(
        None, "--max-model-calls", min=0,
        help="Hard ceiling on paid model calls for this run (0 = no ceiling). "
             "Counts every screen, escalation and retry, so it is not the same as "
             "--limit, which slices candidates. Defaults to "
             "METASCIENCE_IMAGE_MAX_MODEL_CALLS or 1000."),
    force: bool = typer.Option(False, help="Re-screen current decisions, retaining history"),
):
    """Screen ALL candidate types; publish only valid medium/high-confidence issues.

    Low confidence, unresolved or invalid initial answers escalate. Database
    rows, caches and counts are reconciled after the run. Detector-only and
    legacy adjudication output never bypasses this publication gate.
    """
    import asyncio
    from .image_forensics.screening import run
    if not corpus.is_dir():
        raise typer.BadParameter("corpus must be a directory")
    initial, escalation = _parse_models(screen), _parse_models(confirm)
    if len(initial) != 1 or len(escalation) != 1:
        raise typer.BadParameter("screen and confirm each take one backend:model")
    asyncio.run(run(corpus.resolve(), initial[0], escalation[0], workers, limit,
                    timeout=timeout, force=force, max_calls=max_model_calls))


@app.command("repair-source-identity")
def image_repair_source_identity_cmd(
    projects: Optional[list[Path]] = typer.Argument(
        None, help="One or more project roots; omit with --all-indexed"),
    all_indexed: bool = typer.Option(
        False, "--all-indexed", help="Use every accessible project in the workbench index"),
    apply: bool = typer.Option(
        False, "--apply", help="Write repairs; otherwise perform a read-only dry run"),
    sync_db: bool = typer.Option(
        False, "--sync-db", help="Also push reconciled findings to the configured database"),
    readjudicate: bool = typer.Option(
        False, "--readjudicate", help="Run paid model checks for changed active context"),
    workers: int = typer.Option(2, "--workers", min=1),
):
    """Repair alternate-source image aliases without changing item IDs."""
    from .image_forensics.repair_source_identity import run
    roots = [p.resolve() for p in (projects or [])]
    if all_indexed:
        from .discovery import default_index_path
        path = default_index_path()
        if not path.is_file():
            raise typer.BadParameter(f"workbench index is absent: {path}")
        index = json.loads(path.read_text(encoding="utf-8"))
        roots.extend(Path(p["root"]).resolve() for p in index.get("projects", [])
                     if p.get("root") and Path(p["root"]).is_dir())
    roots = list(dict.fromkeys(roots))
    if not roots:
        raise typer.BadParameter("supply a project root or --all-indexed")
    if readjudicate and not apply:
        raise typer.BadParameter("--readjudicate requires --apply")
    summaries = []
    for n, root in enumerate(roots, 1):
        console.print(f"[{n}/{len(roots)}] {root}", markup=False, highlight=False)
        summaries.append(asyncio.run(run(root, apply=apply, readjudicate=readjudicate,
                                         workers=workers, sync_db=sync_db)))
    keys = ("n_papers", "n_parent_pairs_evaluated", "n_parent_aliases",
            "n_ambiguous_parents", "n_verified_artifacts", "n_newly_cleared",
            "n_pending_context", "n_errors")
    result = {"revision": 2, "applied": apply, "database_sync": sync_db,
              "projects": len(roots),
              **{key: sum(s.get(key, 0) for s in summaries) for key in keys},
              "project_reports": [{"root": str(root), **{k: s.get(k) for k in keys}}
                                  for root, s in zip(roots, summaries)]}
    print(json.dumps(result, indent=2))
    if result["n_errors"]:
        raise typer.Exit(1)


@app.command("adjudicate-cross")
def image_adjudicate_cross_cmd(
    corpus: Path = typer.Argument(..., help="Corpus root whose papers carry cross_paper_matches.json"),
    screen_model: str = typer.Option(
        "haiku", "--screen-model",
        help="Judges every pending pair first (cheap screen)"),
    confirm_model: Optional[str] = typer.Option(
        "sonnet", "--confirm-model",
        help="Re-judges pairs the screen would clear or left undecided; a "
             "match is cleared only when BOTH models say explained. "
             "--no-confirm runs the screen alone."),
    no_confirm: bool = typer.Option(False, "--no-confirm", help="Screen model only"),
    effort: str = typer.Option("high", "--effort"),
    timeout: Optional[int] = typer.Option(900, "--timeout", help="Per-call seconds"),
    budget_usd: Optional[float] = typer.Option(None, "--budget-usd", help="Per-call spend cap"),
    force: bool = typer.Option(False, "--force", help="Re-judge matches that already carry a verdict"),
    backend: Optional[str] = typer.Option(None, "--backend", help="claude (default) | codex | grok"),
):
    """Adjudicate the cross-paper matches already on disk (SPENDS MONEY).

    The sweep-time adjudicator is only reachable from a full image-corpus
    run; this verb reads every paper's cross_paper_matches.json, deduplicates
    the mirror rows, and runs the screen-then-confirm ladder over the matches
    with no verdict. Downgrade-only, fails open per pair, rewrites the
    per-paper files when done. Rebuild the review feed afterwards
    (`metascience image-review-items <corpus>`) so the queue sees verdicts.
    """
    import asyncio
    from .image_forensics.image_corpus import readjudicate_cross_matches
    from .llm_backend import resolve_backend

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)
    be = resolve_backend(backend)
    if budget_usd is not None and not be.supports_budget:
        console.print(f"[red]{be.name} has no spend cap; re-run without "
                      "--budget-usd or use --backend claude.[/red]")
        raise typer.Exit(2)
    summary = asyncio.run(readjudicate_cross_matches(
        corpus, screen_model=screen_model,
        confirm_model=None if no_confirm else confirm_model,
        effort=effort, timeout=timeout, budget_usd=budget_usd, force=force,
        backend=be.name,
        progress=lambda s: console.print(s, markup=False, highlight=False)))
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("screen", "confirm")}, default=str))


@app.command("rebuild-exhibits")
def image_rebuild_exhibits_cmd(
    corpus: Path = typer.Argument(..., help="Corpus root that image-sweep ran over"),
    papers: Optional[Path] = typer.Option(None, "--papers", help="Restrict to these paper dir names"),
    workers: int = typer.Option(3, "--workers"),
):
    """Re-render every paper's exhibits and review manifest from the findings
    already on disk. This is the backfill for the unaligned control
    (`match_control`), which is measured at render time and lives in the
    manifest. Free, local, idempotent; the sweep stamp is untouched, so
    nothing is re-swept or re-adjudicated."""
    from .image_forensics.review_media import rebuild_exhibits
    from .image_forensics.sweep import read_names

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)
    names = read_names(papers) if papers else None
    out = rebuild_exhibits(
        corpus, papers=names, workers=workers,
        progress=lambda s: console.print(s, markup=False, highlight=False))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"},
                     default=str))


@app.command("figure-sources")
def image_figure_sources_cmd(
    corpus: Path = typer.Argument(..., help="Corpus root that image-sweep ran over"),
    papers: Optional[Path] = typer.Option(None, "--papers", help="Restrict to these paper dir names"),
    workers: int = typer.Option(3, "--workers"),
    force: bool = typer.Option(False, "--force", help="Rebuild ledgers that are current"),
):
    """Build every swept paper's figure source ledger
    (`panels/figure_sources.json`): each figure's renditions -- the embedded
    PDF stream(s) with a raw-stream proof, `pmc_figures/`,
    `publisher_figures/`, fetchpdf `_figures/`, supplement copies -- with
    decoded pixel size and a keypoint-verified link to the PDF stream, and
    the largest VERIFIED rendition as `best_pixels`. Free, local, idempotent;
    the sweep stamp is untouched. Identity stays with the PDF stream: this
    changes no detector answer."""
    from .image_forensics.figure_sources import run_ledgers
    from .image_forensics.sweep import read_names

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)
    names = read_names(papers) if papers else None
    out = run_ledgers(
        corpus, papers=names, workers=workers, force=force,
        progress=lambda s: console.print(s, markup=False, highlight=False))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"},
                     default=str))


@app.command("identity-backfill")
def image_identity_backfill_cmd(
    corpus: Path = typer.Argument(..., help="Corpus root that image-sweep ran over"),
    papers: Optional[Path] = typer.Option(None, "--papers", help="Restrict to these paper dir names"),
    workers: int = typer.Option(3, "--workers"),
):
    """Write every swept paper's `panels/panel_identity.json`: per placement
    the page, page size and rotation, the affine, the exact crop polygon
    and the sub-panel letter read from the PDF's own text -- computed once
    from the PDF and keyed to its sha256, so the viewer and the evidence
    packets stop re-deriving them from a live PDF that may have been
    replaced. Free, local, idempotent; the sweep stamp is untouched."""
    from .image_forensics.panel_identity import backfill
    from .image_forensics.sweep import read_names

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)
    names = read_names(papers) if papers else None
    out = backfill(corpus, papers=names, workers=workers,
                   progress=lambda line: console.print(line, markup=False, highlight=False))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, default=str))


@app.command("blot-scan")
def image_blot_scan_cmd(
    corpus: Path = typer.Argument(..., help="Corpus root that image-sweep ran over"),
    papers: Optional[Path] = typer.Option(None, "--papers", help="Restrict to these paper dir names"),
    workers: int = typer.Option(4, "--workers", help="Papers scanned in parallel"),
    max_pairs: int = typer.Option(
        25_000, "--max-pairs",
        help="Strip pairs compared per paper; a paper over it is complete:false, with the count"),
    include_frequency: bool = typer.Option(
        False, "--include-frequency",
        help="Also run the synthetic-blot frequency field (research only; chance on real splices)"),
    panel_detector_onnx: Optional[Path] = typer.Option(
        None, "--panel-detector-onnx",
        help="Panel model for the learned Blots arm (default: the installed one; none -> typer_not_run)"),
    no_localize: bool = typer.Option(
        False, "--no-localize",
        help="Do not run CRAFT for parents the sweep kept no text mask for (tiny, tile_member); "
             "under an enforced text policy those are then refused by name"),
    force: bool = typer.Option(False, "--force", help="Rescan papers whose sidecar is current"),
    no_freeze: bool = typer.Option(False, "--no-freeze",
                                   help="Run the live tree instead of a frozen snapshot (recorded)"),
):
    """The blot pass (`image_forensics/blots/`): for every swept paper, find
    blot regions -- the panel model's Blots boxes INCLUDING those under the
    splitter's side floor, plus band rows found directly in each parent
    image -- and measure every strip pair (shape + shared grain over offset x
    identity/mirror/rot180 x scale) and every region's straight seams.
    Writes `panels/blots/blot_scan.json` and `blot_pairs.jsonl.gz`, stamped
    with the run they derive from; resumes by that stamp. NO thresholds and
    no verdicts: scoring is `blot-benchmark`. Outside the detector
    fingerprint: no retained image run goes stale. Local, never spends."""
    _freeze("image blot-scan", no_freeze)
    from .image_forensics.blots.scan import ScanOptions, run_corpus
    from .image_forensics.sweep import read_names

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)
    names = set(read_names(papers)) if papers else None
    out = run_corpus(corpus, names=names, workers=workers,
                     options=ScanOptions(max_pairs=max_pairs, include_frequency=include_frequency),
                     force=force, panel_detector_onnx=str(panel_detector_onnx) if panel_detector_onnx else None,
                     localize=not no_localize,
                     progress=lambda line: console.print(line, markup=False, highlight=False))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, default=str))
    if out["errors"]:
        raise typer.Exit(1)


@app.command("blot-benchmark")
def image_blot_benchmark_cmd(
    corpus: Path = typer.Argument(..., help="Corpus root that blot-scan ran over"),
    split: str = typer.Option("dev", "--split", help="dev or holdout: names the labels file and the record"),
    labels: Optional[Path] = typer.Option(
        None, "--labels", help="Labels payload (default <corpus>/.image_track/pubpeer_labels.<split>.json)"),
    review: Optional[Path] = typer.Option(
        None, "--review", help="Per-paper visual reviews (default <corpus>/.image_track/pubpeer_review)"),
    out_dir: Path = typer.Option(Path("eval/blots"), "--out-dir",
                                 help="Where <blot sha>-<split>.json is written"),
    write: bool = typer.Option(True, "--write/--no-write", help="Write the record (a holdout only once)"),
):
    """Score `blot-scan` sidecars against PubPeer labels: per rule (shape x
    grain x region basis), figure-agreeing hits on papers alleging blot reuse,
    any fire on blot positives, fires on screened-clean papers -- each beside
    its denominator, every unscored paper counted by why. Refuses to pool
    sidecars from different blot code, detector fingerprints, panel models or
    text policies; refuses to score a holdout twice for one blot code.
    Read-only on the corpus."""
    from .image_forensics.blots.score import benchmark, write_record

    labels = labels or corpus / ".image_track" / f"pubpeer_labels.{split}.json"
    review = review or corpus / ".image_track" / "pubpeer_review"
    if split not in ("dev", "holdout") or not labels.exists():
        console.print(f"[red]split must be dev or holdout, and {labels} must exist[/red]")
        raise typer.Exit(1)
    result = benchmark(corpus, labels, review, split)
    console.print(json.dumps(result["populations"]), markup=False, highlight=False)
    console.print(f"{'basis':13s}{'grain':18s}{'shape':>6s}{'g':>5s}  reuse hit  reuse any  blot any   negatives",
                  markup=False, highlight=False)
    for r in result["table"]:
        rule = r["grain_key"] + ("" if r["noise_floor"] is None else f">n{r['noise_floor']}")
        console.print(f"{r['basis']:13s}{rule:18s}{r['shape']:>6}{r['grain']:>5}  "
                      f"{r['reuse_hit']:>4}/{r['n_reuse']:<4} {r['reuse_any']:>7}    {r['blot_any']:>3}/{r['n_blot']:<4} "
                      f"{r['neg_fire']:>4}/{r['n_neg']}", markup=False, highlight=False)
    if write:
        try:
            path = write_record(out_dir, result)
        except FileExistsError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(2) from exc
        console.print(f"wrote {path}", markup=False, highlight=False)


@app.command("patch-benchmark")
def image_patch_benchmark_cmd(
    corpus: Path = typer.Argument(..., help="Swept corpus root (panels/panel_index.json per paper)"),
    labels: Path = typer.Option(..., "--labels", help="Labels payload naming screened-clean papers and their split, "
                                "or a review fixture (.jsonl) whose papers without a true_issue are halved by hash"),
    split: str = typer.Option("dev", "--split", help="dev or holdout"),
    workers: int = typer.Option(8, "--workers", help="Panels measured in parallel"),
    max_per_paper: int = typer.Option(20, "--max-per-paper", help="Panels sampled per paper (seeded)"),
    out_dir: Path = typer.Option(Path("eval/blots"), "--out-dir",
                                 help="Where pasted_patch-<code sha>-<corpus>-<split>.json is written"),
    render_dir: Optional[Path] = typer.Option(None, "--render",
                                              help="Also draw 20 clean-panel fires and 20 misses here"),
    write: bool = typer.Option(True, "--write/--no-write", help="Write the record (a holdout only once)"),
):
    """Measure the pasted-patch detector (`image_forensics/pasted_patch`,
    deterministic, outside the detector fingerprint, not called by the
    sweep): fire rate on the Blots/Microscopy panels of screened-clean
    papers under each degradation, and recall of synthetic erase / smudge /
    paste edits on the same panels after downscaling and JPEG. Read-only on
    the corpus."""
    from .image_forensics.pasted_patch import bench as B

    if split not in ("dev", "holdout") or not labels.exists():
        console.print(f"[red]split must be dev or holdout, and {labels} must exist[/red]")
        raise typer.Exit(1)
    result = B.run(corpus, labels, split, workers=workers, max_per_paper=max_per_paper)
    console.print(f"{result['n_panels']} panels from {result['n_papers_scored']} papers; skipped {result['skips']}",
                  markup=False, highlight=False)
    for t in result["null"]:
        if t["side"] == "any":
            console.print(f"null {t['degradation']:10s} panels {t['panels_fired']}/{t['panels_searched']}"
                          f"  papers {t['papers_fired']}/{t['papers_searched']}", markup=False, highlight=False)
    for t in result["recall"]:
        if t["frac"] >= 0.02 and t["kind"] != "paste_same":
            console.print(f"recall {t['kind']:11s} {t['frac']:.2f} {t['scale']}|{t['q']}  {t['hit']}/{t['n']}"
                          f"  traceable {t['hit_traceable']}/{t['n_traceable']}", markup=False, highlight=False)
    if render_dir:
        specs, _ = B.panel_specs(corpus, B.clean_papers(labels, split), max_per_paper=max_per_paper)
        console.print(json.dumps(B.render(result, {s["uid"]: s for s in specs}, render_dir)),
                      markup=False, highlight=False)
    if write:
        try:
            path = B.write_record(out_dir, result)
        except FileExistsError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(2) from exc
        console.print(f"wrote {path}", markup=False, highlight=False)


@app.command("render-videos")
def image_render_videos_cmd(
    corpus: Path = typer.Argument(..., help="Corpus root that image-sweep ran over"),
    papers: Optional[Path] = typer.Option(None, "--papers", help="Restrict to these paper dir names"),
    max_videos: Optional[int] = typer.Option(
        None, "--max-videos", help="Per-paper cap (default: every eligible group)"),
    workers: int = typer.Option(3, "--workers"),
    repair_existing: bool = typer.Option(False, "--repair-existing",
        help="Replace legacy videos and clips with changed citations using the current renderer"),
    include_unadjudicated: bool = typer.Option(
        False, "--include-unadjudicated",
        help="Also render for papers no adjudicator has stamped (skipped by "
             "default: an in-flight judgement may clear the group and will "
             "rewrite the manifest)"),
):
    """Render missing animations for rotation >30 degrees or flip plus >=25% zoom,
    excluding rotations within 3 degrees of 180. Includes the title card.
    Missing citations are fetched and cached before
    local rendering; no model calls. A video already on disk is
    re-attached unless --repair-existing selects an outdated render."""
    from .image_forensics.review_media import render_missing_videos
    from .image_forensics.sweep import read_names

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)
    names = read_names(papers) if papers else None
    out = render_missing_videos(
        corpus, papers=names, max_videos=max_videos, workers=workers,
        include_unadjudicated=include_unadjudicated,
        repair_existing=repair_existing,
        progress=lambda s: console.print(s, markup=False, highlight=False))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"},
                     default=str))


@app.command("review-items")
def image_review_items_cmd(
    project_root: Path = typer.Argument(..., help="A project directory of paper folders"),
    no_materialise: bool = typer.Option(
        False, "--no-materialise",
        help="Do not write segment crops; items whose panel has no PNG say so"),
    include_cleared: bool = typer.Option(
        True, "--include-cleared/--candidates-only",
        help="Carry adjudicator-cleared groups (as context) or drop them"),
    cached: bool = typer.Option(False, "--cached", help="Serve the cache if present"),
    fast_cache: bool = typer.Option(False, "--fast-cache", help="Validate displayed evidence; refresh discovery separately"),
    summary_only: bool = typer.Option(False, "--summary", help="Counts only, no items"),
):
    """Every reviewable image item in a project, ranked, as JSON (for the
    workbench's image review system). Builds the feed, caches it under
    <project>/.image_track/image_review_items.json, and prints it -- or, with
    --cached, prints the cache when present and builds only when absent."""
    from .image_review import read_cache, read_fast_cache, write_cache
    out = read_fast_cache(project_root) if fast_cache else (read_cache(project_root) if cached else None)
    if out is None:
        out = write_cache(project_root, materialise=not no_materialise,
                          include_cleared=include_cleared)
    if summary_only:
        out = {k: v for k, v in out.items() if k != "items"}
    print(json.dumps(out, default=str))


@app.command("review-write")
def image_review_write_cmd(
    project_root: Path = typer.Argument(..., help="A project directory of paper folders"),
    item: str = typer.Option(..., "--item", help="Item id (within:… or cross:…)"),
    decision: str = typer.Option(..., "--decision"),
    reviewer: str = typer.Option(..., "--reviewer"),
    note: Optional[str] = typer.Option(None, "--note"),
):
    """Record one human decision on an image item: review.json for the
    paper(s) involved, plus the corpus ledger for a cross-paper pair."""
    from .image_review import write_decision
    try:
        out = write_decision(project_root, item, decision, reviewer, note)
    except (ValueError, FileNotFoundError) as exc:
        print(json.dumps({"error": str(exc)}))
        raise typer.Exit(2)
    print(json.dumps(out, default=str))


@app.command("summary-figure")
def image_summary_figure_cmd(
    project_root: Path = typer.Argument(..., help="A project directory of paper folders"),
    item: str = typer.Option(..., "--item", help="Item id (within:… or cross:…)"),
    rebuild: bool = typer.Option(False, "--rebuild", help="Redraw even if a fresh PNG exists"),
):
    """ONE PubPeer-ready PNG for an image review item: both panels, the
    red/green inlier boxes and the identifying labels baked into the image.
    Cached under <project>/.image_track/summary/ and printed as JSON."""
    from .image_review import summary_figure_for_item
    out = summary_figure_for_item(project_root, item, rebuild=rebuild)
    print(json.dumps(out, default=str))
    if out.get("error"):
        raise typer.Exit(2)




@app.command("preflight")
def preflight_cmd(backend: Optional[str] = typer.Option(None, "--backend")):
    """Report image capabilities; optionally check a model CLI."""
    from .preflight import checks
    rows = checks(backend)
    ready = all(r.get("available") for r in rows if r["required"])
    console.print_json(data={"ready": ready, "checks": rows})
    if not ready:
        raise typer.Exit(1)


@app.command("analyze")
def analyze_cmd(paper: Path = typer.Argument(..., exists=True, file_okay=False),
                timeout_s: float = typer.Option(600.0, "--timeout-s"),
                segment_montages: bool = typer.Option(True, "--segment-montages/--no-segment-montages"),
                panel_detector: str = typer.Option(
                    "auto", "--panel-detector",
                    help="'auto' (default: learned when a model is configured, else gutter), 'gutter' or 'learned' (refuses when unavailable)"),
                panel_detector_onnx: Optional[Path] = typer.Option(None, "--panel-detector-onnx"),
                reassemble_tiles: bool = typer.Option(
                    False, "--reassemble-tiles",
                    help="Paste strip-sliced photographs back into one panel each (opt-in)"),
                sync: bool = typer.Option(False, "--sync"),
                snapshot_cleanup: Optional[str] = typer.Option(None, "--snapshot-cleanup", help=_SNAPSHOT_HELP)):
    """Run detection and mandatory AI screening, retaining compatible artifacts."""
    _snapshot_level(snapshot_cleanup)
    from .pipeline import run
    from .preflight import assert_ready
    from .image_forensics.screening_reconcile import reconcile_project, project_root
    from .history_db import try_sync
    from .history_runtime import preserve_image
    assert_ready()
    result = asyncio.run(run(paper.resolve(), timeout_s=timeout_s,
                             segment_montages=segment_montages,
                             panel_detector=panel_detector,
                             panel_detector_onnx=_panel_detector_onnx(panel_detector_onnx),
                             reassemble_tiles=reassemble_tiles))
    root = project_root(paper.resolve())
    if result.get("ran"):
        from .image_forensics.retain import write_v2_document
        from .analysis_runs import now
        write_v2_document(paper.resolve(), {
            "findings_rows_v2": result.get("findings", []),
            "pipeline_record": result,
            "status": (result.get("output") or {}).get("status", {}),
        }, {"completed_at": now()})
        saved = preserve_image(paper.resolve(), "Standalone image analysis")
        result["finalization"] = reconcile_project(root, push=False, papers=[paper.resolve()])
        if sync:
            result["shared_sync"] = try_sync(root, [saved["id"]] if saved else [])
    console.print_json(data=result)
    if result.get("is_error") or result.get("execution_status") != "completed":
        raise typer.Exit(1)
    if sync and result.get("shared_sync", {}).get("state") != "synced":
        raise typer.Exit(1)


@app.command("sync")
def sync_cmd(root: Path = typer.Argument(..., exists=True, file_okay=False),
             run: Optional[List[str]] = typer.Option(None, "--run")):
    """Synchronize retained image runs and publication state with the local findings database."""
    from .analysis_runs import Archive, read
    from .history_db import try_sync
    index = read(Archive(root).base / "index.json", {"runs": {}})["runs"]
    selected = run if run is not None else [uid for uid, r in index.items()
                                           if r["component"] == "image_forensics"]
    for uid in selected:
        if uid not in index or index[uid]["component"] != "image_forensics":
            raise typer.BadParameter(f"Not an image run: {uid}")
    result = try_sync(root, selected)
    console.print_json(data=result)
    if result.get("state") != "synced":
        raise typer.Exit(1)


@app.command("workspace-reclaim")
def workspace_reclaim_cmd(
    root: Path = typer.Argument(..., exists=True, file_okay=False),
    apply: bool = typer.Option(False, "--apply",
                               help="actually delete; without this it only reports"),
    min_age_seconds: int = typer.Option(3600, "--min-age-seconds",
                                        help="never touch a tree touched this recently"),
    orphan_age_seconds: int = typer.Option(
        6 * 3600, "--orphan-age-seconds",
        help="an unsealed run idle this long with no live owner is orphaned: "
             "sealed failed, then reclaimed"),
):
    """Remove producer workspaces under `.analysis_runs/work` that back nothing.

    Reports by default and deletes only with `--apply`, because it removes real
    data: a plan is taken, every tree is re-measured, and the WHOLE operation
    aborts if any changed since the plan. It only ever touches
    `.analysis_runs/work`, so sources, `objects/`, the sealed manifests, the
    paid screening ledger, the cumulative furniture set and the review fixtures
    are all out of reach by construction -- see `workspace_reclaim`'s docstring
    for why each is excluded.
    """
    from . import workspace_reclaim

    plan = workspace_reclaim.plan(root, min_age_seconds=min_age_seconds,
                                  orphan_age_seconds=orphan_age_seconds)
    console.print_json(data={k: v for k, v in plan.items()
                             if k not in ("directories", "orphans", "staging_files")}
                       | {"n_directories": len(plan["directories"]),
                          "n_staging_files": len(plan["staging_files"])})
    if not apply:
        console.print("[yellow]report only -- pass --apply to delete[/yellow]")
        return
    removed = workspace_reclaim.apply(plan)
    console.print_json(data=removed)


@app.command("panel-types")
def image_panel_types_cmd(
    corpus: Path = typer.Argument(..., help="Corpus root that image-sweep ran over"),
    papers: Optional[Path] = typer.Option(None, "--papers", help="Restrict to these paper dir names"),
    classifier_onnx: Optional[Path] = typer.Option(
        None, "--classifier-onnx",
        help="Panel-type classifier (default: METASCIENCE_PANEL_CLASSIFIER_ONNX, then the installed one)"),
    device: str = typer.Option(
        "auto", "--device",
        help="auto (CUDA when this interpreter's onnxruntime offers it), cpu, or cuda (refuse without it)"),
    batch: int = typer.Option(32, "--batch", help="Panels per inference batch"),
    min_side: int = typer.Option(32, "--min-side", help="Panels smaller than this are counted, not scored"),
    force: bool = typer.Option(False, "--force", help="Rescore papers whose sidecar is current"),
    no_freeze: bool = typer.Option(False, "--no-freeze",
                                   help="Run the live tree instead of a frozen snapshot (recorded)"),
):
    """The panel-type SHADOW pass (`image_forensics/panel_types/`): score every
    panel of every swept paper with the operator-supplied classifier and write
    the raw class scores to `panels/types/panel_types.json`, stamped with the
    run, the code and the model. NO thresholds, no verdicts, and no detector
    reads it: `panel_type` is unchanged. Without a model it refuses before
    opening a paper. Outside the detector fingerprint. Local, never spends."""
    _freeze("image panel-types", no_freeze)
    from .image_forensics.panel_types.model import ModelUnavailable
    from .image_forensics.panel_types.scan import run_corpus
    from .image_forensics.sweep import read_names

    if not corpus.is_dir():
        console.print(f"[red]Not a directory: {corpus}[/red]")
        raise typer.Exit(1)
    if device not in ("auto", "cpu", "cuda"):
        console.print(f"[red]--device must be auto, cpu or cuda, not {device}[/red]")
        raise typer.Exit(1)
    names = set(read_names(papers)) if papers else None
    try:
        out = run_corpus(corpus, names=names, force=force, device=device, batch=batch, min_side=min_side,
                         onnx=str(classifier_onnx) if classifier_onnx else None,
                         progress=lambda line: console.print(line, markup=False, highlight=False))
    except ModelUnavailable as exc:
        console.print(f"image panel-types: {exc}", markup=False)
        raise typer.Exit(2) from exc
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, default=str))
    if out["errors"]:
        raise typer.Exit(1)


@app.command("panels-reclaim")
def panels_reclaim_cmd(
    corpus: Path = typer.Argument(..., exists=True, file_okay=False),
    apply: bool = typer.Option(False, "--apply",
                               help="actually delete; without this it only reports"),
    level: str = typer.Option("media", "--snapshot-cleanup",
                              help="'media' (default: keep text-mask JSON) or 'all' (masks too)"),
    papers: Optional[Path] = typer.Option(None, "--papers",
                                          help="Text or JSONL file of paper directory names"),
):
    """Remove pixel snapshots from already-swept papers' panels/ folders.

    The backfill of what each new run now does itself (`panel_reclaim`). A
    text_regions file goes only when a sealed run of that paper holds the same
    bytes; anything else is kept and counted. inventory/ is not archived: it is
    removed with a `panels/inventory_cleared.json` tombstone, and `complete`
    reports such a paper as needing re-detection. Reports by default.
    """
    from .image_forensics import panel_reclaim
    from .image_forensics.sweep import read_names
    if level not in ("media", "all"):
        raise typer.BadParameter("--snapshot-cleanup must be 'media' or 'all'")
    plan = panel_reclaim.plan_corpus(corpus, level=level,
                                     papers=read_names(papers) if papers else None)
    console.print(panel_reclaim.render(plan), markup=False, highlight=False)
    if not apply:
        console.print("[yellow]report only -- pass --apply to delete[/yellow]")
        return
    console.print_json(data=panel_reclaim.apply_corpus(plan))


@app.command("raw-deposit-labels")
def raw_deposit_labels_cmd(
    paths: List[Path] = typer.Argument(..., exists=True, file_okay=False,
                                       help="Paper folders, or a corpus folder holding them"),
):
    """Read the figure's labels for every figure-panel x raw-supplement-image pair.

    Backfill of what each new run now writes beside its exhibits
    (`panels/raw_deposit/labels.json`, raw_deposit.py). Reads the published
    findings, panel index and figure pixels; changes no finding. Annotation
    only: an `agree` never clears a pair.
    """
    from .image_forensics import raw_deposit
    folders = []
    for p in paths:
        if (p / "image_duplication_findings.json").is_file():
            folders.append(p)
        else:
            folders.extend(sorted(c for c in p.iterdir()
                                  if (c / "image_duplication_findings.json").is_file()))
    totals: dict = {}
    for folder in folders:
        try:
            result = json.loads((folder / "image_duplication_findings.json").read_text(encoding="utf-8"))
            out = raw_deposit.scan(folder, result)
        except Exception as exc:  # noqa: BLE001 -- one paper's failure is named, not fatal
            out = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
        for k, v in (out.get("by_status") or {}).items():
            totals[k] = totals.get(k, 0) + v
        if out.get("n_checked") or out.get("status") not in ("completed", "no_supplement_manifest"):
            console.print_json(data={"paper": folder.name, **out})
    console.print_json(data={"papers": len(folders), "by_status": totals})


@app.command("reuse-scan-export")
def reuse_scan_export_cmd(
    scan: Path = typer.Argument(..., exists=True, file_okay=False,
                                help="The scan's output folder (confirm.jsonl, labels.jsonl, panels.npz, crops/)"),
    mirror: Optional[Path] = typer.Option(None, "--mirror",
                                help="PMC OA mirror root the scan read"),
    review_root: Optional[Path] = typer.Option(None, "--review-root",
                                     help="Folder to build: paper folders plus .analysis_runs/"),
    project: str = typer.Option("pmc_reuse_v1", "--project"),
    batch_size: int = typer.Option(250, "--batch-size", min=1, help="Items per sealed run"),
    limit: Optional[int] = typer.Option(None, "--limit", min=0, help="Export at most this many items"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report the counts; write nothing"),
    include_pair: Optional[List[str]] = typer.Option(
        None, "--include-pair", help="'PMCID.v,PMCID.v': export this article pair's confirmed rows even "
                                     "if a filter would withhold them (recorded in the report); repeatable"),
    notify: bool = typer.Option(False, "--notify", help="Wake the local review service on each sealed run"),
    rows: Optional[Path] = typer.Option(None, "--rows", exists=True, dir_okay=False,
                                        help="Rows of another confirmer over the same scan table, in "
                                             "confirm.jsonl's shape (default: SCAN/confirm.jsonl)"),
    labels: Optional[Path] = typer.Option(None, "--labels", exists=True, dir_okay=False,
                                          help="Labels for --rows (default: SCAN/labels.jsonl)"),
    crops: Optional[Path] = typer.Option(None, "--crops", exists=True, file_okay=False,
                                         help="Panel crops <panel>.png for --rows (default: SCAN/crops)"),
    family: str = typer.Option("cross:reuse_scan", "--family", help="selection_family of the sealed runs"),
    matcher: Optional[str] = typer.Option(None, "--matcher", help="Name of the confirmer that wrote --rows"),
):
    """Package a corpus re-use scan's confirmed cross-paper pairs as sealed review runs.

    Copies each article's JATS XML and graphics from the mirror into
    REVIEW_ROOT/<PMCID.v>/ and seals `kind: cross` items under
    REVIEW_ROOT/.analysis_runs. Byte-identical, scanned-archive and
    many-paper pairs are counted by reason and never exported. Idempotent;
    imports nothing into any review database.
    """
    from .image_forensics.reuse_scan_export import export_reuse_scan
    pairs = []
    for value in include_pair or []:
        names = [v.strip() for v in value.split(",") if v.strip()]
        if len(names) != 2:
            raise typer.BadParameter("--include-pair takes two article ids: 'PMC1.1,PMC2.1'")
        pairs.append((names[0], names[1]))
    from .image_forensics.reuse_paths import ReusePaths
    paths = ReusePaths.configured()
    mirror = mirror or paths.mirror
    review_root = review_root or paths.review
    if not mirror.is_dir():
        raise typer.BadParameter("Provide an existing local PMC mirror with --mirror")
    report = export_reuse_scan(scan, mirror, review_root, project=project, batch_size=batch_size,
                               limit=limit, dry_run=dry_run, include_pairs=pairs, notify=notify,
                               rows_file=rows, labels_file=labels, crops_dir=crops,
                               selection_family=family, matcher=matcher,
                               log=lambda message: console.print(message, markup=False, highlight=False))
    console.print_json(data=report)


@app.command("cache-prune")
def cache_prune_cmd(
    keep: list[str] = typer.Option([], "--keep",
                                   help="also keep this detector fingerprint (>= 8 hex "
                                        "characters); the current one is always kept"),
    apply: bool = typer.Option(False, "--apply",
                               help="actually prune; without this it only reports"),
    drop_unattributable: bool = typer.Option(
        False, "--drop-unattributable",
        help="with --apply: also delete completed search rows, which cannot be "
             "attributed to a fingerprint (read the advisory first)"),
    compact: bool = typer.Option(True, "--compact/--no-compact",
                                 help="VACUUM INTO a copy and swap it in, if there is room"),
    feature_min_age_hours: float = typer.Option(
        24.0, "--feature-min-age-hours",
        help="keep pair-feature entries created this recently whatever their fingerprint "
             "(other worktrees on this machine run other fingerprints)"),
    as_json: bool = typer.Option(False, "--json", help="print the inventory as JSON"),
):
    """Inventory every image cache; with --apply, prune what no kept detector can reach.

    Read-only by default (SQLite opened `mode=ro`). Prunes progress rows and
    pair-feature entries of fingerprints outside the keep-list; compacts a
    search database only while no other process holds it and only if the
    filesystem has room, refusing by name otherwise. Text-region masks,
    compute state and frozen-code snapshots are reported, never pruned here.
    See `image_forensics.cache_prune`.
    """
    from .image_forensics import cache_prune

    try:
        inv = cache_prune.inventory(keep, feature_min_age_hours * 3600)
    except ValueError as exc:
        raise typer.BadParameter(str(exc))
    if as_json:
        console.print_json(data=inv)
    else:
        console.print(cache_prune.render(inv), markup=False, highlight=False)
    if not apply:
        console.print("[yellow]report only -- pass --apply to prune[/yellow]")
        return
    result = cache_prune.prune(keep, drop_unattributable=drop_unattributable, compact=compact,
                               feature_min_age_seconds=feature_min_age_hours * 3600)
    console.print_json(data=result)
    if any(r.get("refused") for r in result["image_search"]):
        raise typer.Exit(1)


@app.command('complete')
def image_complete_cmd(
    snapshot: Path = typer.Argument(..., exists=True, dir_okay=False),
    acceptance: Path = typer.Option(..., '--acceptance', exists=True, dir_okay=False),
    labs: Optional[Path] = typer.Option(None, '--labs', exists=True, dir_okay=False, help='JSON paper-folder to verified lab IDs; missing affiliations remain unknown.'),
    available_sources: bool = typer.Option(False, '--available-sources', help='Analyze delivered files; missing retrieval evidence stays a coverage gap.'),
    clone_engine: str = typer.Option("hybrid", "--clone-engine", help="hybrid, hybrid_core, legacy, or off (no within-panel clone tier); requires authorization matching the selected profile."),
    jobs: int = typer.Option(1, min=1),
    timeout_s: float = typer.Option(1800, '--timeout', min=1),
    pair_timeout_s: float = typer.Option(60, '--pair-timeout', min=1, help='Deadline in seconds per cross-paper pair; timeouts remain unfinished and retryable.'),
    cross_paper: str = typer.Option("exhaustive", "--cross-paper", help="exhaustive (every cross-paper pair; default) or retrieval (only pairs a descriptor index shortlists; parameters and measured recall are recorded in coverage). Each mode needs an acceptance record for its own profile."),
    pair_store: Optional[Path] = typer.Option(None, '--pair-store', dir_okay=False, help='Content-keyed pair results reused across snapshots and detector edits outside the pair matcher (default: cross_pair_store.sqlite beside the snapshot).'),
    no_freeze: bool = typer.Option(False, '--no-freeze', help=_NO_FREEZE_HELP),
    snapshot_cleanup: Optional[str] = typer.Option(None, '--snapshot-cleanup', help=_SNAPSHOT_HELP),
):
    """Complete deterministic coverage from a frozen population, after acceptance gates."""
    from .image_forensics.complete import run_complete
    _snapshot_level(snapshot_cleanup)
    _freeze('image complete', no_freeze)
    result = run_complete(snapshot, acceptance, jobs=jobs, timeout_s=timeout_s, pair_timeout_s=pair_timeout_s,
                          refresh_sources=not available_sources, clone_engine=clone_engine,
                          cross_paper=cross_paper, pair_store=pair_store,
                          labs=json.loads(labs.read_text()) if labs else None)
    console.print(json.dumps(result, indent=2, default=str))
    if result['status'] != 'complete':
        raise typer.Exit(2)


@app.command("review-export")
def review_export_cmd(
    project: Path = typer.Argument(..., exists=True, file_okay=False),
    destination: Path = typer.Argument(...),
    portable: bool = typer.Option(False, "--portable", help="Copy sealed image history for toolkit import, including private source media."),
):
    """Write a local HTML report, or a portable project for private webapp review."""
    from .review_export import export_review
    try:
        export_review(project, destination, portable=portable)
    except (OSError, ValueError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(str(destination if portable else destination / "index.html"))


# `python -m metascience_observatory_image_analysis.cli <verb>` is a natural
# thing to type, and without this it IMPORTS THIS MODULE AND EXITS 0 -- no
# output, no work, no error. That silent no-op cost three benchmark runs here
# on 2026-09-12. The package entry point stays
# `python -m metascience_observatory_image_analysis`; this makes the other
# spelling work instead of lying about it.
if __name__ == "__main__":  # pragma: no cover - exercised by the CLI, not tests
    app()
