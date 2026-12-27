"""
duplication_review_figure: turn `analyze_paper_images` findings into a
single human-review PNG.

Consumes the `duplicate_groups` list produced by
``metascience_observatory_image_analysis.tools.image_analysis.analyze_paper_images`` (or the
per-row findings the image_track child injects) plus the paper directory's
panel harvest (``<paper_dir>/panels/xref*.png``), and renders one composite
image a human can look at and either confirm or dismiss.

The output is DELIBERATELY plain:

  * one row per duplicate group, strongest tier first
  * per-row header carrying `kind`, `figure_labels`, `spans_figures`, and the
    tier-specific stat that made the call (max Hamming, RANSAC inliers, xref)
  * side-by-side panel thumbnails at native aspect, upscaled with NEAREST so
    band-level texture stays legible
  * for pairs of comparable size, a `|A - B| x N` amplified pixel-difference
    view. The N is annotated. For groups of >2 members the diff column shows
    the first two panels only; the rest sit as extra thumbnails in the row.
  * the module ALWAYS includes the module's own quarantine wording, so a
    reviewer never confuses "the detector fired" with "duplication is
    established" -- calibration status lives in
    ``tools/image_analysis.py``'s docstring.

The file is a rendering-only helper; no thresholds, no severity math, no new
match logic runs here. If it reads a group with an unfamiliar `kind` it still
renders it (label plus panel thumbnails) rather than dropping it silently.

USAGE (library)::

    from metascience_observatory_image_analysis.tools.duplication_review_figure import (
        render_review_figure,
    )
    png_path = render_review_figure(
        findings=result,                # dict from analyze_paper_images
        paper_dir=Path("papers/10.xxxx--xxxx"),
        out_path=Path("papers/10.xxxx--xxxx/duplication_review.png"),
    )

USAGE (CLI)::

    python -m metascience_observatory_image_analysis.tools.duplication_review_figure \\
        --findings result.json --paper-dir papers/10.xxxx--xxxx \\
        --out review.png
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

# Colored strips keyed by duplication kind, worst-first. If a new kind arrives
# we still render it -- see `_kind_color` -- but grey signals "no house tier
# assigned" so a reviewer notices.
_KIND_COLORS: dict[str, str] = {
    "same_xref_reused": "#7f1d1d",       # tier 1 -- deepest red
    "identical_stream": "#b91c1c",       # tier 2
    "near_duplicate_phash": "#c2410c",   # tier 3
    "transformed_match": "#a16207",      # tier 4
    "shared_field_overlap": "#0e7490",   # tier 6 -- one field, shifted
    "intra_panel_clone": "#6d28d9",      # tier 5 -- inside ONE panel (opt-in)
    "same_field_independent_capture": "#525252",  # reported but NOT evidence
    "channel_overlay_reshow": "#525252",          # a channel beside its own merge; NOT evidence
    "chart_furniture": "#525252",                 # shared caption/axis/scale bar; NOT evidence
    "chart_template": "#525252",                  # a typed chart's plot template; NOT evidence
    "document_redelivery": "#525252",
    "explained_zoom": "#525252",                  # an overview beside its own boxed or captioned enlargement; NOT evidence
    "supplement_reshow": "#525252",               # a peer-review/source-data copy of the paper's figure; NOT evidence             # the article delivered twice; NOT evidence
    "reprinted_publication": "#525252",           # one paper reprinted inside another; NOT evidence
    "shared_plot_template": "#525252",            # a complete sibling clique; NOT evidence
    "parent_level_restatement": "#525252",        # a whole figure's view of a reported sub-panel pair; NOT evidence
    "typed_chart_pair": "#525252",                # every panel is a chart by the type classifier; NOT evidence
    "repeated_template": "#525252",               # a template repeated across figures; NOT evidence
    "splice_seam_candidate": "#525252",           # a blot's strongest straight seam; NOT evidence
}

# Amplification factor for the |A-B| view. Tuned so JPEG-block noise is
# visible but not saturating -- higher misleads the reviewer that a clean
# copy looks dirty.
_DIFF_AMP = 3

# Upscale for panel thumbnails, so a 60x40 blot patch is legible in the row.
_THUMB_MIN_HEIGHT = 140
_THUMB_MAX_WIDTH = 480


def _kind_color(kind: str) -> str:
    return _KIND_COLORS.get(kind, "#4b5563")


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """DejaVu when present (Ubuntu default), else Pillow's bundled bitmap."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-"
        + ("Bold.ttf" if bold else "Book.ttf"),
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-"
        + ("Bold.ttf" if bold else "Regular.ttf"),
    ]
    for name in candidates:
        if Path(name).exists():
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Locating panel PNGs
# ---------------------------------------------------------------------------

@dataclass
class _ResolvedPanel:
    """One entry in a duplication group as we render it."""
    uid: str
    png_path: Optional[Path]
    figure_label: str
    page: Optional[int]
    note: str = ""       # why the PNG could not be located, if that happened


def _iter_placements(group: dict, uid: str) -> Iterable[dict]:
    """Placements for `uid` within a group, tolerating both shapes.

    Tier 1 stores a bare `placements: [...]` (one panel implicated).
    Tiers 2-4 store `placements: {uid: [...], ...}`.
    """
    ps = group.get("placements")
    if isinstance(ps, dict):
        return ps.get(uid, ()) or ()
    if isinstance(ps, list):
        # Tier 1: the panels list has one entry and it owns the placements.
        return ps
    return ()


def _first_placement_label_and_page(group: dict, uid: str) -> tuple[str, Optional[int]]:
    for pl in _iter_placements(group, uid):
        return pl.get("figure_label", "") or "", pl.get("page")
    return "", None


def _find_panel_png(paper_dir: Path, uid: str) -> Optional[Path]:
    """Best-effort PNG lookup for a panel uid like ``"paper.pdf:xref1042"``.

    Panels are written by ``extraction/panels.py`` into ``<paper_dir>/panels/``
    keyed by ``panel_id``. Uids in findings prefix ``<doc_tag>:``, so we strip
    that off and try ``<panel_id>.png``. When that panel_id has slashes (the
    supplement-media convention ``media:file.docx/image3.png``), we substitute
    filesystem-safe characters -- mirroring how the harvester wrote them.
    """
    _, _, panel_id = uid.partition(":")
    panel_id = panel_id or uid

    # Direct file: xref1042.png
    candidates: list[Path] = []
    panels_root = paper_dir / "panels"
    if panels_root.is_dir():
        candidates.append(panels_root / f"{panel_id}.png")
        # Handle harvest naming for supplement media (colons, slashes replaced)
        safe = panel_id.replace(":", "_").replace("/", "_")
        candidates.append(panels_root / f"{safe}.png")
        # Search the tree as a last resort (SI subdirs, figmap children, etc.)
        for match in panels_root.rglob(f"{panel_id}.png"):
            candidates.append(match)
            break
        else:
            for match in panels_root.rglob(f"{safe}.png"):
                candidates.append(match)
                break

    for c in candidates:
        if c.is_file():
            return c
    return None


def _resolve_group_panels(group: dict, paper_dir: Path) -> list[_ResolvedPanel]:
    resolved: list[_ResolvedPanel] = []
    for uid in group.get("panels", []):
        png = _find_panel_png(paper_dir, uid)
        label, page = _first_placement_label_and_page(group, uid)
        resolved.append(_ResolvedPanel(
            uid=uid, png_path=png, figure_label=label, page=page,
            note="" if png else "panel PNG not found in <paper_dir>/panels",
        ))
    # An intra-panel clone names ONE panel; the thing to look at is the
    # detector's red/green overlay, so it joins the row as a second column
    # and the |A-B| view then shows exactly where the two boxes sit.
    if group.get("kind") == "intra_panel_clone" and len(resolved) == 1 \
            and resolved[0].png_path is not None:
        base = resolved[0]
        try:
            from .review_media import _write_clone_overlay
            safe = base.uid.replace(":", "_").replace("/", "_")
            out = paper_dir / "panels" / "review" / f"figure_{safe}_clone_overlay.png"
            _write_clone_overlay(base.png_path,
                                 (group.get("match_stats") or {}).get("regions"), out)
            resolved.append(_ResolvedPanel(
                uid="clone overlay", png_path=out, figure_label=base.figure_label,
                page=base.page, note="red = source region, green = copy"))
        except Exception as exc:  # noqa: BLE001 -- the row still renders
            resolved.append(_ResolvedPanel(
                uid="clone overlay", png_path=None, figure_label=base.figure_label,
                page=base.page,
                note=f"overlay could not be drawn ({type(exc).__name__})"))
    return resolved


# ---------------------------------------------------------------------------
# Panel rendering
# ---------------------------------------------------------------------------

def _load_panel_image(png_path: Optional[Path], target_h: int) -> Image.Image:
    """Return a thumbnail of the panel PNG, or a placeholder if missing."""
    if png_path is None or not png_path.is_file():
        ph = Image.new("RGB", (target_h * 3 // 2, target_h), (238, 238, 238))
        d = ImageDraw.Draw(ph)
        f = _load_font(14, bold=True)
        d.text((10, target_h // 2 - 8), "panel PNG missing", fill="#555", font=f)
        return ph
    try:
        img = Image.open(png_path).convert("RGB")
    except Exception:
        ph = Image.new("RGB", (target_h * 3 // 2, target_h), (238, 238, 238))
        d = ImageDraw.Draw(ph)
        f = _load_font(14, bold=True)
        d.text((10, target_h // 2 - 8), "unreadable panel PNG", fill="#555", font=f)
        return ph
    w, h = img.size
    if h == 0:
        return img
    scale = target_h / h
    new_w = max(1, min(_THUMB_MAX_WIDTH, int(round(w * scale))))
    # NEAREST so bands and grain stay recognizable; a smooth resample makes
    # every panel look like every other panel.
    return img.resize((new_w, target_h), Image.NEAREST)


def _diff_image(a: Image.Image, b: Image.Image, amp: int) -> Optional[Image.Image]:
    """Return the amplified |A-B| view, or None if shapes differ irreconcilably."""
    if a.size != b.size:
        # Force the second to the first for a fair diff -- but only if the
        # aspect ratios agree within 20%, else the diff is meaningless and we
        # decline to invent one.
        ar_a = a.size[0] / max(a.size[1], 1)
        ar_b = b.size[0] / max(b.size[1], 1)
        if abs(ar_a - ar_b) / max(ar_a, ar_b, 1e-9) > 0.2:
            return None
        b = b.resize(a.size, Image.NEAREST)
    an = np.asarray(a).astype(np.int16)
    bn = np.asarray(b).astype(np.int16)
    d = np.clip(np.abs(an - bn) * amp, 0, 255).astype(np.uint8)
    return Image.fromarray(d)


def _tier_stat_line(group: dict) -> str:
    """One short line naming the specific stat that made the call."""
    kind = group.get("kind", "")
    if kind == "same_xref_reused":
        n = group.get("n_pairs", 0)
        placements = group.get("placements") or []
        n_place = len(placements) if isinstance(placements, list) else \
            sum(len(v) for v in placements.values())
        return f"same embedded xref placed {n_place} times ({n} pairwise identity claim(s))"
    if kind == "identical_stream":
        sha = group.get("content_sha256", "")
        return f"identical stream bytes (sha256 {sha[:12] + '...' if sha else 'unknown'})"
    if kind == "near_duplicate_phash":
        return f"perceptual-hash Hamming <= {group.get('max_hamming', '?')} of 64"
    if kind == "shared_field_overlap":
        blk = (group.get("match_stats", {}) or {}).get("overlap_field") or {}
        return (f"one field shifted: overlap r={blk.get('peak', '?')} over "
                f"{blk.get('overlap_frac', '?')} of the panel, next-best translation "
                f"{blk.get('sidelobe', '?')} (margin {blk.get('margin', '?')})")
    if kind == "transformed_match":
        ms = group.get("match_stats", {}) or {}
        bits = [f"{ms.get('n_inliers', '?')} inliers",
                f"inlier ratio {ms.get('inlier_ratio', '?')}",
                f"scale {ms.get('scale', '?')}",
                f"rotation {ms.get('rotation_deg', '?')}°"]
        if ms.get("flip"):
            bits.append("MIRRORED")
        gr = ms.get("grain_residual_r")
        if gr is not None:
            bits.append(f"grain r={gr}")
        return "keypoint transform: " + ", ".join(str(b) for b in bits)
    if kind == "channel_overlay_reshow":
        blk = ((group.get("match_stats") or {}).get("channel_overlay")
               or group.get("channel_overlay") or {})
        return (f"a single channel and the merge containing it (rank r="
                f"{blk.get('r_channel', '?')} on {blk.get('best_channel', '?')}) "
                "-- the figure's design, not one image reused")
    if kind == "document_redelivery":
        return ("the same object number in two builds of one PDF -- the "
                "supplement file is the article delivered again, not a "
                "second use of the figure")
    if kind == "typed_chart_pair":
        return ("every panel of the match is a chart or flow plot, where axes, "
                "gates and templates match by construction -- context, not a "
                "finding; a chart reused as two results is not ruled out")
    if kind == "parent_level_restatement":
        return ("the whole figure's view of a match that one sub-panel pair "
                "already reports -- the same duplication counted once")
    if kind == "reprinted_publication":
        return ("one paper's text is reproduced inside the other (a volume "
                "reprinted as a book) -- the same article twice, not a "
                "second use of the figure")
    if kind == "same_field_independent_capture":
        ms = group.get("match_stats", {}) or {}
        return (f"geometry matches (n_inliers={ms.get('n_inliers', '?')}) but "
                f"grain r={ms.get('grain_residual_r', '?')} -- two exposures, "
                "not one image reused")
    if kind == "intra_panel_clone":
        ms = group.get("match_stats", {}) or {}
        flat = ms.get("flat_fraction")
        return (f"block match INSIDE one panel: offset {ms.get('offset', '?')} px, "
                f"{ms.get('area_px', '?')} px repeated, NCC {ms.get('mean_ncc', '?')}"
                + (f", {flat:.0%} of it uniform" if isinstance(flat, (int, float)) else "")
                + " -- red box = source, green box = copy")
    return "no standard stat available for this kind"


def _row_header(group: dict, index: int) -> str:
    kind = group.get("kind", "unknown")
    labels = group.get("figure_labels") or []
    figs = ", ".join(labels) if labels else "(no figure label mapped)"
    spans = " -- spans figures" if group.get("spans_figures") else ""
    tier = f"tier {group.get('tier', '?')}"
    return f"Group {index+1}. {kind} ({tier}) in {figs}{spans}"


# ---------------------------------------------------------------------------
# Row + composite
# ---------------------------------------------------------------------------

def _render_group_row(group: dict, index: int, resolved: list[_ResolvedPanel],
                      row_width: int) -> Image.Image:
    """One horizontal band: header line, panel thumbnails, optional diff."""
    thumb_h = _THUMB_MIN_HEIGHT
    header_h = 74
    footer_h = 42
    gap = 14
    padding = 12

    # Load thumbnails first so we know the row's natural width.
    thumbs = [_load_panel_image(rp.png_path, thumb_h) for rp in resolved]

    # Optional diff between the first two comparable-shape thumbnails.
    diff = _diff_image(thumbs[0], thumbs[1], _DIFF_AMP) if len(thumbs) >= 2 else None

    columns: list[tuple[str, Image.Image, str]] = []  # (label, img, sub)
    for rp, im in zip(resolved, thumbs):
        sub_bits = []
        if rp.figure_label:
            sub_bits.append(rp.figure_label)
        if rp.page is not None:
            sub_bits.append(f"p.{rp.page}")
        sub = "  ".join(sub_bits) or "(no placement)"
        columns.append((rp.uid, im, sub))
    if diff is not None:
        columns.append((f"|A-B| x {_DIFF_AMP}", diff, "difference view"))

    inner_w = sum(im.size[0] for _, im, _ in columns) + gap * (len(columns) - 1)
    canvas_w = max(row_width, inner_w + padding * 2)
    canvas_h = header_h + thumb_h + footer_h + padding * 2

    row = Image.new("RGB", (canvas_w, canvas_h), "white")
    d = ImageDraw.Draw(row)

    color = _kind_color(group.get("kind", ""))
    # Left color strip (rulebook-style ladder cue).
    d.rectangle([0, 0, 8, canvas_h], fill=color)

    header_font = _load_font(17, bold=True)
    stat_font = _load_font(14)
    sub_font = _load_font(12)
    footer_font = _load_font(12)

    d.text((padding + 4, padding), _row_header(group, index),
           fill="black", font=header_font)
    d.text((padding + 4, padding + 22), _tier_stat_line(group),
           fill="#333", font=stat_font)
    d.text((padding + 4, padding + 42),
           (group.get("sentence") or "").strip()[:320],
           fill="#555", font=sub_font)

    # Lay out thumbnails.
    y = padding + header_h
    x = padding
    for label, im, sub in columns:
        row.paste(im, (x, y))
        # Column label under image
        d.text((x, y + im.size[1] + 4), label[:64], fill="black", font=sub_font)
        d.text((x, y + im.size[1] + 18), sub[:64], fill="#666", font=sub_font)
        x += im.size[0] + gap

    # Footer: a note about missing panels, if any.
    missing = [rp.uid for rp in resolved if rp.png_path is None]
    if missing:
        d.text((padding + 4, canvas_h - footer_h + 6),
               f"note: {len(missing)} panel PNG(s) not found -- "
               f"({', '.join(missing[:3])}{'...' if len(missing) > 3 else ''})",
               fill="#a16207", font=footer_font)

    # Bottom rule so rows visually separate.
    d.rectangle([0, canvas_h - 1, canvas_w, canvas_h], fill="#e5e7eb")
    return row


def _title_banner(findings: dict, width: int) -> Image.Image:
    """Top banner: paper id, severity, group count, quarantine reminder."""
    padding = 14
    line1 = f"Duplication-review figure -- {findings.get('paper_id', '?')}"
    sev = findings.get("severity", "?")
    sev_before = findings.get("severity_before_quarantine")
    if sev_before and sev_before != sev:
        sev_line = f"severity: {sev}   (before quarantine: {sev_before})"
    else:
        sev_line = f"severity: {sev}"

    n_groups = findings.get("n_duplicate_groups", 0)
    n_pairs = findings.get("n_duplicate_pairs", 0)
    n_impl = findings.get("n_panels_implicated", 0)
    counts_line = (f"groups={n_groups}   pairs={n_pairs}   "
                   f"panels_implicated={n_impl}")

    banner_h = 108
    banner = Image.new("RGB", (width, banner_h), (250, 250, 251))
    d = ImageDraw.Draw(banner)
    d.text((padding, padding), line1,
           fill="black", font=_load_font(22, bold=True))
    d.text((padding, padding + 30), sev_line,
           fill="black", font=_load_font(15, bold=True))
    d.text((padding, padding + 52), counts_line,
           fill="#333", font=_load_font(14))
    d.text((padding, padding + 74),
           "For human review only. Detector is unvalidated on ground truth; "
           "see tools/image_analysis.py docstring for release criteria.",
           fill="#a16207", font=_load_font(12))
    d.rectangle([0, banner_h - 1, width, banner_h], fill="#d1d5db")
    return banner


def _empty_figure(findings: dict, out_path: Path) -> Path:
    """When there are no groups, still emit a one-page 'nothing to review' image
    so the pipeline output is uniform. The banner is enough."""
    banner = _title_banner(findings, width=1100)
    body = Image.new("RGB", (banner.size[0], 90), "white")
    d = ImageDraw.Draw(body)
    d.text((16, 20), "No duplicate panel groups to review for this paper.",
           fill="black", font=_load_font(15, bold=True))
    d.text((16, 46),
           findings.get("explanation", "")[:220],
           fill="#555", font=_load_font(13))
    out = Image.new("RGB", (banner.size[0], banner.size[1] + body.size[1]),
                    "white")
    out.paste(banner, (0, 0))
    out.paste(body, (0, banner.size[1]))
    out.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------

def render_review_figure(
    findings: dict,
    paper_dir: str | Path,
    out_path: str | Path,
    row_width: int = 1100,
    max_groups: Optional[int] = None,
) -> Path:
    """Render the review PNG for one paper's duplication findings.

    Args:
        findings: the dict returned by
            ``metascience_observatory_image_analysis.tools.image_analysis.analyze_paper_images``.
            The `refusal shape` (``success=False``) is handled: we still emit
            a one-page image saying nothing was compared and why.
        paper_dir: directory holding the harvested panels (looked up under
            ``<paper_dir>/panels/``). May be a string or Path.
        out_path: PNG to write. Overwrites in place.
        row_width: target width in pixels. Rows expand if their content is
            wider (many-panel groups, wide thumbnails).
        max_groups: optional cap. Extra groups are announced in a footer line
            so silent truncation is impossible.

    Returns the ``out_path`` after writing.
    """
    paper_dir = Path(paper_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not findings.get("success", True):
        # A refusal from image_analysis (unreadable PDF, engine missing,
        # etc.). Emit a one-pager with the reason instead of nothing.
        return _empty_figure(findings, out_path)

    groups: list[dict] = list(findings.get("duplicate_groups", []))
    # Same ordering as image_analysis -- strongest tier first, keep it.
    groups.sort(key=lambda g: g.get("tier", 99))

    if not groups:
        return _empty_figure(findings, out_path)

    truncation_note: str = ""
    if max_groups is not None and len(groups) > max_groups:
        truncation_note = (
            f"note: {len(groups) - max_groups} additional group(s) omitted "
            f"by --max-groups={max_groups}. Every count in the banner "
            "reflects the FULL findings, not the truncated view."
        )
        groups = groups[:max_groups]

    rows: list[Image.Image] = []
    for i, g in enumerate(groups):
        resolved = _resolve_group_panels(g, paper_dir)
        rows.append(_render_group_row(g, i, resolved, row_width))

    total_w = max(row_width, max(r.size[0] for r in rows))
    banner = _title_banner(findings, total_w)
    total_h = banner.size[1] + sum(r.size[1] for r in rows)
    footer_h = 42 if truncation_note else 0
    total_h += footer_h

    canvas = Image.new("RGB", (total_w, total_h), "white")
    canvas.paste(banner, (0, 0))
    y = banner.size[1]
    for r in rows:
        if r.size[0] < total_w:
            pad = Image.new("RGB", (total_w, r.size[1]), "white")
            pad.paste(r, (0, 0))
            r = pad
        canvas.paste(r, (0, y))
        y += r.size[1]

    if truncation_note:
        d = ImageDraw.Draw(canvas)
        d.text((16, y + 10), truncation_note,
               fill="#a16207", font=_load_font(13, bold=True))

    canvas.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Render a human-review PNG from image_analysis findings."
        ),
    )
    p.add_argument("--findings", required=True,
                   help="Path to a JSON file with the "
                        "analyze_paper_images result dict.")
    p.add_argument("--paper-dir", required=True,
                   help="Paper directory containing panels/ from the harvest.")
    p.add_argument("--out", required=True, help="Output PNG path.")
    p.add_argument("--row-width", type=int, default=1100)
    p.add_argument("--max-groups", type=int, default=None,
                   help="Cap the number of groups drawn; the omitted count is "
                        "annotated in the output.")
    args = p.parse_args()

    findings_path = Path(args.findings)
    if not findings_path.is_file():
        sys.exit(f"findings JSON not found: {findings_path}")
    with findings_path.open() as f:
        findings = json.load(f)

    out = render_review_figure(
        findings=findings,
        paper_dir=Path(args.paper_dir),
        out_path=Path(args.out),
        row_width=args.row_width,
        max_groups=args.max_groups,
    )
    print(f"wrote {out}  ({Image.open(out).size[0]}x{Image.open(out).size[1]} px)")


if __name__ == "__main__":
    _cli()
