"""A figure panel matched to the authors' own raw image: what its labels say.

Authors increasingly deposit the original micrographs behind a figure as a
supplement (`10.3389--fphar.2022.870699`: `DataSheet1.zip`, 110 images named
by condition, "Sham+LQ perivascular.jpg"). The published panel is a crop of
one of them, so every panel matches its raw file: 18 of that paper's evidence
groups were this shape (2026-12-03, Dan: "image A appears to be a small
cropped region of image B").

That match is the deposit doing its job only when the raw file belongs to the
condition the figure says it shows; a raw image named "AB+Veh" under a
"Sham / Veh" header is what such a deposit exists to expose. This module
READS the figure's labels and says whether they agree with the raw file name.
It never clears anything: Dan (2026-12-03) chose to annotate these pairs and
keep them as evidence, because printed labels cannot tell "Sham+Veh.jpg" from
"KO Sham+Veh.jpg" when the figure never prints "KO" (on fphar, the labels
singled out one raw file for only 1 of the 18 pairs).

- The raw file's name is split into words ("sham", "lq", "perivascular").
- The parent figure is read with Tesseract at 0, 90 and 270 degrees (row
  labels are usually vertical). A word counts only if it is one of the
  deposit's own file-name words, which keeps OCR noise in micrographs out.
- The panel's labels are the deposit words inside it, in the nearest band
  above it and in the nearest band to its left. A group header ("AB" over
  "Veh | LQ") reaches every column its drawn rule spans (`_bar_span`).
- Status: `agree` (labels are exactly the raw name's printed words),
  `labels_differ` (the panel carries other deposit words), `labels_incomplete`
  (a raw word was not read beside the panel), `labels_unread`,
  `too_few_tokens`, `ocr_unavailable`, `figure_pixels_unavailable`.

PACKAGING, not detector: NOT in `retain.FINGERPRINT_FILES`, no stamp flag,
changes no group. `scan` writes `panels/raw_deposit/labels.json` beside the
review exhibits (`review_media.render_after_detection`) and the verb
`raw-deposit-labels` backfills it; the review workbench reads it, never
computes it. Every entry carries this file's sha256 and the OCR engine.
MEASURED 2026-12-03 on fphar.2022.870699 (18 figure-vs-raw evidence pairs):
14 agree, 4 `labels_incomplete` (Figure 3's "AB" header is never read).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

#: Raw-name words that are not condition labels.
_STOPWORDS = frozenset({
    "figure", "fig", "figs", "supplementary", "supplemental", "supplement",
    "data", "datasheet", "sheet", "image", "images", "img", "original", "raw",
    "file", "jpg", "jpeg", "png", "tif", "tiff", "bmp", "copy", "final", "new",
})
_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".gif"})
#: Fewest raw-name words that must be printed in the figure before agreement
#: can mean anything (one shared word is a coin toss between two groups).
_MIN_TOKENS = 2
#: Tesseract settings: sparse text, 2x upsampling (headers in a 1,900 px
#: figure are ~18 px tall; at 1x "AB" and "Interstitial" were missed on
#: fphar.2022.870699 Figure 3), words below this confidence are dropped.
_OCR_SCALE = 2
_OCR_MIN_CONF = 50.0
_OCR_CONFIG = "--psm 11"
#: A header band is the nearest deposit word plus any within this fraction of
#: the panel's height (above) or width (left): two-level headers
#: ("Sham" over "Veh | LQ") are ~46 px apart on a 233 px panel.
_BAND_FRAC = 0.4
#: How far a header word may intrude into the panel and still be "above" it.
_EDGE_TOL_PX = 4
#: A group-header rule: pixels darker than this, at most this many rows thick
#: (the bars on fphar.2022.870699 Figures 1, 3, 5 are 4-5 px; a micrograph's
#: dark region is far thicker).
_BAR_DARK = 110
_BAR_MAX_THICK_PX = 8

_SPLIT = re.compile(r"[^a-z0-9]+")


def name_tokens(name: str) -> list[str]:
    """Condition words of a raw file name: lowercase, stopwords, single
    characters and bare numbers removed, order kept, no repeats."""
    stem = Path(str(name)).stem.lower()
    out: list[str] = []
    for tok in _SPLIT.split(stem):
        if len(tok) < 2 or tok.isdigit() or tok in _STOPWORDS or tok in out:
            continue
        out.append(tok)
    return out


def deposit_vocabulary(manifest: dict[str, dict]) -> frozenset[str]:
    """Every condition word used by the supplement's image files."""
    words: set[str] = set()
    for rec in manifest.values():
        name = str(rec.get("original_name") or rec.get("filename") or "")
        if Path(name).suffix.lower() in _IMAGE_SUFFIXES:
            words.update(name_tokens(name))
    return frozenset(words)


def ocr_engine() -> Optional[str]:
    """`tesseract <version>`, or None when it cannot run here."""
    try:
        import pytesseract
        return f"tesseract {pytesseract.get_tesseract_version()}"
    except Exception:  # noqa: BLE001 -- absent engine is a named state, not an error
        return None


@lru_cache(maxsize=32)
def _figure_words_cached(path: str, size: int, mtime_ns: int) -> tuple:
    import pytesseract
    from PIL import Image
    import numpy as np
    with Image.open(path) as im:
        gray = im.convert("L")
    w, h = gray.size
    dark = np.asarray(gray) < _BAR_DARK
    big = gray.resize((w * _OCR_SCALE, h * _OCR_SCALE), Image.LANCZOS)
    words = []
    for rot in (0, 90, 270):
        img = big.rotate(rot, expand=True) if rot else big
        d = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT,
                                      config=_OCR_CONFIG)
        for i, text in enumerate(d["text"]):
            try:
                conf = float(d["conf"][i])
            except (TypeError, ValueError):
                continue
            if not str(text).strip() or conf < _OCR_MIN_CONF:
                continue
            x0, y0 = d["left"][i] / _OCR_SCALE, d["top"][i] / _OCR_SCALE
            x1, y1 = x0 + d["width"][i] / _OCR_SCALE, y0 + d["height"][i] / _OCR_SCALE
            # Back to the unrotated frame. PIL rotates counter-clockwise:
            # 90 maps (x, y) -> (y, W - x); 270 maps (x, y) -> (H - y, x).
            if rot == 90:
                box = (w - y1, x0, w - y0, x1)
            elif rot == 270:
                box = (y0, h - x1, y1, h - x0)
            else:
                box = (x0, y0, x1, y1)
            for tok in _SPLIT.split(str(text).lower()):
                if tok:
                    box = tuple(round(v, 1) for v in box)
                    words.append((tok, box, _bar_span(dark, box)))
    return tuple(words)


def _bar_span(dark, box: tuple) -> tuple:
    """The extent a header word labels. A group header ("AB" over "Veh | LQ")
    sits over one column and names two through the bar drawn between it and
    the panels. So a thin dark rule just BELOW a horizontal word (just RIGHT of
    a vertical one) that runs through the word's centre and is at least twice
    as long widens the word's span to the rule's. Only that side: the rule
    above a sub-header ("Veh" under "Sham") belongs to the group word, and
    searching both sides gave every sub-header the group's full span.
    No rule: the word's own box."""
    import numpy as np
    x0, y0, x1, y1 = box
    vertical = (y1 - y0) > (x1 - x0)
    grid = dark.T if vertical else dark
    # In `grid` rows run along the text: (a0, a1) along it, (b0, b1) across.
    a0, a1, b0, b1 = (y0, y1, x0, x1) if vertical else (x0, x1, y0, y1)
    size, length = b1 - b0, a1 - a0
    n_rows, n_cols = grid.shape
    centre = int(round((a0 + a1) / 2))
    if not (0 <= centre < n_cols):
        return box
    best = None
    lines = [r for r in range(int(b1) + 1, int(b1 + 1.5 * size) + 1) if 0 <= r < n_rows]
    for r in lines:
        row = grid[r]
        if not row[centre]:
            continue
        lo = centre
        while lo > 0 and row[lo - 1]:
            lo -= 1
        hi = centre
        while hi < n_cols - 1 and row[hi + 1]:
            hi += 1
        if hi - lo + 1 < 2 * length:
            continue
        # A rule is thin: a thick dark block is picture content, not a bar.
        thick = sum(1 for rr in range(max(0, r - _BAR_MAX_THICK_PX), min(n_rows, r + _BAR_MAX_THICK_PX + 1))
                    if np.all(grid[rr, lo:hi + 1]))
        if thick > _BAR_MAX_THICK_PX:
            continue
        if best is None or hi - lo > best[1] - best[0]:
            best = (lo, hi + 1)
    if best is None:
        return box
    lo, hi = best
    return (x0, float(lo), x1, float(hi)) if vertical else (float(lo), y0, float(hi), y1)


def figure_words(path: str | Path) -> list[tuple[str, tuple, tuple]]:
    """OCR words of a figure as `(word, box, span)` in its own pixels, each
    `(x0, y0, x1, y1)`; `span` is the extent the word labels (`_bar_span`)."""
    p = Path(path)
    st = p.stat()
    return list(_figure_words_cached(str(p), st.st_size, st.st_mtime_ns))


def _overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    return min(a1, b1) > max(a0, b0)


def panel_labels(words: Iterable[tuple[str, tuple, tuple]], vocab: frozenset[str],
                 box_rc: tuple[int, int, int, int]) -> dict[str, list[str]]:
    """Deposit words that label the panel at `box_rc` ([r0, c0, r1, c1]):
    inside it, in the nearest band above it and in the nearest band left of it."""
    r0, c0, r1, c1 = (float(v) for v in box_rc)
    ph, pw = r1 - r0, c1 - c0
    hits = [(t, b, s) for t, b, s in words if t in vocab]
    inside = [t for t, (x0, y0, x1, y1), _ in hits
              if c0 <= (x0 + x1) / 2 <= c1 and r0 <= (y0 + y1) / 2 <= r1]
    above = [(t, b[3]) for t, b, s in hits
             if b[3] <= r0 + _EDGE_TOL_PX and _overlap(s[0], s[2], c0, c1)]
    left = [(t, b[2]) for t, b, s in hits
            if b[2] <= c0 + _EDGE_TOL_PX and _overlap(s[1], s[3], r0, r1)]
    band_above: list[str] = []
    if above:
        near = max(e for _, e in above)
        band_above = [t for t, e in above if e >= near - _BAND_FRAC * ph]
    band_left: list[str] = []
    if left:
        near = max(e for _, e in left)
        band_left = [t for t, e in left if e >= near - _BAND_FRAC * pw]
    return {"inside": sorted(set(inside)), "above": sorted(set(band_above)),
            "left": sorted(set(band_left))}


def check_labels(raw_name: str, figure_png: str | Path,
                 box_rc: tuple[int, int, int, int], vocab: frozenset[str],
                 deposit_names: Iterable[str] = ()) -> dict:
    """Does the figure label this panel as the raw file is named?

    `same_label_files` names the OTHER deposit images whose names reduce to
    the same printed words in this figure: the figure's labels cannot tell
    them from this one ("Sham+Veh.jpg" vs "KO Sham+Veh.jpg" when the figure
    never prints "KO"), so agreement never says which of them belongs."""
    raw = name_tokens(raw_name)
    out: dict = {"raw_name": raw_name, "raw_tokens": raw, "status": None,
                 "code_sha256": CODE_SHA256}
    engine = ocr_engine()
    out["ocr_engine"] = engine
    if engine is None:
        out["status"] = "ocr_unavailable"
        out["sentence"] = sentence(out)
        return out
    try:
        words = figure_words(figure_png)
    except Exception as exc:  # noqa: BLE001 -- an unread figure confirms nothing
        out["status"] = "ocr_unavailable"
        out["reason"] = f"{type(exc).__name__}: {exc}"
        out["sentence"] = sentence(out)
        return out
    in_figure = {w[0] for w in words if w[0] in vocab}
    printed = [t for t in raw if t in in_figure]
    labels = panel_labels(words, vocab, box_rc)
    found = set(labels["inside"]) | set(labels["above"]) | set(labels["left"])
    # In the raw name's word order, then any others: "sham, lq, perivascular".
    panel = [t for t in raw if t in found] + sorted(found - set(raw))
    same = sorted({n for n in deposit_names if n != raw_name
                   and {t for t in name_tokens(n) if t in in_figure} == set(printed)})
    out.update(printed_tokens=printed, panel_tokens=panel, panel_labels=labels,
               same_label_files=same[:_MAX_LISTED], n_same_label_files=len(same))
    if len(printed) < _MIN_TOKENS:
        out["status"] = "too_few_tokens"
    elif not panel:
        out["status"] = "labels_unread"
    elif set(panel) == set(printed):
        out["status"] = "agree"
    elif set(panel) < set(printed):
        # Every word near the panel is in the raw name, some raw word was not
        # read there: an unread header (fphar Figure 3's "AB") looks the same.
        out["status"] = "labels_incomplete"
    else:
        out["status"] = "labels_differ"
    out["sentence"] = sentence(out)
    return out


def sentence(check: dict) -> str:
    """One line for the reviewer. Never a clearance: Dan, 2026-12-03, chose
    to annotate these pairs and keep them as evidence."""
    raw = check.get("raw_name") or "the raw file"
    printed = ", ".join(check.get("printed_tokens") or []) or "none"
    panel = ", ".join(check.get("panel_tokens") or []) or "none read"
    st = check.get("status")
    if st == "agree":
        s = f"The figure labels this panel {panel}, as the raw file {raw!r} is named."
        n = check.get("n_same_label_files") or 0
        if n:
            s += (f" {n} other raw file(s) reduce to the same printed labels, so the "
                  "labels cannot say which of them belongs here.")
        return s
    if st == "labels_differ":
        return (f"The figure labels this panel {panel}, but the raw file {raw!r} "
                f"is named {printed}: check that the raw image belongs to this condition.")
    if st == "labels_incomplete":
        missing = [t for t in check.get("printed_tokens") or [] if t not in (check.get("panel_tokens") or [])]
        return (f"The figure labels this panel {panel}; the raw file {raw!r} also says "
                f"{', '.join(missing)}, which was not read beside the panel.")
    if st == "labels_unread":
        return f"No label of the raw file {raw!r} was read beside this panel."
    if st == "too_few_tokens":
        return f"The raw file name {raw!r} carries too few words printed in the figure to check."
    return "The figure's labels could not be read (OCR unavailable)."


#: Where the sidecar lives, beside the run's other panel products. Not under
#: `panels/*.json` directly: a subdirectory, as `panels/blots/` and
#: `panels/types/` are.
SIDECAR = Path("panels") / "raw_deposit" / "labels.json"
SIDECAR_VERSION = 1
_MAX_LISTED = 12
CODE_SHA256 = __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest()


def pair_key(uid_a: str, uid_b: str) -> str:
    return "|".join(sorted((str(uid_a), str(uid_b))))


def supplement_manifest(paper_dir: Path) -> dict[str, dict]:
    """`filename -> files[] record` from the fetcher's supplementary_info.json."""
    import json
    out: dict[str, dict] = {}
    for path in sorted(Path(paper_dir).glob("*_supplementary_info.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for rec in data.get("files") or []:
            if isinstance(rec, dict) and rec.get("filename"):
                out[str(rec["filename"])] = rec
    return out


_FETCHER_PREFIX = re.compile(r"_supplementary_info_\d+_(.+)$")


def container_name(manifest: dict[str, dict], extracted_from) -> Optional[str]:
    """The archive's own name ("DataSheet1.zip"): its manifest record's
    `original_name` when it has one, else the fetcher's file name without
    the `<paper>_supplementary_info_<n>_` prefix."""
    if not extracted_from:
        return None
    rec = manifest.get(str(extracted_from)) or {}
    if rec.get("original_name"):
        return str(rec["original_name"])
    m = _FETCHER_PREFIX.search(str(extracted_from))
    return m.group(1) if m else str(extracted_from)


def loose_file(uid: str) -> Optional[str]:
    """The paper-folder file name behind a `supplement:media:<name>` panel;
    None for anything else, including a member inside a container."""
    prefix = "supplement:media:"
    if not str(uid).startswith(prefix):
        return None
    name = str(uid)[len(prefix):]
    return name if name and "/" not in name else None


def scan(paper_dir: str | Path, result: dict) -> dict:
    """Label-check every two-member group pairing a figure panel with a loose
    supplement image, and write `SIDECAR` under `paper_dir`. Reads the
    findings, the panel index and the figure pixels; writes nothing else and
    changes no group. Returns a summary."""
    import json
    paper_dir = Path(paper_dir)
    manifest = supplement_manifest(paper_dir)
    summary: dict = {"status": "completed", "n_checked": 0, "by_status": {}}
    if not manifest:
        summary["status"] = "no_supplement_manifest"
        return summary
    try:
        index = json.loads((paper_dir / "panels" / "panel_index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        summary.update(status="no_panel_index", reason=f"{type(exc).__name__}: {exc}")
        return summary
    records = index if isinstance(index, list) else index.get("panels") or []
    by_uid = {r.get("uid"): r for r in records if isinstance(r, dict)}
    by_pid = {r.get("panel_id"): r for r in records if isinstance(r, dict)}
    images = {name: rec for name, rec in manifest.items()
              if Path(str(rec.get("original_name") or name)).suffix.lower() in _IMAGE_SUFFIXES}
    vocab = deposit_vocabulary(images)
    names = [str(r.get("original_name") or n) for n, r in images.items()]
    entries: dict[str, dict] = {}
    for g in result.get("duplicate_groups") or []:
        uids = [u if isinstance(u, str) else (u or {}).get("uid") for u in g.get("panels") or []]
        if len(uids) != 2:
            continue
        loose = [loose_file(u) for u in uids]
        if sum(x is not None for x in loose) != 1:
            continue
        raw_uid, fig_uid = (uids[0], uids[1]) if loose[0] else (uids[1], uids[0])
        rec = images.get(loose[0] or loose[1])
        fig = by_uid.get(fig_uid)
        if rec is None or fig is None or fig.get("acquisition") == "supplement_media":
            continue
        parent = by_pid.get(fig.get("parent_panel_id")) if fig.get("crop_box") else fig
        rel = (parent or {}).get("image_relpath") or ""
        png = paper_dir / rel if rel else None
        box = fig.get("crop_box") or [0, 0, fig.get("height") or 0, fig.get("width") or 0]
        if png is None or not png.is_file() or not all(box):
            check = {"status": "figure_pixels_unavailable", "raw_name": rec.get("original_name"),
                     "code_sha256": CODE_SHA256}
            check["sentence"] = "The figure's pixels were not on disk, so its labels were not read."
        else:
            check = check_labels(str(rec.get("original_name") or rec["filename"]), png,
                                 tuple(int(v) for v in box), vocab, names)
        check.update(raw_uid=raw_uid, figure_uid=fig_uid, crop_box=list(box) if fig.get("crop_box") else None,
                     raw_file=rec.get("filename"),
                     extracted_from=container_name(manifest, rec.get("extracted_from")),
                     provider=rec.get("provider"))
        entries[pair_key(raw_uid, fig_uid)] = check
        summary["by_status"][check["status"]] = summary["by_status"].get(check["status"], 0) + 1
    summary["n_checked"] = len(entries)
    out = {"version": SIDECAR_VERSION, "code_sha256": CODE_SHA256, "ocr_engine": ocr_engine(),
           "findings_run": result.get("history_run_id"), "pairs": entries}
    from ..atomicio import atomic_write_text
    target = paper_dir / SIDECAR
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(target, json.dumps(out, indent=1, sort_keys=True))
    summary["path"] = str(target)
    return summary
