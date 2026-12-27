"""Turn a corpus re-use scan's confirmed cross-paper pairs into sealed review runs.

PACKAGING ONLY. Nothing here matches, screens or judges: it reads what the scan
(`scripts/reuse_scan_*.py`) already wrote -- `confirm.jsonl`, `labels.jsonl`,
`triage_calls.jsonl`, `panels.npz`, `figures.json`, `crops/` -- and the PMC OA
mirror, and writes a REVIEW ROOT the workbench can import:

    <review root>/<PMCID.v>/<PMCID.v>.xml        a COPY of the article's JATS XML
    <review root>/<PMCID.v>/<graphic file>       copies of every graphic the XML names
    <review root>/<PMCID.v>/reuse_scan_panels/   the panel crops the matcher compared
    <review root>/.analysis_runs/                sealed runs of `kind: 'cross'` items
    <review root>/export_report.json             counts, every filter by reason

Modelled on `complete_export.export_matches`; it reaches the toolkit through the
same seams (`analysis_runs`, `extraction.jats`). Outside
`retain.FINGERPRINT_FILES`, no stamp flag.

COORDINATE FRAMES (measured facts about the scan, not choices made here):
- `corpus_prep` reduces a figure whose long side exceeds 2000 px and records
  the panel boxes in the REDUCED frame. The archived parent is the ORIGINAL
  file, so `crop_box` is stored in the FULL-SIZE figure frame
  (`[r0, c0, r1, c1]`, rows/columns, as `complete_export` panels) and the
  reduction is kept beside it in `analysis_frame`.
- `inlier_box_a/b` are `[x0, y0, x1, y1]` in the pixels of the archived crops
  (`panel_px_a/b`). The scan did not record WHICH panel the matcher took as its
  source: tier 4 retries a pair in the other direction and relabels it. The
  orientation is therefore recovered from the recorded boxes and matched
  fractions (`box_orientation`), and `panels[0]` is the match's source side.
- A tier-3 (pHash) hit has no localisation: both boxes are the whole panel and
  rotation/scale/flip are None (unmeasured, never identity).
- The scan recorded no affine matrix; `affine` is absent, not identity.

ROWS FROM ANOTHER CONFIRMER (`rows_file`, 2026-11-22). The same export takes
rows written by a different confirmation step over the same scan table, in
`confirm.jsonl`'s shape, with their own labels and crops (`labels_file`,
`crops_dir`) and their own `selection_family`. Such a row's evidence group may
carry `engine`, `source_side: 'a'` (the row's panel `a` IS the match's source:
no orientation is guessed) and `affine`: the 2 x 3 matrix that maps panel A's
crop pixels into panel B's crop pixels, B mirrored first when `flip` is true,
the detector's convention. It is then sealed in `measurements` with
`affine_recorded: true`. The scan's model triage is keyed by ITS rows and is
never attached to another confirmer's rows.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

DETECTOR_KIND = 'cross_paper_image_reuse'
SELECTION_FAMILY = 'cross:reuse_scan'
PANEL_DIR = 'reuse_scan_panels'
REPORT_NAME = 'export_report.json'
#: A panel confirmed against this many OTHER papers is shared furniture or a
#: stock image for review purposes: never exported, counted by reason.
MANY_PAPERS = 3
#: Graphic suffixes tried, in order, for an `xlink:href` with no extension.
HREF_SUFFIXES = ('.jpg', '.jpeg', '.png', '.gif')
#: What `extraction.xml_figures` can show (its IMAGE_SUFFIXES); anything else
#: is copied and counted as not displayable.
DISPLAYABLE = {'.png', '.jpg', '.jpeg', '.gif', '.webp'}
CLASS_NAMES = ('Blots', 'Graphs', 'Microscopy', 'Body Imaging', 'Flow Cytometry')
FILTER_REASONS = ('not_confirmed', 'pixels_unavailable', 'matcher_error', 'matcher_refused',
                  'same_article', 'byte_identical_file', 'identical_panel_pixels',
                  'scanned_archive_same_journal', 'panel_matched_to_many_papers', 'unlabelled',
                  'blot_fuzzy_match')
#: Rows the confirmer never measured: its crops could not be read, the matcher
#: raised, or it refused the pair. They are NOT `not_confirmed` (the matcher
#: looked and found nothing): the pair is unchecked, and the sealed coverage
#: counts it as `scan_pairs_not_checked`.
NOT_CHECKED = ('pixels_unavailable', 'matcher_error', 'matcher_refused')


def unconfirmed_reason(outcome: str) -> str:
    """Why a row that is not a hit was not exported."""
    if outcome == 'pixels_unavailable':
        return 'pixels_unavailable'
    if outcome.startswith('matcher_error'):
        return 'matcher_error'
    if outcome.startswith('refused'):
        return 'matcher_refused'
    return 'not_confirmed'
#: `blot_fuzzy_match` (`corpus_search_policy`, Dan 2026-11-22): a pair with a
#: Blots panel on EITHER side that was found by a fuzzy search. Blots keep only
#: the exact / near-exact route; a row of that route says so in `exact_route`.
#: Checked after every other pair filter and before the article kinds, so its
#: count is the blot pairs nothing else had withheld. COUNTS only.
#: Prefix of the reasons `article_kind:<kind>`: either paper is a kind of
#: article that is not searched (`corpus_article_kinds.EXCLUDED`). Checked
#: LAST, so its counts are the pairs no other filter already withheld.
KIND_REASON = 'article_kind:'
XLINK = '{http://www.w3.org/1999/xlink}'
_SPACE = re.compile(r'\s+')


def _local(tag) -> str:
    return tag.rsplit('}', 1)[-1] if isinstance(tag, str) else ''


def _text(node) -> str:
    return _SPACE.sub(' ', ''.join(node.itertext())).strip() if node is not None else ''


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def latest_per_row(rows: list[dict]) -> list[dict]:
    """One record per confirm `row`: the LAST one written. The confirmer
    appends a retry of a `pixels_unavailable` row instead of rewriting the
    file, so an earlier record of the same row is superseded. Order is the
    row's first appearance."""
    latest: dict = {}
    for r in rows:
        latest[r['row']] = r
    return list(latest.values())


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _copy(source: Path, destination: Path) -> int:
    """Copy `source` to `destination` unless the same bytes are there.

    Same size is not enough: PMC rewrites an article's XML in place, often at
    the same length, and the export would seal the old file. Sizes are compared
    first, so only a candidate match is hashed.

    Written to a temporary name and renamed, so an interrupted export never
    leaves half a file under a real name. Returns the bytes written (0 when
    the destination was already complete)."""
    size = source.stat().st_size
    try:
        if (destination.stat().st_size == size and not destination.is_symlink()
                and _sha(destination) == _sha(source)):
            return 0
    except OSError:
        pass
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.part')
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)
    return size


class ScanTable:
    """The scan's panel table: which figure and box each panel index names."""

    def __init__(self, scan: Path):
        import numpy as np
        self.scan = Path(scan)
        table = np.load(self.scan / 'panels.npz')
        self.panel_fig = table['panel_fig']
        self.panel_box = table['panel_box']
        self.panel_cls = table['panel_cls']
        self.fig_key = json.loads((self.scan / 'figures.json').read_text())['fig_key']
        self._ordinals: dict[int, dict[int, int]] = {}

    def key(self, p: int) -> str:
        return self.fig_key[int(self.panel_fig[p])]

    def article(self, p: int) -> str:
        return self.key(p).split('/', 1)[0]

    def paper(self, p: int) -> str:
        """The PMCID without its version: `PMC123.1` and `PMC123.2` are one
        paper (the mirror keeps an old version's folder beside the new one),
        as the scan's own `paper_of` counts them."""
        return self.article(p).split('.', 1)[0]

    def box(self, p: int) -> list[int]:
        return [int(v) for v in self.panel_box[p]]

    def panel_type(self, p: int) -> Optional[str]:
        c = int(self.panel_cls[p])
        return CLASS_NAMES[c] if 0 <= c < len(CLASS_NAMES) else None

    def ordinal(self, p: int) -> int:
        """0-based position of a panel among its figure's panels in the table."""
        import numpy as np
        fig = int(self.panel_fig[p])
        if fig not in self._ordinals:
            self._ordinals[fig] = {int(q): n for n, q in enumerate(np.flatnonzero(self.panel_fig == fig))}
        return self._ordinals[fig][int(p)]


def read_article(xml: Path) -> dict:
    """Front matter, reference identities and figure containers of one JATS file.

    `{'xml': False, 'error': ...}` when the file cannot be parsed: nothing is
    inferred from an unreadable article."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.parse(xml).getroot()
    except (OSError, ET.ParseError) as exc:
        return {'xml': False, 'error': f'{type(exc).__name__}: {exc}'[:200]}
    from ..extraction.jats import article_metadata
    try:
        meta = article_metadata(root)
    except Exception as exc:  # noqa: BLE001 - a head is orientation; the gap is named
        meta = {'metadata_error': f'{type(exc).__name__}: {exc}'[:200]}
    parents = {child: parent for parent in root.iter() for child in parent}
    info: dict[str, Any] = {'xml': True, 'article_type': root.get('article-type') or '', 'meta': meta}
    front = next((n for n in root.iter() if _local(n.tag) == 'front'), root)
    ids: dict[str, str] = {}
    surnames: list[str] = []
    related: list[dict] = []
    place: dict[str, Any] = {'journals': set(), 'volume': '', 'pages': set()}
    for node in front.iter():
        tag = _local(node.tag)
        holder = parents.get(node)
        if tag == 'article-id':
            ids.setdefault(node.get('pub-id-type') or '', (node.text or '').strip())
        elif tag == 'surname':
            holder = parents.get(holder)
            if holder is not None and _local(holder.tag) == 'contrib':
                surnames.append(_text(node))
        elif tag == 'related-article':
            related.append({'href': (node.get(XLINK + 'href') or '').strip(),
                            'journal': _journal_key(node.get('journal-id') or ''),
                            'volume': (node.get('vol') or '').strip().lower(),
                            'page': (node.get('page') or '').strip().lower()})
        elif tag in ('journal-id', 'journal-title', 'abbrev-journal-title'):
            place['journals'].add(_journal_key(_text(node)))
        elif holder is not None and _local(holder.tag) == 'article-meta':
            # The article's OWN volume and first page: a <related-article> also
            # carries <volume>/<fpage> children, which describe the other paper.
            if tag == 'volume' and not place['volume']:
                place['volume'] = _text(node).lower()
            elif tag in ('fpage', 'elocation-id'):
                place['pages'].add(_text(node).lower())
    place['journals'].discard('')
    place['pages'].discard('')
    info.update(ids=ids, surnames=surnames, related_article=bool(related), related=related, place=place)
    refs = {'doi': set(), 'pmid': set(), 'pmcid': set(), 'title': set(), 'n': 0}
    for node in root.iter():
        if _local(node.tag) != 'ref':
            continue
        refs['n'] += 1
        for child in node.iter():
            tag = _local(child.tag)
            if tag == 'pub-id':
                kind = (child.get('pub-id-type') or '').lower()
                value = (child.text or '').strip().lower()
                if kind in ('doi', 'pmid') and value:
                    refs[kind].add(value)
                elif kind in ('pmcid', 'pmc') and value:
                    refs['pmcid'].add(value.removeprefix('pmc'))
            elif tag == 'article-title':
                title = _title_key(_text(child))
                if title:
                    refs['title'].add(title)
    info['refs'] = refs
    graphics: list[str] = []
    figures: dict[str, dict] = {}
    for node in root.iter():
        if _local(node.tag) not in ('graphic', 'inline-graphic'):
            continue
        href = node.get(XLINK + 'href')
        if not href:
            continue
        if href not in graphics:
            graphics.append(href)
        holder = parents.get(node)
        while holder is not None and _local(holder.tag) not in (
                'fig', 'table-wrap', 'supplementary-material', 'boxed-text', 'disp-formula'):
            holder = parents.get(holder)
        if holder is None:
            continue
        label = next((c for c in holder if _local(c.tag) == 'label'), None)
        caption = next((c for c in holder if _local(c.tag) == 'caption'), None)
        record = {'container': _local(holder.tag), 'label': _text(label), 'caption': _text(caption)[:3000]}
        name = href.rsplit('/', 1)[-1].lower()
        figures.setdefault(name, record)
        figures.setdefault(name.rsplit('.', 1)[0] if '.' in name else name, record)
    info.update(graphics=graphics, figures=figures)
    return info


def _journal_key(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', ' ', name.lower()).strip()


def related_article_link(info_a: dict, info_b: dict, dir_a: str, dir_b: str) -> Optional[bool]:
    """Does either article's JATS `<related-article>` name the other?

    By identifier (`xlink:href` holding the other's DOI, PMID or PMCID) or by
    PLACE: the same journal id, volume and first page (or e-location), all
    three stated. An "In This Issue" item often links its article by place
    only. None when neither XML could be read."""
    if not info_a.get('xml') and not info_b.get('xml'):
        return None

    def names(source: dict, target: dict, target_dir: str) -> bool:
        ids = target.get('ids') or {}
        pmcid = target_dir.split('.', 1)[0].lower()
        wanted = {v for v in ((ids.get('doi') or '').strip().lower(), (ids.get('pmid') or '').strip(),
                              pmcid, pmcid.removeprefix('pmc')) if v}
        place = target.get('place') or {}
        for link in source.get('related') or []:
            href = link['href'].lower()
            for prefix in ('https://doi.org/', 'http://dx.doi.org/', 'https://dx.doi.org/', 'doi:'):
                href = href.removeprefix(prefix)
            if href and href in wanted:
                return True
            if (link['journal'] and link['volume'] and link['page'] and link['journal'] in place.get('journals', ())
                    and link['volume'] == place.get('volume') and link['page'] in place.get('pages', ())):
                return True
        return False

    return names(info_a, info_b, dir_b) or names(info_b, info_a, dir_a)


def _title_key(title: str) -> str:
    """A title reduced for an exact-match citation test; '' when too short to trust."""
    key = re.sub(r'[^a-z0-9]+', ' ', title.lower()).strip()
    return key if len(key) >= 25 else ''


def figure_record(info: dict, file_name: str) -> dict:
    name = file_name.lower()
    figures = info.get('figures') or {}
    return figures.get(name) or figures.get(name.rsplit('.', 1)[0] if '.' in name else name) or {}


def _cites(citing: dict, cited: dict, cited_dir: str) -> Optional[bool]:
    """Does `citing`'s reference list name `cited`? None when it has no list."""
    if not citing.get('xml') or not cited.get('xml') or not citing['refs']['n']:
        return None
    refs, ids = citing['refs'], cited.get('ids') or {}
    doi = (ids.get('doi') or '').strip().lower()
    pmid = (ids.get('pmid') or '').strip()
    pmcid = cited_dir.split('.', 1)[0].lower().removeprefix('pmc')
    title = _title_key((cited.get('meta') or {}).get('title') or '')
    return bool((doi and doi in refs['doi']) or (pmid and pmid in refs['pmid'])
                or pmcid in refs['pmcid'] or (title and title in refs['title']))


def cross_context(info_a: dict, info_b: dict, dir_a: str, dir_b: str, label: dict) -> dict:
    """What is on record about how the two ARTICLES relate. Read-only context."""
    flags = label.get('flags') or {}
    fallback = [label.get('article_a') or {}, label.get('article_b') or {}]
    if label.get('swap'):
        fallback.reverse()

    def field(info, n, name):
        value = (info.get('meta') or {}).get(name) if info.get('xml') else None
        return value or fallback[n].get(name) or None

    lower_b = {s.lower() for s in info_b.get('surnames') or []}
    shared = sorted({s for s in info_a.get('surnames') or [] if s.lower() in lower_b}, key=str.lower)
    journals = [field(info_a, 0, 'journal'), field(info_b, 1, 'journal')]
    a_cites_b, b_cites_a = _cites(info_a, info_b, dir_b), _cites(info_b, info_a, dir_a)
    cites = True if (a_cites_b or b_cites_a) else None if (a_cites_b is None or b_cites_a is None) else False
    return {
        'shared_surnames': shared,
        'same_journal': bool(journals[0] and journals[1] and journals[0].strip().lower() == journals[1].strip().lower()),
        'journals': journals,
        'years': [field(info_a, 0, 'year'), field(info_b, 1, 'year')],
        'article_types': [(info_a.get('article_type') if info_a.get('xml') else None) or fallback[0].get('article_type') or None,
                          (info_b.get('article_type') if info_b.get('xml') else None) or fallback[1].get('article_type') or None],
        # The scan's label, or either XML's <related-article> naming the other
        # by identifier or by journal + volume + first page.
        'related_article_link': bool(flags.get('related_article_link')
                                     or related_article_link(info_a, info_b, dir_a, dir_b)),
        # True: one reference list names the other article (DOI, PMID, PMCID
        # or exact title). False: both lists were read and neither does.
        # None: a reference list is absent or unreadable.
        'cites_other': cites,
        'cites_other_detail': {'a_cites_b': a_cites_b, 'b_cites_a': b_cites_a},
        'labels': sorted(k for k, v in flags.items() if v is True),
        'primary_label': flags.get('primary'),
        'byte_identical': bool(flags.get('byte_identical_file') or flags.get('identical_panel_pixels')),
    }


def model_triage(calls: Iterable[dict]) -> list[dict]:
    """One compact entry per model, its LAST recorded attempt. A model's
    category is a triage label recorded for the reviewer, never a decision."""
    latest: dict[str, dict] = {}
    for call in calls:
        latest[str(call.get('model'))] = call
    out = []
    for model in sorted(latest):
        call = latest[model]
        triage = call.get('cross_paper_triage') if isinstance(call.get('cross_paper_triage'), dict) else {}
        out.append({'model': model, 'category': triage.get('category'), 'confidence': triage.get('confidence'),
                    'reason': triage.get('reason'), 'prompt_version': call.get('prompt_version'),
                    **({} if triage else {'unparsed': call.get('parse') or 'no_triage_block'})})
    return out


def _evidence_group(row: dict) -> tuple[int, dict]:
    """(tier, the group that made the outcome) of one confirmed row."""
    tier = int(str(row['outcome']).rsplit('tier', 1)[-1])
    groups = (row.get('independent') or {}).get(f'tier{tier}') or []
    return tier, next((g for g in groups if g.get('evidence')), groups[0] if groups else {})


def box_orientation(group: dict, shape_a, shape_b) -> str:
    """Which scan panel the matcher's `_a` box lies in.

    `as_recorded`: `inlier_box_a` is in the scan's panel `a`. `swapped`: the
    matcher matched in the reverse direction and relabelled the pair.
    `ambiguous_as_recorded`: both readings fit the recorded sizes and matched
    fractions equally (equal-sized panels); kept as recorded and SAID."""
    box_a, box_b = group.get('inlier_box_a'), group.get('inlier_box_b')
    if not box_a or not box_b:
        return 'as_recorded'

    def reading(first, second):
        (ha, wa), (hb, wb) = first, second
        fits = box_a[2] <= wa + 1 and box_a[3] <= ha + 1 and box_b[2] <= wb + 1 and box_b[3] <= hb + 1
        error = 0.0
        for box, (h, w), name in ((box_a, (ha, wa), 'matched_frac_a'), (box_b, (hb, wb), 'matched_frac')):
            recorded = group.get(name)
            if isinstance(recorded, (int, float)) and h and w:
                error += abs((box[2] - box[0]) * (box[3] - box[1]) / float(h * w) - recorded)
        return fits, error

    fits_fwd, error_fwd = reading(shape_a, shape_b)
    fits_rev, error_rev = reading(shape_b, shape_a)
    if fits_fwd != fits_rev:
        return 'as_recorded' if fits_fwd else 'swapped'
    if error_rev < error_fwd - 0.02:
        return 'swapped'
    if error_fwd < error_rev - 0.02:
        return 'as_recorded'
    return 'ambiguous_as_recorded'


def classify(rows: list[dict], labels: dict[int, dict], table: ScanTable,
             include_pairs: Iterable[tuple[str, str]] = (),
             kind_of: Optional[Callable[[str], str]] = None) -> tuple[list[dict], dict, list[dict]]:
    """(rows to export, counts by filter reason, override records).

    Every row read lands in exactly one of `exported` or one filter reason.
    `kind_of(article) -> kind` adds the reasons `article_kind:<kind>`: either
    paper is a kind that is not searched. It is asked only about rows no other
    filter withheld, in sorted article order (one pass over the mirror)."""
    from .corpus_article_kinds import EXCLUDED
    from .corpus_search_policy import EXACT_ROUTES, FUZZY_REASON, pair_fuzzy_searchable
    assert FUZZY_REASON in FILTER_REASONS
    include = {tuple(sorted(pair)) for pair in include_pairs}
    confirmed = [r for r in rows if str(r.get('outcome', '')).startswith('hit_tier')]
    others: dict[int, set[str]] = {}
    for r in confirmed:
        a, b = int(r['a']), int(r['b'])
        others.setdefault(a, set()).add(table.paper(b))
        others.setdefault(b, set()).add(table.paper(a))
    counts = {reason: 0 for reason in FILTER_REASONS}
    if kind_of is not None:
        counts.update({KIND_REASON + kind: 0 for kind in sorted(EXCLUDED)})
    keep, overrides = [], []

    def other_reason(r) -> Optional[str]:
        a, b = int(r['a']), int(r['b'])
        flags = (labels.get(int(r['row'])) or {}).get('flags')
        if table.paper(a) == table.paper(b):
            return 'same_article'  # not a cross-paper pair (any version); never overridden
        if flags is None:
            return 'unlabelled'
        if flags.get('byte_identical_file'):
            return 'byte_identical_file'
        if flags.get('identical_panel_pixels'):
            return 'identical_panel_pixels'
        if flags.get('scanned_archive_same_journal'):
            return 'scanned_archive_same_journal'
        if max(len(others[a] - {table.paper(a)}), len(others[b] - {table.paper(b)})) >= MANY_PAPERS:
            return 'panel_matched_to_many_papers'
        if r.get('exact_route') not in EXACT_ROUTES \
                and not pair_fuzzy_searchable(table.panel_type(a), table.panel_type(b)):
            return FUZZY_REASON
        return None

    kinds: dict[str, str] = {}
    if kind_of is not None:
        asked = {table.article(int(r[side])) for r in confirmed if other_reason(r) is None for side in ('a', 'b')}
        kinds = {article: kind_of(article) for article in sorted(asked)}
    for r in rows:
        outcome = str(r.get('outcome', ''))
        if not outcome.startswith('hit_tier'):
            counts[unconfirmed_reason(outcome)] += 1
            continue
        a, b = int(r['a']), int(r['b'])
        reason = other_reason(r)
        if reason is None:
            excluded = [kinds[name] for name in sorted((table.article(a), table.article(b)))
                        if kinds.get(name) in EXCLUDED]
            if excluded:
                reason = KIND_REASON + excluded[0]
        pair = tuple(sorted((table.article(a), table.article(b))))
        if reason and reason not in ('unlabelled', 'same_article') and pair in include:
            overrides.append({'row': int(r['row']), 'pair': list(pair), 'filter_overridden': reason})
            reason = None
        if reason:
            counts[reason] += 1
        else:
            keep.append(r)
    return keep, counts, overrides


def _figure_frame(path: Path, box: list[int]) -> dict:
    """The panel box in the FULL-SIZE frame of the figure file at `path`.

    The scan's box is in the frame `corpus_prep.decode_figure` produced; a
    figure over its `MAX_SIDE` is decoded here exactly as the preparation did,
    so the reduction is the one that was applied rather than a formula's."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None  # only the header is read here
    with Image.open(path) as probe:
        width, height = probe.size
    from . import corpus_prep
    reduced_w, reduced_h = width, height
    if max(width, height) > corpus_prep.MAX_SIDE:
        import cv2
        import numpy as np
        pixels = corpus_prep.decode_figure(np.frombuffer(path.read_bytes(), np.uint8), cv2)[0]
        if pixels is None:
            return {'crop_box': None, 'figure_px': [width, height], 'frame_gap': 'figure_not_decodable'}
        reduced_h, reduced_w = pixels.shape[:2]
    r0, c0, r1, c1 = box
    if r1 > reduced_h + 1 or c1 > reduced_w + 1:
        return {'crop_box': None, 'figure_px': [width, height], 'analysis_px': [reduced_w, reduced_h],
                'frame_gap': 'scan_box_outside_decoded_figure'}
    sy, sx = height / float(reduced_h), width / float(reduced_w)
    full = [max(0, round(r0 * sy)), max(0, round(c0 * sx)), min(height, round(r1 * sy)), min(width, round(c1 * sx))]
    return {'crop_box': full, 'figure_px': [width, height], 'analysis_px': [reduced_w, reduced_h],
            'reduced': (reduced_w, reduced_h) != (width, height)}


def _resolve_graphics(info: dict, mirror_dir: Path, needed: set[str]) -> tuple[dict[str, Path], dict]:
    """{name in the paper folder: mirror file} for every graphic the XML names
    plus the figures the findings need, and what could not be resolved."""
    try:
        present = {p.name: p for p in mirror_dir.iterdir() if p.is_file()}
    except OSError:
        present = {}
    lower = {name.lower(): path for name, path in present.items()}
    files: dict[str, Path] = {}
    counts = {'graphics_referenced': 0, 'graphics_missing_in_mirror': 0, 'href_without_extension': 0,
              'href_with_path_or_scheme': 0, 'not_displayable_suffix': 0}
    for href in info.get('graphics') or []:
        counts['graphics_referenced'] += 1
        if '/' in href or ':' in href:
            # `xml_figures._safe_file` resolves a reference inside the paper
            # folder only; a nested or remote reference is counted, not guessed.
            counts['href_with_path_or_scheme'] += 1
            continue
        found = present.get(href) or lower.get(href.lower())
        if found is None and not Path(href).suffix:
            found = next((present.get(href + s) or lower.get((href + s).lower()) for s in HREF_SUFFIXES
                          if (href + s) in present or (href + s).lower() in lower), None)
            if found is not None:
                counts['href_without_extension'] += 1
        if found is None:
            counts['graphics_missing_in_mirror'] += 1
            continue
        if found.suffix.lower() not in DISPLAYABLE:
            counts['not_displayable_suffix'] += 1
        files[found.name] = found
    for name in needed:
        if name in present:
            files[name] = present[name]
    return files, counts


def _head(root: Path, directory: str, info: dict, fallback: dict) -> dict:
    """A paper head in `image_review._paper_head`'s shape, citation fields
    (`local_images._CITATION_FIELDS`) filled from the XML when it was read."""
    meta = info.get('meta') or {} if info.get('xml') else {}
    names = [str(a).strip() for a in (meta.get('author_list') or []) if str(a).strip()]
    head = {'dir': directory, 'path': (root / directory).as_posix(),
            'doi': meta.get('doi') or fallback.get('doi') or None,
            'title': meta.get('title') or fallback.get('title') or None,
            'journal': meta.get('journal') or fallback.get('journal') or None,
            'year': meta.get('year') or fallback.get('year') or None, 'pdf': None}
    for name, value in (('authors', '; '.join(names) or meta.get('authors')), ('volume', meta.get('volume')),
                        ('issue', meta.get('issue')), ('pages', meta.get('pages'))):
        if value:
            head[name] = value
    if info.get('xml'):
        head['article_type'] = info.get('article_type') or None
        head['pmid'] = (info.get('ids') or {}).get('pmid') or None
    else:
        head['xml_unreadable'] = info.get('error') or 'article XML unavailable'
    return head


#: Names copied from a row's evidence group into `measurements` when present.
MEASURED = ('n_inliers', 'inlier_ratio', 'scale', 'rotation_deg', 'flip', 'grain_residual_r',
            'matched_frac', 'matched_frac_a', 'inlier_box_a', 'inlier_box_b', 'translation_frac',
            'overlap_field', 'n_inliers_raw', 'n_inliers_text', 'gates')


def _usable_affine(value) -> Optional[list]:
    """A recorded 2 x 3 affine as plain floats, or None: never a guessed identity."""
    try:
        rows = [[float(v) for v in row] for row in value]
    except (TypeError, ValueError):
        return None
    if len(rows) != 2 or any(len(row) != 3 for row in rows) or any(v != v or abs(v) == float('inf')
                                                                    for row in rows for v in row):
        return None
    return rows


def _measurements(row: dict, tier: int, group: dict, orientation: str, px_a, px_b) -> dict:
    swapped = orientation == 'swapped'
    entropy = list(row.get('entropy_bits') or [None, None])
    if swapped:
        entropy.reverse()
    out: dict[str, Any] = {
        'tier': tier, 'kind': group.get('kind'),
        'engine': group.get('engine') or {3: 'phash', 6: 'masked_ncc'}.get(tier, 'keypoint'),
        'panel_px_a': list(px_a), 'panel_px_b': list(px_b),
        'phash_hamming': row.get('phash_hamming'), 'entropy_bits': entropy,
        'scan_row': int(row['row']), 'scan_stratum': row.get('stratum'),
        'affine_recorded': False,
    }
    if tier == 3:
        # A perceptual-hash hit has no localisation and no transform: the box
        # is the whole panel, and the geometry is UNMEASURED, not identity.
        out.update(inlier_box_a=[0, 0, px_a[0], px_a[1]], inlier_box_b=[0, 0, px_b[0], px_b[1]],
                   region_basis='whole_panel: a tier-3 pHash hit has no localisation or affine',
                   max_hamming=group.get('max_hamming'), rotation_deg=None, scale=None, flip=None,
                   matched_frac=None, matched_frac_a=None)
        other = next((g for g in (row.get('independent') or {}).get('tier4') or [] if g.get('evidence')), None)
        if other:
            out['independent_tier4'] = other
    else:
        for name in MEASURED:
            if name in group:
                out[name] = group[name]
        out['region_basis'] = 'matcher inlier boxes, in the archived crops\' pixels'
        out['box_orientation'] = orientation
        affine = _usable_affine(group.get('affine'))
        # An affine is sealed only when the row SAYS which panel is its source:
        # a matrix read in the wrong direction would draw the wrong region.
        if affine is not None and group.get('source_side') == 'a' and orientation == 'as_recorded':
            out['affine'] = affine
            out['affine_recorded'] = True
            out['affine_frame'] = ('maps panel A crop pixels (x, y) into panel B crop pixels; '
                                   'B is mirrored left-right first when flip is true')
    return out


def _sentence(tier: int, context: dict) -> str:
    how = {3: 'Two panels in two papers are near-identical by perceptual hash (no localisation; '
              'the boxes mark the whole panels).',
           6: 'Two panels in two papers show one field with a shift (masked correlation of the overlap).'}.get(
        tier, 'Regions in two papers match under a measured transform.')
    text = how + ' Copying direction is unknown. A candidate from the PMC OA re-use test scan, not a finding.'
    if context.get('labels'):
        text += (' On record about the two articles: ' + ', '.join(context['labels'])
                 + ' (labels of mundane explanations, never judgements).')
    return text


def export_reuse_scan(scan: Path, mirror: Path, review_root: Path, *, project: str = 'pmc_reuse_v1',
                      batch_size: int = 250, limit: Optional[int] = None, dry_run: bool = False,
                      include_pairs: Iterable[tuple[str, str]] = (), notify: bool = False, log=None,
                      article_kinds: bool = True, rows_file: Optional[Path] = None,
                      labels_file: Optional[Path] = None, crops_dir: Optional[Path] = None,
                      selection_family: str = SELECTION_FAMILY, matcher: Optional[str] = None) -> dict:
    """Export the scan's confirmed, unfiltered pairs as sealed cross-paper runs.

    Idempotent: paper files are copied once, run ids are a function of the
    exported content, and a sealed run is never rewritten. A pair with a
    paper of a kind that is not searched (news, editorial, commentary,
    correction, protocol, preprint: `corpus_article_kinds`) is counted under
    `article_kind:<kind>` and never exported. `notify=False`
    (default) seals without waking any review service: the publication journal
    in the review root is still written, and nothing outside the root is.

    `rows_file` / `labels_file` / `crops_dir` replace the scan's own
    `confirm.jsonl`, `labels.jsonl` and `crops/` with another confirmer's
    (same shapes, same scan table); `selection_family` and `matcher` name it
    in the sealed runs. With `rows_file` no model triage is attached."""
    from .pmc_oa_mirror import article_dir
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    scan, mirror, review_root = Path(scan), Path(mirror), Path(review_root)
    log = log or (lambda message: None)
    include_pairs = [tuple(pair) for pair in include_pairs]
    table = ScanTable(scan)
    own_rows = rows_file is None
    rows = latest_per_row(_jsonl(scan / 'confirm.jsonl' if own_rows else Path(rows_file)))
    labels = {int(r['row']): r for r in _jsonl(Path(labels_file) if labels_file else scan / 'labels.jsonl')}
    crops = Path(crops_dir) if crops_dir else scan / 'crops'
    triage: dict[int, list[dict]] = {}
    if own_rows and (scan / 'triage_calls.jsonl').is_file():
        for call in _jsonl(scan / 'triage_calls.jsonl'):
            if call.get('row') is not None:
                triage.setdefault(int(call['row']), []).append(call)
    # Article kinds, from the front matter of each article's XML in the mirror.
    from .corpus_article_kinds import EXCLUDED, VERSION, article_kind
    kind_basis: dict[str, tuple[str, str]] = {}

    def kind_of(article: str) -> str:
        if article not in kind_basis:
            try:
                xml_bytes = (article_dir(mirror, article) / f'{article}.xml').read_bytes()
            except OSError:
                xml_bytes = None        # no XML: `research` / `no_xml`, never excluded
            kind_basis[article] = article_kind(xml_bytes)
        return kind_basis[article][0]

    keep, filtered, overrides = classify(rows, labels, table, include_pairs, kind_of if article_kinds else None)
    kept_pairs = {tuple(sorted((table.article(int(r['a'])), table.article(int(r['b']))))) for r in keep}
    report: dict[str, Any] = {
        'scan': str(scan), 'mirror': str(mirror), 'review_root': str(review_root), 'project': project,
        'dry_run': dry_run, 'batch_size': batch_size, 'limit': limit,
        'rows_file': None if own_rows else str(rows_file), 'selection_family': selection_family,
        'pairs_read': len(rows),
        'pairs_confirmed': len(rows) - filtered['not_confirmed'] - sum(filtered[r] for r in NOT_CHECKED),
        'pairs_not_checked': sum(filtered[r] for r in NOT_CHECKED),
        'filtered': filtered, 'filtered_total': sum(filtered.values()),
        # COUNTS only (Dan, 2026-11-22): which pairs a kind withheld is not listed.
        'article_kinds': {
            'version': VERSION if article_kinds else None, 'excluded_kinds': sorted(EXCLUDED),
            'pairs_filtered': sum(v for k, v in filtered.items() if k.startswith(KIND_REASON)),
            'articles_classified': len(kind_basis),
            'articles_by_kind': {k: sum(1 for v in kind_basis.values() if v[0] == k)
                                 for k in sorted({v[0] for v in kind_basis.values()})},
            'excluded_articles_by_basis': {b: sum(1 for v in kind_basis.values() if v == (k, b))
                                           for k, b in sorted({v for v in kind_basis.values() if v[0] in EXCLUDED})},
            'articles_without_xml': sum(1 for v in kind_basis.values() if v[1] == 'no_xml'),
        },
        'include_pair_overrides': overrides,
        'include_pairs_not_found': [list(p) for p in include_pairs if tuple(sorted(p)) not in kept_pairs],
    }

    # ---- identities first: ids, ordering and --limit need no pixels.
    plans = []
    for r in keep:
        a, b = int(r['a']), int(r['b'])
        tier, group = _evidence_group(r)
        orientation = 'not_applicable'
        if tier != 3 and group.get('source_side') == 'a':
            orientation = 'as_recorded'     # the row says its panel `a` is the source
        elif tier != 3:
            orientation = box_orientation(group, r.get('shape_a') or (0, 0), r.get('shape_b') or (0, 0))
        first, second = (b, a) if orientation == 'swapped' else (a, b)
        identities = sorted(f'{table.key(p)}#{",".join(str(v) for v in table.box(p))}' for p in (a, b))
        token = hashlib.sha256(json.dumps(identities).encode()).hexdigest()[:20]
        names = sorted((table.article(a), table.article(b)))
        plans.append({'row': r, 'tier': tier, 'group': group, 'orientation': orientation, 'panels': (first, second),
                      'token': token, 'id': f'cross:{names[0]}:{names[1]}:{token}',
                      'forced': any(o['row'] == int(r['row']) for o in overrides)})
    unique: dict[str, dict] = {}
    duplicates = 0
    for plan in sorted(plans, key=lambda p: (p['id'], int(p['row']['row']))):
        if plan['id'] in unique:
            duplicates += 1  # the same two panels nominated twice
        else:
            unique[plan['id']] = plan
    plans = list(unique.values())
    report['duplicate_panel_pairs'] = duplicates
    if limit is not None:
        forced = [p for p in plans if p['forced']]
        rest = [p for p in plans if not p['forced']][:max(0, limit - len(forced))]
        report['limited_out'] = len(plans) - len(forced) - len(rest)
        plans = sorted(forced + rest, key=lambda p: p['id'])
    articles = sorted({table.article(p) for plan in plans for p in plan['panels']})
    report.update(exported=len(plans), papers=len(articles),
                  exported_by_tier={str(t): sum(1 for p in plans if p['tier'] == t) for t in (3, 4, 6)},
                  box_orientation={k: sum(1 for p in plans if p['orientation'] == k)
                                   for k in ('as_recorded', 'swapped', 'ambiguous_as_recorded', 'not_applicable')},
                  model_triaged=sum(1 for p in plans if triage.get(int(p['row']['row']))),
                  affine_recorded=sum(1 for p in plans if p['tier'] != 3 and p['group'].get('source_side') == 'a'
                                      and _usable_affine(p['group'].get('affine')) is not None))
    if dry_run:
        report['runs'] = -(-len(plans) // batch_size) if plans else 0
        return report

    # ---- paper folders: XML and graphics, read from the mirror in path order.
    review_root.mkdir(parents=True, exist_ok=True)
    needed: dict[str, set[str]] = {}
    for plan in plans:
        for p in plan['panels']:
            needed.setdefault(table.article(p), set()).add(table.key(p).split('/', 1)[1])
    infos: dict[str, dict] = {}
    copies: list[tuple[Path, Path]] = []
    graphic_counts = {'graphics_referenced': 0, 'graphics_missing_in_mirror': 0, 'href_without_extension': 0,
                      'href_with_path_or_scheme': 0, 'not_displayable_suffix': 0}
    xml_missing = []
    for article in articles:
        source_dir = article_dir(mirror, article)
        xml = source_dir / f'{article}.xml'
        if xml.is_file():
            copies.append((xml, review_root / article / f'{article}.xml'))
            infos[article] = read_article(xml)
        else:
            infos[article] = {'xml': False, 'error': 'no XML in the mirror'}
            xml_missing.append(article)
        files, counts = _resolve_graphics(infos[article], source_dir, needed[article])
        for name, value in counts.items():
            graphic_counts[name] += value
        copies.extend((path, review_root / article / name) for name, path in files.items())
    bytes_copied = files_copied = 0
    for n, (source, destination) in enumerate(sorted(copies, key=lambda c: str(c[0]))):
        written = _copy(source, destination)
        bytes_copied += written
        files_copied += bool(written)
        if n and n % 2000 == 0:
            log(f'copied {n} of {len(copies)} files')
    report.update(files=len(copies), files_copied_now=files_copied, bytes_copied_now=bytes_copied,
                  graphics=graphic_counts, xml_missing=xml_missing,
                  xml_unreadable=sorted(a for a, i in infos.items() if not i.get('xml') and a not in xml_missing))

    # ---- items.
    from PIL import Image
    from .triage_rank import rank_group
    frames: dict[tuple[str, tuple], dict] = {}
    gaps: dict[str, int] = {}
    items = []
    for plan in plans:
        r = plan['row']
        label = labels[int(r['row'])]
        panels, heads, sizes = [], [], []
        recorded_a = table.article(int(r['a']))
        for p in plan['panels']:
            article, file_name = table.key(p).split('/', 1)
            paper = review_root / article
            crop_source = crops / f'{p}.png'
            if not crop_source.is_file():
                raise FileNotFoundError(f'The scan holds no crop for panel {p}: {crop_source}')
            relative = f'{PANEL_DIR}/p{p}.png'
            bytes_copied += _copy(crop_source, paper / relative)
            with Image.open(paper / relative) as crop:
                sizes.append([int(crop.size[0]), int(crop.size[1])])
            figure = paper / file_name
            if not figure.is_file():
                raise FileNotFoundError(f'Figure file missing from the mirror copy: {article}/{file_name}')
            key = (table.key(p), tuple(table.box(p)))
            if key not in frames:
                frames[key] = _figure_frame(figure, table.box(p))
            frame = frames[key]
            if frame.get('frame_gap'):
                gaps[frame['frame_gap']] = gaps.get(frame['frame_gap'], 0) + 1
            side = 'a' if article == recorded_a else 'b'
            fig = figure_record(infos[article], file_name)
            fallback_caption = label.get(f'caption_{side}') or {}
            caption = fig.get('caption') or fallback_caption.get('caption') or None
            panels.append({
                'uid': f'{article}:pmc:{file_name}-seg{table.ordinal(p)}',
                'paper_dir': article, 'paper_path': paper.as_posix(),
                'image': relative, 'parent_image': file_name,
                'crop_box': frame.get('crop_box'), 'crop_coordinate_system': 'parent_pixels_r0_c0_r1_c1',
                'analysis_frame': {'crop_box': table.box(p), **{k: v for k, v in frame.items() if k != 'crop_box'}},
                'figure_label': fig.get('label') or fallback_caption.get('label') or None,
                'caption': caption, 'caption_key': None, 'caption_source': 'jats_xml' if caption else None,
                'placements': [],
                'document': {'id': file_name, 'role': 'pmc_render', 'path': file_name},
                'acquisition': 'pmc_oa_mirror', 'panel_type': table.panel_type(p),
                'scan_panel': int(p), 'source_key': table.key(p),
            })
            heads.append(_head(review_root, article, infos[article], label.get(f'article_{side}') or {}))
        dir_a, dir_b = heads[0]['dir'], heads[1]['dir']
        context = cross_context(infos[dir_a], infos[dir_b], dir_a, dir_b,
                                {**label, 'swap': dir_a != recorded_a})
        stats = _measurements(r, plan['tier'], plan['group'], plan['orientation'], sizes[0], sizes[1])
        group = {'kind': DETECTOR_KIND, 'match_stats': stats, 'duplication_evidence': True}
        items.append({
            'id': plan['id'], 'kind': 'cross', 'source_id': f'XPAPER-{plan["token"]}',
            'paper': heads[0], 'papers': heads, 'panels': panels,
            'detector_kind': DETECTOR_KIND, 'group_index': None,
            'sentence': _sentence(plan['tier'], context),
            'figure_labels': [p['figure_label'] for p in panels if p.get('figure_label')],
            'spans_figures': True, 'direction': None, 'captions': {}, 'targets': [],
            'measurements': stats, 'adjudication': None, 'cleared': False, 'rank': rank_group(group),
            'exhibit': None, 'video': None, 'decision': None, 'coverage_status': 'complete',
            'cross_context': context,
            'model_triage': model_triage(triage.get(int(r['row']), [])),
            # The scan's own panel classes, sealed with the item: there is no
            # panels/panel_index.json here for the importer to type from.
            'panel_types_recorded': {'typer': 'reuse_scan:panel_cls',
                                     'types': {p['uid']: p['panel_type'] for p in panels}},
            'filter_override': next((o['filter_overridden'] for o in overrides if o['row'] == int(r['row'])), None),
        })
    report['frame_gaps'] = gaps
    report['bytes_copied_now'] = bytes_copied
    report['bytes_in_paper_folders'] = sum(
        f.stat().st_size for article in articles for f in (review_root / article).rglob('*') if f.is_file())

    # ---- sealed runs, through the archive API only.
    from .. import integration
    from ..analysis_runs import Archive, digest, now, provenance
    archive = Archive(review_root)
    publication = digest(['reuse_scan_export', scan.name, project, batch_size, items]
                         + ([] if selection_family == SELECTION_FAMILY else [selection_family]))
    execution_id = 'reuse_scan_' + publication[:24]
    meta = {}
    if (scan / 'confirm_meta.json').is_file():
        meta = json.loads((scan / 'confirm_meta.json').read_text())
    stamp = provenance('image_forensics', source='reuse_scan_export', scan=scan.name,
                       scan_matcher=matcher or meta.get('matcher'),
                       scan_detector_fingerprint=meta.get('detector_fingerprint') if own_rows else None,
                       **({} if own_rows else {'rows_file': Path(rows_file).name}))
    saved_notify = integration.notify_published
    if not notify:
        integration.notify_published = None
    try:
        execution_path = archive.base / 'executions' / f'{execution_id}.json'
        if execution_path.exists():
            execution = json.loads(execution_path.read_text())
        else:
            execution = archive.execution(
                'image_forensics', name='PMC OA cross-paper re-use scan: confirmed pairs for review',
                execution_id=execution_id, components=['image_forensics'],
                configuration={'source': 'reuse_scan_export', 'scan': scan.name, 'project': project,
                               'ai_screening': False, 'ai_adjudication': False,
                               **({} if own_rows else {'rows_file': Path(rows_file).name,
                                                       'selection_family': selection_family,
                                                       'matcher': matcher})},
                provenance=stamp, started_at=now())
        coverage = {'total': report['pairs_confirmed'], 'attempted': report['pairs_confirmed'],
                    'completed': len(items), 'failed': 0, 'remaining': 0, 'status': 'complete',
                    'mode': 'reuse_scan_export', 'filtered': filtered,
                    # Rows the confirmer never measured (unreadable crops,
                    # matcher errors, refusals): unchecked, never clean.
                    'scan_pairs_not_checked': report['pairs_not_checked'],
                    'scope': 'The export of this scan\'s confirmed pairs is complete. The scan itself confirmed a '
                             'capped selection of nominated pairs (see its report.json): not corpus coverage. '
                             '`scan_pairs_not_checked` nominated pairs were never measured by the confirmer.'}
        run_ids, sealed_now = [], 0
        for ordinal, start in enumerate(range(0, len(items), batch_size)):
            rid = f'ar_reuse_{publication[:24]}_{ordinal:06d}'
            run_ids.append(rid)
            if (archive.base / 'runs' / f'{rid}.json').is_file():
                continue
            batch = items[start:start + batch_size]
            run = archive.start(execution['id'], 'image_forensics', None, run_id=rid, provenance=stamp)
            run['scope_key'] = f'{selection_family}:{ordinal}'
            run['selection_family'] = selection_family
            run['coverage'] = coverage
            frozen, artifacts = archive.freeze_items(run, batch, verified=True)
            # Whole figures are frozen through the same API, as panels of a
            # carrier record that is not sealed: `freeze_items` archives a
            # panel's `image` and nothing else of it.
            carrier = [{'id': '__parents__', 'paper': {}, 'papers': [], 'panels': [
                {'uid': p['uid'], 'paper_dir': p['paper_dir'], 'image': p['parent_image']}
                for item in frozen for p in item['panels']]}]
            carried, parent_artifacts = archive.freeze_items(run, carrier, verified=True)
            references = iter(p['image'] for p in carried[0]['panels'])
            for item in frozen:
                for panel in item['panels']:
                    panel['parent_image'] = next(references)
            for aid, record in parent_artifacts.items():
                artifacts.setdefault(aid, {**record, 'role': 'parent_figure'})
            if any(not p.get('image') or not p.get('parent_image') for it in frozen for p in it['panels']):
                raise ValueError('Re-use scan export lost panel or figure pixels')
            archive.seal(run, frozen, artifacts=artifacts, status='completed', completed_at=now())
            sealed_now += 1
            log(f'sealed {rid} ({len(batch)} items)')
        if execution.get('status') != 'completed' or sealed_now:
            archive.finish_execution(execution['id'], 'completed')
    finally:
        integration.notify_published = saved_notify
    report.update(execution_id=execution_id, run_ids=run_ids, runs=len(run_ids), runs_sealed_now=sealed_now,
                  runs_already_sealed=len(run_ids) - sealed_now, items=len(items), ai_calls=0,
                  example_item_ids=[it['id'] for it in items[:3]])
    from ..atomicio import atomic_write_text
    atomic_write_text(review_root / REPORT_NAME, json.dumps(report, indent=1) + '\n')
    return report
