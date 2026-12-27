"""Conservative same-paper PDF delivery equivalence, before panel comparison.

A filename is never evidence. Compare every page, image draw, scientific text
line and vector drawing; only named publisher packaging in margins may differ.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

REVISION = 1


def _close(a, b, tolerance=.02):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a-b) <= tolerance
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tolerance) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_close(x, y, tolerance) for x, y in zip(a, b))
    return a == b


def _packaging(text, box, height):
    margin = box[3] < height*.1 or box[1] > height*.93
    return margin and bool(re.fullmatch(
        r'RESEARCH|SUPPLEMENTARY INFORMATION|doi:\s*10\.1038/\S+|WWW\.NATURE\.COM/NATURE(?:\s*(?:\|\s*)?\d+)?', text))


def _page_signature(page):
    from .pdf_occurrences import page_inventory
    inventory = page_inventory(page)
    if not inventory["success"] or any(
            not row["compositing_verified"]
            for rows in inventory["by_digest"].values() for row in rows):
        raise ValueError("document compositing unresolved")
    import fitz
    masks = {}
    for entry in page.get_images(full=True):
        pix = fitz.Pixmap(page.parent, entry[0])
        digest = pix.digest.hex()
        mask = fitz.Pixmap(page.parent, entry[1]).digest.hex() if entry[1] else None
        if digest in masks and masks[digest] != mask:
            raise ValueError("ambiguous image/mask association")
        masks[digest] = mask
    appearances = sorted((digest, tuple(row["bbox"]), row["visibility"],
                          tuple(row["visible_bbox"] or []), row["unsupported_clips"])
                         for digest, rows in inventory["by_digest"].items() for row in rows)
    images = []
    for row in page.get_image_info(hashes=True):
        images.append((row['digest'].hex(), tuple(row['transform']), row['width'], row['height']))
    lines, packaging = [], []
    headings = []
    packaging_boxes = []
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines', []):
            text = ' '.join(''.join(s['text'] for s in line['spans']).split())
            if not text:
                continue
            box = tuple(line['bbox'])
            if (page.number == 0 and box[3] < page.rect.height*.12
                    and box[2]-box[0] > page.rect.width*.4
                    and max(s.get('size', 0) for s in line['spans']) >= 12
                    and text.startswith('Supplementary ')
                    and not re.fullmatch(r'Supplementary Fig\. \d+', text)):
                headings.append(text)
            elif _packaging(text, box, page.rect.height):
                packaging.append(text)
                packaging_boxes.append(box)
            else:
                lines.append((text, box))
    drawings = []
    for drawing in page.get_drawings():
        # Publisher margin rules are packaging only when the page also contains
        # a recognized publisher header. Body graphics are compared in full.
        box = drawing['rect']
        is_margin_rule = (drawing['type'] == 's' and len(drawing['items']) == 1
                          and drawing['items'][0][0] == 'l' and box.height < .02
                          and (drawing.get('width') or 0) <= 1)
        is_header_label_box = (len(drawing['items']) == 1 and drawing['items'][0][0] == 're'
                               and any((fitz.Rect(b) + (-6, -6, 6, 6)).contains(box) for b in packaging_boxes))
        if packaging and (is_margin_rule or is_header_label_box) and (box.y1 < page.rect.height*.07 or box.y0 > page.rect.height*.93):
            continue
        items = [(item[0], *[tuple(x) if hasattr(x, '__len__') and not isinstance(x, str)
                              else x for x in item[1:]]) for item in drawing['items']]
        drawings.append((drawing['type'], items, drawing.get('color'), drawing.get('fill'),
                         drawing.get('width'), drawing.get('fill_opacity'), drawing.get('stroke_opacity')))
    return {'size': tuple(page.rect), 'images': images, 'appearances': appearances, 'masks': masks,
            'lines': sorted(lines, key=lambda row: (row[0], round(row[1][1], 1), round(row[1][0], 1))),
            'drawings': drawings, 'packaging': packaging, 'headings': sorted(headings)}


def document_signature(path: Path) -> dict:
    import fitz
    with fitz.open(path) as doc:
        if doc.is_encrypted:
            raise ValueError('encrypted document')
        return {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'pages': [_page_signature(page) for page in doc]}


def equivalent(a: dict, b: dict) -> tuple[bool, str]:
    if a['sha256'] == b['sha256']:
        return True, 'identical_document_bytes'
    if not a['pages'] or len(a['pages']) != len(b['pages']):
        return False, 'page_count_differs'
    for page_number, (x, y) in enumerate(zip(a['pages'], b['pages'])):
        if (not x['images'] or not _close(x['size'], y['size'])
                or not _close(x['images'], y['images'])
                or not _close(x['appearances'], y['appearances'])
                or x['masks'] != y['masks']):
            return False, 'image_or_page_geometry_differs'
        if x['headings'] != y['headings']:
            return False, 'document_heading_differs'
        xlines, ylines = list(x['lines']), list(y['lines'])
        # Named, narrow Nature delivery profile: an NIHMS first-page package
        # heading is replaced by Nature's verified supplement wrapper. Body
        # figure labels/captions are never removed by this exception.
        if page_number == 0 and len(a['pages']) > 1:
            for original, wrapped, original_lines in ((x, y, xlines), (y, x, ylines)):
                package = wrapped['packaging']
                if ('SUPPLEMENTARY INFORMATION' in package
                        and any(t.startswith('doi:10.1038/') for t in package)
                        and any(t.startswith('WWW.NATURE.COM/NATURE') for t in package)):
                    original_lines[:] = [row for row in original_lines if not (
                        row[0] == 'Supplementary Fig. 1' and row[1][3] < original['size'][3]*.1)]
        if not xlines or not ylines:
            return False, 'scientific_text_unavailable'
        if not _close(xlines, ylines):
            return False, 'scientific_text_or_labels_differ'
        if len(x['drawings']) != len(y['drawings']):
            return False, 'vector_graphics_differ'
        for left, right in zip(x['drawings'], y['drawings']):
            # Coordinates can shift by PDF serialization precision; colors and
            # opacity have a substantially tighter tolerance than geometry.
            if (left[0] != right[0] or not _close(left[1], right[1], .35)
                    or not _close(left[2:4], right[2:4], .001)
                    or not _close(left[4], right[4], .01)
                    or not _close(left[5:], right[5:], .001)):
                return False, 'vector_graphics_differ'
    return True, 'all_pages_images_text_and_graphics_correspond'


class DeliveryInventory:
    """One analysis invocation only; no filename/mtime cache can become stale."""
    def __init__(self):
        self.documents = []
        self.error = None

    def add(self, path: Path) -> dict | None:
        self.error = None
        try:
            signature = document_signature(path)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            return None  # Cannot prove alias: retain as a separate input.
        for canonical, previous in self.documents:
            same, proof = equivalent(previous, signature)
            if same:
                return {'canonical_path': str(canonical), 'canonical_sha256': previous['sha256'],
                        'alias_sha256': signature['sha256'], 'proof': proof,
                        'revision': REVISION, 'pages_compared': len(signature['pages']),
                        'packaging_profile': 'nature_margin_wrapper_v1',
                        'scientific_text_geometry_tolerance_pt': .02,
                        'vector_geometry_tolerance_pt': .35}
        self.documents.append((path, signature))
        return None
