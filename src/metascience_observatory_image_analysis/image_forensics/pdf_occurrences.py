"""Conservative PDF paint-occurrence inventory (never counts resource aliases).

MuPDF's get_image_rects joins by decoded digest, not resource identity. Join
its image inventory to renderer trace events before trusting those locations.
Unsupported clipping/masks are unknown, never evidence of a second appearance.
"""
from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET

#: 2 (2026-09-14): `fill_image_mask` draws are inventoried like
#: `fill_image`. A 1-bit `/ImageMask` painted as artwork (the line-art
#: figures of JBC/AJP 1998-2003 papers) reaches the trace device as
#: `<fill_image_mask transform=...>`, and revision 1 never read it: the
#: page then had more `get_image_info` rows than draws, `page_inventory`
#: raised "count mismatch", and EVERY OTHER stream on that page was
#: withheld `visibility_unresolved`. MEASURED on 10.1074/jbc.m001151200:
#: 3 of its 4 JPEG micrographs sat on the two stencil pages and were
#: withheld for it.
#: 3 (2026-09-22): trace in unrotated PDF coordinates, matching
#: get_image_info. Identity CTM rotates the trace on rotated pages, rejecting
#: every otherwise valid placement there as an inventory geometry mismatch.
#: 4 (2026-09-29): OCCLUSION. A draw covered by a LATER, provably opaque
#: image is hidden where it is covered (`apply_occlusion`). Revision 3 judged
#: each draw alone, from clips, masks and alpha. MEASURED on
#: 10.1038/s41423-019-0260-y p.11: a corrected Figure 8 (xref780) pasted over
#: the original (xref779) at a 1.5 pt offset; both were compared, and every
#: panel matched its own twin -- 23 groups, 16 of them evidence. A census of
#: the 197 masliah_subset PDFs found 61 draws >= 95% covered by a later image
#: on 12 papers, 31 of them figure-sized on 7.
#: 5 (2026-10-01): a rectangular clip spelled with a trailing bare `moveto`,
#: collinear extra vertices or repeated points is a rectangle (`_rectangle`).
#: Revision 4 called those draws `unknown`, withholding every raster under
#: them as visibility_unresolved (87 + 17 draws on masliah_subset). Also
#: (same revision, same branch): XML-illegal control characters in a trace
#: attribute no longer make the page unparseable (`trace_images`).
REVISION = 5

#: A covering rectangle within this many points of an edge covers it (the
#: same slack `trace_images` allows before calling a draw partial).
OCCLUSION_TOL = .05


def _box(matrix, points):
    a, b, c, d, e, f = matrix
    coords = [(a*x+c*y+e, b*x+d*y+f) for x, y in points]
    return [min(x for x, y in coords), min(y for x, y in coords),
            max(x for x, y in coords), max(y for x, y in coords)]


def _intersection(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def _rectangle(event):
    """Only a single axis-aligned rectangle proves a visible interior.

    A clip path is closed implicitly (PDF 8.5.4: clipping uses the path as
    if every subpath were closed), and producers spell a rectangle three
    ways: `moveto + 3 lineto + closepath`, `moveto + 3 lineto` with no
    closepath, and `moveto + 4 lineto` whose last point returns to the
    first. Only the first was accepted. MEASURED 2026-09-14 on
    10.1016/j.cell.2015.11.060, 10.1242/dev.134627 and 10.1242/jcs.113191
    (Elsevier and Company of Biologists PDFs): 16 figure draws under the
    other two spellings were `unknown`, and every one of those panels was
    withheld from comparison as visibility_unresolved.

    REVISION 5 (2026-10-01) accepts three more spellings of the SAME
    rectangle, each a no-op for the clip region: a trailing `moveto` after
    the closed path (Adobe/InDesign emit `re h` and then a bare `m` -- a
    subpath with no segment encloses nothing), a redundant vertex lying ON
    an edge between its neighbours, and a repeated point. MEASURED on the
    masliah_subset and internal collection scratch corpora: 87 and 241
    `unknown` draws were a rectangle plus a dangling moveto, 17 and 39 a
    rectangle with collinear extra vertices; 10.1001/jamaneurol.2025.1801
    went from 0 eligible panels (10 visibility_unresolved, 5 tiny) to 8. What is accepted is still only a
    PROVEN axis-aligned rectangle: the simplified polygon must be exactly
    the four corners of its own bounding box, joined by axis-parallel
    edges. A spike (a vertex that doubles back), a curve, a second
    non-empty subpath, a rotated rectangle or anything after a closepath
    stays `unknown`.
    """
    children = list(event)
    # Subpaths start at each moveto. One consisting of the moveto alone (or
    # moveto + closepath) has no segment and contributes nothing.
    subpaths: list[list] = []
    for child in children:
        if child.tag == 'moveto' or not subpaths:
            subpaths.append([])
        subpaths[-1].append(child)
    subpaths = [s for s in subpaths
                if any(e.tag not in ('moveto', 'closepath') for e in s)]
    if len(subpaths) != 1:
        return None
    path = subpaths[0]
    if path[-1].tag == 'closepath':
        path = path[:-1]
    tags = [e.tag for e in path]
    if tags[0] != 'moveto' or any(t != 'lineto' for t in tags[1:]):
        return None
    matrix = [float(v) for v in event.attrib['transform'].split()]
    a, b, c, d, e, f = matrix
    raw = [(float(el.attrib['x']), float(el.attrib['y'])) for el in path]
    points = []
    for x, y in raw:
        p = (a*x+c*y+e, b*x+d*y+f)
        # A repeated point (including an explicit return to the start,
        # handled after the loop) is not a corner.
        if points and abs(p[0]-points[-1][0]) <= .001 and abs(p[1]-points[-1][1]) <= .001:
            continue
        points.append(p)
    if len(points) > 1 and abs(points[-1][0]-points[0][0]) <= .001 \
            and abs(points[-1][1]-points[0][1]) <= .001:
        points.pop()

    def _between(p, q, r):
        """q lies on the axis-parallel segment p-r, strictly inside it."""
        if abs(p[0]-q[0]) <= .001 and abs(q[0]-r[0]) <= .001:
            return min(p[1], r[1]) < q[1] < max(p[1], r[1])
        if abs(p[1]-q[1]) <= .001 and abs(q[1]-r[1]) <= .001:
            return min(p[0], r[0]) < q[0] < max(p[0], r[0])
        return False

    # Drop vertices that sit on an edge, until none does (cyclically).
    changed = True
    while changed and len(points) > 4:
        changed = False
        for i in range(len(points)):
            if _between(points[i-1], points[i], points[(i+1) % len(points)]):
                del points[i]
                changed = True
                break
    if len(points) != 4:
        return None
    if any(abs(p[0]-q[0]) > .001 and abs(p[1]-q[1]) > .001
           for p, q in zip(points, points[1:]+points[:1])):
        return None
    box = [min(p[0] for p in points), min(p[1] for p in points),
           max(p[0] for p in points), max(p[1] for p in points)]
    # Each of the four points must BE a distinct corner of the box (within
    # the same .001 slack), so a zero-width box or a repeated corner fails.
    corners = [(x, y) for x in (box[0], box[2]) for y in (box[1], box[3])]
    hit = [next((k for k, (cx, cy) in enumerate(corners)
                 if abs(px-cx) <= .001 and abs(py-cy) <= .001), None)
           for px, py in points]
    if None in hit or len(set(hit)) != 4 \
            or box[2]-box[0] <= .001 or box[3]-box[1] <= .001:
        return None
    return box


def align_inventory(infos, draws, tol=.02):
    """Pair `get_image_info` rows with traced draws by geometry, in order.

    Returns `(pairs, unmatched_infos)` or raises ValueError. The counts used
    to have to agree exactly; MEASURED 2026-09-14 on 10.1007/s12325-024-02850-9
    p.1, `get_image_info` reports a 30x30 entry with xref 0 for a `fill_shade`
    (a shading MuPDF rasterises) that the trace device never calls an image,
    so the whole page was "renderer/image inventory count mismatch" and its
    figure withheld. A leftover info row that has NO stream (xref 0: inline
    or synthetic) is nothing the harvest could extract anyway and is
    returned rather than raised on; a leftover row with a real xref, or a
    draw no info explains, is still a mismatch, because then the renderer
    and the inventory disagree about a stream we would compare.
    """
    remaining = list(enumerate(infos))
    pairs = []
    for draw in draws:
        hit = next((k for k, (_, info) in enumerate(remaining)
                    if max(abs(a-b) for a, b in zip(info['bbox'], draw['bbox'])) <= tol), None)
        if hit is None:
            raise ValueError('renderer/image inventory geometry mismatch')
        pairs.append((remaining.pop(hit)[1], draw))
    leftover = [info for _, info in remaining]
    if any(info.get('xref') for info in leftover):
        raise ValueError('renderer/image inventory count mismatch')
    return pairs, leftover


def _same_transform(a, b, tol=1e-3):
    """Two six-number transforms within `tol` per element (`-0` equals `0`)."""
    try:
        return (isinstance(a, list) and isinstance(b, list) and len(a) == 6 and len(b) == 6
                and all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b)))
    except (TypeError, ValueError):
        return False


def _attributes(event):
    result = {}
    for key, value in event.attrib.items():
        try:
            result[key] = [float(v) for v in value.split()]
        except ValueError:
            result[key] = value
    return result


def trace_images(trace: bytes, page_box) -> list[dict]:
    # Glyphs are irrelevant to geometry and some MuPDF builds emit XML control
    # characters in unicode attributes. Keep clip_text itself (unsupported).
    text = re.sub(r'^\s*<g\s[^\n]*?/>\s*$', '', trace.decode('utf-8'), flags=re.M)
    # The same control characters reach OTHER attributes: a marked-content
    # ActualText of U+0008 arrives as `<metatext type="actualtext"
    # txt="\x08">`, which is not well-formed XML, so the whole page raised
    # and every stream on it was withheld visibility_unresolved. MEASURED
    # 2026-10-01 on 10.1038/ncb2090: pages 17, 19, 21, 23, 25 -- its
    # supplementary figure pages, 65 streams. No attribute carrying one is
    # geometry, so the characters XML 1.0 forbids are dropped.
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
    text = re.sub(r'<group\b([^>]*?)(?<!/)>', r'<begin_group\1/>', text)
    text = text.replace('</group>', '<end_group/>')
    text = re.sub(r'<layer\b([^>]*?)(?<!/)>', r'<begin_layer\1/>', text)
    text = text.replace('</layer>', '<end_layer/>')
    # A TAGGED PDF (Word/Acrobat PDFMaker, PDF/UA) makes MuPDF's trace device
    # nest every drawing event inside `<structure standard="Figure">` (and
    # `Sect`, `P`, ...). This loop walks the ROOT's children only, so an image
    # inside a structure element was never seen: zero draws against a
    # non-zero `get_image_info`, `page_inventory` raised its count mismatch,
    # and every figure of the document was withheld `visibility_unresolved`.
    # MEASURED 2026-09-14 on the Dickendesher (U Michigan 2013) thesis, the
    # first tagged PDF through the track: 64 of 66 streams on 65 pages, the
    # paper refused `all_panels_withheld`, coverage zero. Structure carries
    # no graphics state -- clips and groups still pair across it -- so it is
    # flattened to inert markers exactly as `group` and `layer` are.
    text = re.sub(r'<structure\b([^>]*?)(?<!/)>', r'<begin_structure\1/>', text)
    text = text.replace('</structure>', '<end_structure/>')
    # The same document's figures with alt text sit inside `<metatext>`
    # (MuPDF's marked-content ActualText/Alt wrapper) together with their
    # clip and ONE of the two pops; the second pop then met an empty stack
    # ("unbalanced PDF clip stack", pages 141/152/158 of the same thesis).
    text = re.sub(r'<metatext\b([^>]*?)(?<!/)>', r'<begin_metatext\1/>', text)
    text = text.replace('</metatext>', '<end_metatext/>')
    root = ET.fromstring('<trace>'+text+'</trace>')
    unsupported_compositing = any(e.tag in {'begin_mask', 'end_mask', 'mask'} for e in root)
    stack = [(list(page_box), True)]
    unsupported_clips = [[]]
    groups = [True]
    images = []
    for event in root:
        tag = event.tag
        if tag.startswith('clip_'):
            rect = _rectangle(event) if tag == 'clip_path' else None
            box, known = stack[-1]
            stack.append((_intersection(box, rect) if rect else box, known and rect is not None))
            unsupported_clips.append(unsupported_clips[-1] + ([
                (event.tag, _attributes(event), [(e.tag, _attributes(e)) for e in event])
            ] if rect is None else []))
        elif tag == 'pop_clip':
            if len(stack) == 1:
                raise ValueError('unbalanced PDF clip stack')
            stack.pop()
            unsupported_clips.pop()
        elif tag == 'begin_group':
            groups.append(groups[-1] and float(event.get('alpha', '1')) == 1
                          and event.get('blendmode', 'Normal') == 'Normal'
                          and event.get('knockout', '0') == '0')
        elif tag == 'end_group':
            if len(groups) == 1:
                raise ValueError('unbalanced PDF group stack')
            groups.pop()
        elif tag in ('fill_image', 'fill_image_mask'):
            # `fill_image_mask` is a stencil painted in the fill colour; it
            # has the same transform and obeys the same clip/alpha state, and
            # `get_image_info` lists it as an image, so the inventory must
            # pair it or the whole page count-mismatches (REVISION 2).
            transform = [float(v) for v in event.attrib['transform'].split()]
            bbox = _box(transform, [(0, 0), (0, 1), (1, 0), (1, 1)])
            clip, known = stack[-1]
            visible = _intersection(bbox, clip)
            empty = visible[2] <= visible[0] or visible[3] <= visible[1]
            if empty or float(event.get('alpha', '1')) == 0:
                state = 'hidden'
            elif (unsupported_compositing or not known or not groups[-1]
                  or float(event.get('alpha', '1')) != 1):
                state = 'unknown'
            elif max(abs(a-b) for a, b in zip(bbox, visible)) > .05:
                # Comparing the full extracted bitmap would include hidden pixels.
                state = 'partial'
            else:
                state = 'visible'
            # A SOFT-MASKED image arrives as `clip_image_mask` + `fill_image`
            # with one transform: the mask clips the image to its own
            # footprint, and the trace cannot say whether it hides a pixel.
            # `unknown` is the honest answer HERE. The caller can decode the
            # mask; when every sample is 255 the mask hides nothing, and
            # `visibility_if_mask_opaque` is what this draw would be without
            # it (only offered when the self-mask is the ONLY reason for
            # `unknown`). MEASURED 2026-09-14, Dickendesher (U Michigan 2013)
            # thesis: Word attached a soft mask to 16 of 66 streams, 12 of
            # them all-255, and every one was withheld from comparison.
            clips_here = unsupported_clips[-1]
            self_mask_only = bool(clips_here) and all(
                c[0] == 'clip_image_mask' and _same_transform(c[1].get('transform'), transform)
                for c in clips_here)
            if_opaque = None
            if (state == 'unknown' and self_mask_only and not unsupported_compositing
                    and groups[-1] and float(event.get('alpha', '1')) == 1):
                if_opaque = ('partial' if max(abs(a-b) for a, b in zip(bbox, visible)) > .05
                             else 'visible')
            # CAN THIS DRAW HIDE WHAT IS UNDER IT? Only a plain image drawn
            # at full opacity, Normal blend, no knockout, inside a known
            # rectangular clip, with no mask clip, axis-aligned so its
            # footprint is exactly its visible rectangle. Whether the STREAM
            # is opaque (no /SMask, /Mask, /ImageMask) is read by the caller,
            # which knows the xref; see `apply_occlusion`.
            axis_aligned = ((abs(transform[1]) < 1e-9 and abs(transform[2]) < 1e-9)
                            or (abs(transform[0]) < 1e-9 and abs(transform[3]) < 1e-9))
            images.append({'bbox': bbox, 'transform': transform,
                           'paint_index': len(images),
                           'can_occlude': (tag == 'fill_image' and not empty and known
                                           and not unsupported_compositing and groups[-1]
                                           and float(event.get('alpha', '1')) == 1
                                           and not unsupported_clips[-1] and axis_aligned),
                           'visible_bbox': visible if not empty else None,
                           'visibility': state,
                           'self_mask_only': self_mask_only,
                           'visibility_if_mask_opaque': if_opaque,
                           'unsupported_clips': unsupported_clips[-1],
                           'compositing_verified': (not unsupported_compositing and groups[-1]
                                                    and float(event.get('alpha', '1')) == 1)})
    if len(stack) != 1 or len(groups) != 1:
        raise ValueError('unbalanced PDF graphics state')
    return images


def _remainder(box, covers, tol=OCCLUSION_TOL):
    """What of rectangle `box` no rectangle in `covers` hides.

    Returns `('none', None)`, `('rect', [x0, y0, x1, y1])` when the uncovered
    part is ONE rectangle, or `('complex', None)` otherwise -- an L-shape is
    not a rectangle and a caller must not pretend it is. Exact on the grid of
    all edges; a cover reaching within `tol` of an edge reaches it."""
    x0, y0, x1, y1 = box
    cs = []
    for c in covers:
        c = [c[0] - tol, c[1] - tol, c[2] + tol, c[3] + tol]
        c = [max(c[0], x0), max(c[1], y0), min(c[2], x1), min(c[3], y1)]
        if c[2] > c[0] and c[3] > c[1]:
            cs.append(c)
    if not cs:
        return 'rect', list(box)
    xs = sorted({x0, x1, *(v for c in cs for v in (c[0], c[2]))})
    ys = sorted({y0, y1, *(v for c in cs for v in (c[1], c[3]))})
    free = [(i, j) for i in range(len(xs) - 1) for j in range(len(ys) - 1)
            if not any(c[0] <= xs[i] and xs[i + 1] <= c[2]
                       and c[1] <= ys[j] and ys[j + 1] <= c[3] for c in cs)]
    free = [(i, j) for i, j in free
            if xs[i + 1] - xs[i] > tol and ys[j + 1] - ys[j] > tol]
    if not free:
        return 'none', None
    i0, i1 = min(i for i, _ in free), max(i for i, _ in free)
    j0, j1 = min(j for _, j in free), max(j for _, j in free)
    if len(free) != (i1 - i0 + 1) * (j1 - j0 + 1):
        return 'complex', None
    return 'rect', [xs[i0], ys[j0], xs[i1 + 1], ys[j1 + 1]]


def apply_occlusion(draws: list[dict], opaque) -> list[dict]:
    """Hide what later opaque images cover. `draws` in paint order, each with
    an `xref`; `opaque(xref)` says whether that STREAM has no transparency.

    Fails closed in the direction that matters: only a draw that
    `can_occlude` AND whose stream is `opaque` covers anything, so an image
    whose opacity is unproven hides nothing. A covered `visible`/`partial`
    draw becomes `hidden` (nothing left), `partial` with the uncovered
    rectangle, or `unknown` when what is left is not one rectangle. `unknown`
    and `hidden` draws are left as they are. `occluded_by` names the xrefs."""
    for k, draw in enumerate(draws):
        if draw.get('visibility') not in ('visible', 'partial') or not draw.get('visible_bbox'):
            continue
        box = draw['visible_bbox']
        # The SAME stream re-drawn at the same transform is one appearance
        # (the occurrence id already collapses it), not a cover.
        later = [d for d in draws[k + 1:]
                 if d.get('can_occlude') and d.get('visible_bbox') and opaque(d.get('xref'))
                 and not (d.get('xref') == draw.get('xref')
                          and _same_transform(d.get('transform'), draw.get('transform')))]
        # A cover must overlap by more than the slack in BOTH directions:
        # strips laid edge to edge (tile slices, montage cells) touch within
        # floating-point noise and must not shave each other into `partial`.
        hits = [d for d in later
                if min(box[2], d['visible_bbox'][2]) - max(box[0], d['visible_bbox'][0]) > OCCLUSION_TOL
                and min(box[3], d['visible_bbox'][3]) - max(box[1], d['visible_bbox'][1]) > OCCLUSION_TOL]
        if not hits:
            continue
        shape, rest = _remainder(box, [d['visible_bbox'] for d in hits])
        if shape == 'rect' and max(abs(u - v) for u, v in zip(rest, box)) <= 2 * OCCLUSION_TOL:
            continue
        draw['occluded_by'] = sorted({int(d.get('xref') or 0) for d in hits})
        if shape == 'none':
            draw['visibility'], draw['visible_bbox'] = 'hidden', None
        elif shape == 'rect':
            draw['visibility'], draw['visible_bbox'] = 'partial', rest
        else:
            draw['visibility'] = 'unknown'
    return draws


def _stream_opaque(doc, xref) -> bool:
    """No soft mask, no colour-key or stencil mask, not itself a stencil.
    Raises when the stream dictionary cannot be read; the caller records it."""
    if not xref:
        return False
    return (doc.xref_get_key(xref, 'SMask')[0] == 'null'
            and doc.xref_get_key(xref, 'Mask')[0] == 'null'
            and doc.xref_get_key(xref, 'ImageMask')[1] != 'true')


def page_inventory(page) -> dict:
    """Return digest→draws only after order and geometry agree independently."""
    import fitz
    try:
        infos = page.get_image_info(hashes=True, xrefs=True)
        buffer = fitz.mupdf.FzBuffer(1024)
        out = fitz.mupdf.FzOutput(buffer)
        device = fitz.mupdf.fz_new_trace_device(out)
        try:
            fitz.mupdf.fz_run_page(page.this, device, fitz.mupdf.FzMatrix(*page.derotation_matrix),
                                  fitz.mupdf.FzCookie())
        finally:
            fitz.mupdf.fz_close_device(device)
            out.fz_close_output()
        draws = trace_images(fitz.JM_BinFromBuffer(buffer), page.rect * page.derotation_matrix)
        pairs, _streamless = align_inventory(infos, draws)
        for info, draw in pairs:
            draw['xref'] = info.get('xref') or 0
        doc = page.parent
        opaque: dict = {}
        # An unreadable stream dictionary is UNPROVEN opacity: it covers
        # nothing (fail closed), and the page says so, so an occlusion that
        # was not applied is named rather than silent.
        unread: dict = {}

        def is_opaque(x):
            if x not in opaque:
                try:
                    opaque[x] = _stream_opaque(doc, x)
                except Exception as exc:  # noqa: BLE001 -- recorded in `opacity_unread`
                    unread[x] = f'{type(exc).__name__}: {exc}'
                    opaque[x] = False
            return opaque[x]

        apply_occlusion(sorted((d for _, d in pairs), key=lambda d: d['paint_index']), is_opaque)
        by_digest = {}
        for info, draw in pairs:
            digest = info['digest'].hex()
            key = (page.number, digest, tuple(round(v, 3) for v in draw['transform']),
                   tuple(round(v, 3) for v in (draw['visible_bbox'] or [])), draw['visibility'])
            draw['occurrence_id'] = hashlib.sha256(repr(key).encode()).hexdigest()[:24]
            rows = by_digest.setdefault(digest, [])
            if not any(r['occurrence_id'] == draw['occurrence_id'] for r in rows):
                rows.append(draw)
        return {'success': True, 'by_digest': by_digest,
                **({'opacity_unread': unread} if unread else {})}
    except Exception as exc:
        return {'success': False, 'by_digest': {}, 'error': f'{type(exc).__name__}: {exc}'}
