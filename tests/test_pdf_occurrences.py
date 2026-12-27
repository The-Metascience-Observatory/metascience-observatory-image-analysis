"""Renderer occurrences must be distinct; resource IDs alone prove nothing."""
from pathlib import Path

import fitz
import numpy as np
from PIL import Image
import pytest

from metascience_observatory_image_analysis.image_forensics.pdf_occurrences import page_inventory, trace_images
from metascience_observatory_image_analysis.image_forensics.panels import extract_panels
from metascience_observatory_image_analysis.image_forensics.pdf_deliveries import DeliveryInventory, document_signature, equivalent


def _image(tmp_path):
    p = tmp_path/'pixels.png'
    Image.fromarray(np.random.default_rng(18).integers(0, 256, (160, 160, 3), dtype=np.uint8)).save(p)
    return p


def _pdf(tmp_path, name='paper.pdf', twice=False, label='Condition A'):
    image = _image(tmp_path)
    doc = fitz.open()
    page = doc.new_page()
    xref = page.insert_image(fitz.Rect(60, 120, 220, 280), filename=str(image))
    page.insert_text((60, 110), label)
    if twice:
        page.insert_image(fitz.Rect(300, 120, 460, 280), xref=xref)
    p = tmp_path/name
    doc.save(p)
    doc.close()
    return p


def test_two_actual_placements_survive(tmp_path):
    path = _pdf(tmp_path, twice=True)
    r = extract_panels(path, out_dir=tmp_path/'panels')
    panel = r['panels'][0]
    assert panel['skip_reason'] is None
    assert panel['n_visible_placements'] == 2
    assert len({p['occurrence_id'] for p in panel['placements']}) == 2


@pytest.mark.parametrize('rotation', [0, 90, 180, 270])
def test_page_rotation_keeps_inventory_in_unrotated_pdf_coordinates(tmp_path, rotation):
    path = _pdf(tmp_path, twice=True)
    with fitz.open(path) as document:
        page = document[0]
        page.set_rotation(rotation)
        inventory = page_inventory(page)
        assert inventory['success'], inventory
        draws = next(iter(inventory['by_digest'].values()))
        assert [draw['bbox'] for draw in draws] == [[60.,120.,220.,280.],[300.,120.,460.,280.]]
        assert all(draw['visibility']=='visible' for draw in draws)
        assert page.rotation==rotation


def test_clipped_form_and_resource_alias_are_not_second_images(tmp_path):
    source = fitz.open(_pdf(tmp_path))
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    # One visible crop, then a second imported form whose clip excludes the image.
    page.show_pdf_page(fitz.Rect(0, 0, 250, 300), source, 0, clip=fitz.Rect(0, 0, 250, 300))
    page.show_pdf_page(fitz.Rect(300, 400, 550, 600), source, 0, clip=fitz.Rect(0, 400, 250, 600))
    # A separate resource object for the same pixels reproduces get_image_rects' alias join.
    resource = page.get_images(full=True)[0][0]
    alias = doc.get_new_xref()
    doc.update_object(alias, doc.xref_object(resource))
    doc.update_stream(alias, doc.xref_stream(resource))
    # Add to the resource dictionary, unused; get_images must still enumerate it.
    form = page.get_images(full=True)[0][-1]
    kind, resources = doc.xref_get_key(form, 'Resources')
    assert kind == 'xref'
    resources_xref = int(resources.split()[0])
    doc.xref_set_key(resources_xref, 'XObject/Alias', f'{alias} 0 R')
    path = tmp_path/'forms.pdf'
    doc.save(path)
    r = extract_panels(path, out_dir=tmp_path/'panels')
    eligible = [p for p in r['panels'] if p['skip_reason'] is None]
    assert len(eligible) == 1
    assert eligible[0]['n_visible_placements'] == 1
    assert any(p['skip_reason'] == 'same_visible_occurrence' for p in r['panels'])
    assert {p['visibility'] for p in eligible[0]['placements']} == {'visible', 'hidden'}


def test_unknown_clip_does_not_become_visible():
    trace = b'''<clip_text transform="1 0 0 1 0 0"/>
    <fill_image alpha="1" transform="100 0 0 100 10 10" width="100" height="100"/>
    <pop_clip/>'''
    assert trace_images(trace, [0, 0, 600, 800])[0]['visibility'] == 'unknown'


def test_zero_alpha_and_same_footprint(tmp_path):
    path = _pdf(tmp_path)
    with fitz.open(path) as d:
        page = d[0]
        page.insert_image(fitz.Rect(60, 120, 220, 280), xref=page.get_images()[0][0])
        inventory = page_inventory(page)
        assert inventory['success']
        assert sum(map(len, inventory['by_digest'].values())) == 1
    trace = b'<fill_image alpha="0" transform="100 0 0 100 10 10" width="100" height="100"/>'
    assert trace_images(trace, [0, 0, 600, 800])[0]['visibility'] == 'hidden'


def test_alternate_delivery_and_changed_scientific_label(tmp_path):
    path = _pdf(tmp_path, twice=True)
    with fitz.open(path) as doc:
        doc[0].insert_text((30, 25), 'SUPPLEMENTARY INFORMATION')
        wrapped = tmp_path/'publisher.pdf'
        doc.save(wrapped)
    inventory = DeliveryInventory()
    assert inventory.add(path) is None
    alias = inventory.add(wrapped)
    assert alias and alias['alias_sha256'] != alias['canonical_sha256']
    changed = _pdf(tmp_path, name='different.pdf', twice=True, label='Condition B')
    assert not equivalent(document_signature(path), document_signature(changed))[0]
    # Delivery dedup leaves the canonical document's real internal reuse intact.
    r = extract_panels(path, out_dir=tmp_path/'panels')
    assert r['panels'][0]['n_visible_placements'] == 2


def test_unused_alias_on_earlier_page_keeps_later_visible_copy(tmp_path):
    path = _pdf(tmp_path)
    doc = fitz.open(path)
    original = doc[0].get_images()[0][0]
    alias = doc.get_new_xref()
    doc.update_object(alias, doc.xref_object(original))
    doc.update_stream(alias, doc.xref_stream(original))
    # Remove the paint instruction but leave the earlier resource in its dictionary.
    for stream in doc[0].get_contents():
        doc.update_stream(stream, b'')
    page = doc.new_page()
    page.insert_image(fitz.Rect(60, 120, 220, 280), xref=alias)
    out = tmp_path/'later.pdf'
    doc.save(out)
    result = extract_panels(out, out_dir=tmp_path/'panels')
    eligible = [p for p in result['panels'] if p['skip_reason'] is None]
    assert len(eligible) == 1
    assert eligible[0]['n_visible_placements'] == 1
    assert eligible[0]['placements'][0]['page'] == 2


def test_visible_crops_exclude_hidden_pixels(tmp_path):
    source = fitz.open(_pdf(tmp_path))
    doc = fitz.open()
    page = doc.new_page()
    page.show_pdf_page(fitz.Rect(0, 0, 140, 300), source, 0, clip=fitz.Rect(0, 0, 140, 300))
    path = tmp_path/'partial.pdf'
    doc.save(path)
    result = extract_panels(path, out_dir=tmp_path/'panels')
    crop = next(p for p in result['panels'] if p.get('parent_panel_id'))
    parent = next(p for p in result['panels'] if p['panel_id'] == crop['parent_panel_id'])
    assert parent['skip_reason'] == 'visible_crops_only'
    assert crop['crop_box'] == [0, 0, 160, 80]
    assert not crop['content_sha256']
    with Image.open(parent['image_path']) as original, Image.open(crop['image_path']) as visible:
        assert np.array_equal(np.asarray(original)[:, :80], np.asarray(visible))


def test_a_tagged_pdf_structure_element_does_not_hide_the_image_inside_it():
    """A tagged PDF (Word/Acrobat PDFMaker) makes MuPDF's trace device nest
    every drawing event in `<structure standard="Figure">`. The parser walks
    the root's children, so the image was invisible to it: zero draws against
    a non-zero inventory, and every figure withheld `visibility_unresolved`.
    MEASURED 2026-09-14 on the Dickendesher (U Michigan 2013) thesis, 64 of
    66 streams, paper refused `all_panels_withheld`. Structure carries no
    graphics state: a clip opened inside one still pairs with its pop."""
    trace = b'''<structure standard="Sect">
    <structure standard="Figure" idx="1083">
        <fill_image alpha="1" transform="420 0 0 517 101 47" width="1055" height="1301"/>
        <fill_text transform="1 0 0 -1 0 792"><span font="X" trm="12 0 0 12"></span></fill_text>
    </structure>
    <structure standard="P" raw="Normal" idx="4">
        <clip_path winding="nonzero" transform="1 0 0 -1 0 792">
            <moveto x="0" y="0"/><lineto x="600" y="0"/><lineto x="600" y="800"/><lineto x="0" y="800"/><closepath/>
        </clip_path>
    </structure>
    <fill_image alpha="1" transform="100 0 0 100 10 10" width="100" height="100"/>
    <pop_clip/>
    <structure standard="Figure" idx="1290">
        <metatext type="Alt" text="a western blot">
            <clip_path winding="nonzero" transform="1 0 0 -1 0 792">
                <moveto x="75.314" y="501.312"/><lineto x="541.86306" y="501.312"/><lineto x="541.86306" y="714.6"/><lineto x="75.314" y="714.6"/><closepath/>
            </clip_path>
            <clip_image_mask transform="466.55 0 -0 213.28815 75.31345 77.39996" width="1427" height="651"/>
            <fill_image alpha="1" transform="466.55 0 -0 213.28815 75.31345 77.39996" width="1427" height="651"/>
            <pop_clip/>
        </metatext>
        <pop_clip/>
    </structure>
</structure>'''
    rows = trace_images(trace, [0, 0, 612, 792])
    # The soft-masked third image is `unknown` (a mask clip has no rectangle),
    # which is the honest answer; before, the whole page raised and every
    # image on it was withheld. The trace also says what the draw would be
    # if the mask hides nothing, for a caller that has decoded the mask.
    assert [row['visibility'] for row in rows] == ['visible', 'visible', 'unknown']
    assert [round(v) for v in rows[0]['bbox']] == [101, 47, 521, 564]
    assert rows[2]['self_mask_only'] is True
    assert rows[2]['visibility_if_mask_opaque'] == 'visible'
    assert rows[0]['self_mask_only'] is False and rows[0]['visibility_if_mask_opaque'] is None


def _rgba_pdf(tmp_path, name, alpha):
    """One page, one RGBA PNG placed once; `alpha` is the mask plane."""
    rgb = np.random.default_rng(7).integers(0, 256, (160, 200, 3), dtype=np.uint8)
    rgba = np.dstack([rgb, alpha.astype(np.uint8)])
    png = tmp_path / f'{name}.png'
    Image.fromarray(rgba).save(png)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(fitz.Rect(60, 120, 260, 280), filename=str(png))
    page.insert_text((60, 110), 'Figure 1. Condition A')
    p = tmp_path / f'{name}.pdf'
    doc.save(p)
    doc.close()
    return p


def test_an_all_opaque_soft_mask_is_not_a_mask(tmp_path):
    """Word/Acrobat PDFMaker attaches a soft mask to PNG figures whose alpha
    plane is entirely 255. MEASURED 2026-09-14 on the Dickendesher
    (U Michigan 2013) thesis: 16 of 66 streams carried one, 12 of them
    all-255, and every one was withheld `visibility_unresolved` -- a quarter
    of the data figures never compared. A mask that hides nothing is read as
    no mask; a mask that hides anything is still withheld, not cleared."""
    opaque = _rgba_pdf(tmp_path, 'opaque', np.full((160, 200), 255))
    r = extract_panels(opaque, out_dir=tmp_path / 'p_opaque')
    panel = r['panels'][0]
    assert panel['smask'], 'the fixture must actually carry a soft mask'
    assert panel['smask_opaque'] is True
    assert panel['skip_reason'] is None
    assert panel['n_visible_placements'] == 1
    assert any('hides nothing' in w for w in panel['warnings'])

    # A GRADIENT alpha is a blend: the reader sees pixels the stream does
    # not contain. Withheld, not cleared.
    alpha = np.tile(np.linspace(0, 255, 200), (160, 1))
    masked = _rgba_pdf(tmp_path, 'masked', alpha)
    r = extract_panels(masked, out_dir=tmp_path / 'p_masked')
    panel = r['panels'][0]
    assert panel['smask'] and panel['smask_opaque'] is False
    assert panel['smask_kind'] == 'blend'
    assert panel['skip_reason'] == 'visibility_unresolved'
    assert panel['n_visible_placements'] == 0


def test_a_cut_out_soft_mask_shows_the_stream_s_own_pixels(tmp_path):
    """A 0/255 mask is a transparency cut-out: the opaque pixels are shown
    exactly and the rest not at all. MEASURED 2026-09-14 on `10.1038--nn.3070`:
    every one of the supplement's ten figure streams carried one (67-99.9%
    opaque) and all ten were withheld `masked or undecoded image` -- two of
    them holding the reuses PubPeer documents against the paper, and the
    whole supplement compared by nobody. Now the placement is read as
    unmasked and the HIDDEN pixels are blanked to white before hashing, so
    nothing a reader never saw can match."""
    alpha = np.full((160, 200), 255)
    alpha[:40, :40] = 0
    cut = _rgba_pdf(tmp_path, 'cutout', alpha)
    r = extract_panels(cut, out_dir=tmp_path / 'p_cutout')
    panel = r['panels'][0]
    assert panel['smask'] and panel['smask_opaque'] is False
    assert panel['smask_kind'] == 'cutout'
    assert abs(panel['smask_opaque_frac'] - 0.95) < 0.01
    assert panel['skip_reason'] is None
    assert panel['n_visible_placements'] == 1
    assert any('cut-out' in w and 'blanked' in w for w in panel['warnings'])
    with Image.open(panel['image_path']) as im:
        arr = np.asarray(im.convert('RGB'))
    assert (arr[:40, :40] == 255).all(), 'the hidden corner is blanked'
    assert (arr[40:, 40:] != 255).any(), 'the shown pixels are the stream\'s own'


def test_a_rectangle_is_a_rectangle_however_the_producer_spelled_it():
    """`moveto + 3 lineto` with no closepath, and `moveto + 4 lineto` back to
    the start, are the same clip as the closed form: clipping closes every
    subpath implicitly. MEASURED 2026-09-14 on Cell/Development/JCS PDFs:
    16 figure draws `unknown`, every panel withheld. A genuinely open
    triangle, a pentagon, or a diagonal stays refused."""
    def clip(points, close):
        body = ''.join(f'<{"moveto" if i == 0 else "lineto"} x="{x}" y="{y}"/>' for i, (x, y) in enumerate(points))
        return (f'<clip_path winding="nonzero" transform="1 0 0 1 0 0">{body}'
                + ('<closepath/>' if close else '') + '</clip_path>'
                '<fill_image alpha="1" transform="100 0 0 100 10 10" width="100" height="100"/><pop_clip/>')
    rect = [(10, 10), (110, 10), (110, 110), (10, 110)]
    for points, close in [(rect, True), (rect, False), (rect + [rect[0]], False), (rect + [rect[0]], True)]:
        assert trace_images(clip(points, close).encode(), [0, 0, 600, 800])[0]['visibility'] == 'visible', (points, close)
    for points in [rect[:3], rect + [(60, 200)], [(10, 10), (110, 20), (110, 110), (10, 110)], rect + [(11, 10)]]:
        assert trace_images(clip(points, False).encode(), [0, 0, 600, 800])[0]['visibility'] == 'unknown', points


def _clip_trace(body, transform='1 0 0 1 0 0', image='100 0 0 100 10 10'):
    return (f'<clip_path winding="nonzero" transform="{transform}">{body}</clip_path>'
            f'<fill_image alpha="1" transform="{image}" width="100" height="100"/>'
            '<pop_clip/>').encode()


def _path(points, close=True, trailing=''):
    body = ''.join(f'<{"moveto" if i == 0 else "lineto"} x="{x}" y="{y}"/>'
                   for i, (x, y) in enumerate(points))
    return body + ('<closepath/>' if close else '') + trailing


def test_re_h_then_a_bare_moveto_is_still_a_rectangle():
    """REVISION 5. Adobe/InDesign write `re h` and then a lone `m` back to the
    first corner -- the exact clip on 10.1001/jamaneurol.2025.1801 p.6
    (`moveto 539.058 415.696 ... closepath moveto 93.728 415.696`): 10 of its
    15 rasters (the other 5 are tiny) were `unknown`, 0 eligible; 8 eligible
    after. A subpath with no segment encloses nothing."""
    pts = [(539.058, 415.696), (93.728, 415.696), (93.728, 313.48103), (539.058, 313.48103)]
    body = _path(pts, trailing='<moveto x="93.728" y="415.696"/>')
    row = trace_images(_clip_trace(body, '1 0 0 -1 0 792',
                                   '445.356 0 -0 102.276 93.717 376.272'), [0, 0, 612, 792])[0]
    assert row['visibility'] == 'visible'
    assert [round(v, 3) for v in row['visible_bbox']] == [93.728, 376.304, 539.058, 478.519]
    # Two trailing movetos, and a leading one, are the same no-op.
    rect = [(10, 10), (110, 10), (110, 110), (10, 110)]
    for body in [_path(rect, trailing='<moveto x="10" y="10"/><moveto x="50" y="50"/>'),
                 '<moveto x="0" y="0"/>' + _path(rect)]:
        assert trace_images(_clip_trace(body), [0, 0, 600, 800])[0]['visibility'] == 'visible', body


def test_collinear_and_repeated_vertices_are_still_a_rectangle():
    rect = [(10, 10), (110, 10), (110, 110), (10, 110)]
    for points in [
            [(10, 10), (60, 10), (110, 10), (110, 110), (10, 110)],          # on an edge
            [(10, 10), (110, 10), (110, 60), (110, 110), (60, 110), (10, 110), (10, 60)],
            [(10, 10), (110, 10), (110, 10), (110, 110), (10, 110), (10, 10)],  # repeats
            [(60, 10), (110, 10), (110, 110), (10, 110), (10, 10)]]:          # start mid-edge
        for close in (True, False):
            assert trace_images(_clip_trace(_path(points, close)), [0, 0, 600, 800])[0]['visibility'] \
                == 'visible', (points, close)
    # Only a PROVEN axis-aligned rectangle is accepted: a spike that doubles
    # back, a second real subpath, a segment after closepath, a rotated
    # square and a zero-width box all stay unknown.
    for body in [
            _path([(10, 10), (150, 10), (110, 10), (110, 110), (10, 110)]),
            _path(rect) + _path([(300, 300), (400, 300), (400, 400)]),
            _path(rect) + '<lineto x="300" y="300"/>',
            _path([(60, 10), (110, 60), (60, 110), (10, 60)]),
            _path([(10, 10), (10, 10), (10, 110), (10, 110)]),
            _path(rect[:3] + [(10, 110.5)])]:
        assert trace_images(_clip_trace(body), [0, 0, 600, 800])[0]['visibility'] == 'unknown', body


def test_a_streamless_inventory_row_is_not_a_count_mismatch():
    """`get_image_info` lists a rasterised shading as a 30x30 image with
    xref 0; the trace device calls it `fill_shade`. MEASURED 2026-09-14 on
    10.1007/s12325-024-02850-9 p.1: the page raised and its figure was
    withheld. A leftover row with a real xref, or a draw no row explains,
    still raises."""
    from metascience_observatory_image_analysis.image_forensics.pdf_occurrences import align_inventory
    draw = {'bbox': [10, 10, 110, 110]}
    img = {'bbox': [10, 10, 110, 110], 'xref': 7}
    shade = {'bbox': [200, 200, 230, 230], 'xref': 0}
    pairs, leftover = align_inventory([shade, img], [draw])
    assert pairs == [(img, draw)] and leftover == [shade]
    import pytest
    with pytest.raises(ValueError, match='count mismatch'):
        align_inventory([img, {'bbox': [300, 300, 400, 400], 'xref': 9}], [draw])
    with pytest.raises(ValueError, match='geometry mismatch'):
        align_inventory([shade], [draw])
    with pytest.raises(ValueError, match='geometry mismatch'):
        align_inventory([img], [draw, {'bbox': [500, 500, 550, 550]}])


def test_nested_rectangles_and_unknown_mask_scope():
    trace = b'''<clip_image_mask transform="10 0 0 10 0 0" width="10" height="10"/>
    <fill_image alpha="1" transform="10 0 0 10 0 0" width="10" height="10"/>
    <pop_clip/>
    <fill_image alpha="1" transform="100 0 0 100 20 20" width="100" height="100"/>'''
    rows = trace_images(trace, [0, 0, 600, 800])
    assert [row['visibility'] for row in rows] == ['unknown', 'visible']


def test_document_alias_rejects_extra_page_and_changed_mask(tmp_path):
    path = _pdf(tmp_path)
    baseline = document_signature(path)
    with fitz.open(path) as doc:
        doc.new_page()
        extra = tmp_path/'extra.pdf'
        doc.save(extra)
    assert not equivalent(baseline, document_signature(extra))[0]
    from copy import deepcopy
    changed = deepcopy(baseline)
    changed['sha256'] = 'different'
    changed['pages'][0]['masks'] = {'changed': 'mask'}
    assert not equivalent(baseline, changed)[0]


def test_nature_package_heading_is_narrowly_scoped(tmp_path):
    from copy import deepcopy
    path = _pdf(tmp_path)
    with fitz.open(path) as doc:
        doc[0].insert_text((30, 50), 'Supplementary Fig. 1')
        second = doc.new_page()
        second.insert_image(fitz.Rect(60, 120, 220, 280), filename=str(_image(tmp_path)))
        second.insert_text((60, 110), 'Condition A')
        original = tmp_path/'package.pdf'
        doc.save(original)
    baseline = document_signature(original)
    wrapped = deepcopy(baseline)
    wrapped['sha256'] = 'publisher-wrapper'
    page = wrapped['pages'][0]
    page['lines'] = [row for row in page['lines'] if row[0] != 'Supplementary Fig. 1']
    page['packaging'] = ['SUPPLEMENTARY INFORMATION', 'doi:10.1038/example', 'WWW.NATURE.COM/NATURE | 1']
    assert equivalent(baseline, wrapped)[0]
    # A different figure label or an actual condition change is scientific content.
    changed = deepcopy(baseline)
    changed['pages'][0]['lines'] = [(('Supplementary Fig. 2' if t == 'Supplementary Fig. 1' else t), box)
                                   for t, box in changed['pages'][0]['lines']]
    assert not equivalent(changed, wrapped)[0]
    changed = deepcopy(wrapped)
    changed['pages'][1]['lines'][0] = ('Condition B', changed['pages'][1]['lines'][0][1])
    assert not equivalent(baseline, changed)[0]


def test_detector_keeps_crop_parent_in_review_index(tmp_path):
    import json
    from metascience_observatory_image_analysis.image_forensics.image_analysis import analyze_paper_images
    source = fitz.open(_pdf(tmp_path))
    doc = fitz.open()
    doc.new_page().show_pdf_page(fitz.Rect(0, 0, 140, 300), source, 0,
                                 clip=fitz.Rect(0, 0, 140, 300))
    path = tmp_path/'partial.pdf'
    doc.save(path)
    out = tmp_path/'analysis'
    result = analyze_paper_images(str(path), out_dir=str(out))
    assert result['success']
    index = json.loads((out/'panel_index.json').read_text())
    by_id = {p['panel_id']: p for p in index['panels']}
    crop = next(p for p in index['panels'] if p.get('parent_panel_id'))
    parent = by_id[crop['parent_panel_id']]
    assert parent['skip_reason'] == 'visible_crops_only'
    assert Path(parent['image_path']).exists()
    from metascience_observatory_image_analysis.image_forensics.pdf_occurrences import REVISION
    assert crop['occurrence_revision'] == REVISION


def test_numeric_scientific_text_is_exact_not_a_geometry_tolerance(tmp_path):
    a = _pdf(tmp_path, name='a.pdf', label='0.01')
    b = _pdf(tmp_path, name='b.pdf', label='0.02')
    assert not equivalent(document_signature(a), document_signature(b))[0]


def test_a_stencil_mask_drawn_as_artwork_is_inventoried_like_an_image():
    """A 1-bit `/ImageMask` painted in the fill colour reaches the trace
    device as `fill_image_mask`, not `fill_image`. Revision 1 never read
    it, so the page had more inventory rows than draws and `page_inventory`
    raised "count mismatch" -- withholding EVERY stream on the page.
    MEASURED 2026-09-14 on 10.1074/jbc.m001151200 (JBC 2000, line-art
    figures as 4155x1819 / 4281x2000 CCITT stencils): 3 of its 4 JPEG
    micrographs were `visibility_unresolved` for this alone."""
    from metascience_observatory_image_analysis.image_forensics.pdf_occurrences import REVISION
    assert REVISION >= 2
    trace = b'''<fill_image_mask transform="300 0 -0 300 50 442" colorspace="DeviceRGB" color="0 0 1" ri="1" bp="1" op="0" opm="0" width="700" height="700"/>
<fill_image alpha="1" transform="100 0 0 100 10 10" width="100" height="100"/>'''
    rows = trace_images(trace, [0, 0, 612, 792])
    assert [row['visibility'] for row in rows] == ['visible', 'visible']
    assert [round(v) for v in rows[0]['bbox']] == [50, 442, 350, 742]


def test_a_stencil_page_resolves_end_to_end(tmp_path):
    """The same mask through a real PDF: `page_inventory` pairs the
    `get_image_info` row with the mask draw, and a JPEG sharing the page is
    no longer withheld beside it."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    bits = np.ones((700, 700), dtype=np.uint8)
    bits[100:600, 100:600] = 0
    mx = doc.get_new_xref()
    doc.update_object(mx, "<</Type/XObject/Subtype/Image/Width 700/Height 700"
                          "/ImageMask true/BitsPerComponent 1>>")
    doc.update_stream(mx, np.packbits(bits, axis=1).tobytes())
    rng = np.random.default_rng(5)
    tex = np.kron(rng.integers(0, 256, (16, 16), dtype=np.uint8), np.ones((8, 8), dtype=np.uint8))
    jpg = fitz.Pixmap(fitz.csGRAY, 128, 128, tex.tobytes(), 0).tobytes("jpg")
    page.insert_image(fitz.Rect(400, 50, 550, 200), stream=jpg)
    jx = page.get_images(full=True)[0][0]
    doc.xref_set_key(page.xref, "Resources", f"<</XObject <</ImM {mx} 0 R /Im1 {jx} 0 R>> >>")
    c = doc.get_new_xref()
    doc.update_object(c, "<<>>")
    doc.update_stream(c, b"q 0 0 1 rg 300 0 0 300 50 50 cm /ImM Do Q "
                         b"q 150 0 0 150 400 592 cm /Im1 Do Q")
    doc.xref_set_key(page.xref, "Contents", f"{c} 0 R")
    doc.save(tmp_path / "stencil.pdf")
    doc.close()
    with fitz.open(tmp_path / "stencil.pdf") as chk:
        inv = page_inventory(chk[0])
    assert inv['success'] is True, inv.get('error')
    assert sum(len(v) for v in inv['by_digest'].values()) == 2
    res = extract_panels(tmp_path / "stencil.pdf", out_dir=tmp_path / "panels")
    by_xref = {p['xref']: p for p in res['panels']}
    assert by_xref[jx]['skip_reason'] is None, "the JPEG beside a stencil is no longer withheld"
    assert by_xref[mx]['skip_reason'] == 'stencil', "the mask itself stays a stencil by default"


# ---------------------------------------------------------------------------
# Occlusion (REVISION 4): a draw covered by a LATER opaque image is hidden
# where it is covered. The defining case: 10.1038/s41423-019-0260-y p.11, a
# corrected Figure 8 pasted over the original at a 1.5 pt offset, both
# compared, every panel matched to its own twin.
# ---------------------------------------------------------------------------

from metascience_observatory_image_analysis.image_forensics.pdf_occurrences import _remainder, apply_occlusion


def _jpeg(tmp_path, seed, name):
    p = tmp_path / name
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (160, 160, 3), dtype=np.uint8)).save(p, 'JPEG')
    return p


def _stacked(tmp_path, top_rect, *, top_alpha=False, name='stacked.pdf'):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(fitz.Rect(60, 120, 220, 280), filename=str(_jpeg(tmp_path, 1, 'under.jpg')))
    if top_alpha:
        rgba = np.dstack([np.random.default_rng(2).integers(0, 256, (160, 160, 3), dtype=np.uint8),
                          np.full((160, 160), 128, np.uint8)])
        png = tmp_path / 'over.png'
        Image.fromarray(rgba, 'RGBA').save(png)
        page.insert_image(top_rect, filename=str(png))
    else:
        page.insert_image(top_rect, filename=str(_jpeg(tmp_path, 2, 'over.jpg')))
    path = tmp_path / name
    doc.save(path)
    doc.close()
    return path


def _states(path):
    with fitz.open(path) as d:
        inv = page_inventory(d[0])
    assert inv['success'], inv
    rows = [r for rs in inv['by_digest'].values() for r in rs]
    return sorted(rows, key=lambda r: r['paint_index'])


def test_an_image_pasted_over_another_hides_it(tmp_path):
    under, over = _states(_stacked(tmp_path, fitz.Rect(58.5, 119, 221.5, 282)))
    assert under['visibility'] == 'hidden' and under['visible_bbox'] is None
    assert under['occluded_by'] == [over['xref']]
    assert over['visibility'] == 'visible' and 'occluded_by' not in over


def test_a_transparent_cover_hides_nothing(tmp_path):
    """Opacity unproven (a soft-masked PNG on top) means not an occluder."""
    under, _over = _states(_stacked(tmp_path, fitz.Rect(58, 118, 222, 282), top_alpha=True))
    assert under['visibility'] == 'visible' and 'occluded_by' not in under


def test_a_partial_cover_leaves_the_uncovered_rectangle(tmp_path):
    under, _over = _states(_stacked(tmp_path, fitz.Rect(140, 100, 240, 300)))
    assert under['visibility'] == 'partial'
    # the cover's 0.05 pt slack is taken from the visible side: conservative
    assert np.allclose(under['visible_bbox'], [60.0, 120.0, 140.0, 280.0], atol=0.06)


def test_the_covered_original_is_withheld_and_named(tmp_path):
    r = extract_panels(_stacked(tmp_path, fitz.Rect(58.5, 119, 221.5, 282)), out_dir=tmp_path / 'panels')
    covered = [p for p in r['panels'] if p['skip_reason'] == 'never_displayed']
    assert len(covered) == 1
    assert any('painted over by a later opaque image' in w for w in covered[0]['warnings'])


def test_remainder_shapes():
    assert _remainder([0, 0, 10, 10], [[0, 0, 10, 10]]) == ('none', None)
    assert _remainder([0, 0, 10, 10], [[4, 0, 10, 10]]) == ('rect', [0, 0, 4 - .05, 10])
    assert _remainder([0, 0, 10, 10], [[5, 0, 10, 5]])[0] == 'complex'   # an L is not a rectangle
    assert _remainder([0, 0, 10, 10], []) == ('rect', [0, 0, 10, 10])


def test_only_later_opaque_occluders_count():
    base = {'visibility': 'visible', 'can_occlude': True, 'transform': [1, 0, 0, 1, 0, 0]}
    under = {**base, 'xref': 1, 'bbox': [0, 0, 10, 10], 'visible_bbox': [0, 0, 10, 10]}
    over = {**base, 'xref': 2, 'bbox': [0, 0, 10, 10], 'visible_bbox': [0, 0, 10, 10],
            'transform': [2, 0, 0, 2, 0, 0]}
    # painted BEFORE: covers nothing
    d = apply_occlusion([dict(over), dict(under)], lambda x: True)
    assert d[1]['visibility'] == 'visible'
    # stream not opaque: covers nothing
    d = apply_occlusion([dict(under), dict(over)], lambda x: False)
    assert d[0]['visibility'] == 'visible'
    # a draw that cannot occlude (alpha, masks, rotation): covers nothing
    d = apply_occlusion([dict(under), {**over, 'can_occlude': False}], lambda x: True)
    assert d[0]['visibility'] == 'visible'
    # the same stream at the same transform is one appearance, not a cover
    d = apply_occlusion([dict(under), dict(under)], lambda x: True)
    assert d[0]['visibility'] == 'visible'
    d = apply_occlusion([dict(under), dict(over)], lambda x: True)
    assert d[0]['visibility'] == 'hidden' and d[0]['occluded_by'] == [2]


def test_an_unreadable_cover_hides_nothing_and_says_so(tmp_path, monkeypatch):
    """Opacity that cannot be READ is unproven: the cover hides nothing, and
    the inventory names the stream so the unapplied occlusion is visible."""
    import metascience_observatory_image_analysis.image_forensics.pdf_occurrences as PO
    def boom(doc, xref):
        raise RuntimeError('broken stream dictionary')
    monkeypatch.setattr(PO, '_stream_opaque', boom)
    path = _stacked(tmp_path, fitz.Rect(58.5, 119, 221.5, 282))
    with fitz.open(path) as d:
        inv = PO.page_inventory(d[0])
    assert inv['success'] and inv['opacity_unread']
    rows = [r for rs in inv['by_digest'].values() for r in rs]
    assert all(r['visibility'] == 'visible' for r in rows)
    r = extract_panels(path, out_dir=tmp_path / 'panels')
    assert any('occlusion not applied' in w for p in r['panels'] for w in p['warnings'])


def test_a_control_character_in_an_attribute_does_not_sink_the_page():
    """MEASURED 2026-10-01 on 10.1038/ncb2090: MuPDF traced an ActualText of
    U+0008 as `<metatext type="actualtext" txt="\\x08">`; ElementTree raised
    "not well-formed", and every stream on its five supplementary figure
    pages was withheld visibility_unresolved."""
    trace = ('<metatext type="actualtext" txt="\x08">'
             '<fill_image alpha="1" transform="100 0 0 100 10 10" width="100" height="100"/>'
             '</metatext>').encode()
    rows = trace_images(trace, [0, 0, 600, 800])
    assert [r['visibility'] for r in rows] == ['visible']
