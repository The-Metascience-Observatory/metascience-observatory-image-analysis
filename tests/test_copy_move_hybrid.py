"""Independent planted-region localization, including non-dihedral transforms."""
import cv2
import numpy as np
import pytest

from metascience_observatory_image_analysis.image_forensics.copy_move_hybrid import detect_copy_move_hybrid


def planted(seed=0, angle=0, scale=1, flip=False, crop=False):
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(130, 28, (360, 560)), 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    # Rounded biological-looking structures over an independently textured field.
    for _ in range(130):
        x, y = rng.integers([0, 0], [560, 360])
        cv2.circle(img, (int(x), int(y)), int(rng.integers(2, 8)), int(rng.integers(30, 220)), -1)
    box = [45, 95, 165, 215]
    if crop:
        box = [65, 115, 145, 195]
    mask = np.zeros_like(img)
    mask[box[1]:box[3], box[0]:box[2]] = 1
    center = ((box[0]+box[2])/2, (box[1]+box[3])/2)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    matrix[:, 2] += np.array([355, 180]) - np.array(center)
    if flip:
        reflection = np.array([[-1., 0., 2*center[0]], [0., 1., 0.], [0., 0., 1.]])
        matrix = (np.vstack([matrix, [0, 0, 1]]) @ reflection)[:2]
    target = cv2.warpAffine(mask, matrix, (560, 360), flags=cv2.INTER_NEAREST)
    pasted = cv2.warpAffine(img, matrix, (560, 360))
    img[target > 0] = pasted[target > 0]
    return img, mask, target


def polygon_mask(region, shape):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(region['polygon']).astype(np.int32)], 1)
    return mask.astype(bool)


def localized(result, a, b, threshold=0.5):
    def iou(x, y):
        return (x & y).sum() / max(1, (x | y).sum())
    for hit in result['hits']:
        x, y = [polygon_mask(r, a.shape) for r in hit['regions']]
        if max(min(iou(x, a > 0), iou(y, b > 0)), min(iou(y, a > 0), iou(x, b > 0))) >= threshold:
            return True
    return False


@pytest.mark.parametrize('angle,scale,flip,crop', [
    (0, 1, False, False), (37, 1, False, False), (90, 1, False, False),
    (173, 1, False, False), (0, 1, True, False), (0, 0.5, False, False),
    (0, 1.5, False, False), (37, 0.7, True, True),
])
def test_both_regions_localize(angle, scale, flip, crop):
    outcomes = []
    for seed in range(10):
        image, a, b = planted(seed=seed, angle=angle, scale=scale, flip=flip, crop=crop)
        result = detect_copy_move_hybrid(image, dense=False)
        outcomes.append(localized(result, a, b))
    assert sum(outcomes) >= 9, outcomes


def test_blank_is_not_a_clone():
    result = detect_copy_move_hybrid(np.full((64, 100), 127, np.uint8))
    assert result['searched'] and not result['found']


def test_input_failure_is_not_a_negative():
    result = detect_copy_move_hybrid(None)
    assert not result['searched'] and result['reason']


@pytest.mark.parametrize('invalid', [
    np.array([[np.nan, 0., 1.], [0., 1., 0.]]),
    np.array([[1., np.inf, 1.], [0., 1., 0.]]),
    np.zeros((2, 2)),
    np.zeros((2, 3)),
])
def test_invalid_transform_does_not_abort_other_supported_regions(monkeypatch, invalid):
    from metascience_observatory_image_analysis.image_forensics import copy_move_hybrid as module
    image, a, b = planted()
    valid = np.array([[1., 0., 250.], [0., 1., 25.]])
    points = np.array([[355., 180.]])
    def proposals(*_):
        yield invalid, points, 12
        yield valid, points, 12
    monkeypatch.setattr(module, '_keypoint_models', proposals)
    result = module.detect_copy_move_hybrid(image, dense=False)
    assert result['complete'] and localized(result, a, b)
    assert result['coverage']['invalid_geometry_proposals'] == 1


@pytest.mark.parametrize('scale', [.25, 4.])
def test_extreme_scale_localization_with_seventy_pixel_detail(scale):
    outcomes = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        height, width = 600, 1100
        image = np.clip(rng.normal(130, 28, (height, width)), 0, 255).astype('uint8')
        image = cv2.GaussianBlur(image, (0, 0), .7)
        for _ in range(600):
            x, y = rng.integers([0, 0], [width, height])
            cv2.circle(image, (int(x), int(y)), int(rng.integers(3, 18)),
                       int(rng.integers(30, 220)), -1)
        side = 280 if scale < 1 else 70
        a = np.zeros_like(image)
        a[100:100+side, 60:60+side] = 1
        center = (60+side/2, 100+side/2)
        transform = cv2.getRotationMatrix2D(center, 0, scale)
        transform[:, 2] += np.array([800, 300]) - center
        b = cv2.warpAffine(a, transform, (width, height), flags=cv2.INTER_NEAREST)
        pasted = cv2.warpAffine(image, transform, (width, height))
        image[b > 0] = pasted[b > 0]
        outcomes.append(localized(detect_copy_move_hybrid(image, dense=False), a, b))
    assert sum(outcomes) >= 9, outcomes


def test_jpeg_degraded_rotated_copies():
    outcomes = []
    for seed in range(10):
        image, a, b = planted(seed=seed, angle=37)
        ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        assert ok
        image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
        outcomes.append(localized(detect_copy_move_hybrid(image, dense=False), a, b))
    assert sum(outcomes) >= 9, outcomes


def test_three_regions_return_multiple_independent_pairs():
    image, a, b = planted()
    image[0:120, 190:310] = image[95:215, 45:165]
    c = np.zeros_like(a)
    c[0:120, 190:310] = 1
    result = detect_copy_move_hybrid(image, dense=False)
    assert localized(result, a, b)
    assert localized(result, a, c)
    assert len(result['hits']) >= 2


def test_failed_dense_engine_preserves_keypoint_hits_and_names_partial_coverage(monkeypatch):
    from metascience_observatory_image_analysis.image_forensics import copy_move_hybrid as module
    def broken(*args):
        raise RuntimeError('dense resource failure')
    monkeypatch.setattr(module, '_dense_models', broken)
    for name in ('_dense_field_models', '_dense_scaled_field_models', '_template_models'):
        monkeypatch.setattr(module, name, lambda *_: iter(()))
    image, a, b = planted()
    result = detect_copy_move_hybrid(image)
    assert result['found'] and localized(result, a, b)
    assert not result['complete']
    assert any('resource failure' in row.get('error', '') for row in result['coverage']['engines'])


@pytest.mark.parametrize('failure', [KeyboardInterrupt, RuntimeError])
def test_engine_boundary_resume_preserves_all_results_and_rng(monkeypatch, tmp_path, failure):
    from metascience_observatory_image_analysis.image_forensics import copy_move_hybrid as module
    from metascience_observatory_image_analysis.image_forensics.search_checkpoint import SearchCheckpoint, array_hash
    image, _, _ = planted()
    names = ['_keypoint_models', '_dense_field_models', '_dense_models',
             '_dense_scaled_field_models', '_template_models']
    calls, random_values = [], []
    crash = [False]
    def engine(name):
        def generate(*_):
            calls.append(name)
            value = np.zeros(4, np.float64)
            cv2.randu(value, 0., 1.)
            random_values.append((name, value.tolist()))
            if name == '_dense_field_models' and crash[0]:
                crash[0] = False
                raise failure('interrupted panel search')
            yield np.array([[1., 0., 250.], [0., 1., 25.]]), np.array([[355., 180.]]), 12
        return generate
    for name in names:
        monkeypatch.setattr(module, name, engine(name))
    expected = module.detect_copy_move_hybrid(image)
    expected_random = dict(random_values)
    calls.clear(); random_values.clear(); crash[0] = True
    cache = SearchCheckpoint('stages', tmp_path)
    if failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            module.detect_copy_move_hybrid(image, checkpoint=cache)
    else:
        partial = module.detect_copy_move_hybrid(image, checkpoint=cache)
        assert partial['found'] and not partial['complete']
    identity = {'pixels': array_hash(image), 'dense': True, 'proposal_profile': 'all'}
    assert [r['engine'] for r in cache.load_progress(identity)['engines']] == ['keypoints']
    cache.close()
    calls.clear(); random_values.clear()
    cache = SearchCheckpoint('stages', tmp_path)
    result = cache.evaluate(identity, lambda: module.detect_copy_move_hybrid(image, checkpoint=cache))
    assert result == expected
    assert calls == names[1:]
    assert dict(random_values) == {name: expected_random[name] for name in names[1:]}
    assert cache.load_progress(identity) is None
    cache.close()


def test_contained_region_is_not_lost_to_a_broad_extent():
    from metascience_observatory_image_analysis.image_forensics.copy_move_hybrid import _same_discovery
    matrix = np.array([[1., 0., 200.], [0., 1., 0.]])
    broad = {'affine': matrix.tolist(), 'regions': [
        {'bbox': [0, 0, 100, 100]}, {'bbox': [200, 0, 300, 100]}]}
    precise = [{'bbox': [25, 25, 75, 75]}, {'bbox': [225, 25, 275, 75]}]
    assert not _same_discovery(matrix, precise, broad)
    assert _same_discovery(matrix, broad['regions'], broad)


def test_vectorized_dedup_preserves_the_exact_bidirectional_rule():
    from metascience_observatory_image_analysis.image_forensics.copy_move_hybrid import _Discoveries, _same_discovery
    rng = np.random.default_rng(32)
    index = _Discoveries()
    for _ in range(80):
        x, y = rng.uniform(0, 300, 2)
        w, h = rng.uniform(10, 100, 2)
        index.append({'affine': [[1., 0., 200.], [0., 1., 0.]], 'regions': [
            {'bbox': [x,y,x+w,y+h]}, {'bbox': [x+200,y,x+200+w,y+h]}]})
    for hit in index.hits:
        for reverse in (False, True):
            regions = hit['regions'][::-1] if reverse else hit['regions']
            matrix = np.array([[1., 0., -200. if reverse else 200.], [0., 1., 0.]])
            expected = next((old for old in index.hits if _same_discovery(matrix, regions, old)), None)
            assert index.equivalent(matrix, regions) is expected


def test_duplicate_lookup_keeps_boundary_overlaps_and_first_representative():
    from metascience_observatory_image_analysis.image_forensics.copy_move_hybrid import _Discoveries, _same_discovery
    rng = np.random.default_rng(804)
    index = _Discoveries()
    for _ in range(150):
        x, y = rng.uniform(-100, 1000, 2)
        w, h = 2 ** rng.uniform(1, 10, 2)
        index.append({'affine': [[1., 0., 1200.], [0., 1., 0.]], 'regions': [
            {'bbox': [x, y, x+w, y+h]}, {'bbox': [x+1200, y, x+1200+w, y+h]}]})
    # A contained rectangle at the IoU boundary has the largest possible
    # center displacement. Also query new boxes, not just stored entries.
    for hit in index.hits:
        for ratio in (.6999, .7001, 1., 1/.7001):
            boxes = []
            for region in hit['regions']:
                x, y, x1, y1 = region['bbox']
                boxes.append({'bbox': [x, y, x+(x1-x)*ratio, y1]})
            for reverse in (False, True):
                regions = boxes[::-1] if reverse else boxes
                matrix = np.array([[1., 0., -1200. if reverse else 1200.], [0., 1., 0.]])
                expected = next((old for old in index.hits if _same_discovery(matrix, regions, old)), None)
                assert index.equivalent(matrix, regions) is expected


def test_region_geometry_preserves_disconnected_masks_and_edge_pixels():
    from metascience_observatory_image_analysis.image_forensics.copy_move_hybrid import _region
    mask = np.zeros((300, 560), bool)
    mask[0, 0] = mask[-1, -1] = True
    mask[50:70, 80:90] = True
    result = _region(mask, 'B', cv2)
    assert result['role'] == 'B'
    assert result['bbox'] == [0, 0, 560, 300]
    assert result['area_px'] == 202
    assert [0., 0.] in result['polygon']
    assert [559., 299.] in result['polygon']


def _few_keypoints_outside_text():
    """A textured panel whose eligibility leaves only a flat corner: fewer
    than six SIFT features survive the text mask, deterministically."""
    image, _, _ = planted()
    image[:60, :60] = 127
    valid = np.zeros(image.shape, bool)
    valid[:60, :60] = True
    return image, valid


def test_too_few_keypoints_outside_text_is_a_named_no_search_not_a_failure(monkeypatch):
    """2026-10-01: this raised inside the keypoint engine, the stage was
    recorded failed, nothing was checkpointed and the result (complete:
    False) was never cached -- so every rerun recomputed every dense engine
    and failed the same way. Rerunning cannot add features."""
    from metascience_observatory_image_analysis.image_forensics import copy_move_hybrid as module
    ran = []
    def other(*_, **__):
        ran.append(True)
        return iter(())
    for name in ('_dense_field_models', '_dense_models', '_dense_scaled_field_models', '_template_models'):
        monkeypatch.setattr(module, name, other)
    image, valid = _few_keypoints_outside_text()
    result = module.detect_copy_move_hybrid(image, valid=valid)
    keypoints = result['coverage']['engines'][0]
    assert keypoints['engine'] == 'keypoints' and keypoints['completed'] is True
    assert keypoints['not_searched']['reason'] == 'insufficient_nontext_keypoints'
    assert 'error' not in keypoints
    assert len(ran) == 4 and result['complete'] is True and result['searched'] is True
    assert any('keypoints engine' in note for note in result['coverage']['limitations'])
    only = module.detect_copy_move_hybrid(image, valid=valid, dense=False)
    assert only['complete'] is True and only['searched'] is False and 'not searched' in only['reason']


def test_too_few_keypoints_result_is_cached_and_reused(monkeypatch, tmp_path):
    from metascience_observatory_image_analysis.image_forensics import copy_move_hybrid as module
    from metascience_observatory_image_analysis.image_forensics.search_checkpoint import SearchCheckpoint
    calls = []
    def other(*_, **__):
        calls.append(True)
        return iter(())
    for name in ('_dense_field_models', '_dense_models', '_dense_scaled_field_models', '_template_models'):
        monkeypatch.setattr(module, name, other)
    image, valid = _few_keypoints_outside_text()
    for _ in range(2):
        cache = SearchCheckpoint('few-keys', tmp_path)
        cache.evaluate({'pixels': 'x'}, lambda: module.detect_copy_move_hybrid(image, valid=valid, checkpoint=cache),
                       reusable=lambda value: value.get('complete', False))
        cache.close()
    assert len(calls) == 4, 'the second run must reuse the cached search'


def test_dense_neighbours_exclude_the_query_by_index_not_position(monkeypatch):
    """With bit-identical descriptors cKDTree returns either twin first (50%
    on random duplicates), so dropping column 0 lost half the partners. Real
    FFT fields measured no bit-exact twins on four images (2026-10-01), but
    the rule must not depend on that."""
    from metascience_observatory_image_analysis.image_forensics import copy_move_hybrid as module
    from metascience_observatory_image_analysis.image_forensics import copy_move_dense as dense
    real = dense._feature_field
    def duplicated(hi, bank):
        field, margin = real(hi, bank)
        if field.shape[1] >= 200:
            field[:, 100:200] = field[:, :100]       # bit-identical twins at +100 px
        return field, margin
    monkeypatch.setattr(dense, '_feature_field', duplicated)
    captured = []
    def spy(src, dst, cv2_, mirrored=False, width=0):
        if not mirrored and not captured:
            captured.append((np.asarray(src), np.asarray(dst)))
        return iter(())
    monkeypatch.setattr(module, '_models', spy)
    rng = np.random.default_rng(3)
    image = cv2.GaussianBlur(np.clip(rng.normal(130, 28, (160, 240)), 0, 255).astype(np.uint8), (0, 0), .7)
    list(module._dense_models(image, cv2))
    src, dst = captured[0]
    _, margin = real(image.astype(np.float32), dense._zernike_bank())
    lattice = {(x, y) for y in range(margin, 160 - margin, 4) for x in range(margin, 240 - margin, 4)
               if x < 100 and x + 100 < 240 - margin}
    partnered = {(int(s[0]), int(s[1])) for s, d in zip(src, dst) if np.allclose(d - s, [100, 0])}
    # The position rule kept 440 of these 888 (2026-10-01).
    assert len(partnered & lattice) >= .95 * len(lattice), (len(partnered & lattice), len(lattice))


def test_transforms_of_one_region_pair_are_one_candidate_led_by_the_plain_copy():
    """BioFors 471/020001 (2026-10-01): 17 hypotheses in one region-pair
    cluster, four mirrored readings of a near-symmetric band outranking the
    plain copy. One candidate per region pair; alternates retained."""
    from metascience_observatory_image_analysis.image_forensics.copy_move_hybrid import _collapse_region_pairs
    def hit(a, b, flip=False, rotation=0., scale=1., ncc=.9):
        return {'regions': [{'bbox': a}, {'bbox': b}], 'affine': [[1, 0, 0], [0, 1, 0]],
                'scale': scale, 'rotation_deg': rotation, 'flip': flip, 'engines': ['x'],
                'n_inliers': 10, 'mean_ncc': ncc, 'area_px': 100, 'review_annotations': []}
    hits = [hit([0, 0, 50, 50], [100, 0, 150, 50], flip=True, ncc=.99),
            hit([2, 0, 52, 50], [101, 1, 151, 51], scale=.97),
            hit([0, 0, 50, 50], [100, 0, 150, 50]),
            hit([101, 1, 150, 50], [1, 0, 50, 50], rotation=180.),   # swapped A/B
            hit([300, 300, 340, 340], [400, 300, 440, 340], flip=True)]
    out, n = _collapse_region_pairs(hits)
    assert n == 5 and len(out) == 2
    lead = out[0]
    assert not lead['flip'] and lead['scale'] == 1. and lead['rotation_deg'] == 0.
    assert len(lead['alternate_hypotheses']) == 3
    assert {h['flip'] for h in lead['alternate_hypotheses']} == {True, False}
    assert any(a['reason'] == 'alternate_transforms' for a in lead['review_annotations'])
    assert out[1]['flip'] and out[1]['alternate_hypotheses'] == []
