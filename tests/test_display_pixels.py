import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from metascience_observatory_image_analysis.image_forensics.display_pixels import source_color
from metascience_observatory_image_analysis.image_forensics.panels import _luma_gray


def fixture(tmp_path):
    pixels = np.random.default_rng(12).integers(0, 255, (24, 32, 3), dtype=np.uint8)
    gray, color = tmp_path/'analysis.png', tmp_path/'color.png'
    Image.fromarray(_luma_gray(pixels)).save(gray)
    Image.fromarray(pixels).save(color)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'panels': [{'pixel_sha256': digest(gray),
        'color': {'file': color.name, 'sha256': digest(color)}}]}))
    return gray, color, manifest, digest(gray), pixels


def test_verified_source_pixels_preserve_color_and_coordinates(tmp_path):
    gray, color, manifest, sha, pixels = fixture(tmp_path)
    found, color_sha = source_color(gray, sha, manifest)
    assert found == color and color_sha == hashlib.sha256(color.read_bytes()).hexdigest()
    assert np.array_equal(np.array(Image.open(found)), pixels)


@pytest.mark.parametrize('damage', ['color', 'gray', 'dimensions', 'luminance', 'missing', 'ambiguous', 'escape'])
def test_display_refuses_unproven_substitution(tmp_path, damage):
    gray, color, manifest, sha, pixels = fixture(tmp_path)
    data = json.loads(manifest.read_text())
    if damage in ('color', 'gray'):
        (color if damage == 'color' else gray).write_bytes(b'changed')
    elif damage in ('dimensions', 'luminance'):
        Image.fromarray(pixels[:12] if damage == 'dimensions' else 255-pixels).save(color)
        data['panels'][0]['color']['sha256'] = hashlib.sha256(color.read_bytes()).hexdigest()
    elif damage == 'missing':
        data['panels'] = []
    elif damage == 'ambiguous':
        data['panels'].append({'pixel_sha256': sha, 'color': {'file': 'other.png', 'sha256': 'a'*64}})
    else:
        data['panels'][0]['color']['file'] = '../other.png'
    manifest.write_text(json.dumps(data))
    with pytest.raises((ValueError, OSError)):
        source_color(gray, sha, manifest)


def test_clone_overlay_retains_source_color(tmp_path):
    from metascience_observatory_image_analysis.image_forensics.review_media import _write_clone_overlay
    _, color, _, _, pixels = fixture(tmp_path)
    out = _write_clone_overlay(color, [], tmp_path/'overlay.png')
    assert np.array_equal(np.array(Image.open(out)), pixels)
