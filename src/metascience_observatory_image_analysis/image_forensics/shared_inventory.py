"""The measured pixel inventory shared by within- and cross-paper detection."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCHEMA_VERSION = 2


def source_files(paper_dir: Path) -> set[Path]:
    """Source bytes used for pixels or identity; never derived panel outputs."""
    from .panels import _supplement_files
    paths = set(_supplement_files(paper_dir))
    for pattern in ("*.pdf", "*.xml", "*.html", "*.htm", "*.provenance.json",
                    "*_figures.json", "*_images.json", "metadata.json"):
        paths.update(paper_dir.glob(pattern))
    for directory in paper_dir.iterdir():
        if directory.is_dir() and directory.name.endswith(("_figures", "_images")):
            paths.update(path for path in directory.iterdir() if path.is_file())
    return {path for path in paths if path.is_file()}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_inventory(out_root: Path, paper_id: str, panels: list, *, exclusions: list,
                    caveats: list, parameters: dict) -> dict:
    """Materialize every supplied panel, including previously unfired crops.

    Pixel hashes identify decoded analysis media, NEVER original PDF streams.
    Separate identities/placements survive byte-identical image renditions.
    """
    import cv2
    from .retain import detector_fingerprint
    target = out_root / 'inventory'
    target.mkdir(parents=True, exist_ok=True)
    rows, gaps, seen = [], [], set()
    for panel in panels:
        if panel.uid in seen:
            continue
        seen.add(panel.uid)
        pixels = panel.gray()
        if pixels is None:
            gaps.append({'uid': panel.uid, 'reason': panel.gray_reason or 'pixels_unavailable'})
            continue
        ok, encoded = cv2.imencode('.png', pixels)
        if not ok:
            gaps.append({'uid': panel.uid, 'reason': 'png_encoding_failed'})
            continue
        content = encoded.tobytes()
        digest = hashlib.sha256(content).hexdigest()
        image = target / f'{digest}.png'
        if not image.exists() or sha256(image) != digest:
            image.write_bytes(content)
        color_reference = None
        color = panel.color() if callable(getattr(panel, 'color', None)) else None
        if color is not None:
            ok, data = cv2.imencode('.png', color)
            if not ok: raise ValueError('Inventory color encoding failed')
            color_bytes = data.tobytes()
            color_sha = hashlib.sha256(color_bytes).hexdigest()
            color_file = target/(color_sha+'.color.png')
            if not color_file.exists(): color_file.write_bytes(color_bytes)
            color_reference = dict(file=color_file.name, sha256=color_sha)
        from .prepared_images import load_record
        from .text_regions import TextRegionStore
        localization = load_record(panel)
        text_reference = TextRegionStore.retain(localization, target) if localization else None
        rows.append({'color': color_reference, 'text_regions': text_reference, 'uid': panel.uid, 'doc': panel.doc, 'panel': panel.p,
                     'file': image.name, 'pixel_sha256': digest,
                     'width': pixels.shape[1], 'height': pixels.shape[0]})
    identity_sources = {path.relative_to(out_root.parent).as_posix(): sha256(path)
                        for path in sorted(source_files(out_root.parent) | {out_root / 'panel_index.json'})
                        if path.is_file()}
    result = {'identity_sources': identity_sources, 'schema_version': SCHEMA_VERSION, 'paper_id': paper_id,
              'detector_fingerprint': detector_fingerprint(), 'parameters': parameters,
              'panels': rows, 'gaps': gaps, 'exclusions': exclusions,
              'caveats': list(caveats)}
    temporary = target / 'manifest.json.tmp'
    temporary.write_text(json.dumps(result, indent=2), encoding='utf-8')
    temporary.replace(target / 'manifest.json')
    return {'path': str(target / 'manifest.json'), 'sha256': sha256(target / 'manifest.json'),
            'panels': len(rows), 'gaps': len(gaps)}


def read_inventory(path: Path, *, verify: bool = True) -> dict:
    data = json.loads(path.read_text())
    if data.get('schema_version') not in (1, SCHEMA_VERSION):
        raise ValueError(f'Unsupported shared inventory: {path}')
    for row in data['panels']:
        image = (path.parent / row['file']).resolve()
        if not image.is_relative_to(path.parent.resolve()):
            raise ValueError('Inventory image escapes its directory')
        if not image.is_file() or (verify and sha256(image) != row['pixel_sha256']):
            raise ValueError(f'Inventory image missing or changed: {image}')
        for name in ('color', 'text_regions'):
            ref = row.get(name)
            if ref:
                reference_path = (image.parent/ref['file']).resolve()
                if not reference_path.is_relative_to(image.parent) or not reference_path.is_file() or (verify and sha256(reference_path) != ref['sha256']):
                    raise ValueError(f'Inventory {name} missing or changed')
                ref['path'] = str(reference_path)
        row['image_path'] = str(image)
        row['identity_sources'] = data.get('identity_sources', {})
    data['manifest_sha256'] = sha256(path)
    return data
