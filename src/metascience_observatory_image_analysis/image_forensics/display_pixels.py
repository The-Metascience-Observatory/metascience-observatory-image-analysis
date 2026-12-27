"""Resolve source-color display pixels without changing analysis coordinates."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path


def stamp(path):
    p=Path(path);s=p.stat()
    return str(p.resolve()),s.st_mtime_ns,s.st_ctime_ns,s.st_size


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=64)
def _references(manifest_stamp):
    data=json.loads(Path(manifest_stamp[0]).read_text())
    result={}
    for row in data.get('panels',[]):
        color=row.get('color')
        if color:result.setdefault(row.get('pixel_sha256'),set()).add((color.get('file'),color.get('sha256')))
    return result


@lru_cache(maxsize=256)
def _verify(gray_stamp,color_stamp,gray_sha,color_sha):
    import numpy as np
    from PIL import Image
    from .panels import _luma_gray
    if sha256(gray_stamp[0])!=gray_sha or sha256(color_stamp[0])!=color_sha:
        raise ValueError('Display/analysis pixel hash mismatch')
    with Image.open(gray_stamp[0]) as image:gray=np.array(image.convert('RGB'))
    with Image.open(color_stamp[0]) as image:color=np.array(image.convert('RGB'))
    if gray.shape!=color.shape:
        raise ValueError('Source-color dimensions differ from analysis coordinates')
    luma=_luma_gray(color)
    if not np.array_equal(gray,color) and not np.array_equal(gray,np.repeat(luma[:,:,None],3,axis=2)):
        raise ValueError('Source-color pixels do not reproduce retained analysis luminance')
    return True


def source_color(gray_path,gray_sha,manifest):
    """Never substitute a rendition based only on its name or apparent similarity."""
    manifest=Path(manifest)
    if not manifest.is_file():
        raise ValueError('Source-color inventory unavailable; refusing grayscale analysis display')
    refs=_references(stamp(manifest)).get(gray_sha,set())
    if len(refs)!=1:
        raise ValueError('Source-color reference is missing or ambiguous; refusing grayscale analysis display')
    name,color_sha=next(iter(refs))
    root=manifest.parent.resolve()
    path=(root/str(name)).resolve()
    if not path.is_relative_to(root) or not isinstance(color_sha,str) or len(color_sha)!=64:
        raise ValueError('Invalid source-color reference')
    _verify(stamp(gray_path),stamp(path),gray_sha,color_sha)
    return path,color_sha
