"""Disposable, content-addressed CPU descriptors shared across pair workers.

Only completed feature extraction is cached. Missing eligibility and detector
errors propagate; a corrupt/missing cache entry is recomputed, never a negative.
Arrays are memory mapped and immutable. Original pixels remain independently
verified by the caller. This cache is not retained scientific evidence.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from ..atomicio import file_lock


class FeatureStore:
    def __init__(self, provenance, root=None):
        from .pair_store import matcher_code_sha256
        import cv2
        self.root = Path(root) if root is not None else Path(
            os.environ.get('XDG_CACHE_HOME', Path.home()/'.cache'))/'metascience'/'pair-features'
        # The matcher's code closure, not the whole detector fingerprint: an
        # edit elsewhere in the detector does not change a descriptor.
        self.version = {'schema': 2, 'matcher_code': matcher_code_sha256(),
                        'opencv': cv2.__version__, 'numpy': np.__version__,
                        'implementation': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        'provenance': provenance}
        self.hits = self.computed = self.corrupt = 0

    def _key(self, identity):
        return hashlib.sha256(json.dumps([self.version, identity], sort_keys=True).encode()).hexdigest()

    def _read(self, directory):
        metadata = json.loads((directory/'manifest.json').read_text())
        if metadata['version'] != self.version or metadata.get('key') != directory.name:
            raise ValueError('feature cache version mismatch')
        arrays = []
        for name in ('points', 'descriptors'):
            entry = metadata[name]
            if entry is None:
                arrays.append(None)
                continue
            path = directory/(name+'.npy')
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                raise ValueError('feature cache checksum mismatch')
            value = np.load(path, mmap_mode='r', allow_pickle=False)
            if list(value.shape) != entry['shape'] or str(value.dtype) != entry['dtype']:
                raise ValueError('feature cache array mismatch')
            arrays.append(value)
        points, descriptors = arrays
        if points is None or (points.size and (points.ndim != 2 or points.shape[1] != 2)):
            raise ValueError('invalid feature points')
        if descriptors is not None and len(descriptors) != len(points):
            raise ValueError('feature row mismatch')
        return points, descriptors

    def get(self, identity, compute):
        key = self._key(identity)
        directory = self.root/key[:2]/key
        # A failed cache filesystem must not make an otherwise valid analysis
        # unavailable. Computation errors are deliberately outside this handler.
        try:
            directory.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.computed += 1
            return compute()
        lock = file_lock(directory.with_suffix('.lock'))
        try:
            lock.__enter__()
        except OSError:
            self.computed += 1
            return compute()
        try:
            if directory.exists():
                try:
                    value = self._read(directory)
                    self.hits += 1
                    return value
                except (OSError, ValueError, KeyError, TypeError):
                    self.corrupt += 1
            self.computed += 1
            points, descriptors = compute()
            temporary = None
            try:
                temporary = Path(tempfile.mkdtemp(prefix=key+'.', dir=directory.parent))
                metadata = {'version': self.version, 'key': key}
                for name, value in (('points', points), ('descriptors', descriptors)):
                    if value is None:
                        metadata[name] = None
                        continue
                    path = temporary/(name+'.npy')
                    np.save(path, value, allow_pickle=False)
                    metadata[name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                      'shape': list(value.shape), 'dtype': str(value.dtype)}
                (temporary/'manifest.json').write_text(json.dumps(metadata, sort_keys=True))
                if directory.exists():
                    shutil.rmtree(directory)
                temporary.replace(directory)
            except OSError:
                # Cache admission is optional, but the computed features exist.
                return points, descriptors
            finally:
                if temporary is not None and temporary.exists():
                    shutil.rmtree(temporary, ignore_errors=True)
            return self._read(directory)
        finally:
            lock.__exit__(None, None, None)
