"""Content-addressed deterministic search checkpoints, independent of scratch runs.

Only completed searches are reusable. Errors remain unfinished work. SQLite
transactions make a killed writer harmless; inputs and executable versions are
part of every key. This is a local cache, never an authority for paper identity.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import zlib
from pathlib import Path


def array_hash(array):
    if array is None:
        return None
    import numpy as np
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str((value.shape, str(value.dtype))).encode())
    digest.update(memoryview(value).cast('B'))
    return digest.hexdigest()


#: Completed results are stored as zlib-compressed JSON (a BLOB) with each
#: hit's copy of the search-wide `coverage` dict stored once. MEASURED
#: 2026-10-01 on 40 random rows of a 26.9 GB within-clones cache: 640 MB of
#: plain JSON, of which the repeated per-hit `search_coverage` (1.4-1.8 KB
#: per hit) was 62%; 51 MB with zlib alone, 39 MB with the coverage stored
#: once as well (16x). The progress table already stored hits this way.
#: Rows written before this are TEXT and are still read.
_ENVELOPE = 'search-checkpoint-v2'


def encode_completed(value):
    """Exact, smaller encoding of a completed result for the `completed` table."""
    stripped = []
    coverage = value.get('coverage') if isinstance(value, dict) else None
    if isinstance(coverage, dict) and isinstance(value.get('hits'), list):
        hits = []
        for index, hit in enumerate(value['hits']):
            if isinstance(hit, dict) and 'search_coverage' in hit and hit['search_coverage'] == coverage:
                hit = {k: v for k, v in hit.items() if k != 'search_coverage'}
                stripped.append(index)
            hits.append(hit)
        value = {**value, 'hits': hits}
    envelope = {'format': _ENVELOPE, 'shared_coverage_hits': stripped, 'value': value}
    return zlib.compress(json.dumps(envelope, allow_nan=False).encode(), level=1)


def decode_completed(body):
    """Read either encoding. A restored hit shares the one coverage object,
    the same sharing `within_parallel._clone_to_disk` already applies."""
    if isinstance(body, str):
        return json.loads(body)
    envelope = json.loads(zlib.decompress(body))
    if not isinstance(envelope, dict) or envelope.get('format') != _ENVELOPE:
        raise ValueError('unrecognised search checkpoint encoding')
    value = envelope['value']
    for index in envelope['shared_coverage_hits']:
        value['hits'][index]['search_coverage'] = value['coverage']
    return value


#: The on-disk store is OPT-IN (Dan, 2026-11-06): it only speeds up a rerun or
#: a restart of a killed paper, and it had grown to 3.2 GB under
#: `image-search/` (26.9 GB before compaction). Without an explicit `root` or
#: this variable set to 1, a checkpoint keeps nothing: every search is
#: computed, no progress is saved, and no file is created. Results are the
#: same either way; only resumption is lost.
ENV_ENABLE = 'METASCIENCE_SEARCH_CHECKPOINTS'


def persistent_by_default():
    return os.environ.get(ENV_ENABLE, '').strip().lower() in ('1', 'true', 'yes', 'on')


class SearchCheckpoint:
    def __init__(self, namespace, root=None):
        self.reused = self.computed = 0
        self.enabled = bool(root) or persistent_by_default()
        if not self.enabled:
            self.db = None
            return
        from .retain import detector_fingerprint
        import cv2
        import numpy as np
        import scipy
        base = Path(root) if root else Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'metascience' / 'image-search'
        base.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(base / f'{namespace}.sqlite', timeout=60)
        try:
            # Concurrent first opens can fail WAL negotiation immediately,
            # despite connect(timeout=...). Retry only transient lock errors.
            for attempt in range(5):
                try:
                    self.db.execute('PRAGMA journal_mode=WAL')
                    self.db.execute('CREATE TABLE IF NOT EXISTS completed(key TEXT PRIMARY KEY, body TEXT NOT NULL)')
                    self.db.execute('CREATE TABLE IF NOT EXISTS progress(key TEXT PRIMARY KEY, body BLOB NOT NULL)')
                    break
                except sqlite3.OperationalError as exc:
                    code = getattr(exc, 'sqlite_errorcode', None)
                    # sqlite_errorcode was added in Python 3.11; this package
                    # also supports 3.10. Do not broaden fallback to all errors.
                    locked = (code & 0xff in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                              if code is not None else str(exc) in (
                                  'database is locked', 'database table is locked',
                                  'database schema is locked'))
                    if not locked or attempt == 4:
                        raise
                    time.sleep(.05 * 2**attempt)
        except BaseException:
            self.db.close()
            raise
        self.version = (detector_fingerprint(), cv2.__version__, np.__version__, scipy.__version__)

    def _key(self, identity):
        return hashlib.sha256(json.dumps([self.version, identity], sort_keys=True).encode()).hexdigest()

    def load_progress(self, identity):
        """Return an unfinished search's committed stage boundary, never a verdict."""
        if self.db is None:
            return None
        row = self.db.execute('SELECT body FROM progress WHERE key=?', (self._key(identity),)).fetchone()
        return json.loads(zlib.decompress(row[0])) if row else None

    def save_progress(self, identity, value):
        if self.db is None:
            return
        body = zlib.compress(json.dumps(value, allow_nan=False).encode(), level=1)
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO progress VALUES (?,?)', (self._key(identity), body))

    def evaluate(self, identity, function, *, reusable=lambda value: True):
        if self.db is None:
            self.computed += 1
            return function()
        key = self._key(identity)
        row = self.db.execute('SELECT body FROM completed WHERE key=?', (key,)).fetchone()
        if row:
            self.reused += 1
            return decode_completed(row[0])
        value = function()
        self.computed += 1
        if reusable(value):
            body = encode_completed(value)
            with self.db:
                self.db.execute('INSERT OR REPLACE INTO completed VALUES (?,?)', (key, body))
                self.db.execute('DELETE FROM progress WHERE key=?', (key,))
        return value

    def close(self):
        if self.db is not None:
            self.db.close()
