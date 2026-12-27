"""Content-keyed cross-paper pair results that survive new papers and detector edits.

A pair comparison reads two panels' analysis pixels and text masks and runs the
pair matcher. Its answer is therefore a function of (pixel sha256, text-mask
sha256) for each side and of the matcher's code -- `matcher_identity()`, the
transitive code closure of `InventoryMatcher`, `_match_once`, the detector
constructor and the text eligibility rule, plus the numerical environment --
NOT of the whole detector fingerprint or of which other papers are in the run.

So results are stored by CONTENT:
  - `panels`: one integer id per distinct content key, with the GENERATION
    (the run that first registered it). New papers add one generation.
  - `outcomes`: per matcher and unordered content pair, `1` matched (body:
    the per-orientation match statistics), `0` compared and unmatched, `-1`
    failed (body: the error; retryable, never a negative).
  - `blocks`: exhaustive enumeration over generation pairs. A block is the
    set of all pairs between two generations' members (or within one); once
    `done`, every pair in it has an outcome or was an unmatched comparison.
    Negatives are not stored per pair in exhaustive mode -- at 4.5e9 pairs
    that is impossible -- the block's `done` flag is what records them.

Adding papers therefore costs (old x new) + (new x new) pairs, and an edit to
a detector file outside the matcher's closure restarts nothing. A block over
a SUBSET of a generation (a population that dropped papers) is a different
block, keyed by its member hash; it is never confused with the full one.

Content pairs are compared whether or not their panels share a paper: whether
a pair is CROSS-paper depends on the population, not the content, and an
identical image reappearing in a new paper turns a within-paper pair into a
cross-paper one. Comparing every distinct content pair (within-paper pairs
are ~1% of the total) keeps a block's `done` true under any later population.
Which pairs are exported is decided per population at materialisation.
"""
from __future__ import annotations

import functools
import hashlib
import json
import sqlite3
from pathlib import Path

SCHEMA = 1

MATCHED, UNMATCHED, FAILED = 1, 0, -1


def content_key(row: dict) -> str:
    """Pixel and text-mask identity: what the matcher reads, and nothing else."""
    text = (row.get('text_regions') or {}).get('sha256')
    return hashlib.sha256(json.dumps([row['pixel_sha256'], text]).encode()).hexdigest()


#: Package modules whose code decides no pair answer: locks, caches, resource
#: budgets, compute brokers. The closure records them by name only.
NON_DECIDING = ('atomicio', 'compute', 'image_resources', 'array_cache', 'feature_store')


@functools.lru_cache(maxsize=1)
def matcher_code_sha256() -> str:
    """Transitive code closure of the pair matcher and its eligibility rule."""
    from .code_identity import closure_sha256
    from .exhaustive_pairs import InventoryMatcher
    from .text_regions import Eligibility, policy
    return closure_sha256([InventoryMatcher, Eligibility, policy], stop=NON_DECIDING)


def matcher_identity() -> dict:
    """The code and environment that decide one pair's answer."""
    from .complete import execution_environment
    from .text_regions import policy
    return {'code_closure_sha256': matcher_code_sha256(),
            'execution_environment': execution_environment(),
            'text_policy': policy('cross_paper')}


def matcher_sha(identity: dict) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


class PairStore:
    """The store, ATTACHED to a run checkpoint's connection as schema `name`.

    Attaching makes one transaction cover the run's cursor and counts AND
    the content results: an interrupted batch leaves neither. (SQLite commits
    attached databases atomically in rollback-journal mode, which both files
    use; WAL would break that, so it is never enabled here.) The caller
    serialises writers with a file lock on the store path.
    """

    def __init__(self, connection: sqlite3.Connection, path: Path, name: str = 'store'):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db, self.s = connection, name
        connection.execute(f'ATTACH DATABASE ? AS {name}', (str(self.path),))
        s = name
        connection.executescript(f'''
          CREATE TABLE IF NOT EXISTS {s}.meta(k TEXT PRIMARY KEY, v TEXT);
          CREATE TABLE IF NOT EXISTS {s}.matchers(id INTEGER PRIMARY KEY, sha TEXT UNIQUE, body TEXT);
          CREATE TABLE IF NOT EXISTS {s}.panels(id INTEGER PRIMARY KEY, key TEXT UNIQUE, generation INTEGER);
          CREATE TABLE IF NOT EXISTS {s}.outcomes(matcher INTEGER, a INTEGER, b INTEGER, status INTEGER,
              body TEXT, PRIMARY KEY(matcher, a, b)) WITHOUT ROWID;
          CREATE INDEX IF NOT EXISTS {s}.outcomes_status ON outcomes(matcher, status);
          CREATE TABLE IF NOT EXISTS {s}.blocks(matcher INTEGER, ga INTEGER, gb INTEGER, members TEXT,
              ordering TEXT, cursor TEXT, attempted INTEGER, done INTEGER,
              PRIMARY KEY(matcher, ga, gb, members)) WITHOUT ROWID;''')
        saved = connection.execute(f"SELECT v FROM {s}.meta WHERE k='schema'").fetchone()
        if saved is None:
            connection.execute(f"INSERT OR IGNORE INTO {s}.meta VALUES('schema', ?)", (str(SCHEMA),))
            if connection.in_transaction:
                connection.execute('COMMIT')
        elif int(saved[0]) != SCHEMA:
            raise ValueError(f'Pair store schema {saved[0]}, this code reads schema {SCHEMA}: {self.path}')

    def matcher(self, identity: dict) -> int:
        """Caller commits."""
        sha = matcher_sha(identity)
        row = self.db.execute(f'SELECT id FROM {self.s}.matchers WHERE sha=?', (sha,)).fetchone()
        if row:
            return row[0]
        return self.db.execute(f'INSERT INTO {self.s}.matchers(sha, body) VALUES(?,?)',
                               (sha, json.dumps(identity, sort_keys=True))).lastrowid

    def register(self, keys: list[str]) -> tuple[dict[str, int], dict[int, int]]:
        """Ids for every key; keys never seen before become ONE new generation,
        in the order given. Returns ({key: id}, {id: generation}). Caller commits."""
        keys = list(dict.fromkeys(keys))
        known = {}
        for start in range(0, len(keys), 900):
            chunk = keys[start:start + 900]
            known.update((k, (i, g)) for k, i, g in self.db.execute(
                f'SELECT key, id, generation FROM {self.s}.panels '
                f'WHERE key IN ({",".join("?" * len(chunk))})', chunk))
        new = [k for k in keys if k not in known]
        if new:
            generation = (self.db.execute(f'SELECT MAX(generation) FROM {self.s}.panels').fetchone()[0] or 0) + 1
            for key in new:
                pid = self.db.execute(f'INSERT INTO {self.s}.panels(key, generation) VALUES(?,?)',
                                      (key, generation)).lastrowid
                known[key] = (pid, generation)
        return {k: v[0] for k, v in known.items()}, {v[0]: v[1] for v in known.values()}

    def saved(self, matcher: int, pairs) -> dict[tuple[int, int], tuple[int, str]]:
        """Saved outcomes for the given (a, b) pairs, a < b, by one join."""
        own = not self.db.in_transaction
        if own:
            self.db.execute('BEGIN')
        self.db.execute('CREATE TEMP TABLE IF NOT EXISTS probe(a INTEGER, b INTEGER)')
        self.db.execute('DELETE FROM temp.probe')
        self.db.executemany('INSERT INTO temp.probe VALUES(?,?)', pairs)
        found = {(a, b): (status, body) for a, b, status, body in self.db.execute(
            f'SELECT p.a, p.b, o.status, o.body FROM temp.probe p JOIN {self.s}.outcomes o '
            'ON o.matcher=? AND o.a=p.a AND o.b=p.b', (matcher,))}
        self.db.execute('DELETE FROM temp.probe')
        if own:
            self.db.execute('COMMIT')
        return found

    def with_status(self, matcher: int, status: int, ids):
        """Every saved outcome of one status with both panels in `ids`."""
        ids = set(ids)
        for a, b, body in self.db.execute(
                f'SELECT a, b, body FROM {self.s}.outcomes WHERE matcher=? AND status=? ORDER BY a, b',
                (matcher, status)):
            if a in ids and b in ids:
                yield (a, b), body

    def put(self, matcher: int, rows):
        """rows: iterable of ((a, b), status, body). Caller commits."""
        self.db.executemany(f'INSERT OR REPLACE INTO {self.s}.outcomes VALUES(?,?,?,?,?)',
                            [(matcher, a, b, status, body) for (a, b), status, body in rows])

    def forget(self, matcher: int, pairs):
        self.db.executemany(f'DELETE FROM {self.s}.outcomes WHERE matcher=? AND a=? AND b=?',
                            [(matcher, a, b) for a, b in pairs])

    def block(self, matcher: int, ga: int, gb: int, members: str):
        """(ordering, cursor, attempted, done) or None."""
        row = self.db.execute(
            f'SELECT ordering, cursor, attempted, done FROM {self.s}.blocks '
            'WHERE matcher=? AND ga=? AND gb=? AND members=?', (matcher, ga, gb, members)).fetchone()
        return None if row is None else (row[0], json.loads(row[1]), row[2], bool(row[3]))

    def set_block(self, matcher: int, ga: int, gb: int, members: str, ordering: str,
                  cursor, attempted: int, done: bool):
        self.db.execute(f'INSERT OR REPLACE INTO {self.s}.blocks VALUES(?,?,?,?,?,?,?,?)',
                        (matcher, ga, gb, members, ordering, json.dumps(cursor), attempted, int(done)))
