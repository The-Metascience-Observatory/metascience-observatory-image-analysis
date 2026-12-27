"""Bounded, durable all-pairs enumeration over the shared image inventory.

Exhaustive refers to pair enumeration. Descriptor searches have finite sensitivity.
Successful negatives use counters/cursors; only matches and failures need rows.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections import Counter
from bisect import bisect_left
from .array_cache import byte_cache
from pathlib import Path

from .shared_inventory import read_inventory

VERSION = 3


def load_population(manifests: list[Path], labs: dict | None = None):
    rows, sources, gaps = [], [], []
    papers = set()
    for path in sorted(manifests):
        inventory = read_inventory(path)
        paper = inventory['paper_id']
        if paper in papers:
            raise ValueError(f'Duplicate paper inventory: {paper}')
        papers.add(paper)
        sources.append({'paper': paper, 'sha256': inventory['manifest_sha256']})
        gaps.extend({'paper': paper, **gap} for gap in inventory['gaps'])
        for row in inventory['panels']:
            rows.append({**row, 'paper': paper, 'labs': sorted(set((labs or {}).get(paper, [])))})
    rows.sort(key=lambda row: (row['paper'], row['uid']))
    return rows, sources, gaps


#: Analysis pixels in this many distinct papers are publisher furniture. The
#: same number as `image_corpus.FURNITURE_MIN_PAPERS`, which the legacy
#: cross-paper sweep has applied since 2026-08; declared here because this
#: file is fingerprinted and that one is not.
FURNITURE_MIN_PAPERS = 3


def _captioned(panel: dict) -> bool:
    return bool(panel.get('figure_labels')) or any(
        p.get('figure_label') for p in panel.get('placements') or [])


def screen_shared_marks(rows):
    """Withhold byte-identical publisher marks before any pair is enumerated.

    The complete workflow compared every panel against every other and never
    ran the furniture screen the legacy sweep has. MEASURED on
    anthony_adame_rw20260922 (2026-09-26): all 14 whole-image, uncaptioned
    cross-paper candidates were journal marks. Twelve were the Neurology
    wordmark and the AAN logo, each in four papers. The other two were the
    Sci Transl Med and J Neurosci Res mastheads, each in two papers.

    Two rules, both on identical ANALYSIS pixels:
      - `corpus_furniture`: in >= FURNITURE_MIN_PAPERS distinct papers,
        captioned or not. A caption here usually means a logo shares a page
        with a figure. Measured over Masliah and both discovery corpora, the
        ≥3-paper streams that carried a caption were blank strips, copyright
        lines and society logos.
      - `uncaptioned_shared_mark`: in exactly two papers, and no copy has a
        figure label. A result image reused across papers sits in a captioned
        figure. Measured over the same corpora, the ten largest such streams
        by page area were all Accepted Article/Article in Press stamps and
        journal mastheads. A pair where either copy is captioned stays in.

    Both rules also require EVERY copy to be placed on a PDF page. Media
    inside a supplement container (docx/pptx/zip) has no page and so no
    caption. For those copies "uncaptioned" means the channel is absent, not
    that the image is a logo. The same blot in two papers' SI files is the
    reuse this stage exists to find, so any unplaced copy keeps the stream in.

    An empty digest means unknown, not a value, and is never grouped.
    Returns (kept_rows, withheld_report); nothing is dropped silently.
    """
    by_digest = {}
    for row in rows:
        if row.get('pixel_sha256'):
            by_digest.setdefault(row['pixel_sha256'], []).append(row)
    withheld = {}
    for digest, copies in by_digest.items():
        papers = sorted({r['paper'] for r in copies})
        if not all((r.get('panel') or {}).get('placements') for r in copies):
            continue
        if len(papers) >= FURNITURE_MIN_PAPERS:
            reason = 'corpus_furniture'
        elif len(papers) == 2 and not any(_captioned(r.get('panel') or {}) for r in copies):
            reason = 'uncaptioned_shared_mark'
        else:
            continue
        withheld[digest] = {'pixel_sha256': digest, 'reason': reason,
                            'n_papers': len(papers), 'papers': papers[:8],
                            'n_panels': len(copies),
                            'uids': sorted(r['uid'] for r in copies)[:16]}
    kept = [r for r in rows if r.get('pixel_sha256') not in withheld]
    report = sorted(withheld.values(), key=lambda w: (-w['n_papers'], w['pixel_sha256']))
    return kept, report


def screen_text_eligibility(rows):
    """Panels whose text eligibility refuses a FEATURE comparison, named once.

    `InventoryMatcher._features` calls `Eligibility.require()`, which under
    `enforce` raises for an excessive or unavailable text mask. The answer is
    a property of the PANEL, so it used to be rediscovered once for every
    pair the panel was in and filed as a retryable failure. MEASURED
    2026-10-01 over all 15 on-disk complete checkpoints: 100% of failed
    pairs were `excessive_text_mask`, 2-7% of all pairs (Semenza: 234,907
    failed pairs from ~78 of 3,114 panels), so every run stayed partial and
    every resume re-ran all of them serially.

    The same `Eligibility` decision is taken here, once per panel, before
    enumeration. A refused panel still takes part in the exact-identity pass
    (`exact_identity_pairs`), because identical analysis pixels need no
    features. Returns {row index: reason}.
    """
    from .text_regions import Eligibility, policy
    if policy('cross_paper') != 'enforce':
        return {}
    refused = {}
    for index, row in enumerate(rows):
        reference = row.get('text_regions') or {}
        record = None
        if reference.get('path'):
            payload = Path(reference['path']).read_bytes()
            if hashlib.sha256(payload).hexdigest() != reference.get('sha256'):
                raise ValueError('Cross-paper text artifact changed')
            record = json.loads(payload)
        eligible = Eligibility(record, 'cross_paper')
        if eligible.reason:
            refused[index] = eligible.reason
    return refused


def exact_identity_pairs(rows):
    """Cross-paper pairs with the same inventory pixel sha256, in linear time.

    Equal inventory PNG bytes mean equal decoded analysis pixels, which
    `InventoryMatcher` reports as `decoded_analysis_pixels_identical` without
    features. Running these first puts every exact reuse on record before the
    quadratic pass, and is how a text-refused panel is still compared for
    identity. (Decoded-equal pixels stored as DIFFERENT PNG bytes are not
    found here; between eligible panels the pairwise pass still finds them.)
    """
    by_digest = {}
    for index, row in enumerate(rows):
        if row.get('pixel_sha256'):
            by_digest.setdefault(row['pixel_sha256'], []).append(index)
    pairs = []
    for members in by_digest.values():
        for x, a in enumerate(members):
            for b in members[x + 1:]:
                if rows[a]['paper'] != rows[b]['paper']:
                    pairs.append((min(a, b), max(a, b)))
    return sorted(pairs)


def pair_total(rows):
    counts = Counter(r['paper'] for r in rows)
    n = len(rows)
    return (n * (n - 1) - sum(v * (v - 1) for v in counts.values())) // 2


class PairEnumerator:
    """Index lab memberships, never the quadratic set of candidate pairs.

    The cursor and ordering match the original two nested-loop passes. The
    priority pass can jump directly to indexed members instead of scanning
    every non-priority pair before any comparisons begin.
    """
    def __init__(self, rows):
        self.rows = rows
        self.labs = [frozenset(row['labs']) for row in rows]
        members, papers = {}, {}
        for i, (row, labs) in enumerate(zip(rows, self.labs)):
            for lab in labs:
                members.setdefault(lab, []).append(i)
                papers.setdefault(lab, set()).add(row['paper'])
        self.members = {lab: indices for lab, indices in members.items() if len(papers[lab]) > 1}
        self.paper_end = [len(rows)] * len(rows)
        for i in range(len(rows)-2, -1, -1):
            self.paper_end[i] = (self.paper_end[i+1] if rows[i]['paper'] == rows[i+1]['paper']
                                 else i+1)

    def next(self, cursor):
        phase, i, j = cursor
        rows, n = self.rows, len(self.rows)
        if phase == 0 and not self.members:
            phase, i, j = 1, 0, 1
        while phase < 2:
            while i < n-1:
                while j < n:
                    if phase == 0:
                        candidates = []
                        for lab in self.labs[i]:
                            indices = self.members.get(lab, ())
                            offset = bisect_left(indices, j)
                            if offset < len(indices):
                                candidates.append(indices[offset])
                        if not candidates:
                            break
                        j = min(candidates)
                    a, b = i, j
                    j += 1
                    if rows[a]['paper'] == rows[b]['paper']:
                        j = self.paper_end[b]
                        continue
                    if phase == 0 or self.labs[a].isdisjoint(self.labs[b]):
                        return (a, b), [phase, i, j]
                i, j = i+1, i+2
            phase, i, j = phase+1, 0, 1
        return None, [2, 0, 1]


#: Pairs per committed batch when a worker pool runs them. Big enough that a
#: batch spans ~20 source panels, so each target panel is decoded once per
#: batch instead of once per pair (see `_pooled`); an interrupted batch is
#: repeated, which at pooled rates is minutes of work.
POOLED_BATCH_PAIRS = 200_000

#: `exhaustive` enumerates every content pair; `retrieval` verifies only the
#: pairs a descriptor index shortlists (`cross_retrieval`), with its measured
#: recall recorded beside the result.
MODES = ('exhaustive', 'retrieval')


def _pooled(pool, rows, batch, goods=None):
    """Outcomes for `batch`, in batch order, executed target-major.

    The enumeration (and so the checkpoint cursor and every result) is
    unchanged; only the EXECUTION order inside one batch differs. Pairs are
    sorted by target then source and cut into contiguous groups, one worker
    per group, so a worker holds the batch's few source panels plus one
    target at a time in its cache. MEASURED 2026-09-27 on
    bharat_b_aggarwal (43.5M pairs, 9 workers): in batch order each worker
    re-read ~460 KB per pair (1.75 TB per worker in 13 h: the PNG, its
    sha256, and normal plus mirrored features of a target it had never
    seen), and ran at ~35-40% of a core."""
    if not batch:
        return []
    order = sorted(range(len(batch)), key=lambda k: (batch[k][1], batch[k][0]))
    n_groups = max(1, min(len(order), 4 * pool.workers))
    size = -(-len(order) // n_groups)
    groups = [order[s:s + size] for s in range(0, len(order), size)]
    def request(k):
        a, b = rows[batch[k][0]], rows[batch[k][1]]
        return (a, b) if goods is None or goods[k] is None else (a, b, goods[k])
    results = pool.map_groups([[request(k) for k in g] for g in groups])
    outcomes = [None] * len(batch)
    for group, result in zip(groups, results):
        for k, outcome in zip(group, result):
            outcomes[k] = outcome
    return outcomes


def content_ref(row: dict) -> dict:
    """What a comparison READS: pixels and text mask, by path and hash.

    Workers receive this (~300 bytes) instead of the inventory row, whose
    panel record and identity sources are ~6 KB and were pickled twice per
    pair; the parent re-attaches row metadata to a result (`hit_record`)."""
    text = row.get('text_regions') or {}
    return {'image_path': row['image_path'], 'pixel_sha256': row['pixel_sha256'],
            'text_regions': ({'path': text.get('path'), 'sha256': text.get('sha256')}
                             if text else None)}


def hit_record(a: dict, b: dict, stats: dict) -> dict:
    """One cross-paper hit: content-level statistics plus both rows' identity."""
    return {'a': a['uid'], 'b': b['uid'], 'a_paper': a['paper'],
            'b_paper': b['paper'], 'a_image': a['image_path'],
            'b_image': b['image_path'], 'match_stats': stats,
            'a_pixel_sha256': a['pixel_sha256'], 'b_pixel_sha256': b['pixel_sha256'],
            'source_a': a['panel'], 'source_b': b['panel'],
            'identity_sources_a': a.get('identity_sources', {}),
            'identity_sources_b': b.get('identity_sources', {})}


class BlockEnumerator:
    """Pairs of one generation block, resumable from a JSON cursor.

    A DIAGONAL block (one generation) holds every pair of its members: phases
    0/1 are `PairEnumerator`'s lab-priority and remaining pairs between
    members that do not share a single paper, phase 2 the pairs within one
    paper. Within-paper CONTENT pairs are compared because an identical image
    can later appear in another paper, which makes them cross-paper without
    changing their content (see `pair_store`); they are ~1% of a block.
    An OFF-DIAGONAL block (two generations) holds every pair between them.
    """

    def __init__(self, tokens, labs, *, diagonal: bool):
        self.diagonal = diagonal
        self.enumerator = PairEnumerator([{'paper': t, 'labs': l} for t, l in zip(tokens, labs)])
        self.end = self.enumerator.paper_end
        self.n = len(tokens)

    def next(self, cursor):
        if cursor[0] < 2:
            pair, cursor = self.enumerator.next(cursor)
            if pair is not None:
                return pair, cursor
            if not self.diagonal:
                return None, [3, 0, 1]
            cursor = [2, 0, 1]
        _, i, j = cursor
        while cursor[0] == 2 and i < self.n - 1:
            if j < self.end[i]:
                return (i, j), [2, i, j + 1]
            i, j = i + 1, i + 2
        return None, [3, 0, 1]


def _block_size(n_a, n_b, diagonal):
    return n_a * (n_a - 1) // 2 if diagonal else n_a * n_b


def run_pairs(manifests: list[Path], checkpoint: Path, **kwargs):
    """One process owns a cursor across batches, including its initial read."""
    from ..atomicio import file_lock
    from .image_resources import execution_resources, stage_slots, ResourceBudget
    requested = kwargs.pop('workers', 0) or ResourceBudget.resolve().cpus
    store = Path(kwargs.pop('store', None) or checkpoint.with_name(checkpoint.stem + '.pairstore.sqlite'))
    with execution_resources(), stage_slots(requested, 768*1024**2) as workers:
        with file_lock(checkpoint.with_suffix(checkpoint.suffix + '.lock')), \
                file_lock(store.with_suffix(store.suffix + '.lock')):
            return _run_pairs_locked(manifests, checkpoint, workers=workers, store=store, **kwargs)


def _run_pairs_locked(manifests: list[Path], checkpoint: Path, *, compare=None,
              labs: dict | None = None, batch_size=None, stop_after_batches=None,
              progress=None, retry_failed=False, timeout_s=60, workers=1,
              mode='exhaustive', store=None, retrieval=None):
    """Resume only identical inputs and matcher. Commit results and cursor together.

    Enumeration v3 compares CONTENT pairs (distinct pixel + text-mask keys)
    and keeps their outcomes in a content-keyed store (`pair_store`) that
    outlives this checkpoint: a population with added papers re-does only
    old x new and new x new, and an edit to a detector file outside the
    matcher's code closure restarts nothing. The checkpoint itself still
    holds this population's row-level matches, which is what export reads.

    One writer owns a checkpoint (and the store). An interrupted uncommitted
    batch is safely repeated; no completed batch is repeated. Failed pairs
    remain named work. Panels refused by text eligibility are named once
    (`refused_panels`) and are neither pairs to count nor failures to retry;
    they keep the run partial, because their pairs were not compared.
    """
    from .complete import execution_environment
    from .comparison_worker import ComparisonWorker, ComparisonPool
    from .pair_store import (PairStore, content_key, matcher_identity, matcher_sha,
                             MATCHED, UNMATCHED, FAILED)
    from .text_regions import policy, signature as text_signature
    if mode not in MODES:
        raise ValueError(f'Unknown cross-paper mode {mode!r}; expected one of {MODES}')
    worker = ComparisonWorker(timeout_s) if compare is None else None
    pool = ComparisonPool(workers, timeout_s) if compare is None and workers > 1 else None
    # The exact accelerator prefilter (pair_prefilter.py): only with the
    # production verifier, and only on a device this machine has qualified
    # for the `match` workload. Otherwise every pair takes the CPU path.
    gpu = prefilter = match_execution = None
    if compare is None:
        from ..compute.match import open_matcher
        gpu, match_execution = open_matcher()
    if batch_size is None:
        batch_size = POOLED_BATCH_PAIRS if (pool or gpu) else 100
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    population = prepare_population(manifests, labs)
    rows, sources, gaps = population['rows'], population['sources'], population['gaps']
    withheld, refused, reasons = population['withheld'], population['refused'], population['reasons']
    n_eligible, exact = population['n_eligible'], population['exact']
    if compare is None:
        matcher_body = matcher_identity()
    else:
        # An injected comparator is the caller's responsibility; it is one
        # matcher for as long as the environment and text policy hold.
        matcher_body = {'comparator': 'injected', 'execution_environment': execution_environment(),
                        'text_policy': policy('cross_paper')}
    retrieval_identity = None
    if mode == 'retrieval':
        from .cross_retrieval import parameters_identity
        retrieval_identity = parameters_identity(retrieval)
    identity = {'version': VERSION, 'mode': mode, 'matcher': matcher_sha(matcher_body),
                'matcher_identity': matcher_body, 'retrieval': retrieval_identity,
                # The CRAFT signature, as on main: which localizer produced
                # the masks this run reads. The masks themselves are keyed by
                # hash in every content key; the signature guards a resume.
                'text_exclusion': {'policy': policy('cross_paper'), 'signature': text_signature()},
                'inventories': sources, 'labs': labs or {}}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(checkpoint, timeout=1)
    # Explicit transactions only: every write below sits inside a BEGIN
    # IMMEDIATE that also covers the attached store.
    db.isolation_level = None
    try:
        db.executescript('''CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY, body TEXT);
          CREATE TABLE IF NOT EXISTS matches(a INTEGER,b INTEGER,body TEXT,PRIMARY KEY(a,b));
          CREATE TABLE IF NOT EXISTS failures(a INTEGER,b INTEGER,error TEXT,PRIMARY KEY(a,b));
          CREATE TABLE IF NOT EXISTS refused_panels(uid TEXT PRIMARY KEY,paper TEXT,reason TEXT);
          CREATE TABLE IF NOT EXISTS shortlist(ordinal INTEGER PRIMARY KEY, a INTEGER, b INTEGER,
                                               score REAL, priority INTEGER);''')
        saved = db.execute('SELECT body FROM state WHERE id=1').fetchone()
        if saved:
            previous = json.loads(saved[0])
            if previous.get('identity', {}).get('version') != VERSION:
                raise ValueError(
                    f"Checkpoint written by pair enumeration version {previous.get('identity', {}).get('version')}, "
                    f"this is version {VERSION} (results are keyed on content in a pair store, "
                    "enumeration is by generation block, and row accounting changed); "
                    "use a new run identity")
            if previous['signature'] != signature:
                raise ValueError('Checkpoint input or matcher changed; use a new run identity')
        pairstore = PairStore(db, store)
        db.execute('BEGIN IMMEDIATE')
        mid = pairstore.matcher(matcher_body)
        keys = [content_key(row) for row in rows]
        ids, generation = pairstore.register(keys)
        row_id = [ids[k] for k in keys]
        members, rows_of, papers_of, labs_of = content_panels(rows, n_eligible, row_id)
        refs = {pid: content_ref(rows[rows_of[pid][0]]) for pid in members}
        if compare is not None:
            refs = {pid: rows[rows_of[pid][0]] for pid in members}
        n_refused_exact = sum(1 for a, b in exact if b >= n_eligible)
        state = json.loads(saved[0]) if saved else {
            'signature': signature, 'identity': identity, 'mode': mode, 'cursor': [0, 0, 1],
            'attempted': 0, 'completed': 0,
            'failed': 0, 'comparison_calls': 0, 'inventory_gaps': gaps, 'ai_calls': 0,
            'limitations': ['All eligible pairs are enumerated; feature matching is not exhaustive over regions.'
                            if mode == 'exhaustive' else
                            'Only pairs shortlisted by descriptor retrieval were compared; '
                            'see retrieval for its parameters and measured recall.'],
            'withheld_marks': {'n_streams': len(withheld),
                               'n_panels': sum(w['n_panels'] for w in withheld),
                               'streams': withheld},
            'exact_identity': {'pairs': len(exact), 'done': False},
            'refused_panels': {'n_panels': len(refused),
                               'reasons': dict(sorted(Counter(refused.values()).items())),
                               'n_pairs_not_compared': pair_total(rows) - pair_total(rows[:n_eligible]) - n_refused_exact}}
        if withheld and not saved:
            state['limitations'].append(
                f"{sum(w['n_panels'] for w in withheld)} panel(s) in {len(withheld)} identical "
                "stream(s) were withheld as publisher marks (corpus_furniture / "
                "uncaptioned_shared_mark); see withheld_marks.")
        if refused and not saved:
            state['limitations'].append(
                f"{len(refused)} panel(s) were refused feature comparison by text eligibility "
                f"({', '.join(sorted(set(refused.values())))}); their "
                f"{state['refused_panels']['n_pairs_not_compared']} pair(s) were compared for "
                "exact pixel identity only. See refused_panels.")
            db.executemany('INSERT OR REPLACE INTO refused_panels VALUES(?,?,?)',
                           [(row['uid'], row['paper'], reason) for row, reason
                            in zip(rows[n_eligible:], reasons[n_eligible:])])
        n_content = len(members)
        state['content'] = {
            'panels': n_content, 'rows': n_eligible,
            'content_pairs': n_content * (n_content - 1) // 2,
            # What v2 enumerated: cross-paper ROW pairs among eligible rows.
            'cross_paper_row_pairs': pair_total(rows[:n_eligible]),
            'generations': dict(sorted(Counter(generation[p] for p in members).items())),
            'store': str(store), 'matcher_sha256': identity['matcher']}

        def materialise(pair, body):
            """Row-level hits for every cross-paper occurrence of a content match."""
            value = json.loads(body)
            for ra in rows_of[pair[0]]:
                for rb in rows_of[pair[1]]:
                    if rows[ra]['paper'] == rows[rb]['paper']:
                        continue
                    hits = ([hit_record(rows[ra], rows[rb], s) for s in value['stats']]
                            if 'stats' in value else value['hits'])
                    db.execute('INSERT OR REPLACE INTO matches VALUES(?,?,?)',
                               (min(ra, rb), max(ra, rb), json.dumps(hits)))

        # Matches already in the store for this population (earlier runs,
        # either mode) are this population's evidence too.
        for pair, body in pairstore.with_status(mid, MATCHED, members):
            materialise(pair, body)

        # --- the schedule of content pairs -------------------------------
        blocks = []
        if mode == 'exhaustive':
            by_generation = {}
            for pid in members:
                by_generation.setdefault(generation[pid], []).append(pid)
            present = sorted(by_generation)
            for gb in present:
                for ga in present:
                    if ga > gb:
                        continue
                    diagonal = ga == gb
                    side_a = sorted(by_generation[ga])
                    side_b = [] if diagonal else sorted(by_generation[gb])
                    if diagonal:
                        def token(pid):
                            only = papers_of[pid]
                            return (0, sorted(only)[0]) if len(only) == 1 else (1, str(pid))
                        side_a.sort(key=lambda pid: (token(pid), pid))
                        tokens = [token(pid) for pid in side_a]
                    else:
                        tokens = [0] * len(side_a) + [1] * len(side_b)
                    sequence = side_a + side_b
                    block_labs = [sorted(labs_of[pid]) for pid in sequence]
                    tag = hashlib.sha256(json.dumps([sorted(side_a), side_b]).encode()).hexdigest()[:32]
                    ordering = hashlib.sha256(json.dumps([sequence, [str(t) for t in tokens],
                                                          block_labs]).encode()).hexdigest()[:32]
                    blocks.append({'ga': ga, 'gb': gb, 'diagonal': diagonal, 'members': tag,
                                   'ordering': ordering, 'sequence': sequence, 'tokens': tokens,
                                   'labs': block_labs,
                                   'size': _block_size(len(side_a), len(side_b), diagonal)})
            content_total = sum(b['size'] for b in blocks)
        else:
            if not state.get('retrieval', {}).get('built'):
                state['retrieval'] = _build_shortlist(db, rows, members, rows_of, papers_of, labs_of,
                                                      refs if compare is None else
                                                      {pid: content_ref(rows[rows_of[pid][0]]) for pid in members},
                                                      retrieval, workers, progress)
                state['cursor'] = 0
            content_total = state['retrieval']['n_shortlisted']
        state['total'] = content_total + len(exact)
        state['content']['scheduled_pairs'] = content_total

        def recount():
            """Counts derived from durable records, never only carried forward."""
            if mode == 'exhaustive':
                attempted = 0
                for block in blocks:
                    saved_block = pairstore.block(mid, block['ga'], block['gb'], block['members'])
                    if saved_block and (saved_block[3] or saved_block[0] == block['ordering']):
                        attempted += block['size'] if saved_block[3] else saved_block[2]
                content_failed = sum(1 for _ in pairstore.with_status(mid, FAILED, members))
            else:
                attempted = state['cursor']
                content_failed = db.execute(
                    'SELECT COUNT(*) FROM shortlist s JOIN store.outcomes o ON o.matcher=? '
                    'AND o.a=s.a AND o.b=s.b AND o.status=? WHERE s.ordinal < ?',
                    (mid, FAILED, state['cursor'])).fetchone()[0]
            exact_done = len(exact) if state['exact_identity']['done'] else 0
            exact_failed = db.execute('SELECT COUNT(*) FROM failures').fetchone()[0]
            state['attempted'] = attempted + exact_done
            state['failed'] = content_failed + exact_failed
            state['completed'] = state['attempted'] - state['failed']

        recount()
        db.execute('INSERT OR REPLACE INTO state VALUES(1,?)', (json.dumps(state),))
        db.execute('COMMIT')
        matcher = compare or worker
        if gpu is not None:
            # The exact GPU descriptor prefilter (validated on main, gate
            # 5b5e68d17dfb), over the CONTENT table: `refs` maps every
            # eligible content id to the pixels and text mask the verifier
            # reads, so the prefilter's indices are the content pairs' ids.
            # A text-refused row has no content id and no features.
            from .pair_prefilter import PairPrefilter
            prefilter = PairPrefilter(refs, gpu, threads=workers)
        # How the descriptor gate is decided: telemetry, not identity -- the
        # prefilter is exact, so a checkpoint resumes across devices.
        state['prefilter'] = {
            'execution': match_execution.record() if match_execution else None,
            'active': prefilter is not None, 'fallback': None}
        timing = state.setdefault('timing', {'batches': 0, 'pairs': 0, 'seconds': 0.0})
        state.setdefault('comparison_calls', state['attempted'])
        state['comparison_timeout_s'] = timeout_s if worker is not None else None
        batches = 0

        def run(batch, table, goods=None):
            """The CPU verifier. `goods[k]` (from the prefilter) is pair k's
            exact survivor lists, or None to let the verifier search."""
            if pool:
                return _pooled(pool, table, batch, goods)
            call = matcher if compare is not None else worker
            outcomes = []
            for k, (a, b) in enumerate(batch):
                extra = () if goods is None or goods[k] is None else (goods[k],)
                try:
                    outcomes.append((call(table[a], table[b], *extra), None))
                except Exception as exc:
                    outcomes.append((None, f'{type(exc).__name__}: {exc}'))
            return outcomes

        def compare_content_pairs(batch):
            """Outcomes for content pairs, through the exact GPU prefilter when
            one is open. Every content-pair path comes here: exhaustive blocks,
            retrieval shortlist batches and content-failure retries."""
            nonlocal prefilter, gpu
            if not batch:
                return []
            started = time.perf_counter()
            outcomes = None
            if prefilter is not None:
                from ..compute.match import NotExact
                try:
                    outcomes = prefilter.outcomes(batch, lambda pairs, goods: run(pairs, refs, goods))
                except (NotExact, MemoryError, RuntimeError, OSError) as exc:
                    # Never a negative: the batch is redone on the CPU path,
                    # and every later batch with it.
                    state['prefilter'].update(active=False,
                                              fallback=f'{type(exc).__name__}: {exc}')
                    prefilter = None
                    gpu.close()
                    gpu = None
            if outcomes is None:
                outcomes = run(batch, refs)
            timing['batches'] += 1
            timing['pairs'] += len(batch)
            timing['seconds'] = round(timing['seconds'] + time.perf_counter() - started, 3)
            timing['pairs_per_second'] = round(timing['pairs'] / timing['seconds'], 1) \
                if timing['seconds'] else None
            if prefilter is not None:
                state['prefilter']['stats'] = prefilter.stats
            return outcomes

        def body_of(value):
            return json.dumps({'hits': value} if compare is not None else {'stats': value})

        def record_content(batch, outcomes, *, keep_negatives):
            """Store each content outcome and materialise its matches."""
            put, forget = [], []
            for pair, (value, error) in zip(batch, outcomes):
                state['comparison_calls'] += 1
                if error is not None:
                    put.append((pair, FAILED, error))
                elif value:
                    body = body_of(value)
                    put.append((pair, MATCHED, body))
                    materialise(pair, body)
                elif keep_negatives:
                    put.append((pair, UNMATCHED, None))
                else:
                    forget.append(pair)
            pairstore.put(mid, put)
            pairstore.forget(mid, forget)

        def commit():
            recount()
            state['remaining'] = state['total'] - state['completed']
            state['status'] = ('complete' if state['remaining'] == 0 and not gaps
                               and not state['refused_panels']['n_panels']
                               and not state.get('retrieval', {}).get('owners_unavailable')
                               else 'partial')
            db.execute('UPDATE state SET body=? WHERE id=1', (json.dumps(state),))
            db.execute('COMMIT')
            if progress:
                progress(dict(state))

        row_table = {i: rows[i] for i in range(len(rows))}
        # Exact identity first: linear in panels, and the only comparison a
        # text-refused panel receives. Row-level: these pairs need no store.
        if not state['exact_identity']['done']:
            exact_table = row_table if compare is not None else {
                i: content_ref(rows[i]) for pair in exact for i in pair}
            outcomes = run(exact, exact_table)
            db.execute('BEGIN IMMEDIATE')
            for (a, b), (value, error) in zip(exact, outcomes):
                state['comparison_calls'] += 1
                if error is not None:
                    db.execute('INSERT OR REPLACE INTO failures VALUES(?,?,?)', (a, b, error))
                elif value:
                    hits = value if compare is not None else [hit_record(rows[a], rows[b], s) for s in value]
                    db.execute('INSERT OR REPLACE INTO matches VALUES(?,?,?)', (a, b, json.dumps(hits)))
            state['exact_identity']['done'] = True
            commit()
        if retry_failed:
            pending = db.execute('SELECT a,b FROM failures ORDER BY a,b').fetchall()
            for start in range(0, len(pending), batch_size):
                batch = [tuple(pair) for pair in pending[start:start + batch_size]]
                exact_table = row_table if compare is not None else {
                    i: content_ref(rows[i]) for pair in batch for i in pair}
                outcomes = run(batch, exact_table)
                db.execute('BEGIN IMMEDIATE')
                for (a, b), (value, error) in zip(batch, outcomes):
                    state['comparison_calls'] += 1
                    if error is not None:
                        db.execute('UPDATE failures SET error=? WHERE a=? AND b=?', (error, a, b))
                        continue
                    db.execute('DELETE FROM failures WHERE a=? AND b=?', (a, b))
                    if value:
                        hits = value if compare is not None else [hit_record(rows[a], rows[b], s) for s in value]
                        db.execute('INSERT OR REPLACE INTO matches VALUES(?,?,?)', (a, b, json.dumps(hits)))
                commit()
            # Content failures are retried from a materialised list; the
            # outcomes table is mutated as they finish.
            pending = [pair for pair, _ in pairstore.with_status(mid, FAILED, members)]
            if mode == 'retrieval':
                listed = {tuple(p) for p in db.execute('SELECT a, b FROM shortlist WHERE ordinal < ?',
                                                       (state['cursor'],))}
                pending = [pair for pair in pending if pair in listed]
            for start in range(0, len(pending), batch_size):
                batch = pending[start:start + batch_size]
                outcomes = compare_content_pairs(batch)
                db.execute('BEGIN IMMEDIATE')
                record_content(batch, outcomes, keep_negatives=mode == 'retrieval')
                commit()

        def execute(candidates, *, keep_negatives):
            """Compare the candidates without a saved outcome. Caller commits."""
            known = pairstore.saved(mid, candidates)
            todo = [pair for pair in candidates if pair not in known]
            outcomes = compare_content_pairs(todo)
            db.execute('BEGIN IMMEDIATE')
            record_content(todo, outcomes, keep_negatives=keep_negatives)

        if mode == 'exhaustive':
            for block in blocks:
                if stop_after_batches is not None and batches >= stop_after_batches:
                    break
                saved_block = pairstore.block(mid, block['ga'], block['gb'], block['members'])
                if saved_block and saved_block[3]:
                    continue
                cursor, attempted = [0, 0, 1], 0
                if saved_block and saved_block[0] == block['ordering']:
                    cursor, attempted = saved_block[1], saved_block[2]
                enumerator = BlockEnumerator(block['tokens'], block['labs'],
                                             diagonal=block['diagonal'])
                sequence = block['sequence']
                while cursor[0] < 3 and (stop_after_batches is None or batches < stop_after_batches):
                    batch = []
                    for _ in range(batch_size):
                        pair, cursor = enumerator.next(cursor)
                        if pair is None:
                            break
                        x, y = sequence[pair[0]], sequence[pair[1]]
                        batch.append((min(x, y), max(x, y)))
                    execute(batch, keep_negatives=False)
                    attempted += len(batch)
                    pairstore.set_block(mid, block['ga'], block['gb'], block['members'],
                                        block['ordering'], cursor, attempted, cursor[0] >= 3)
                    commit()
                    batches += 1
        else:
            while state['cursor'] < content_total and (stop_after_batches is None or batches < stop_after_batches):
                batch = [(a, b) for a, b in db.execute(
                    'SELECT a, b FROM shortlist WHERE ordinal >= ? ORDER BY ordinal LIMIT ?',
                    (state['cursor'], batch_size))]
                execute(batch, keep_negatives=True)
                state['cursor'] += len(batch)
                commit()
                batches += 1
        state['matches'] = db.execute('SELECT COUNT(*) FROM matches').fetchone()[0]
        db.execute('BEGIN IMMEDIATE')
        commit()
        return state
    finally:
        if gpu is not None:
            gpu.close()
        if pool is not None:
            pool.close()
        if worker is not None:
            worker.close()
        db.close()


def prepare_population(manifests, labs=None) -> dict:
    """Rows in checkpoint order, with every screen applied and named.

    Eligible rows come first in their original order; rows refused by text
    eligibility follow, for the exact-identity pass. Row indices key a
    checkpoint's `matches`."""
    rows, sources, gaps = load_population(manifests, labs)
    rows, withheld = screen_shared_marks(rows)
    refused = screen_text_eligibility(rows)
    order = [i for i in range(len(rows)) if i not in refused] + sorted(refused)
    reasons = [refused.get(i) for i in order]
    rows = [rows[i] for i in order]
    return {'rows': rows, 'sources': sources, 'gaps': gaps, 'withheld': withheld,
            'refused': refused, 'reasons': reasons, 'n_eligible': len(rows) - len(refused),
            'exact': exact_identity_pairs(rows)}


def content_panels(rows, n_eligible, row_id):
    """Distinct eligible content ids in row order, with their rows, papers and labs."""
    members, rows_of, papers_of, labs_of = [], {}, {}, {}
    for index in range(n_eligible):
        pid = row_id[index]
        if pid not in rows_of:
            members.append(pid)
            rows_of[pid] = []
        rows_of[pid].append(index)
        papers_of.setdefault(pid, set()).add(rows[index]['paper'])
        labs_of.setdefault(pid, set()).update(rows[index].get('labs') or [])
    return members, rows_of, papers_of, labs_of


def retrieval_shortlist(rows, members, rows_of, papers_of, labs_of, refs, params=None, *,
                        workers=1, progress=None, scores_out=None):
    """(ranked [(priority, a, b, score)], coverage record) for content ids.

    The one shortlist path: `run_pairs` persists it, and
    `scripts/cross_retrieval_recall.py` measures it against past checkpoints."""
    from . import cross_retrieval
    owner_paper, paper_index = [], {}
    for pid in members:
        only = papers_of[pid]
        owner_paper.append(paper_index.setdefault(sorted(only)[0], len(paper_index))
                           if len(only) == 1 else -1)
    descriptors, unavailable = cross_retrieval.extract_all([refs[pid] for pid in members],
                                                           params, workers=workers, progress=progress)
    indexed, normal, mirrored = descriptors
    pairs, scores, stats = cross_retrieval.build_index_and_shortlist(
        indexed, normal, mirrored, owner_paper, params, progress=progress)
    if scores_out is not None:
        scores_out.update({tuple(sorted((members[x], members[y]))): v for (x, y), v in scores.items()})
    ranked = []
    for x, y in pairs:
        a, b = members[x], members[y]
        shared = bool(labs_of[a] & labs_of[b]) and papers_of[a] != papers_of[b]
        ranked.append((0 if shared else 1, min(a, b), max(a, b), scores.get((x, y), 0.0)))
    # Lab-priority pairs first; then source-major, so a source stays hot.
    ranked.sort()
    n = len(members)
    record = {**cross_retrieval.parameters_identity(params), 'built': True,
              'stats': stats, 'n_shortlisted': len(ranked),
              'n_priority': sum(1 for r in ranked if r[0] == 0),
              'content_pairs_total': n * (n - 1) // 2,
              'content_pairs_not_compared': n * (n - 1) // 2 - len(ranked),
              'owners_unavailable': [{'uid': rows[rows_of[members[i]][0]]['uid'], 'error': e}
                                     for i, e in unavailable],
              'measured_recall': cross_retrieval.MEASURED_RECALL}
    return ranked, record


def _build_shortlist(db, rows, members, rows_of, papers_of, labs_of, refs, params, workers, progress):
    """Retrieve, score and persist the shortlist; return its coverage record."""
    ranked, record = retrieval_shortlist(rows, members, rows_of, papers_of, labs_of, refs, params,
                                         workers=workers, progress=progress)
    db.execute('DELETE FROM shortlist')
    db.executemany('INSERT INTO shortlist VALUES(?,?,?,?,?)',
                   [(k, a, b, s, p) for k, (p, a, b, s) in enumerate(ranked)])
    return record


class InventoryMatcher:
    """Existing geometric verifier, with separately computed reflected features."""
    def __init__(self):
        from .image_analysis import _make_detector
        engine = _make_detector()
        if engine is None:
            raise RuntimeError('No keypoint detector; cross-paper comparisons unsearched')
        self.name, self.detector, self.norm, self.cv2 = engine
        from .feature_store import FeatureStore
        self.feature_store = FeatureStore({'engine': self.name, 'norm': int(self.norm)})

    # 64 entries, not the default 32: a pooled batch keeps ~20 source panels
    # hot while targets stream past (`_pooled`); the byte ceiling still binds.
    @byte_cache(max_entries=64)
    def _pixels(self, path, digest):
        from .shared_inventory import sha256
        if sha256(Path(path)) != digest:
            raise ValueError(f'Inventory pixels changed: {path}')
        gray = self.cv2.imread(path, self.cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f'Cannot decode inventory pixels: {path}')
        gray.flags.writeable = False
        return gray

    @byte_cache(max_entries=64)
    def _features(self, path, digest, reflected=False, text_path=None, text_sha=None):
        import numpy as np
        gray = self._pixels(path, digest)
        if reflected:
            gray = np.ascontiguousarray(gray[:, ::-1])
        from .text_regions import Eligibility
        record = None
        if text_path:
            payload = Path(text_path).read_bytes()
            if hashlib.sha256(payload).hexdigest() != text_sha:
                raise ValueError('Cross-paper text artifact changed')
            record = json.loads(payload)
        eligible = Eligibility(record, 'cross_paper')
        eligible.require()
        def compute():
            keys, descriptors = self.detector.detectAndCompute(gray, None)
            keys, descriptors = eligible.keypoints(keys, descriptors, flip=reflected)
            return np.float32([k.pt for k in keys]), descriptors
        features = self.feature_store.get(
            {'pixels': digest, 'reflected': reflected, 'text': text_sha,
             'policy': eligible.mode}, compute)
        return gray, features, eligible.valid(flip=reflected)

    def compare_content(self, a, b, good=None):
        """Per-orientation match statistics for two content references.

        Reads only `image_path`, `pixel_sha256` and `text_regions`, so a
        result is a function of content and is stored by it (`pair_store`).
        `good` ({reflected: survivor arrays}, from the exact accelerator
        prefilter) replaces the 2-NN search `_match_once` would run;
        everything after it is unchanged."""
        from .image_analysis import _match_once
        import numpy as np
        found = []
        ga = self._pixels(a['image_path'], a['pixel_sha256'])
        gb = self._pixels(b['image_path'], b['pixel_sha256'])
        exact = ga.shape == gb.shape and np.array_equal(ga, gb)
        for reflected in (False, True):
            if exact:
                # This proves equality only of the recorded analysis pixels.
                # It does not promote grayscale PNG equality to original-byte
                # identity, nor require keypoints in a flat image.
                h, w = ga.shape
                stats = {'verification': 'decoded_analysis_pixels_identical',
                         'affine': [[1., 0., 0.], [0., 1., 0.]], 'scale': 1.,
                         'rotation_deg': 0., 'n_inliers': 0,
                         'inlier_box_a': [0, 0, w, h], 'inlier_box_b': [0, 0, w, h],
                         'matched_frac_a': 1., 'matched_frac': 1.,
                         'source_dimensions': [[w, h], [w, h]],
                         'panel_px_a': [w, h], 'panel_px_b': [w, h],
                         'review_annotations': [{'reason': 'analysis_pixel_identity',
                             'detail': 'Identical analysis pixels; shared templates, flat fields and source redeliveries remain review context.'}]}
            else:
                ra, rb = a.get('text_regions') or {}, b.get('text_regions') or {}
                ga, fa, va = self._features(a['image_path'], a['pixel_sha256'],
                    text_path=ra.get('path'), text_sha=ra.get('sha256'))
                gb, fb, vb = self._features(b['image_path'], b['pixel_sha256'], reflected,
                    text_path=rb.get('path'), text_sha=rb.get('sha256'))
                given = None
                if good is not None:
                    from ..compute.match import as_dmatches
                    given = as_dmatches(good[reflected])
                stats = _match_once(fa, fb, (ga.shape[1], ga.shape[0]),
                                (gb.shape[1], gb.shape[0]), self.norm, self.cv2,
                                gray_a=ga, gray_b=gb, valid_a=va, valid_b=vb, good=given)
            if stats:
                stats['flip'] = reflected
                stats['coordinate_system_b'] = 'horizontally_reflected_pixels' if reflected else 'original_pixels'
                found.append(stats)
            if exact:
                break
        return found

    def __call__(self, a, b):
        return [hit_record(a, b, stats) for stats in self.compare_content(a, b)]
