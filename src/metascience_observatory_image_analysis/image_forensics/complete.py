"""Explicit deterministic complete-profile policy and immutable population snapshot.

A population snapshot is not a claim that its sources or stages are complete.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REQUIRED = {'include_supplements': True, 'copy_move': True, 'clone_engine': 'hybrid',
            'rendered_regions': True, 'hires_pixels': True, 'max_panels': 0,
            'max_pairs': 0, 'ai_screening': False, 'ai_adjudication': False,
            'cross_paper': 'exhaustive'}


#: `off` is the complete profile WITHOUT the within-panel clone tier (Dan,
#: 2026-09-25: author runs on "the old stack of techniques, the stack that
#: isn't prone to blowup"). It is a declared profile, recorded as
#: copy_move=False in coverage and in the acceptance record it must match,
#: never a silent omission: clone search is reported as not run by choice.
CLONE_ENGINES = {"hybrid", "hybrid_core", "legacy", "off"}

#: `exhaustive` compares every cross-paper pair (the default). `retrieval`
#: verifies only pairs a descriptor index shortlists, with the shortlist's
#: parameters and MEASURED recall recorded in coverage (`cross_retrieval`).
#: It is a different profile, so it needs an acceptance record of its own.
CROSS_PAPER_MODES = ("exhaustive", "retrieval")


def complete_options(overrides: dict | None = None, *, clone_engine="hybrid",
                     cross_paper="exhaustive") -> dict:
    if clone_engine not in CLONE_ENGINES:
        raise ValueError(f"Unknown clone engine: {clone_engine}")
    if cross_paper not in CROSS_PAPER_MODES:
        raise ValueError(f"Unknown cross-paper mode: {cross_paper}")
    required = {**REQUIRED, "clone_engine": clone_engine, "cross_paper": cross_paper}
    if clone_engine == "off":
        required["copy_move"] = False
    for key, value in (overrides or {}).items():
        if key in required and value != required[key]:
            raise ValueError(f'complete profile requires {key}={required[key]!r}; got {value!r}')
    return {**(overrides or {}), **required}


def snapshot_population(corpus: Path, manifests: list[Path], destination: Path,
                        *, expected_count: int | None = None) -> dict:
    """Freeze selection before any retrieval; retain each prior budget limitation."""
    from .shared_inventory import sha256
    papers, sources = {}, []
    for manifest in manifests:
        source = str(manifest.relative_to(corpus))
        sources.append({'path': source, 'sha256': sha256(manifest)})
        for line in manifest.read_text().splitlines():
            row = json.loads(line)
            name = row['rel_dir']
            directory = (corpus / name).resolve()
            if not directory.is_relative_to(corpus.resolve()):
                raise ValueError(f'Paper outside corpus: {name}')
            paper = papers.setdefault(name, {'paper': name, 'previous_runs': [], 'previously_capped': []})
            if source not in paper['previous_runs']:
                paper['previous_runs'].append(source)
            if row.get('truncated_by_budget') and source not in paper['previously_capped']:
                paper['previously_capped'].append(source)
    if expected_count is not None and len(papers) != expected_count:
        raise ValueError(f'Selection has {len(papers)} papers; expected {expected_count}')
    for name, row in papers.items():
        directory = corpus / name
        # Source inventories are recorded independently: XML-only is not absent.
        files = sorted(p.name for p in directory.iterdir() if p.is_file()
                       and p.suffix.lower() in {'.pdf', '.xml', '.html', '.htm'}) if directory.is_dir() else []
        row['source_files_at_selection'] = files
        row['source_status'] = ('pdf_present' if any(p.lower().endswith('.pdf') for p in files)
                                else 'markup_only' if files else 'missing_sources')
    population = sorted(papers.values(), key=lambda x: x['paper'])
    identity = {'selection_manifests': sources, 'papers': population}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    result = {**identity, 'schema_version': 1, 'population_sha256': fingerprint,
              'selected': len(population), 'created_at': datetime.now(timezone.utc).isoformat(),
              'corpus': str(corpus.resolve()), 'profile': complete_options(),
              'status': 'selected_not_analyzed', 'ai_calls': 0}
    if destination.exists():
        saved = json.loads(destination.read_text())
        if saved['population_sha256'] != fingerprint:
            raise ValueError('Snapshot exists with different selection; never overwrite it')
        return saved
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as stream:
        json.dump(result, stream, indent=2)
    return result


def execution_environment() -> dict:
    """Numerical implementations are part of an evaluated/resumable run."""
    import platform
    import cv2
    import numpy
    import scipy
    return {'python': platform.python_version(), 'opencv': cv2.__version__,
            'numpy': numpy.__version__, 'scipy': scipy.__version__}


def require_acceptance(path: Path, *, clone_engine="hybrid", cross_paper="exhaustive") -> dict:
    """Require measured acceptance or an explicit, version-bound operator override."""
    from .retain import detector_fingerprint
    gate = json.loads(path.read_text())
    if gate.get('detector_fingerprint') != detector_fingerprint():
        raise ValueError('Acceptance report belongs to a different detector')
    if gate.get('execution_environment') != execution_environment():
        raise ValueError('Acceptance report belongs to a different or unrecorded numerical environment')
    if gate.get('profile') != complete_options(clone_engine=clone_engine, cross_paper=cross_paper):
        raise ValueError('Acceptance report belongs to a different or unrecorded complete profile')
    authorization = gate.get('authorization')
    if authorization is not None:
        from .text_regions import rollout_status
        if (not isinstance(authorization, dict)
                or authorization.get('type') != 'operator_override'
                or authorization.get('approved') is not True
                or any(not isinstance(authorization.get(key), str) or not authorization[key].strip()
                       for key in ('approved_by', 'approved_at', 'reason'))
                or gate.get('scientific_acceptance') != 'incomplete'
                or not isinstance(gate.get('known_limitations'), list)
                or not gate['known_limitations']):
            raise ValueError('Invalid or undocumented operator rollout authorization')
        if gate.get('text_exclusion') != rollout_status()['policies']:
            raise ValueError('Operator authorization belongs to a different text-exclusion policy')
        # Retain this record verbatim in coverage.json. It permits execution;
        # it does not mark any failed/unmeasured scientific stage as passed.
        return gate
    required = ('planted_localization', 'biofors', 'rsiid', 'viewer', 'full_stack', 'pilot', 'zero_ai')
    for stage in required:
        if gate.get('stages', {}).get(stage, {}).get('status') != 'passed':
            raise ValueError(f'Acceptance stage not passed: {stage}')
    from .shared_inventory import sha256
    for stage in required:
        evidence = gate['stages'][stage].get('evidence', [])
        if not evidence:
            raise ValueError(f'Acceptance stage has no evidence: {stage}')
        for row in evidence:
            artifact = (path.parent / row['path']).resolve()
            if not artifact.is_file() or sha256(artifact) != row['sha256']:
                raise ValueError(f'Acceptance evidence missing or changed: {stage}')
    families = gate['stages']['planted_localization'].get('families', {})
    expected = {'translation', 'arbitrary_rotation', 'right_angle_rotation', 'reflection',
                'resize_quarter', 'resize_four', 'crop', 'combined', 'jpeg',
                'small_strip', 'large_lane', 'multiple_copies'}
    for modality in ('blot', 'microscopy'):
        for family in expected:
            measurement = families.get(modality, {}).get(family, {})
            total = measurement.get('total', 0)
            localized = measurement.get('both_mask_iou_at_least_half', 0)
            if type(total) is not int or type(localized) is not int or not 0 <= localized <= total:
                raise ValueError(f'Invalid localization denominator: {modality}/{family}')
            if total < 10 or localized / total < .9:
                raise ValueError(f'Localization acceptance below 90%: {modality}/{family}')
    calls = gate['stages']['zero_ai'].get('calls')
    if type(calls) is not int or calls != 0:
        raise ValueError('Zero-AI acceptance has no observed zero call count')
    return gate


def _save(path, body):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(body, indent=2, default=str))
    temporary.replace(path)


def _delivery_gaps(manifest: Path, *, kind: str, expected_sha: str | None = None) -> list[dict]:
    """Verify local deliveries, not just a provider's saved success count."""
    from .shared_inventory import sha256
    try:
        if expected_sha is not None and sha256(manifest) != expected_sha:
            return [{'reason': 'retrieval manifest changed', 'manifest': str(manifest)}]
        data = json.loads(manifest.read_text())
        rows = data.get('files' if kind == 'supplement' else 'figures')
        if not isinstance(rows, list):
            return [{'reason': 'delivery inventory absent', 'manifest': str(manifest)}]
        gaps = []
        for row in rows:
            if kind != 'supplement' and row.get('status') != 'ok':
                continue
            name = row.get('file') or row.get('filename') or row.get('local_name')
            file = (manifest.parent / name).resolve() if isinstance(name, str) and name else None
            if file is None or not file.is_relative_to(manifest.parent.resolve()):
                gaps.append({'reason': 'delivery path absent or outside source directory', 'file': name})
            elif not file.is_file():
                gaps.append({'reason': 'delivery missing', 'file': name})
            elif not row.get('sha256'):
                gaps.append({'reason': 'delivery hash absent', 'file': name})
            elif sha256(file) != row['sha256']:
                gaps.append({'reason': 'delivery bytes changed', 'file': name})
        return gaps
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        return [{'reason': 'retrieval manifest unreadable', 'manifest': str(manifest), 'detail': str(exc)}]


def supplement_retrieval_gaps(result: dict) -> list[dict]:
    if result.get('status') not in {'ok', 'none_found'}:
        return [{'reason': 'supplement retrieval unfinished', **result}]
    if not result.get('manifest') or not result.get('manifest_sha256'):
        return [{'reason': 'supplement retrieval evidence absent'}]
    return _delivery_gaps(Path(result['manifest']), kind='supplement', expected_sha=result['manifest_sha256'])


def supplement_download_command(request: Path, corpus: Path) -> list[str]:
    """One deterministic, legal-only retrieval command for execution and preflight."""
    import sys
    return [sys.executable, '-m', 'fetchpdf_grey', '--legal-only',
            '--csv', str(request), '--output-dir', str(corpus),
            '--make-subfolder', '--on-existing', 'supplement',
            '--pull-supplementary', '--refresh-supplementary', '--workers', '1']


def fetch_supplements(corpus: Path, paper: str, workspace: Path) -> dict:
    """Use fetchpdf-grey's legal-only deterministic supplementary routes, recording their manifest.

    A one-record batch activates the existing-record supplement policy. No
    retrieval-agent or LLM option is supplied. A subprocess exit is not coverage.
    """
    import csv
    import subprocess
    from ..paper_metadata import doi_of
    doi = doi_of(corpus / paper)
    if not doi:
        return {'status': 'unresolved_identifier', 'paper': paper}
    request = workspace / 'request.csv'
    with request.open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['DOI'])
        writer.writerow([doi])
    log = workspace / 'fetch.log'
    try:
        with log.open('w') as stream:
            result = subprocess.run(supplement_download_command(request, corpus),
                                    stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                    timeout=1500, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'status': 'unfinished', 'reason': f'{type(exc).__name__}: {exc}', 'log': str(log)}
    manifest = corpus / paper / f'{paper}_supplementary_info.json'
    if result.returncode != 0:
        return {'status': 'unfinished', 'returncode': result.returncode, 'log': str(log)}
    if not manifest.is_file():
        return {'status': 'manifest_absent', 'returncode': result.returncode, 'log': str(log)}
    try:
        data = json.loads(manifest.read_text())
    except (OSError, ValueError) as exc:
        return {'status': 'manifest_unreadable', 'reason': str(exc), 'log': str(log)}
    from .shared_inventory import sha256
    return {'status': data.get('status', 'unknown'), 'returncode': result.returncode,
            'manifest': str(manifest), 'declared': data.get('declared'),
            'manifest_sha256': sha256(manifest),
            'files': data.get('files'), 'skipped': data.get('skipped'), 'log': str(log)}


def local_retrieval_evidence(paper: Path) -> tuple[dict, dict]:
    """Read delivered-source evidence without holding analysis for network retries.

    Missing manifests remain unmeasured coverage. This does not claim that an
    absent supplement or figure route was searched successfully.
    """
    from .shared_inventory import sha256

    def read(path):
        try:
            data = json.loads(path.read_text())
            if not isinstance(data, dict):
                raise ValueError('manifest is not an object')
            return {**data, 'status': data.get('status', 'unknown'),
                    'manifest': str(path), 'manifest_sha256': sha256(path),
                    'retrieval_action': 'existing_evidence_only'}
        except (OSError, ValueError) as exc:
            return {'status': 'unfinished', 'retrieval_action': 'existing_evidence_only',
                    'reason': f'No usable retrieval evidence: {exc}'}

    supplement = read(paper / f'{paper.name}_supplementary_info.json')
    figures = {route: read(paper / f'{route}_figures' / 'manifest.json')
               for route in ('pmc', 'publisher')}
    return supplement, figures


from .image_resources import managed_run


@managed_run
def run_complete(snapshot_path: Path, acceptance_path: Path, *, jobs=1,
                 timeout_s=1800, pair_timeout_s=60, labs: dict | None = None,
                 refresh_sources=True, progress=print, clone_engine="hybrid",
                 cross_paper="exhaustive", pair_store: Path | None = None) -> dict:
    """Run new retained deterministic analyses, then immutable cross-paper work.

    Narrow commands retain their historical defaults. This entry point exposes
    no switch that disables a required stage or enables AI. `cross_paper`
    selects exhaustive enumeration or measured-recall retrieval; either way
    pair results are kept by content in `pair_store` (default: beside the
    snapshot), so a later snapshot with added papers, or a detector edit
    outside the pair matcher, reuses every comparison already made.
    """
    import shutil
    from .exhaustive_pairs import run_pairs
    from .frozen_code import current as frozen_code
    from .retain import detector_fingerprint
    from .shared_inventory import read_inventory
    from .sweep import run_sweep
    gate = (require_acceptance(acceptance_path) if clone_engine == "hybrid" and cross_paper == "exhaustive" else
            require_acceptance(acceptance_path, clone_engine=clone_engine, cross_paper=cross_paper))
    profile = complete_options(clone_engine=clone_engine, cross_paper=cross_paper)
    snapshot = json.loads(snapshot_path.read_text())
    corpus = Path(snapshot['corpus'])
    workspace = snapshot_path.parent
    pair_store = Path(pair_store) if pair_store else workspace / 'cross_pair_store.sqlite'
    snapshot_id = snapshot['population_sha256']
    identity = {k: snapshot[k] for k in ('selection_manifests', 'papers')}
    if hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() != snapshot_id:
        raise ValueError('Population snapshot changed')
    for row in snapshot['papers']:
        if not (corpus / row['paper']).resolve().is_relative_to(corpus.resolve()):
            raise ValueError('Population paper escapes corpus')
    for name, identifiers in (labs or {}).items():
        if not isinstance(identifiers, list) or any(not isinstance(i, str) or not i.strip() for i in identifiers):
            raise ValueError(f'Lab mapping for {name} must be a list of nonempty verified lab IDs')
    labs = {name: identifiers for name, identifiers in (labs or {}).items()
            if name in {row['paper'] for row in snapshot['papers']} and identifiers}
    labs_sha = hashlib.sha256(json.dumps(labs, sort_keys=True).encode()).hexdigest()
    environment = execution_environment()
    retrieval_mode = 'refresh' if refresh_sources else 'available_sources'
    configuration_sha = hashlib.sha256(json.dumps(
        {'environment': environment, 'profile': profile,
         'retrieval_mode': retrieval_mode}, sort_keys=True).encode()).hexdigest()
    run_id = f"complete_{snapshot_id[:12]}_{detector_fingerprint()[:12]}_{labs_sha[:8]}_{configuration_sha[:8]}"
    run_root = workspace / run_id
    run_root.mkdir(exist_ok=True)
    report_path = run_root / 'coverage.json'
    report = {'run_id': run_id, 'population_sha256': snapshot_id,
              'selected': len(snapshot['papers']), 'profile': profile,
              'execution_environment': environment, 'retrieval_mode': retrieval_mode,
              'acceptance': gate, 'status': 'partial',
              # Which tree executed this run (frozen_code.current()): the
              # acceptance names a detector fingerprint, and only a frozen
              # snapshot guarantees every child ran that fingerprint.
              'frozen_code': frozen_code(), 'papers': {
                  row['paper']: {'previously_capped': row['previously_capped'],
                      'retrieval': {'status': 'pending'}, 'figure_retrieval': {},
                      'detection': 'pending', 'cross_inventory': 'pending'}
                  for row in snapshot['papers']}, 'ai_calls': 0,
              'cross_paper': {'status': 'pending'}}
    # A killed acquisition must still reconcile every selected paper. Delivery
    # ledgers permit resumption, but alone leave no visible population report.
    _save(report_path, report)
    for selected in snapshot['papers']:
        name = selected['paper']
        paper_work = run_root / 'papers' / name
        paper_work.mkdir(parents=True, exist_ok=True)
        retrieval = paper_work / 'retrieval.json'
        figures_path = paper_work / 'figure_retrieval.json'
        if refresh_sources:
            if not retrieval.exists() or supplement_retrieval_gaps(json.loads(retrieval.read_text())):
                _save(retrieval, fetch_supplements(corpus, name, paper_work))
            if not figures_path.exists() or figure_retrieval_gaps(json.loads(figures_path.read_text())):
                _save(figures_path, fetch_figure_sources(corpus / name))
        else:
            supplement, figures = local_retrieval_evidence(corpus / name)
            _save(retrieval, supplement)
            _save(figures_path, figures)
        report['papers'][name] = {'previously_capped': selected['previously_capped'],
                                 'retrieval': json.loads(retrieval.read_text()),
                                 'figure_retrieval': json.loads(figures_path.read_text()),
                                 'detection': 'pending', 'cross_inventory': 'pending'}
        _save(report_path, report)
        progress(f'{name}: supplements {report["papers"][name]["retrieval"]["status"]}')
    _save(report_path, report)
    report['lab_priority'] = {'mapped_papers': len(labs or {}),
                              'unmapped_papers': len(set(report['papers']) - set(labs or {})),
                              'basis': 'operator-supplied verified lab IDs' if labs else 'lab identities unavailable'}
    report['sweep'] = run_sweep(corpus, sweep_id=run_id,
        papers=[p['paper'] for p in snapshot['papers']], include_supplements=True,
        copy_move=clone_engine != "off",
        clone_engine="legacy" if clone_engine == "off" else clone_engine,
        rendered_regions=True, hires_pixels=True,
        max_panels=0, max_pairs=0, jobs=jobs, timeout_s=timeout_s,
        segment_montages=True, furniture_pass=False, render_exhibits=True,
        # The cross-paper stage below reads every paper's inventory; each is
        # cleared here only once its frozen copy exists (panel_reclaim).
        keep_inventory=True)
    from . import panel_reclaim
    snapshot_level = panel_reclaim.level_from_env()
    report['snapshot_cleanup'] = {'level': snapshot_level, 'inventories_cleared': 0,
                                  'freed_bytes': 0, 'errors': []}
    manifests = []
    sweep_rows = {}
    manifest_path = corpus / '.image_track/sweeps' / run_id / 'manifest.jsonl'
    if manifest_path.is_file():
        for line in manifest_path.read_text().splitlines():
            row = json.loads(line)
            sweep_rows[row['rel_dir']] = row
    selection_path = manifest_path.with_name('sweep.json')
    if selection_path.is_file():
        selected_run = json.loads(selection_path.read_text())
        for name in selected_run.get('selection', {}).get('skipped_done_papers', []):
            # run_sweep already verifies input digests, detector and all STAMP
            # flags before reusing a result. Do not reinterpret that as unrun.
            sweep_rows.setdefault(name, {'outcome': 'reused'})
    for name, record in report['papers'].items():
        row = sweep_rows.get(name, {})
        record['detection'] = row.get('outcome', 'unfinished')
        source = corpus / name / 'panels/inventory/manifest.json'
        try:
            if row.get('outcome') not in {'ran', 'reused'}:
                raise ValueError(f'New run did not complete: {record["detection"]}')
            findings = json.loads((corpus / name / 'image_duplication_findings.json').read_text())
            record['unfinished_stages'] = detection_gaps(findings, clones_expected=clone_engine != "off")
            reference = findings.get('shared_inventory')
            if not reference or not reference.get('sha256'):
                raise ValueError('Selected detection has no shared inventory reference')
            cleared = panel_reclaim.read_tombstone(corpus / name)
            frozen = run_root / 'inventories' / name / reference['sha256']
            if not source.exists() and cleared:
                if cleared.get('manifest_sha256') == reference['sha256'] and (frozen / 'manifest.json').is_file():
                    # Cleared by an earlier pass of THIS run after freezing.
                    source = frozen / 'manifest.json'
                else:
                    record['cross_inventory'] = 'cleared'
                    record['inventory_error'] = ('inventory removed to save disk '
                                                 f'(run {cleared.get("run_id")}); re-detect this paper')
                    continue
            inventory = read_inventory(source)
            if inventory['manifest_sha256'] != reference['sha256']:
                raise ValueError('Inventory does not match selected detection evidence')
            if inventory['detector_fingerprint'] != detector_fingerprint():
                raise ValueError('Inventory belongs to another detector')
            destination = run_root / 'inventories' / name / inventory['manifest_sha256']
            if not destination.exists():
                shutil.copytree(source.parent, destination)
            # Content verification happens again against the frozen copy.
            read_inventory(destination / 'manifest.json')
            manifests.append(destination / 'manifest.json')
            record['cross_inventory'] = 'ready'
            record['inventory_gaps'] = inventory['gaps']
            record['image_exclusions'] = inventory['exclusions']
            if snapshot_level != 'off' and (corpus / name / 'panels/inventory').is_dir():
                done = panel_reclaim.clear_inventory(corpus / name, run_id=run_id)
                if done['status'] == 'applied':
                    report['snapshot_cleanup']['inventories_cleared'] += 1
                    report['snapshot_cleanup']['freed_bytes'] += done['freed_bytes']
                else:
                    report['snapshot_cleanup']['errors'].append({'paper': name, **done})
        except (OSError, ValueError, KeyError) as exc:
            record['cross_inventory'] = 'unfinished'
            record['inventory_error'] = str(exc)
    _save(report_path, report)
    from .shared_inventory import sha256
    inventory_revision = hashlib.sha256(json.dumps([sha256(p) for p in manifests]).encode()).hexdigest()
    cross_root = run_root / 'cross' / inventory_revision
    cross_root.mkdir(parents=True, exist_ok=True)
    report['inventory_revision'] = inventory_revision
    report['cross_checkpoint'] = str(cross_root / 'cross_pairs.sqlite')
    report['cross_progress_path'] = str(cross_root / 'progress.json')
    report['cross_pair_store'] = str(pair_store)
    _save(report_path, report)
    def cross_progress(state):
        report['cross_paper'] = state
        # A corpus-sized delivery ledger must not be rewritten for every small
        # pair batch. This compact, atomic report is the live count surface;
        # the full report is checkpointed at stage boundaries/cancellation.
        _save(Path(report['cross_progress_path']), {
            'run_id': run_id, 'inventory_revision': inventory_revision,
            'checkpoint': report['cross_checkpoint'],
            **{key: state[key] for key in ('mode', 'total', 'attempted', 'completed', 'failed',
                'remaining', 'comparison_calls', 'status', 'ai_calls',
                'refused_panels', 'exact_identity', 'content') if key in state},
            **({'retrieval': {k: v for k, v in state['retrieval'].items() if k != 'owners_unavailable'}}
               if state.get('retrieval') else {})})
        progress(f'Cross-paper: {state["completed"]}/{state["total"]} completed; '
                 f'{state["remaining"]} remaining')
    try:
        report['cross_paper'] = run_pairs(manifests, cross_root / 'cross_pairs.sqlite', labs=labs, retry_failed=True,
                                        timeout_s=pair_timeout_s, progress=cross_progress,
                                        mode=cross_paper, store=pair_store)
        cross_progress(report['cross_paper'])
    except Exception as exc:
        # Durable committed batches remain in the checkpoint. A setup/resource
        # failure must still produce a coverage report, never an empty negative.
        report['cross_paper'] = {**report['cross_paper'], 'status': 'unfinished',
                                 'error': f'{type(exc).__name__}: {exc}',
                                 'checkpoint': report['cross_checkpoint']}
    except BaseException:
        _save(report_path, report)
        raise
    incomplete = [name for name, row in report['papers'].items()
                  if row['detection'] not in {'ran', 'reused'} or row['cross_inventory'] != 'ready'
                  or row.get('inventory_gaps') or row.get('unfinished_stages')
                  or supplement_retrieval_gaps(row['retrieval'])
                  or figure_retrieval_gaps(row['figure_retrieval'])]
    from .complete_export import export_matches
    try:
        report['cross_publication'] = export_matches(corpus, cross_root / 'cross_pairs.sqlite', cross_root)
    except Exception as exc:
        report['cross_publication'] = {'status': 'unfinished', 'error': f'{type(exc).__name__}: {exc}'}
    report['unfinished_papers'] = incomplete
    report['status'] = 'complete' if not incomplete and report['cross_paper']['status'] == 'complete' and report['cross_publication'].get('status') != 'unfinished' else 'partial'
    _save(report_path, report)
    return report


def detection_gaps(findings: dict, *, clones_expected: bool = True) -> list[dict]:
    """A finished child does not mean its searches or extraction finished.

    With `clones_expected=False` (the declared `off` profile) the clone tier's
    absence is the profile, not an unfinished stage; it is still named in the
    findings' own `tiers_not_run`."""
    gaps = [t for t in (findings.get('tiers_not_run') or [])
            if clones_expected or (t.get('tier') if isinstance(t, dict) else t) != 'intra_panel_clone']
    for consumer, coverage in (findings.get('text_exclusion_coverage') or {}).items():
        if coverage.get('status') == 'incomplete':
            gaps.append({'stage': 'text_eligibility', 'consumer': consumer,
                         'reason': 'required text eligibility incomplete', **coverage})
    for record in (findings.get('clone_coverage') or []) if clones_expected else []:
        if not record.get('searched') or not record.get('complete'):
            gaps.append({'stage': 'within_panel', **record})
    if clones_expected and not findings.get('clone_coverage'):
        gaps.append({'stage': 'within_panel', 'reason': 'search coverage absent'})
    for document in findings.get('documents') or []:
        if document.get('error') or document.get('truncated'):
            gaps.append({'stage': 'extraction', **document})
    if findings.get('truncated_by_budget'):
        gaps.append({'stage': 'extraction', 'reason': 'panel budget reached'})
    unresolved = {'visibility_unresolved', 'undecodable', 'pixels_unavailable', 'lfs_stub',
                  'unreadable_container', 'nested_container_skipped', 'inline_image', 'inline_inventory_failed'}
    for record in findings.get('excluded') or []:
        if record.get('skip_reason', record.get('reason')) in unresolved:
            gaps.append({'stage': 'extraction', **record})
    for reason, count in (findings.get('n_skipped') or {}).items():
        if count and (reason in unresolved or reason.startswith(('undecoded_', 'decode_errors_'))):
            gaps.append({'stage': 'extraction', 'reason': reason, 'count': count})
    for warning in findings.get('caveats') or []:
        if 'budget' in warning.lower() or 'failed' in warning.lower():
            gaps.append({'stage': 'search', 'reason': warning})
    return gaps


def fetch_figure_sources(paper: Path) -> dict:
    """Fetch missing alternate figure deliveries; preserve every route outcome."""
    from . import pmc_figures, publisher_figures
    result = {}
    for name, module in (("pmc", pmc_figures), ("publisher", publisher_figures)):
        try:
            existing = module.read_manifest(paper)
            directory = paper / f'{name}_figures'
            missing = _delivery_gaps(directory / 'manifest.json', kind='figure') if existing else []
            retry = bool(existing and (missing or existing.get('n_failed') or existing.get('refusal')))
            manifest = module.fetch_figures(paper, force=retry)
            from .shared_inventory import sha256
            result[name] = {'n_ok': manifest.get('n_ok', 0), 'n_failed': manifest.get('n_failed', 0),
                            'refusal': manifest.get('refusal'), 'route_status': manifest.get('route_status'),
                            'manifest': str(directory / 'manifest.json'),
                            'manifest_sha256': sha256(directory / 'manifest.json')}
        except Exception as exc:
            result[name] = {'status': 'unfinished', 'error': f'{type(exc).__name__}: {exc}'}
    return result


def figure_retrieval_gaps(result: dict) -> list[dict]:
    """A route refusal is recorded separately from an observed empty delivery."""
    gaps = []
    for route, row in result.items():
        if row.get('status') == 'unfinished' or row.get('n_failed') or row.get('refusal'):
            gaps.append({'route': route, **row})
        if not row.get('manifest') or not row.get('manifest_sha256'):
            gaps.append({'route': route, 'reason': 'figure retrieval evidence absent'})
        else:
            gaps.extend({'route': route, **gap} for gap in _delivery_gaps(
                Path(row['manifest']), kind='figure', expected_sha=row['manifest_sha256']))
    if not result:
        gaps.append({'reason': 'figure retrieval outcomes absent'})
    return gaps
