"""Frozen, nonpublishing context/fallback comparison using production validation.

The input manifest is a list of {id, reference, packet, record, assets}. Reference
labels and saved model decisions never enter the new model inputs. An original
and repaired packet use the same current prompt/validator to isolate context.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

from ..atomicio import atomic_write_text
from ..image_review import _within_items
from . import screening as S
from .pair_context import incomplete_read


def freeze_assets(packet: dict, directory: Path) -> dict:
    packet = deepcopy(packet)
    replacements = {}
    for rec in [*packet.get('attachments', []), *packet.get('panels', []), *packet.get('figures', [])]:
        path = Path(rec['path'])
        if not path.is_file():
            continue
        data = path.read_bytes(); sha = hashlib.sha256(data).hexdigest()
        if rec.get('sha256') and rec['sha256'] != sha:
            raise ValueError(f"Evidence changed before freezing: {path}")
        target = directory / f'{sha}{path.suffix}'
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists(): target.write_bytes(data)
        replacements[str(path)] = str(target)
    def replace(value):
        if isinstance(value, dict): return {k:replace(v) for k,v in value.items()}
        if isinstance(value, list): return [replace(v) for v in value]
        return replacements.get(value,value) if isinstance(value,str) else value
    return replace(packet)


def summarize(rows: list[dict], references: dict) -> dict:
    results = {}
    for key in sorted({(r['variant'],r['reviewer']) for r in rows}):
        selected=[r for r in rows if (r['variant'],r['reviewer'])==key]
        def terminal(r,decision):
            return (r['final'].get('validated') is True and r['final'].get('decision')==decision
                    and r['final'].get('confidence') in ('medium','high'))
        results['/'.join(key)]={
            'evaluations':len(selected), 'unique_cases':len({r['id'] for r in selected}),
            'reference_evaluations':dict(Counter(references[r['id']] for r in selected)),
            'false_issues':sum(references[r['id']]=='innocuous' and terminal(r,'issue') for r in selected),
            'false_clearances':(sum(references[r['id']]=='issue' and terminal(r,'innocuous') for r in selected)
                                if any(references[r['id']]=='issue' for r in selected) else None),
            'correct_terminal':sum(terminal(r,references[r['id']]) for r in selected),
            'unresolved_or_invalid':sum(not terminal(r,'issue') and not terminal(r,'innocuous') for r in selected),
            'delivery_failures':sum(a.get('images_delivered') is False for r in selected for a in r['attempts']),
            'missing_evidence':sum(a.get('terminal_evidence_block')=='missing_evidence' for r in selected for a in r['attempts']),
            'wall_seconds':sum(a.get('wall_seconds') or 0 for r in selected for a in r['attempts']),
            'input_tokens':sum(a.get('input_tokens') or 0 for r in selected for a in r['attempts']),
            'output_tokens':sum(a.get('output_tokens') or 0 for r in selected for a in r['attempts']),
            'cost_usd_reported':sum(a.get('cost_usd') or 0 for r in selected for a in r['attempts']),
            'unreported_usage_attempts':sum(a.get('input_tokens') is None for r in selected for a in r['attempts']),
        }
    return {'references':dict(Counter(references.values())), 'results':results,
            'promotion_eligible':False,
            'promotion_note':'No automatic promotion. Require ten independently checked positive cases, '
                             'all three benign regressions consistently cleared, no added false clearances, '
                             'and improved usable decisions. Repetitions are not independent cases.'}


def rescore(manifest: Path, output: Path) -> dict:
    """Apply one current validator to all saved raw responses, without model calls."""
    from ..runtime import _extract_json
    frozen=json.loads(manifest.read_text())
    references={r['id']:r['reference'] for r in frozen}
    rows=[]
    for line in (output/'results.jsonl').read_text().splitlines():
        row=json.loads(line);uid=row['id'];variant=row['variant'];reviewer=row['reviewer'];repeat=row['repeat'];fp=row['fingerprint']
        packet=json.loads((output/f'{uid.split(":")[1]}.{variant}.json').read_text())
        if S.fingerprint(packet)!=fp:
            raise ValueError('Saved response does not belong to this frozen packet')
        trace=output/'traces'/hashlib.sha256(f'{uid}/{variant}/{reviewer}/{repeat}/{fp}'.encode()).hexdigest()
        attempts=[]
        for index,attempt in enumerate(row['attempts']):
            path=trace/('first.json' if index==0 else 'retry.json')
            if path.exists():
                saved=json.loads(path.read_text())
                if 'stage' in saved:
                    raw,_=_extract_json(saved['stage'])
                    validated=S.validate(raw if isinstance(raw,dict) else {},packet,attempt.get('images_delivered') is True)
                    attempt={**attempt,**validated}
                elif not saved.get('error'):
                    raise ValueError(f'Invalid raw transcript: {path}')
            elif not S.terminal_evidence_block(attempt):
                raise ValueError(f'Missing raw transcript: {path}')
            attempts.append(attempt)
        rows.append({**row,'attempts':attempts,'final':attempts[-1]})
    summary=summarize(rows,references)
    summary['validation_sha256']=hashlib.sha256((Path(S.__file__).read_text()+
        Path(S.__file__).with_name('pair_context.py').read_text()+
        Path(S.__file__).with_name('channel_validation.py').read_text()).encode()).hexdigest()
    atomic_write_text(output/'rescored_results.jsonl',''.join(json.dumps(row)+'\n' for row in rows))
    atomic_write_text(output/'rescored_summary.json',json.dumps(summary,indent=2))
    return summary


async def evaluate(root: Path, manifest: Path, output: Path, repeats=3, workers=2,
                   reviewers=('grok:grok-4.6','codex:gpt-6-astra'), timeout=300):
    output.mkdir(parents=True,exist_ok=True)
    root=root.resolve()
    frozen=json.loads(manifest.read_text())
    references={r['id']:r['reference'] for r in frozen}
    if len(references)!=len(frozen) or not references or any(v not in ('issue','innocuous') for v in references.values()):
        raise ValueError('References must be nonempty, uniquely identified, and issue/innocuous')
    packets={}
    for row in frozen:
        uid=row['id']; paper=uid.split(':')[1]
        item=next(i for i in _within_items(root/paper,False,[],root) if i['id']==uid)
        for variant,packet in [('original',row['packet']),('repaired',S.evidence(root,item))]:
            packet=deepcopy(packet)
            packet.update(policy=S.POLICY, prompt_sha=hashlib.sha256(S.SYSTEM.encode()).hexdigest())
            # Use only frozen original assets, never later replacements.
            if variant=='original':
                mapping={a['original']:a['frozen'] for a in row['assets'] if a.get('frozen')}
                def replace(v):
                    if isinstance(v,dict):return {k:replace(x) for k,x in v.items()}
                    if isinstance(v,list):return [replace(x) for x in v]
                    return mapping.get(v,v) if isinstance(v,str) else v
                packet=replace(packet)
            packet=freeze_assets(packet,output/'assets')
            packets[(uid,variant)]=packet
            atomic_write_text(output/f'{paper}.{variant}.json',json.dumps(packet,indent=2))
    log=output/'results.jsonl'
    previous=[json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    done={(r['id'],r['variant'],r['reviewer'],r['repeat'],r['fingerprint']) for r in previous}
    lock=asyncio.Lock();sem=asyncio.Semaphore(workers)
    async def one(uid,variant,reviewer,repeat):
        packet=packets[(uid,variant)];fp=S.fingerprint(packet)
        if (uid,variant,reviewer,repeat,fp) in done:return
        async with sem:
            trace=output/'traces'/hashlib.sha256(f'{uid}/{variant}/{reviewer}/{repeat}/{fp}'.encode()).hexdigest()
            # A direct reviewer comparison on identical packets, independent
            # of Luna's routing choice; no reference or old verdict is passed.
            attempts=[await S.judge(packet,*reviewer.split(':',1),timeout=timeout,trace_path=trace/'first.json')]
            if incomplete_read(attempts[-1]) and not S.terminal_evidence_block(attempts[-1]):
                attempts.append(await S.judge(packet,*reviewer.split(':',1),timeout=timeout,
                                             previous=attempts[-1],trace_path=trace/'retry.json'))
            row={'id':uid,'variant':variant,'reviewer':reviewer,'repeat':repeat,'fingerprint':fp,
                 'attempts':attempts,'final':attempts[-1]}
            async with lock:
                with log.open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps({k:row[k] for k in ('id','variant','reviewer','repeat')} |
                             {'decision':attempts[-1].get('decision'),'errors':attempts[-1].get('validation_errors')}),flush=True)
    jobs=[(uid,variant,reviewer,repeat) for uid,variant in packets
          for reviewer in reviewers for repeat in range(repeats)]
    random.Random(20260911).shuffle(jobs)
    await asyncio.gather(*(one(*job) for job in jobs))
    rows=[json.loads(line) for line in log.read_text().splitlines()]
    rows=[r for r in rows if r['fingerprint']==S.fingerprint(packets[(r['id'],r['variant'])])
          and r['reviewer'] in reviewers and r['repeat']<repeats]
    summary=summarize(rows,references)
    atomic_write_text(output/'summary.json',json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('manifest',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--repeats',type=int,default=3);parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--reviewer',action='append');parser.add_argument('--timeout',type=int,default=300)
    parser.add_argument('--rescore',action='store_true')
    args=parser.parse_args()
    if args.repeats<1 or args.workers<1:parser.error('repeats and workers must be positive')
    if args.rescore:
        print(json.dumps(rescore(args.manifest,args.output)))
    else:
        asyncio.run(evaluate(args.root,args.manifest,args.output,args.repeats,args.workers,
                             tuple(args.reviewer or ('grok:grok-4.6','codex:gpt-6-astra')),args.timeout))
