"""Frozen, non-publishing paired evaluation of content-support evidence.

Manifest: {"cases": [{"id": ..., "paper": ..., "packet": "/saved/packet.json",
"reference": "issue|innocuous", "label_provenance": ..., "image_class": ...}]}
Use --freeze first, inspect frozen.json, then --run. Neither path imports corpus
maintenance, review writers, or publication. Three paired repetitions default.
"""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import time

from ..atomicio import atomic_write_text
from .content_support import file_sha, digest, generate, NOTE, code_sha


def _write(path, value):
    atomic_write_text(path,json.dumps(value,indent=2,allow_nan=False))


def _replace_paths(value, mapping):
    if isinstance(value,dict): return {k:_replace_paths(v,mapping) for k,v in value.items()}
    if isinstance(value,list): return [_replace_paths(v,mapping) for v in value]
    return mapping.get(value,value) if isinstance(value,str) else value


def _snapshot(packet, destination):
    """Snapshot only hash-verified media; never regenerate production evidence."""
    mapping={}
    for entry in packet.get('panels',[])+packet.get('attachments',[]):
        path=Path(entry['path']); sha=entry.get('sha256')
        if not sha or not path.is_file() or file_sha(path)!=sha:
            raise ValueError(f'Missing or changed archived evidence: {path}')
        target=destination/'assets'/f'{sha}{path.suffix.lower()}'
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists(): target.write_bytes(path.read_bytes())
        if file_sha(target)!=sha: raise ValueError('Snapshot hash mismatch')
        mapping[str(path)]=str(target.resolve())
    return _replace_paths(deepcopy(packet),mapping)


def enhanced_packet(packet, diagnostic, folder):
    """Independent copy. Reference labels and previous judgments never enter it."""
    result=deepcopy(packet)
    summary={k:deepcopy(diagnostic[k]) for k in ('status','note','reason','limitations','saved_support',
                     'independent_masked_fit','agreement','cell_pairs') if k in diagnostic}
    summary['panels']=[{k:deepcopy(p[k]) for k in ('uid','mask','segmentation') if k in p}
                       for p in diagnostic.get('panels',[])]
    # Correspondence arrays remain in the sidecar; measurements plus actual overlays
    # provide bounded extra evidence without burying original context in JSON.
    if 'independent_masked_fit' in summary:
        summary['independent_masked_fit'].pop('correspondences',None)
    result['experimental_content_diagnostics']=summary
    result['experimental_content_diagnostics']['instruction']=NOTE+' Inspect all original candidates, including regions outside these masks.'
    result.setdefault('attachments',[])
    used={a['id'] for a in result['attachments']}
    for a in diagnostic.get('artifacts',[]):
        if a['role'] not in ('furniture','content_support'): continue
        path=Path(folder)/a['file']
        if file_sha(path)!=a['sha256']: raise ValueError('Changed diagnostic image')
        ident='content-support-'+a['role']+'-'+a['side']
        if ident in used: raise ValueError('Diagnostic attachment ID collision')
        result['attachments'].append(dict(id=ident,path=str(path.resolve()),sha256=a['sha256'],
            roles=[dict(role=f"Experimental derived {a['role']} overlay for candidate {a['side'].upper()}; not a new specimen",
                        document_id=None)]))
    return result


def freeze(manifest, output, screen, confirm):
    from .evidence import code_stamp
    from .retain import detector_fingerprint
    output=Path(output).resolve()
    if (output/'frozen.json').exists(): raise ValueError('Frozen evaluation already exists; use a new directory')
    records=json.loads(Path(manifest).read_text())['cases']
    if not records: raise ValueError('No independently labelled cases supplied')
    papers=sorted({c['paper'] for c in records},key=lambda p:digest(p))
    held=set(papers[::3]) if len(papers)>1 else set()
    rows=[]; seen=set()
    for c in records:
        if c['id'] in seen: raise ValueError('Duplicate case ID')
        seen.add(c['id'])
        if c.get('reference') not in ('issue','innocuous') or not c.get('label_provenance'):
            raise ValueError('Every case requires an explicit independent reference and provenance')
        original=Path(c['packet']); packet=json.loads(original.read_text())
        if packet.get('id')!=c['id']: raise ValueError('Case/packet identity mismatch')
        if any(k in packet for k in ('reference','decision','screening','adjudication','prior_decisions')):
            raise ValueError('Packet contains reference labels or previous judgments')
        folder=output/'cases'/digest(c['id']); folder.mkdir(parents=True,exist_ok=True)
        (folder/'original_packet.json').write_bytes(original.read_bytes())
        baseline=_snapshot(packet,folder)
        _write(folder/'baseline.json',baseline)
        diagnostic=generate(folder/'baseline.json',folder/'diagnostics')
        enhanced=enhanced_packet(baseline,diagnostic,folder/'diagnostics'/diagnostic['key'])
        _write(folder/'enhanced.json',enhanced)
        rows.append({**c,'partition':'held_out' if c['paper'] in held else 'development',
            'original_packet_sha256':file_sha(original),'diagnostic_status':diagnostic['status'],
            'baseline':str(folder/'baseline.json'),'enhanced':str(folder/'enhanced.json'),
            'baseline_sha256':file_sha(folder/'baseline.json'),'enhanced_sha256':file_sha(folder/'enhanced.json'),
            'baseline_detector':deepcopy(packet.get('measurements')),
            'source_hashes':[p.get('sha256') for p in packet['panels']]})
    frozen=dict(schema='content-support-shadow-v1',cases=rows,screen=list(screen),confirm=list(confirm),
                code=dict(diagnostic=code_sha(),evaluator=file_sha(Path(__file__)),evidence=code_stamp(),detector=detector_fingerprint()),
                note='Candidate-conditioned screening evaluation; not an estimate of corpus detection recall.')
    frozen['freeze_sha256']=digest(frozen)
    _write(output/'frozen.json',frozen)
    return frozen


def summarize(frozen, rows):
    refs={c['id']:c for c in frozen['cases']}
    result=dict(case_counts=dict(positive=sum(c['reference']=='issue' for c in refs.values()),
                                negative=sum(c['reference']=='innocuous' for c in refs.values())),
                cells=[],transitions=[],production_changed=False,
                detection_recall=dict(status='not_measured',reason='Frozen candidates do not contain a full figure-level detector denominator'),
                exact_pair_recall=dict(status='not_measured',reason='Candidate retention is reported separately from independently annotated localization recall'))
    for partition in ('development','held_out'):
        classes=sorted({c.get('image_class','unspecified') for c in refs.values() if c['partition']==partition})
        for cls in classes:
            for arm in ('baseline','enhanced'):
                selected=[r for r in rows if r['arm']==arm and refs[r['id']]['partition']==partition and refs[r['id']].get('image_class','unspecified')==cls]
                def good(r): return r['answer'].get('validated') and r['answer'].get('decision')=='issue' and r['answer'].get('confidence') in ('medium','high')
                positives=[r for r in selected if refs[r['id']]['reference']=='issue']
                negatives=[r for r in selected if refs[r['id']]['reference']=='innocuous']
                result['cells'].append(dict(partition=partition,image_class=cls,arm=arm,calls=len(selected),
                    positive_trials=len(positives),retained_positive_trials=sum(bool(good(r)) for r in positives),
                    negative_trials=len(negatives),false_issue_trials=sum(bool(good(r)) for r in negatives),
                    unresolved_or_invalid=sum(r['answer'].get('decision')=='unresolved' or not r['answer'].get('validated') for r in selected),
                    unavailable_diagnostics=sum(refs[r['id']]['diagnostic_status'] not in ('measured','inconclusive') for r in selected)))
    paired={(r['id'],r['repeat'],r['arm']):r for r in rows}
    for (uid,rep,arm),r in paired.items():
        if arm!='baseline' or refs[uid]['reference']!='issue': continue
        other=paired.get((uid,rep,'enhanced'))
        if not other: continue
        a,b=r['answer'],other['answer']
        retained=lambda x: x.get('validated') and x.get('decision')=='issue' and x.get('confidence') in ('medium','high')
        if retained(a) and not retained(b):
            result['transitions'].append(dict(id=uid,repeat=rep,baseline=a.get('decision'),enhanced=b.get('decision'),
                                               validated=b.get('validated'),confidence=b.get('confidence')))
    result['usage']={key:dict(known_total=sum(r['answer'][key] for r in rows if isinstance(r['answer'].get(key),(int,float))),
                                   unreported_calls=sum(not isinstance(r['answer'].get(key),(int,float)) for r in rows))
                     for key in ('cost_usd','input_tokens','output_tokens','wall_seconds')}
    result['newly_lost_positive_trials']=len(result['transitions'])
    return result


async def evaluate(output, repeats=3, workers=2):
    from .screening import judge, needs_escalation
    from .evidence import code_stamp
    from .retain import detector_fingerprint
    output=Path(output)
    frozen=json.loads((output/'frozen.json').read_text())
    check={k:v for k,v in frozen.items() if k!='freeze_sha256'}
    if digest(check)!=frozen['freeze_sha256']: raise ValueError('Frozen manifest changed')
    if frozen['code']!=dict(diagnostic=code_sha(),evaluator=file_sha(Path(__file__)),evidence=code_stamp(),detector=detector_fingerprint()):
        raise ValueError('Code changed since freeze; create a new evaluation')
    if repeats<1 or workers<1: raise ValueError('repeats and workers must be positive')
    log=output/'results.jsonl'
    rows=[json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
    if any(r.get('freeze_sha256')!=frozen['freeze_sha256'] for r in rows):
        raise ValueError('Resume log belongs to a different frozen experiment')
    rows=[r for r in rows if r['repeat']<repeats]
    done={(r['id'],r['repeat'],r['arm']) for r in rows}
    sem=asyncio.Semaphore(workers)
    async def pair(c,rep):
        async with sem:
            # Alternate order to avoid always testing the enhanced arm later.
            for arm in (('baseline','enhanced') if rep%2==0 else ('enhanced','baseline')):
                if (c['id'],rep,arm) in done: continue
                path=Path(c[arm])
                if file_sha(path)!=c[arm+'_sha256']: raise ValueError('Frozen packet changed')
                packet=json.loads(path.read_text())
                for asset in packet.get('attachments',[])+packet['panels']:
                    if file_sha(asset['path'])!=asset['sha256']: raise ValueError('Frozen media changed')
                started=time.monotonic()
                first=await judge(packet,*frozen['screen'])
                attempts=[first]
                if needs_escalation(first): attempts.append(await judge(packet,*frozen['confirm'],previous=first))
                answer=deepcopy(attempts[-1])
                for key in ('cost_usd','input_tokens','output_tokens'):
                    values=[a.get(key) for a in attempts]
                    answer[key]=sum(values) if all(isinstance(v,(int,float)) for v in values) else None
                answer['wall_seconds']=time.monotonic()-started
                row=dict(id=c['id'],repeat=rep,arm=arm,answer=answer,attempts=attempts,freeze_sha256=frozen['freeze_sha256'])
                with log.open('a') as f: f.write(json.dumps(row)+'\n')
                rows.append(row)
                print(json.dumps(dict(id=c['id'],repeat=rep,arm=arm,decision=answer.get('decision'))),flush=True)
                _write(output/'summary.json',summarize(frozen,rows))
    await asyncio.gather(*(pair(c,rep) for c in frozen['cases'] for rep in range(repeats)))
    return summarize(frozen,rows)


def main():
    from .screening_config import DEFAULT_SCREEN, DEFAULT_CONFIRM
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--freeze',type=Path,metavar='MANIFEST')
    p.add_argument('--run',action='store_true')
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if bool(a.freeze)==a.run: p.error('Choose exactly one of --freeze or --run')
    result=freeze(a.freeze,a.output,DEFAULT_SCREEN,DEFAULT_CONFIRM) if a.freeze else asyncio.run(evaluate(a.output,a.repeats,a.workers))
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
