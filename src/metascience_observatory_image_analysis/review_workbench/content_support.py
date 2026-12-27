"""Read-only access to explicitly generated diagnostic sidecars and media."""
from pathlib import Path

from ..image_forensics.content_support import load_sidecar, file_sha


def detail(catalog, project, item):
    ref=((item.get('screening') or {}).get('evidence_packet') or {}).get('sha256')
    if not ref:
        return {'status':'not_measured','reason':'No saved evidence packet reference for this item'}
    failures=[]
    for root in catalog.roots(project):
        try:
            result,_=load_sidecar(root['path'],ref,item['id'])
            for a in result['artifacts']:
                a['ref']=f"__diagnostics/{ref}/{a['sha256']}"
            # Keep dense coordinates in the audited sidecar, not the interactive response.
            result.pop('correspondences',None)
            result.get('independent_masked_fit',{}).pop('correspondences',None)
            for p in result.get('panels',[]):
                p.pop('path',None)  # Native paths are not browser media references.
                text=p.get('mask',{}).get('text',{})
                text.pop('boxes',None)
                for source in text.get('sources',[]): source.pop('boxes',None)
            return result
        except FileNotFoundError:
            continue
        except (OSError,ValueError,KeyError,TypeError) as exc:
            failures.append(str(exc))
    return {'status':'unavailable' if failures else 'not_measured',
            'reason':'; '.join(failures) if failures else 'Diagnostics have not been generated on this computer'}


def artifact(catalog, project, ref):
    parts=ref.split('/')
    if len(parts)!=3 or parts[0]!='__diagnostics': raise ValueError('Invalid diagnostic reference')
    _,packet_sha,sha=parts
    if len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha): raise ValueError('Invalid artifact hash')
    for root in catalog.roots(project):
        try:
            result,folder=load_sidecar(root['path'],packet_sha)
        except FileNotFoundError:
            continue
        record=next((a for a in result['artifacts'] if a['sha256']==sha),None)
        if not record: continue
        path=(folder/record['file']).resolve()
        if not path.is_relative_to(folder.resolve()) or file_sha(path)!=sha:
            raise ValueError('Diagnostic artifact changed or outside diagnostic folder')
        return dict(path=str(path),record={'name':Path(record['file']).name},sha256=sha,availability='verified')
    raise FileNotFoundError('Diagnostic artifact unavailable on this computer')
