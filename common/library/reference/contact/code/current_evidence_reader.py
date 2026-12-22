"""Typed, bounded reads of already-created public evidence; no new computation."""
from pathlib import Path
import hashlib,json

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def shape(value):
    if isinstance(value,dict):return {'kind':'object','keys':list(value),'child_types':{k:type(v).__name__ for k,v in value.items()}}
    if isinstance(value,list):return {'kind':'array','length':len(value),'item_types':sorted(set(type(v).__name__ for v in value))}
    return {'kind':type(value).__name__}
def read(current,receipts,proposals,kind,receipt_index=-1,proposal_id='',path_components=None,fields=None,start=0,count=8):
    if kind=='calculation':
        try:row=receipts[receipt_index]
        except IndexError:raise ValueError('Receipt index unavailable; current receipt count='+str(len(receipts)))
        path=Path(row['path']);expected=row['sha256'];version=row['parent_reference'];pid=row.get('proposal_id','')
    else:
        if proposal_id not in proposals:raise ValueError('Use an existing proposal_id')
        row=proposals[proposal_id];base=Path(row['path']);version=row['parent_reference'];pid=proposal_id
        if kind=='proposal_request':path=base/'REQUEST.json'
        elif kind=='proposal_numerical':path=base/'NUMERICAL.json'
        elif kind in ('proposal_path','proposal_feasibility'):
            filename='PATH.json' if kind=='proposal_path' else 'FEASIBILITY.json'
            paths=sorted((base/'checks').glob('*/'+filename),key=lambda p:p.stat().st_mtime)
            if not paths:raise ValueError('No existing evidence; call the actual inspection tool first')
            path=paths[-1]
        else:raise ValueError('Choose calculation, proposal_request, proposal_numerical, proposal_path, proposal_feasibility')
        expected=digest(path)
    if digest(path)!=expected:raise ValueError('Evidence changed since its receipt')
    value=json.loads(path.read_text());components=path_components or []
    if len(components)>16:raise ValueError('Use at most 16 explicit path components')
    for key in components:
        if isinstance(value,dict) and isinstance(key,str) and key in value:value=value[key]
        elif isinstance(value,list) and isinstance(key,int) and not isinstance(key,bool) and 0<=key<len(value):value=value[key]
        else:raise ValueError('Path component '+repr(key)+' unavailable; current structure: '+json.dumps(shape(value)))
    if fields:
        if not isinstance(value,dict):raise ValueError('fields requires an object; structure: '+json.dumps(shape(value)))
        missing=[k for k in fields if k not in value]
        if missing:raise ValueError('Unknown fields '+repr(missing)+'; available '+repr(list(value)))
        value={k:value[k]for k in fields}
    total=len(value)if isinstance(value,list)else None
    if isinstance(value,list):value=value[max(0,int(start)):max(0,int(start))+min(20,max(1,int(count)))]
    metadata=dict(path=str(path),sha256=expected,parent_reference=version,proposal_id=pid,matches_current_parent=version==current['reference_version'],path_components=components,array_total=total,structure=shape(value),calculation_repeated=False)
    if len(json.dumps(value))>18000:return dict(**metadata,value=None,more_specific_selection_required=True,note='Choose child keys/array index or fields; never a truncated JSON string')
    return dict(**metadata,value=value,more_specific_selection_required=False)
