"""Read-only bulk projection of immutable history plus the original owner commit notes.

The pack is built off-line from verified entries. The ordinary, digest-checked
files are still the only authority for execution, exact ID reads and recovery.
There is no new writer, poller, data service, model tool or owner workflow.
"""
from functools import lru_cache
import gzip
import logging
import time
import hashlib
import json
import os
from pathlib import Path
import re

ROLE='reference.native_operation'
PACK='library-bulk-v1'
RELEASE_PIN='771140ee2befc7fe7bd0b3a2bf82331ab70ae1a6e82e7a2413ff0eae0b10d1ce'
_seals={}
def checked(home,key,*,absent=False):
    """Check the exact pointer being opened, including after an in-process pointer change."""
    path=home.parent/key
    digest=_seals.get(home,{}).get(key)
    if absent:
        if digest:raise ValueError('Pinned Library pointer is absent: '+key)
        return
    raw=path.read_bytes()
    if digest and hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('Pinned Library pointer was replaced: '+key)
    return raw
def root_for(project,default):
    """Open only this worker’s pinned, stage-specific Library generation."""
    raw=os.environ.get('DEX_RUA_LIBRARY_GENERATION')
    if not raw:
        raw=project/'infra'/'oakink_library_releases'/RELEASE_PIN
    root=Path(raw).resolve(strict=True)
    if not root.is_relative_to(project) or not (root/'LIBRARY_RELEASE.json').is_file():
        raise ValueError('Choose an installed Library generation within this project.')
    mode=os.getenv('DEX_RUA_KINEMATIC_LIBRARY')
    if ROLE=='reference.kinematics' and mode not in ('strong','weak'):
        raise ValueError('Choose the owner kinematics input mode before using its library.')
    suffix={'reference.native_operation':'dynamics','reference.scene_completion':'prelude',
            'reference.kinematics':'kinematics/'+str(mode)}[ROLE]
    home=root/suffix
    if not home.resolve().is_relative_to(root):raise ValueError('Stage path escaped its generation.')
    p=root/'LIBRARY_RELEASE.json'
    st=p.stat()
    _generation(root,st.st_ino,st.st_mtime_ns,st.st_ctime_ns,st.st_size,suffix)
    return home/'workbench-skills'

@lru_cache(maxsize=4)
def _generation(root,ino,stamp,changed,size,suffix):
    raw=(root/'LIBRARY_RELEASE.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=RELEASE_PIN:
        raise ValueError('This runtime must be paired with its exact Library generation.')
    head=json.loads(raw)
    stage=head['libraries'][suffix]
    if head.get('format')!='oakink-library-generation-v1' or stage.get('stage')!=ROLE:
        raise ValueError('Incompatible Library generation.')
    for key in ('CATALOG.json','LIBRARY_STAGE.json','task-experiences/method-index/current.json'):
        f=root/suffix/key
        if hashlib.sha256(f.read_bytes()).hexdigest()!=stage['pointers'][key]:
            raise ValueError('Library pointer does not belong to the installed generation.')
    if not (root/suffix/'workbench-skills').is_dir():raise ValueError('Missing stage method storage.')
    _seals[root/suffix/'task-experiences']=dict(stage['pointers'])

def state(home):
    p=home.parent/'CATALOG.json'
    try:st=p.stat()
    except FileNotFoundError:return checked(home,'CATALOG.json',absent=True)
    from .library_index import check_home
    check_home(home)
    try:delta=(home/'.owners').stat();epoch=(delta.st_ino,delta.st_mtime_ns,delta.st_ctime_ns)
    except FileNotFoundError:epoch=None
    return (st.st_ino,st.st_mtime_ns,st.st_ctime_ns,st.st_size),epoch

@lru_cache(maxsize=2)
def _base(home,head):
    meta=json.loads(checked(home,'CATALOG.json'))
    key=meta['sha256']
    if meta.get('schema')!=PACK or not re.fullmatch('[a-f0-9]{64}',key):
        raise ValueError('Unknown Library catalog.')
    content=(home/'method-index'/(key+'.catalog.gz')).read_bytes()
    if hashlib.sha256(content).hexdigest()!=key:raise ValueError('Library catalog digest mismatch.')
    data=json.loads(gzip.decompress(content))
    if (data['stage']!=json.loads(checked(home,'LIBRARY_STAGE.json'))
        or data['stage']['stage']!=ROLE or meta['counts']!=[len(data['cases']),len(data['skills'])]):
        raise ValueError('Library catalog scope or size mismatch.')
    root=home.parent/'workbench-skills'
    return data['cases'],{ident:(root/v['id'],v)for ident,v in data['skills'].items()}

@lru_cache(maxsize=1024)
def _opened(home,tx,inode):
    # Atomic replacement of an owner note must invalidate only this transaction.
    # DirEntry.inode() is carried by readdir on the production Linux hosts.
    return _entry(home,tx,inode)
def _entry(home,tx,inode=None):
    # Atomic commit is the visibility boundary; an interrupted prepare is invisible.
    from .library_closeout import record_read
    file=home/'.owners'/(tx+'.json')
    if file.is_symlink():raise ValueError('Owner commit must be a local file.')
    with file.open('rb') as stream:
        if inode is not None and os.fstat(stream.fileno()).st_ino!=inode:
            raise ValueError('Owner publication changed during lookup.')
        note=json.loads(stream.read())
    if note['transaction']!=tx:raise ValueError('Invalid Library commit identity.')
    if 'retained_guides' in note:
        from .library_closeout import sha
        if set(note)!={'transaction','case','retained_guides'} or sha({k:v for k,v in note.items()if k!='transaction'})!=tx:
            raise ValueError('Invalid retained Library receipt.')
        c,rolled=_legacy_rows(home,note)
        # Old IDs remain readable. Only a confirmed publication can add
        # a global method or change another task's current recommendations.
        return c,tuple(_retained_guide(c,g) for g in rolled),{}
    c=record_read(home,note['case'],'case')
    g=record_read(home,note['guide'],'guide')
    origin=c['origin']
    if (origin.get('family_tx')!=tx or origin['stage']!=ROLE or not origin.get('confirmed_use')
        or origin['family_key']!=note['family_key'] or g['origin']!=origin or c['id']not in g['guide']['case_ids']):
        raise ValueError('Invalid stage owner commit.')
    return c,g,_methods(home,c)

def _methods(home,c):
    methods={}
    for item in c['skills']:
        ident=item['name']
        if not re.fullmatch('workbench:[a-zA-Z0-9_-][a-zA-Z0-9_.-]*',ident):continue
        p=home.parent/'workbench-skills'/ident.split(':')[1]
        v=json.loads((p/'PROVENANCE.json').read_bytes())
        if v['schema']!='dex-workbench-skill-v1' or v['id']!=p.name or p.is_symlink():
            raise ValueError('Inconsistent published method.')
        body={k:x for k,x in v.items() if k!='id'}
        fingerprint=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()[:16]
        if v['id']!=v['name']+'-'+fingerprint:
            raise ValueError('Owner method content does not match its address.')
        methods[ident]=(p,v)
    return methods

# Compatibility for a retained owner tool table. Never create an attestation,
# family head or replacement from a legacy note.
def _retained(home,ref,kind):
    from .library_closeout import record_read
    path=home/(kind+'s')/(ref['id'].split(':')[-1]+'.json')
    if not re.fullmatch(r'task-'+kind+':[a-f0-9]{24}',ref['id']) or path.resolve()!=path:
        raise ValueError('Invalid retained record address.')
    return record_read(home,ref,kind)

def _retained_guide(case,row):
    guide=row['guide']
    direct=[case['id']] if case['id'] in guide['case_ids'] else []
    if (guide['case_ids']==direct and not any(guide.get(k) for k in
            ('supersedes','retired_for_this_family','preferred_methods'))):return row
    visible=dict(guide,case_ids=direct,supersedes=[],retired_for_this_family=[],preferred_methods=[])
    origin=row['origin'] if direct else dict(row['origin'],archive_only=True)
    return dict(row,guide=visible,origin=origin,_retained_record=row)

def _retained_stage(r):
    if 'source_stage' in r:return r['source_stage']==ROLE
    # The pre-confirmation D writer retained the stage on the linked case only. Accept
    # that exact historical shape, never a newer record with stage removed.
    proof=r['original_receipt']
    return (ROLE=='reference.native_operation' and set(r)=={
        'id','schema','kind','source_id','job','reason','phase_id','argv','scripts',
        'inputs','code_digests','original_receipt','original_result','note','interpretation'}
        and set(proof)=={'job','request_sha256','result_sha256','code'}
        and all(re.fullmatch(r'[a-f0-9]{64}',proof[k]) for k in ('request_sha256','result_sha256'))
        and proof['code']==r['code_digests']
        and {n:hashlib.sha256(v.encode()).hexdigest() for n,v in r['scripts'].items()}
            =={n:v['sha256'] for n,v in proof['code'].items()})

def _legacy_rows(home,note):
    for ref in (note['case'],*note['retained_guides']):
        if set(ref)!={'id','sha256'} or not re.fullmatch(r'[a-f0-9]{64}',ref['sha256']):
            raise ValueError('Invalid retained reference.')
    c=_retained(home,note['case'],'case')
    o=c['origin']
    if (o['stage']!=ROLE or o['author']!='original_stage_owner'
        or any(key in o for key in ('family_tx','family_key','confirmed_use','method_index','supersedes_case','reuse_entry'))
        or not Path(o['owner_session']).is_absolute() or not re.fullmatch(r'[a-f0-9]{64}',o['terminal_sha256'])
        or not c['walkthrough'] or not c['summary'].strip()
        or (ROLE=='reference.kinematics' and o.get('input_mode')!=home.parent.name)):
        raise ValueError('Mismatched retained stage or owner.')
    codes=[_retained(home,{'id':s},'code') for s in o.get('task_code_ids',())]
    if (set(c['task'].get('code_jobs',[]))!={r['job'] for r in codes}
        or any(r['source_id']!=(o.get('source_id') or o['owner_session']) or not _retained_stage(r)
               or r['original_result']['status']!='completed' or r['original_receipt']['job']!=r['job'] for r in codes)):
        raise ValueError('Mismatched retained code receipt.')
    guides=tuple(_retained(home,r,'guide') for r in note['retained_guides'])
    if any(g['origin']!=o for g in guides):
        raise ValueError('Retained guide differs from its original submitter.')
    methods=_methods(home,c)
    for item in c['skills']:
        source=methods[item['name']][1]
        if (source['source_job']['stage']!=ROLE or item['code']!=source['code']
            or item['skill_sha256']!=source['skill_sha256']):
            raise ValueError('Mismatched retained method.')
    return c,guides

def _prepared(root):
    files=list(root.glob('.CASE_RETROSPECTIVE.*.prepared'))
    if not files:return None
    if len(files)!=1 or files[0].is_symlink():raise ValueError('Ambiguous retained receipt.')
    return files[0]

def _receipt_path(root,value):
    from .library_closeout import sha
    return root/('.CASE_RETROSPECTIVE.'+sha(value)+'.prepared')

def finish_retained(root,pending,origin,terminal):
    """Finish a validated old receipt without executing a tool or requesting an answer."""
    from .task_experience import root_path,canonical,digest
    if (terminal or {}).get('state')!='ready':raise ValueError('Missing original selection.')
    value=json.loads(pending.read_bytes())
    if pending!=_receipt_path(root,value) or value.get('protocol') or not value.get('task_experience'):
        raise ValueError('Retained receipt changed.')
    identity=dict(origin,owner_session=str(root),author='original_stage_owner',
                  terminal_sha256=digest(canonical(terminal)))
    if not retain(root_path(),value,identity,receipt=root/'CASE_RETROSPECTIVE.json'):
        raise ValueError('Missing retained library.')
    return value

def retain(home,value,origin,*,receipt=None):
    """Project only an old table's own complete, content-addressed submission."""
    from .library_closeout import sha,write
    if home is None or state(home) is None or value.get('protocol'):return
    errors=('task_experience_write_error','task_guide_write_errors','task_code_errors','walkthrough_write_error','publication_failures')
    for field in errors:
        if value.get(field):raise ValueError(str(value[field])[:600])
    if value.get('status')!='recorded' or (value.get('task_guides') and not value.get('task_experience')):
        raise ValueError('Use the recorded owner submission.')
    if not value.get('task_experience'):return
    def reference(x):
        if not re.fullmatch(r'[0-9a-f]{64}',x['sha256']):raise ValueError('Missing retained digest.')
        return dict(id=x['id'],sha256=x['sha256'])
    note=dict(case=reference(value['task_experience']),
              retained_guides=[reference(g) for g in value.get('task_guides',())])
    c,guides=_legacy_rows(home,note)
    saved=dict(c['origin'])
    if 'task_code_ids' not in origin:saved.pop('task_code_ids',None)
    if (saved!=origin or
        c['summary']!=value['summary'] or c['skills']!=value['skills']):
        raise ValueError('Use the original owner, source and terminal receipt.')
    walk=Path(origin['owner_session'])/'CASE_WALKTHROUGH.json'
    if walk.is_symlink() or value['walkthrough']['path']!=str(walk):
        raise ValueError('Use the original walkthrough.')
    raw=walk.read_bytes()
    if (hashlib.sha256(raw).hexdigest()!=value['walkthrough']['sha256'] or
        {k:v for k,v in json.loads(raw).items() if k not in ('schema','status')}!=c['walkthrough']):
        raise ValueError('Stored walkthrough differs from the original submission.')
    tx=sha(note)
    path=home/'.owners'/(tx+'.json')
    expected=dict(note,transaction=tx)
    if receipt is not None:
        from agent_retarget.common import dump
        pending=_receipt_path(walk.parent,value)
        if receipt!=walk.with_name('CASE_RETROSPECTIVE.json') or receipt.is_symlink():
            raise ValueError('Wrong retained owner path.')
        if receipt.exists() and not json.loads(receipt.read_bytes()).get('publication_failures'):
            raise ValueError('Original retrospective already exists.')
        staged=_prepared(walk.parent)
        if staged is None:dump(pending,value)
        elif staged!=pending or json.loads(staged.read_bytes())!=value:
            raise ValueError('Different retained owner submission.')
    if not path.exists():write(path,expected)
    if path.is_symlink() or json.loads(path.read_bytes())!=expected:
        raise ValueError('Stored retained owner receipt changed.')
    if receipt is not None:
        from .library_closeout import sync_directory
        os.replace(pending,receipt)
        sync_directory(receipt.parent)
        return True


_unreadable={}
@lru_cache(maxsize=2)
def _combined(home,stamp,retry=0):
    ref,epoch=stamp
    old,known=_base(home,ref)
    if epoch is None:return old,known
    cases=dict(old);skills=dict(known)
    bad=set()
    with os.scandir(home/'.owners')as entries:
        notes=sorted((p.name,p.inode())for p in entries if re.fullmatch(r'[0-9a-f]{64}\.json',p.name))
    for name,inode in notes:
        try:c,g,methods=_opened(home,name[:-5],inode)
        except (ValueError,KeyError,TypeError,AttributeError,OSError,IndexError)as exc:
            bad.add(name)
            if name not in _unreadable.get(home,()):
                logging.getLogger(__name__).warning('Library owner commit unavailable: %s (%s)',name,type(exc).__name__)
            continue
        cases[c['id']]=c
        for entry in (g if isinstance(g,tuple) else (g,)):
            cases[entry['id']]=entry
        skills.update(methods)
    if bad:_unreadable[home]=bad
    elif home in _unreadable:
        _unreadable.pop(home)
        _combined.cache_clear()
    return cases,skills

def bulk(home,kind):
    stamp=state(home)
    if stamp is None:return None
    # Recheck unreadable entries even after a transient storage error with no new writes.
    retry=int(time.monotonic()//30)if home in _unreadable else 0
    return dict(_combined(home,stamp,retry)[kind])

