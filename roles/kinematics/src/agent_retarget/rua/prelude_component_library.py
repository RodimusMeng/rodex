"""Discover qualified physical parts by exact source identity; never inherit destination acceptance."""
from agent_retarget.site_config import ROOT as _rodex_root
from pathlib import Path
from hashlib import sha256
import json

from .prelude_delivery import bind, read

CATALOGUE = Path(__file__).resolve().parents[3] / 'library/prelude_methods/references/verified-components.json'
SHARED = (_rodex_root / 'library/prelude-assets/verified-components.json')

def component_hashes(row):
    return row.get('component_mesh_sha256') or {row['object_id']:row['source_mesh_sha256']}

def reuse_id(row):
    ref=row.get('native_model') or row.get('topology') or row.get('collider_artifact')
    return sha256(json.dumps([row['object_id'],component_hashes(row),ref['sha256']],sort_keys=True).encode()).hexdigest()[:24]

def exact_components(meshes):
    catalogue=SHARED if SHARED.is_file() else CATALOGUE
    if not catalogue.is_file():return []
    packet=read(bind(catalogue))
    if packet['schema']!='prelude-verified-components-v1':raise ValueError('Unknown Prelude component catalogue')
    hashes={}; result=[]
    for row in packet['components']:
        expected=component_hashes(row)
        if not set(expected).issubset(meshes):continue
        for uid in expected:
            if uid not in hashes:hashes[uid]=bind(meshes[uid])['sha256']
        if all(hashes[uid]==h for uid,h in expected.items()):
            result.append(dict(row,reuse_asset_id=reuse_id(row),reuse_action='reuse_verified_scene_asset' if row['kind'] in ('native_asset','native_collision_only') else 'use as a measured collision reference'))
    return result


def public_components(meshes, *, per_group=3):
    groups={}
    for row in exact_components(meshes):
        groups.setdefault(row['object_id'],[]).append(row)
    result=[]
    for uid,rows in groups.items():
        # Existing qualified mechanism and rigid-repair variants are visible
        # separately. Do not treat another scene's signoff as this scene's.
        for i,row in enumerate(rows if per_group is None else rows[:per_group]):
            out={k:row[k] for k in ('object_id','family','kind','component_ids','reuse_asset_id','source_case','scope') if k in row}
            out.update(verified_scene=row.get('verified_scene'),native_model=row.get('native_model'))
            if row['kind'] in ('native_asset','native_collision_only'):
                out['reuse_call']={'tool':'reuse_verified_scene_asset','arguments':{
                   'reuse_asset_id':row['reuse_asset_id'],'scene_handle':'<current scene handle>',
                   'reason':'Exact source-local qualified component; adapt and verify this scene'}}
            if i==0 and per_group is not None and len(rows)>per_group:
                out['other_variants']=len(rows)-per_group
                out['discover_all']={'tool':'query_scene_assets','arguments':{'query':row.get('family') or uid}}
            result.append(out)
    return result

def native_candidate(row,source,group,*,retained_inertials=None):
    from agent_retarget.scene_init.assets import component_groups
    groups=component_groups(source.context,source.motion['object_ids'])
    parts=groups.get(group)
    expected=component_hashes(row)
    if row['kind'] not in ('native_asset','native_collision_only') or row['object_id']!=group or parts is None or set(parts)!=set(expected):
        raise ValueError('Stored native component does not match the complete destination source group.')
    if any(uid not in source.meshes or bind(source.meshes[uid])['sha256']!=h for uid,h in expected.items()):
        raise ValueError('Source-local native asset needs the exact released component geometry.')
    read(row['verified_scene'])
    candidate=read(row['topology'])[group]
    if (set(candidate['component_ids'])!=set(parts) or candidate['root_component_id'] not in parts
        or candidate['kind']!='native_mechanism' or set(candidate['body_mapping'])!=set(parts)):
        raise ValueError('Stored native model has a different complete component binding.')
    deps={**candidate['evidence']['native']['input_sha256'],candidate['model_path']:candidate['model_sha256']}
    for path,wanted in deps.items():
        if bind(path)['sha256']!=wanted:raise ValueError('Stored asset dependency changed: '+path)
    if row['kind']=='native_collision_only':
        if (not retained_inertials or set(retained_inertials.get('source_members',()))!=set(parts)
                or len(parts)!=1 or candidate.get('mechanism',{}).get('kind')!='native_passive'
                or candidate.get('source_frame_registration')):
            raise ValueError('Collision template needs this scene’s own exact rigid source member/inertia.')
        # Inertia is a property of the destination baseline, not the donor's model.
        read(retained_inertials['bindings'])
        if bind(retained_inertials['model']['path'])!=retained_inertials['model']:
            raise ValueError('Destination inertia model changed')
        candidate=dict(candidate,retained_inertials=retained_inertials)
    return candidate

def retained_native(topology, source):
    from agent_retarget.scene_init.assets import component_groups
    groups=component_groups(source.context,source.motion['object_ids'])
    output=dict(topology);reused=[];unavailable=[]
    for row in exact_components(source.meshes):
        uid=row['object_id']
        if row['kind']!='native_asset' or uid in output or set(groups.get(uid,[]))!=set(component_hashes(row)):continue
        try:candidate=native_candidate(row,source,uid)
        except (OSError,ValueError,KeyError) as e:
            unavailable.append(dict(object_id=uid,detail=str(e)));continue
        output[uid]=candidate
        reused.append(dict(object_id=uid,component_mesh_sha256=component_hashes(row),source_mesh_sha256=row.get('source_mesh_sha256'),
                           local_asset=bind(candidate['model_path']),donor=row['verified_scene'],reuse_asset_id=row['reuse_asset_id']))
    return output,dict(installed_inputs=reused,unavailable=unavailable,target_scene_functional_signoff=False)


def published_templates():
    path=SHARED.with_name('published-templates.json')
    if not path.is_file():return []
    packet=read(bind(path))
    if packet.get('schema')!='prelude-signed-templates-v1':return []
    return packet['rows']
