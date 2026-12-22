"""Reopen only the scene-dependent stages for a signed same-run assembly correction."""
import json
from pathlib import Path
from agent_retarget.common import verified_digest
from .raw_episode_binding import check


def read(path):
    return json.loads(path.read_bytes())


def reopen(record, root, source_plan):
    root=Path(root).resolve(strict=True)
    stage=root/'stages/prelude_raw'
    checkpoint=stage/'COMPILED_PLAN.json'
    original=read(source_plan)
    check(original,source_plan=source_plan,checkpoint=checkpoint)
    retained=record['retained']
    def pinned(ref, scope):
        path=Path(ref['path']).resolve(strict=True)
        if not path.is_relative_to(scope) or retained.get(str(path))!=ref['sha256'] or verified_digest(path)!=ref['sha256']:
            raise ValueError('Missing or changed same-run assembly revision artifact: '+str(path))
        return path
    previous=pinned(read(checkpoint)['plan'],stage)
    replacement=pinned(record['compiled_scene_revision'],stage/'assembly_revisions')
    if replacement==previous:raise ValueError('Unchanged assembly revision')
    pp,rp=read(previous),read(replacement)
    refkey='annotated_preparation'
    before=Path(pp['provided_source'][refkey]).resolve(strict=True)
    after=Path(rp['provided_source'][refkey]).resolve(strict=True)
    if (before==after or not after.is_relative_to(replacement.parent)
            or pinned({'path':str(after),'sha256':rp['input_sha256'][str(after)]},replacement.parent)!=after):
        raise ValueError('Unexpected corrected preparation identity')
    old_desc=read(before);new_desc=read(after)
    if verified_digest(before)!=pp['input_sha256'][str(before)]:raise ValueError('Changed earlier compiled source')
    versioned_fields={'scene','original_inputs','input_sha256'}
    if old_desc.keys()!=new_desc.keys():
        raise ValueError('Assembly correction changed source descriptor schema')
    for key in old_desc.keys()-versioned_fields:
        if old_desc[key]!=new_desc[key]:raise ValueError('Assembly revision changed original source field: '+key)
    def source_inputs(descriptor):
        return {k:v for k,v in descriptor['original_inputs'].items() if k not in ('ASSET_RECEIPT.json','physical_topology_registered.json') and not k.startswith('native/')}
    if source_inputs(old_desc)!=source_inputs(new_desc):
        raise ValueError('Assembly correction changed original input bindings')
    def topology(descriptor):
        path=Path(descriptor['original_inputs']['physical_topology_registered.json'])
        if verified_digest(path)!=descriptor['input_sha256'][str(path)]:
            raise ValueError('Changed registered topology')
        return {name:{k:v for k,v in binding.items() if k not in ('model_path','model_sha256','evidence')}
                for name,binding in read(path).items()}
    parent_topology=topology(old_desc)
    candidate_topology=topology(new_desc)
    if repair:=record.get('reviewed_asset_revision'):
        from .reviewed_asset_resume import validate_revision
        validate_revision(repair,root,pp,new_desc,parent_topology,candidate_topology,pinned)
    elif parent_topology!=candidate_topology:
        raise ValueError('Ownership correction changed mechanism or component identities')
    expected=dict(pp)
    expected['provided_source']=dict(pp['provided_source'],annotated_preparation=str(after))
    expected['input_sha256']=dict(pp['input_sha256']);expected['input_sha256'].pop(str(before))
    expected['input_sha256'][str(after)]=verified_digest(after)
    if expected!=rp:raise ValueError('Assembly correction changed original plan, semantic evidence or case configuration')
    scene=Path(new_desc['scene']).resolve(strict=True)
    if scene.parent!=replacement.parent:raise ValueError('Revised physical scene belongs to another attempt')
    for name in ('model.mjb','INITIALIZATION.json','BINDINGS.json'):
        path=scene/name
        pinned({'path':str(path),'sha256':new_desc['input_sha256'][str(path)]},scene)
    tag=record['compiled_scene_revision']['sha256']
    return replacement,root/'stages/prelude/scene_revisions'/tag,root/'stages/reference/revision_00/scene_revisions'/tag
