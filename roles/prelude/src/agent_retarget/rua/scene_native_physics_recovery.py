"""Original-owner reuse of a published author's declared physical fields."""
from pathlib import Path
from types import SimpleNamespace
import json,hashlib
import mujoco
import numpy as np
from agent_retarget.common import verified_digest as digest, dump


def recover(work, source, source_plan, parent_scene_handle, request):
    from .prelude_oakink_compile import finish_source
    from .prelude_semantic_handoff import SourceOperation
    from agent_retarget.retarget.upstream import prepare_provided
    from agent_retarget.scene_init.usdcraft_native import materialize
    from agent_retarget.scene_init.native_authored_physics import verify
    from agent_retarget.scene_init.background import verify_preserved_members
    from .program import ToolFeedbackError
    if not parent_scene_handle or not work.raw_scene_owner():
        raise ToolFeedbackError('Select an existing original-owner scene and a published authored object.')
    oid=request['object_id'];scope=request.get('fields')
    old=Path(source.scene);source.verify_inputs()
    manifest=json.loads(Path(source.manifest).read_bytes())
    ref=manifest['original_inputs'].get('physical_topology_registered.json')
    if not ref or digest(ref)!=manifest['input_sha256'].get(ref):
        raise ToolFeedbackError('This parent lacks an original authored native topology.')
    topology=json.loads(Path(ref).read_bytes())
    from agent_retarget.scene_init.assets import component_groups
    source_groups=component_groups(source.context,source.motion['object_ids'])
    candidates=[(k,x) for k,x in topology.items() if x.get('model_path')
                and (oid in x.get('component_ids',[]) or (k==oid and k in source_groups
                     and set(source_groups[k])==set(x.get('component_ids',()))))]
    if len(candidates)!=1:
        raise ToolFeedbackError('Choose one installed authored asset_id or its released object_id. Available native groups: '+str(
            {k:z.get('component_ids',[])for k,z in topology.items() if z.get('model_path')}))
    _,group=candidates[0]
    native=group.get('evidence',{}).get('native',{})
    if not native or group['model_sha256']!=native.get('sha256') or digest(native['path'])!=native['sha256']:
        raise ToolFeedbackError('This selected group has no intact published authored native artifact.')
    hashes=native['input_sha256']
    urdfs=[p for p,h in hashes.items() if p.endswith('.urdf') and digest(p)==h]
    if len(urdfs)!=1 or str(Path(urdfs[0]).with_name('compile_report.json')) not in hashes:
        raise ToolFeedbackError('This archived asset has no exact published Newton compiler receipt; do not reconstruct it silently.')
    independent=request.get('independent_placement',False)
    if independent and (scope is not None or group['mechanism'].get('independent_placement')):
        raise ToolFeedbackError('Select an existing floating pair without changing any contact or joint properties.')
    # Only an actual requested physical field scope can change a model.
    key=hashlib.sha256(json.dumps(dict(parent=digest(old/'model.mjb'),initial=digest(old/'INITIALIZATION.npz'),
        native=native['sha256'],request=request),sort_keys=True).encode()).hexdigest()
    handle='native_physics_'+key[:20]
    if handle in work.scenes:
        row=work.scenes[handle]
        if digest(row['revision'])!=row['sha256']:raise ValueError('Retained physics revision changed')
        return dict(scene_handle=handle,reused=True,next_tool='review_completed_scene')
    folder=work.root/handle
    folder.mkdir(exist_ok=True)
    serial=work.next_slot('scene_candidates',geometry_signature=key)
    retained_compilation=False
    if independent:
        # Same registered native source; express its unforced floating
        # pair in independent world coordinates. No new asset author.
        group['mechanism']=dict(group['mechanism'],independent_placement=True)
        declaration=native.get('authored_physics') or dict(geoms={},joints={},unsupported=[])
    else:
        retained_desc=folder/'PROVIDED.json'
        retained_compilation=retained_desc.is_file() and not (folder/'provided_reference').exists()
        if retained_compilation:
            # A previous request may have completed compilation and initialization,
            # then failed during immutable evidence validation. Read its exact
            # archived output. Do not repeat the completed compiler or reset.
            from agent_retarget.scene_init.native_authored_physics import declarations, restrict
            native_receipt=folder/'authored_native/NATIVE.json'
            new=json.loads(native_receipt.read_bytes())
            if (Path(new['path']).resolve(strict=True)!=(folder/'authored_native/native.xml').resolve(strict=True)
                    or digest(new['path'])!=new['sha256']
                    or any(digest(path)!=sha for path,sha in new['input_sha256'].items())
                    or new.get('authored_physics')!=restrict(declarations(Path(urdfs[0]),hashes),scope)):
                raise ValueError('Retained authored compilation does not match the signed native source')
        else:
            new=materialize(urdfs[0],hashes,folder/'authored_native',physics_scope=scope)
        declaration=new.get('authored_physics')
        if not declaration or not any(declaration[k] for k in ('geoms','joints')):
            raise ToolFeedbackError('The signed author artifact has no supported selected physical field.')
        # Preserve the author's original physical and visual geometry and source
        # frame. A normalized/scoped assembly needs its original author route,
        # never an implicit body-frame substitution.
        a=mujoco.MjModel.from_xml_path(native['path']);b=mujoco.MjModel.from_xml_path(new['path'])
        if (a.ngeom,a.nbody,a.njnt,a.nu)!=(b.ngeom,b.nbody,b.njnt,b.nu):
            raise ToolFeedbackError('The original author asset had a scoped frame transformation; reuse its original registered asset route.')
        for key_field in ('body_mass','body_inertia','body_pos','body_quat','body_ipos','body_iquat',
                'geom_type','geom_size','geom_pos','geom_quat','geom_rgba','geom_contype','geom_conaffinity',
                'mesh_vert','mesh_face','mesh_texcoord','mesh_facetexcoord','jnt_type','jnt_axis','jnt_pos','jnt_range'):
            if not np.array_equal(getattr(a,key_field),getattr(b,key_field)):
                raise ToolFeedbackError('The source-local authored geometry differs; no automatic physical reinstallation: '+key_field)
        if [a.body(i).name for i in range(a.nbody)]!=[b.body(i).name for i in range(b.nbody)]:
            raise ToolFeedbackError('The source-local authored body binding differs')
        group.update(model_path=new['path'],model_sha256=new['sha256'])
        new['input_sha256']={**hashes,**new['input_sha256']}
        group['evidence']['native']=new
        if group.get('source_frame_registration'):
            reg=group['source_frame_registration']
            if reg['native_model_sha256']!=native['sha256']:
                raise ValueError('Original authors source frame not bound to original native model')
            reg['native_model_sha256']=new['sha256']
    raw_ref=work.plan['prelude_raw_origin']
    if digest(raw_ref['path'])!=raw_ref['sha256']:raise ValueError('Original raw source changed')
    raw=json.loads(Path(raw_ref['path']).read_bytes())
    old_assets=json.loads((old/'ASSETS.json').read_bytes())
    bindings=json.loads((old/'BINDINGS.json').read_bytes())
    previous=json.loads((old/'RECONSTRUCTED_BACKGROUND.json').read_bytes())['objects'] if (old/'RECONSTRUCTED_BACKGROUND.json').is_file() else []
    names={r['object_id']:r['body_name'] for r in bindings if r.get('reference_scope')=='estimated_initial_environment_pose'}
    indices={}
    for row in previous:
        name=names[row['object_id']];n=row.get('usdcraft_native')
        idx=name.removeprefix('context_').removesuffix('_'+n['root_link']) if n else name.removeprefix('object_')
        if not idx.isdecimal():raise ValueError('Retained context binding differs')
        indices[row['object_id']]=int(idx)
    cfg=work.cfg
    args=SimpleNamespace(robot=None,cache=Path(cfg['cache']),read_only_caches=cfg['read_only_caches'],registry=None,topology=None,collision_proxy=None)
    assets=json.loads(Path(raw['original_inputs']['ORIGINAL_ASSETS.json']).read_bytes())
    operation=SourceOperation(work.plan['source_task_card'],work.plan['manifest'])
    original=mujoco.MjModel.from_binary_path(str(old/'model.mjb'))
    kept=[r['object_id'] for r in bindings if r['object_id'] not in group['component_ids']]
    if retained_compilation:
        desc=retained_desc.resolve(strict=True)
        sealed=json.loads(desc.read_bytes())
        saved_topology=Path(sealed['original_inputs']['physical_topology_registered.json']).resolve(strict=True)
        if (Path(sealed['scene']).resolve(strict=True)!=(folder/'scene').resolve(strict=True)
                or any(sealed[k]!=raw[k] for k in ('source_id','motion','geometry','context','meshes'))
                or saved_topology!=(folder/'REGISTERED_TOPOLOGY.json').resolve(strict=True)
                or json.loads(saved_topology.read_bytes())!=topology
                or any(digest(path)!=sha for path,sha in sealed['input_sha256'].items())):
            raise ValueError('Retained scene compilation differs from this original source and physical request')
        for artifact in ('model.mjb','INITIALIZATION.npz','BINDINGS.json','ASSETS.json'):
            file=(folder/'scene'/artifact).resolve(strict=True)
            if sealed['input_sha256'].get(str(file))!=digest(file):
                raise ValueError('Retained native scene artifact changed: '+artifact)
    else:
        desc=finish_source(folder,raw['source_id'],args,source.motion,source.context,source.geometry,list(map(str,source.motion['object_ids'])),
            source.meshes,assets,topology,input_root=Path(raw['motion']).parent,registered_background=previous,
            prior_native_prefixes={k:v['prefix'] for k,v in old_assets.items() if v.get('component_bodies')},
            prior_context_indices=indices,scene_only=True,operation=operation,
            retained_physics=dict(model=original,bindings=bindings,identities=kept,
                                  supports=json.loads((old/'SUPPORTS.json').read_bytes())))
    scene=folder/'scene';model=mujoco.MjModel.from_binary_path(str(scene/'model.mjb'))
    after=json.loads((scene/'ASSETS.json').read_bytes())
    verify_preserved_members(model,json.loads((scene/'BINDINGS.json').read_bytes()),original,bindings,kept,
        old_assets=old_assets,assets=after,preserve_xml_roundoff=True)
    prefix=next(v['prefix'] for v in after.values() if v.get('component_bodies') and set(group['component_ids'])<=set(v['component_bodies']))
    if independent:
        report=next(x for x in after.values() if x.get('prefix')==prefix)
        free=report['free_joints']
        if set(free)!=set(group['component_ids']) or len(free)!=2:
            raise ValueError('Missing independent source body in final scene')
        for uid,name in free.items():
            body=model.body(report['component_bodies'][uid])
            joint=model.joint(name)
            if (model.body_parentid[body.id]!=0 or model.jnt_bodyid[joint.id]!=body.id
                    or model.jnt_type[joint.id]!=mujoco.mjtJoint.mjJNT_FREE):
                raise ValueError('World placement not present in the installed binary')
    verify(model,declaration,prefix)
    plan=json.loads(Path(source_plan).read_bytes())
    plan['provided_source']=dict(annotated_preparation=str(desc),active_hands=source.active_hands)
    plan['input_sha256'][str(desc)]=digest(desc)
    plan_file=folder/'SCENE_PLAN.json';dump(plan_file,plan)
    handoff=prepare_provided(plan_file,folder/'provided_reference')
    revision=folder/'REVISION.json'
    dump(revision,dict(status='prepared',reference_plan=str(plan_file),handoff=str(handoff),source_scope_unchanged=True,
        source_clock_unchanged=True,full_task_physics_executed=False,admission_is_not_geometry_acceptance=True,
        unchanged_objects=kept,original_author_physics=request,original_parent=parent_scene_handle,model_sha256=digest(scene/'model.mjb'),retained_compilation=retained_compilation))
    work.counts['scene_candidates']=serial+1
    work.scenes[handle]=dict(revision=str(revision),sha256=digest(revision),review=None,geometry_signature=key)
    work.save()
    return dict(scene_handle=handle,reused=False,author_model_calls=0,retained_compilation=retained_compilation,installed_physics=(dict(world_free_joints=free)
                    if independent else {k:declaration[k]for k in ('geoms','joints','unsupported')}),
                next_tool='review_completed_scene')
