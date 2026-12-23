"""Complete preparation/reset stages shared by IK, control and replay.

Ports Flash/CHORD support preparation, keeps native MuJoCo mechanism import,
and exports one immutable physical model + full integration state. Canonical
source trajectories are reference evidence, never rewritten by settling.
"""
from agent_retarget.storage_pressure import atomic_npz
from dataclasses import dataclass,asdict
from pathlib import Path
from types import SimpleNamespace
import json,hashlib,os
import numpy as np
from .assets import asset_inventory,sha,import_mechanism
from .source_frame_registration import native_free_velocity, source_frame_bindings, source_pose_from_body


@dataclass(frozen=True)
class Settings:
    timestep_s:float=.001
    settling_s:float=.25
    verification_s:float=1.
    velocity_sigma_frames:float=2.
    density_kg_m3:float=1000.
    # Borrow physical coefficients, not engine-specific PhysX solver knobs.
    object_friction:float=.8
    support_friction:float=1.
    surface_contact_skin_m:float=.0001
    arena_memory_mb:int=256
    reuse_floor_for_coplanar_supports:bool=False


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial')
    with temp.open('w') as stream:
        stream.write(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
    temp.replace(path)


def transform_source(motion):
    from .source import source_times,world_from_source
    world=world_from_source(motion);A=world[:3,:3]
    poses=motion['object_transforms'].copy()
    poses[:,:,:3,:3]=np.einsum('ij,tojk->toik',A,poses[:,:,:3,:3])
    poses[:,:,:3,3]=np.einsum('ij,toj->toi',A,poses[:,:,:3,3])+world[:3,3]
    times=source_times(motion)
    if len(times)<2 or np.any(np.diff(times)<=0) or not np.isfinite(poses).all():raise ValueError('Invalid canonical source')
    if not np.allclose(poses[:,:,3,:],[0,0,0,1]):raise ValueError('Invalid homogeneous source transforms')
    if not (np.allclose(np.linalg.det(poses[:,:,:3,:3]),1,atol=1e-5) and np.allclose(np.swapaxes(poses[:,:,:3,:3],-1,-2)@poses[:,:,:3,:3],np.eye(3),atol=1e-5)):raise ValueError('Invalid source rotations')
    return times,poses


class MeshPool:
    def __init__(self,paths):self.paths=paths;self.cache={}
    def get(self,oid,scale=1):
        import trimesh
        if scale!=1:raise ValueError('Canonical mesh scales remain one')
        if oid not in self.cache:
            m=trimesh.load(self.paths[oid],force='mesh',process=False,skip_materials=True)
            self.cache[oid]=dict(verts=np.asarray(m.vertices),hull=np.asarray(m.convex_hull.vertices),
                com=np.asarray(m.center_mass if m.is_watertight else m.vertices.mean(axis=0)))
        return self.cache[oid]


def reconstruct_supports(ids,poses,meshes,fps=120.,*,excluded_seed_ids=()):
    """Execute upstream support_disks on complete scene, without outcome filtering.

    Optional scene slots are the only interface extension. Upstream rest-run,
    disk merge, phantom removal, COM/bottom pruning and fallback stay unchanged.
    Fixtures are thin, fixed surfaces, not full-height cylinders under fingers.
    """
    slots=[f'component_{i}' for i in range(len(ids))]
    clip={'scene_object_slots':slots,'desk_context_ids':np.array(ids),'desk_context_scales':np.ones(len(ids)),
          'desk_support_seed_exclusions':tuple(excluded_seed_ids),
          'desk_context_poses':np.moveaxis(poses,1,0)}
    for i,(s,oid) in enumerate(zip(slots,ids)):
        clip[f'obj_{s}_id']=oid;clip[f'obj_{s}_pose']=poses[:,i]
    cfg=SimpleNamespace(still_speed=.03,still_ang_speed=.3,min_still_sec=.1667,disk_height=.01,
        phantom_in_disk_frac=.9,phantom_z=.10,consolidate_z=.05,rest_band=[-.02,.25],contact_z=.02)
    from .third_party.flash import desk
    disks=desk.support_disks(clip,meshes,cfg,fps)
    return disks,dict(provider='FlashDexRetarget/CHORD',commit='7919f8ae0fce5d88d634f8137e9dfe9a40da22fb',
        cfg=vars(cfg),complete_source_objects_used=ids,disks=disks.tolist(),estimated_geometry=True,
        articulated_parts_excluded_from_support_seeding=sorted(excluded_seed_ids),
        original_source_unchanged=True,primitive='fixed thin support surfaces')


def support_context(ids, poses, mesh_paths, registered_background):
    """Include explicitly stationary observed props in the existing support fitter.

    A registration supplies an initial pose, not a measured motion track. Only
    an attributed stationary observation may supply a constant fitting context.
    This context never becomes object reference/actuation: the prop is still a
    free body in the simulator. Source-only callers retain the original inputs.
    """
    from .background import validate_registration
    context_ids = list(ids); context_poses = poses; context_meshes = dict(mesh_paths)
    assumptions = []
    for record in registered_background:
        pose = validate_registration(record, context_ids)
        hypothesis = record.get('support_reference')
        if hypothesis is None:
            continue
        if (hypothesis.get('kind') != 'stationary_observation'
                or not hypothesis.get('evidence')):
            raise ValueError('Background support context needs an attributed stationary observation')
        oid = record['object_id']
        context_ids.append(oid); context_meshes[oid] = record['mesh_path']
        context_poses = np.concatenate([context_poses,
            np.broadcast_to(pose, (len(poses), 1, 4, 4))], axis=1)
        assumptions.append(dict(object_id=oid, **hypothesis,
            interpretation='Constant estimated context for support fitting only; not GT or a kinematic constraint'))
    return context_ids, context_poses, context_meshes, assumptions


def estimate_initial_velocities(times,poses,sigma=2.):
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    # The same smooth-before-differentiate convention used in Flash packing.
    p=gaussian_filter1d(poses[:,:,:3,3],sigma,axis=0,mode='nearest') if sigma else poses[:,:,:3,3]
    linear=np.gradient(p,times,axis=0,edge_order=1)
    angular=np.empty_like(linear)
    for i in range(poses.shape[1]):
        q=Rotation.from_matrix(poses[:,i,:3,:3]).as_quat()
        dq=Rotation.from_quat(q[1:])*Rotation.from_quat(q[:-1]).inv()
        v=dq.as_rotvec()/np.diff(times)[:,None]
        angular[:,i]=np.r_[v[:1],v]
    if sigma:angular=gaussian_filter1d(angular,sigma,axis=0,mode='nearest')
    return linear[0],angular[0]


def add_passive_body(spec,oid,index,pose,mesh,collisions,cfg,*,fixed_environment=False,visual_rgba=None,native_appearance=None):
    """One asset path for tracked objects and reconstructed removable props."""
    import mujoco
    from scipy.spatial.transform import Rotation
    from .inertial import estimated_inertia
    name=f'object_{index}';geom=f'obj_{index}'
    body=spec.worldbody.add_body(name=name,pos=pose[:3,3],quat=Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]])
    if fixed_environment:
        mass=0.;estimate=dict(scope='Static observed environment working surface, no simulated body inertia')
    else:
        body.add_freejoint(name=name+'_joint')
        mass,center,inertia,estimate=estimated_inertia(mesh,cfg.density_kg_m3)
        vals,axes=np.linalg.eigh(inertia)
        if np.linalg.det(axes)<0:axes[:,0]*=-1
        body.mass=mass;body.ipos=center;body.inertia=vals;body.iquat=Rotation.from_matrix(axes).as_quat()[[3,0,1,2]];body.explicitinertial=True
    spec.add_mesh(name=geom+'_visual',file=str(Path(mesh).resolve()))
    rgba = [.7,.75,.8,1] if visual_rgba is None else visual_rgba
    body.add_geom(name=geom+'_visual',type=mujoco.mjtGeom.mjGEOM_MESH,meshname=geom+'_visual',contype=0,conaffinity=0,mass=0,group=0,rgba=rgba)
    if native_appearance:
        from .native_appearance import apply_rigid_appearance
        apply_rigid_appearance(spec,body,geom+'_visual',native_appearance)
    surface = None
    if fixed_environment:
        from .support_primitive import explicit_support_box

        surface = explicit_support_box(mesh, collisions)
    contact = dict(contype=1, conaffinity=3, mass=0, group=3, condim=4,
                   friction=[cfg.support_friction if fixed_environment else cfg.object_friction, .002, 0],
                   margin=0, solref=[.02, 1])
    if surface:
        body.add_geom(name=f'{geom}_0', type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=surface['center_m'], size=surface['half_size_m'], **contact)
    else:
        for k,path in enumerate(collisions):
            part=geom+f'_{k}'
            spec.add_mesh(name=part,file=str(Path(path).resolve()))
            body.add_geom(name=part,type=mujoco.mjtGeom.mjGEOM_MESH,meshname=part,**contact)
    binding=dict(object_id=oid,body_name=name,kind='fixed_environment' if fixed_environment else 'free_component')
    if not fixed_environment:binding['joint_name']=name+'_joint'
    report=dict(source_sha256=sha(mesh),mass_kg=mass,inertia_estimate=estimate,collision_sha256={str(p):sha(p) for p in collisions})
    if surface:
        report['measured_support_box'] = surface
    if native_appearance:
        report['native_appearance']=native_appearance
    return binding,report


def _inherit_supports(spec, parent, report):
    """A component-only revision keeps the selected installed plane and disks, including removed disks' gaps in numbering."""
    import mujoco
    floor=parent.geom('floor')
    ids=[int(i) for i in np.flatnonzero(parent.geom_bodyid==0)
         if parent.geom(int(i)).name.startswith('support_inferred_')]
    if (floor.bodyid[0]!=0 or parent.geom_type[floor.id]!=mujoco.mjtGeom.mjGEOM_PLANE
            or len(ids)!=len(report.get('disks',())) or
            any(parent.geom_type[i]!=mujoco.mjtGeom.mjGEOM_CYLINDER for i in ids)):
        raise ValueError('Installed world supports differ from the selected parent support record')
    for i in [floor.id,*ids]:
        geom=spec.geom('floor') if i==floor.id else spec.worldbody.add_geom(
            name=parent.geom(i).name,type=mujoco.mjtGeom.mjGEOM_CYLINDER)
        for key in ('pos','quat','size','friction','solref','solimp','rgba'):
            setattr(geom,key,getattr(parent,'geom_'+key)[i].copy())
        for key in ('group','priority','contype','conaffinity','condim','solmix','margin','gap'):
            setattr(geom,key,getattr(parent,'geom_'+key)[i].item())
    if hasattr(mujoco.mjtEnableBit,'mjENBL_MULTICCD'):
        mask=int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
        spec.option.enableflags=(spec.option.enableflags & ~mask) | (parent.opt.enableflags & mask)
    else:
        mask=int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        spec.option.disableflags=(spec.option.disableflags & ~mask) | (parent.opt.disableflags & mask)
    return report


def prepare_scene(robot_xml,motion,context,mesh_paths,collision_paths,library,folder,cfg=None,*,registered_background=(),asset_registry=None,asset_namespace=None,asset_aliases=None,observed_supports=None,diagnostic_observed_scene=False,arena_ground=None,activate_hand_contacts=False,tracked_asset_appearance=None,inferred_support_multiccd=False,prior_native_prefixes=None,prior_context_indices=None,retained_physics=None):
    """No implicit multipart fallback; return an actionable asset repair inventory."""
    import mujoco
    from scipy.spatial.transform import Rotation
    from agent_retarget.retarget.physics_scene import source_inertia,ScenePhysics
    cfg=cfg or Settings();folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    ids=list(map(str,motion['object_ids']));times,poses=transform_source(motion)
    if asset_registry is not None:
        if not asset_namespace or asset_aliases is None:raise ValueError('Registry needs an explicit namespace and component bindings')
        shared=asset_registry.scene_library(asset_namespace,asset_aliases)
        overlap=set(library)&set(shared)
        if overlap:raise ValueError('Physical asset has two providers: '+str(sorted(overlap)))
        library=dict(library,**shared)
    inventory=asset_inventory(context,ids,library);write(folder/'ASSET_INVENTORY.json',inventory)
    write(folder/'ASSET_CAPABILITIES.json',{r['asset_id']:dict(functional_scope=r.get('functional_scope'),capabilities=r.get('capabilities'),
        registry_content_key=r.get('registry_content_key'),registry_alias=r.get('registry_alias')) for r in inventory})
    unresolved=[x for x in inventory if not x['ready']]
    if unresolved:
        write(folder/'REPAIR_REQUESTS.json',dict(status='requires_physical_asset',assets=unresolved,
            source_hashes={oid:sha(mesh_paths[oid]) for x in unresolved for oid in x['parts']},
            repair_scope='Asset-level repair reused across all scenes; canonical geometry/identities and task goals preserved'))
        return dict(prepared=False,reason='Missing complete physical mechanism model',unresolved_asset_ids=[x['asset_id'] for x in unresolved])
    if robot_xml is None and activate_hand_contacts:
        raise ValueError('Object-only scene construction has no robot contact geometry')
    spec = mujoco.MjSpec() if robot_xml is None else mujoco.MjSpec.from_file(str(robot_xml))
    if type(cfg.arena_memory_mb) is not int or cfg.arena_memory_mb<1:raise ValueError('Positive shared engine working-memory budget required')
    spec.memory=cfg.arena_memory_mb*1024*1024
    if spec.actuators and any('object' in a.name for a in spec.actuators):raise ValueError('Robot template includes object actuation')
    # Input must be a robot-only template, not a previous task's scene.
    if any('object' in b.name for b in spec.bodies):raise ValueError('Use the reusable robot-only asset')
    restored_hand_contacts = []
    if activate_hand_contacts:
        from agent_retarget.retarget.physics_scene import activate_template_hand_contacts

        restored_hand_contacts = activate_template_hand_contacts(spec)
    for mesh in spec.meshes:
        if mesh.file and not Path(mesh.file).is_absolute():mesh.file=str((Path(robot_xml).parent/(spec.meshdir or '')/mesh.file).resolve())
    spec.meshdir='';spec.option.timestep=cfg.timestep_s;spec.option.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations=20;spec.option.ls_iterations=50
    statics=[g for g in spec.geoms if g.name=='floor']
    if not statics:
        spec.worldbody.add_geom(name='floor',type=mujoco.mjtGeom.mjGEOM_PLANE,size=[0,0,.05],contype=1,conaffinity=3,friction=[cfg.support_friction,.002,0])
    from .source import nominal_fps,world_from_source
    if (robot_xml is None and arena_ground is None and observed_supports is None
            and retained_physics is not None and retained_physics.get('supports') is not None):
        support_report=_inherit_supports(spec,retained_physics['model'],retained_physics['supports'])
    elif observed_supports is not None:
        from agent_retarget.rgbd.observed_scene import add_supports
        support_report=add_supports(spec,observed_supports,world_from_source(motion),folder/'observed_supports',cfg,diagnostic=diagnostic_observed_scene)
        if activate_hand_contacts:
            # Single-point mesh contacts can let broad bases tunnel through
            # thin, finite support hulls. Preserve the hulls and material
            # settings, and use MuJoCo's native multi-point manifold.
            spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_MULTICCD
            support_report['native_collision_manifold']='multiccd'
    elif any(r.get('scene_geometry_role')=='observed_working_surface' and not r.get('local_support') for r in registered_background):
        # Explicit source-grounded static working geometry replaces inferred
        # trajectory disks. Its placement is already estimated from images and
        # context relations, never from the tracked source motion.
        from .background import validate_registration
        surfaces=[r for r in registered_background if r.get('scene_geometry_role')=='observed_working_surface']
        for row in surfaces:validate_registration(row,ids)
        support_report=dict(provider='Explicit finite observed working surfaces',disks=[],
            surface_evidence=[r['surface_evidence'] for r in surfaces],trajectory_supports_used=False,
            estimated_geometry=True,hidden_table_construction_unknown=True)
    else:
        support_ids,support_poses,support_meshes,assumptions=support_context(
            ids,poses,mesh_paths,registered_background)
        pool=MeshPool(support_meshes)
        # A retained joint or connector can hold a stationary part above the working surface.
        # Keep the part for clearance/pruning; its stillness is no evidence of a separate support.
        attached_parts = {mechanism['child_component_id'] for row in inventory
                          if (mechanism := row.get('mechanism', {})).get('kind') in
                          ('hinge','slide','flexible_connector')}
        disks,support_report=reconstruct_supports(support_ids,support_poses,pool,nominal_fps(motion),
                                                 excluded_seed_ids=attached_parts)
        support_report['complete_source_objects_used']=ids
        support_report['complete_scene_objects_used']=support_ids
        support_report['estimated_background_support_context']=assumptions
        support_report['source_nominal_fps']=nominal_fps(motion)
        support_report['source_clock_policy']='Support provider uses declared nominal rate; source timestamps remain exact for derivatives/interpolation'
        # Flash's thin disks retain space underneath. Their inferred heights stay
        # explicit; floor is lowered only when scan geometry starts below zero.
        if arena_ground is None:
            bottom=min(float((pool.get(oid)['verts']@support_poses[0,i,:3,:3].T+support_poses[0,i,:3,3])[:,2].min()) for i,oid in enumerate(support_ids))
            floor=spec.geom('floor');floor.pos=[0,0,min(0,bottom-cfg.surface_contact_skin_m)]
            floor.contype=1;floor.conaffinity=3;floor.friction=[cfg.support_friction,.002,0]
        if cfg.reuse_floor_for_coplanar_supports and arena_ground is None and len(disks):
            # The active, horizontal scene floor already provides this bearing level.
            floor_height = float(spec.geom('floor').pos[2])
            top_height = disks[:, 2] - cfg.surface_contact_skin_m
            coplanar = np.abs(top_height - floor_height) <= .001
            if coplanar.any():
                support_report['supports_reusing_floor'] = dict(
                    geom='floor', height_m=floor_height,
                    omitted_inferred_disks=disks[coplanar].tolist())
                disks = disks[~coplanar]
                support_report['disks'] = disks.tolist()
        if len(disks) and inferred_support_multiccd:
            if hasattr(mujoco.mjtEnableBit,'mjENBL_MULTICCD'):
                spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
            else:
                spec.option.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
            support_report['native_collision_manifold']='multiccd'
        for k,(x,y,z,r,h) in enumerate(disks):
            spec.worldbody.add_geom(name=f'support_inferred_{k:03d}',type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[r,h/2,0],pos=[x,y,z-h/2-cfg.surface_contact_skin_m],contype=1,conaffinity=3,
                friction=[cfg.support_friction,.002,0],condim=4,rgba=[.45,.48,.5,1])
    if arena_ground is not None:
        from agent_retarget.rgbd.ground import ArenaGround
        if not isinstance(arena_ground,ArenaGround):raise TypeError('Explicit attributed ArenaGround required')
        expected_frame='camera' if observed_supports is not None else 'source'
        inherited=arena_ground.inherited_plane is not None and arena_ground.input_frame=='world'
        if not inherited and arena_ground.input_frame!=expected_frame:
            raise ValueError('Arena ground coordinate frame differs from the support/source input frame')
        ground_record=arena_ground.add_to(spec,np.eye(4) if inherited else world_from_source(motion),
            support_friction=cfg.support_friction)
        write(folder/'ARENA_GROUND.json',ground_record)
        support_report.update(arena_ground=ground_record,infinite_floor_collision=True,
            inherited_display_floor_visible=True,ground_role='Arena boundary, separate from task support geometry')
    native_parts=set();bindings=[];asset_reports={}
    prefixes=dict(prior_native_prefixes or {})
    if len(set(prefixes.values()))!=len(prefixes):
        raise ValueError('Duplicate parent native asset prefix')
    slots={}
    for asset,prefix in prefixes.items():
        number=prefix.removeprefix('mechanism_').removesuffix('_')
        if not number.isdecimal() or prefix!=f'mechanism_{int(number)}_':
            raise ValueError('Invalid parent native prefix for '+asset)
        slots[asset]=int(number)
    next_slot=max(slots.values(),default=-1)+1
    ordered=sorted(inventory,key=lambda row:slots.get(row['asset_id'],next_slot)) if slots else inventory
    for record in ordered:
        if record['kind']=='native_mechanism' or (record['kind']=='rigid' and record.get('model_path')):
            from .mechanisms import initial_joint_positions
            source_poses={oid:poses[0,ids.index(oid)] for oid in record['parts']}
            if record.get('source_frame_registration') is not None:
                source_frame_bindings(record,source_mesh_sha256={oid:sha(mesh_paths[oid]) for oid in record['parts']})
            if record.get('mechanism'):
                record=dict(record,initial_joint_positions=initial_joint_positions(record,source_poses))
            identity=record['asset_id']
            prefix=prefixes.get(identity)
            if prefix is None:
                prefix=f'mechanism_{next_slot}_'
                next_slot+=1
            attached=import_mechanism(spec,record,source_poses,prefix)
            asset_reports[record['asset_id']]=attached;native_parts.update(record['parts'])
            component_frames=(attached.get('source_frame_registration') or {}).get('components',{})
            for oid,body in attached['component_bodies'].items():
                binding=dict(object_id=oid,body_name=body,kind='native_component',asset_id=record['asset_id'])
                if oid in component_frames:
                    binding['body_from_source_m']=component_frames[oid]['body_from_source_m']
                bindings.append(binding)
    collision_for = collision_paths if callable(collision_paths) else collision_paths.__getitem__
    for i,oid in enumerate(ids):
        if oid in native_parts:continue
        binding,report=add_passive_body(spec,oid,i,poses[0,i],mesh_paths[oid],collision_for(oid),cfg)
        bindings.append(binding);asset_reports[oid]=report
    for binding in bindings:binding['reference_scope']='released_motion_track'
    from agent_retarget.rgbd.work_surface_appearance import apply_body_colors
    apply_body_colors(spec, bindings, tracked_asset_appearance)
    # Install a released map only on the visual that uses its exact OBJ UV layout.
    # Native authored visuals retain their own material and texture assignments.
    from agent_retarget.rua.scene_appearance import released_texture
    for row in bindings:
        oid = row['object_id']
        source_path = Path(mesh_paths[oid]).resolve()
        style = released_texture(source_path)
        if not style:
            continue
        for geom in spec.body(row['body_name']).geoms:
            if geom.contype or geom.conaffinity or not geom.meshname or geom.material:
                continue
            mesh = spec.mesh(geom.meshname)
            if not mesh.file or Path(mesh.file).resolve() != source_path:
                continue
            name = geom.name + '_official'
            texture = style['texture']
            if Path(texture).suffix.lower() in ('.jpg','.jpeg'):
                from PIL import Image
                texture = folder/(style['input_sha256'][texture]+'.png')
                if not texture.exists():
                    with Image.open(style['texture']) as image:
                        image.convert('RGB').save(texture)
            spec.add_texture(name=name,type=mujoco.mjtTexture.mjTEXTURE_2D,file=str(texture))
            material = spec.add_material(name=name,rgba=[1,1,1,1])
            material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
            geom.material = name
            geom.rgba = [1,1,1,1]

    background=[]
    context_indices=dict(prior_context_indices or {})
    reserved=set(context_indices.values())
    if (set(context_indices)-{row['object_id'] for row in registered_background}
            or len(reserved)!=len(context_indices)
            or any(type(i) is not int or i<0 for i in reserved)):
        raise ValueError('Invalid prior registered-context indices')
    next_context_index=len(ids)
    tracked_bodies={binding['body_name'] for binding in bindings}
    for record in registered_background:
        from .background import fixed_environment,validate_registration
        pose=validate_registration(record,ids+[r['object_id'] for r in background])
        fixed=fixed_environment(record)
        index=context_indices.get(record['object_id'])
        if index is None:
            while next_context_index in reserved:
                next_context_index+=1
            index=next_context_index
            next_context_index+=1
        if record.get('usdcraft_native'):
            from .usdcraft_native import attach_background
            binding,report=attach_background(spec,record,index,pose,fixed)
        else:
            if f'object_{index}' in tracked_bodies:
                raise ValueError('Prior registered-context index conflicts with a tracked body')
            binding,report=add_passive_body(spec,record['object_id'],index,pose,record['mesh_path'],record['collision_paths'],cfg,
                fixed_environment=fixed,visual_rgba=record.get('visual_rgba'),
                native_appearance=record.get('native_appearance'))
        binding['reference_scope']='estimated_initial_environment_pose'
        bindings.append(binding);asset_reports[record['object_id']]=dict(report,registration=record,passive_removable=not fixed)
        background.append(record)
    metadata=[dict(prefix=r['prefix'],mechanism=r['mechanism']) for r in asset_reports.values() if r.get('mechanism')]
    if metadata:spec.add_text(name='dex_passive_mechanisms',data=json.dumps(metadata,separators=(',',':')))
    from agent_retarget.retarget.media_scene import configure_oakink_scene_display
    display = configure_oakink_scene_display(spec, poses[:, :, :3, 3])
    if retained_physics is not None:
        from .native_authored_physics import retain_installed_physics
        retain_installed_physics(spec,retained_physics['model'],retained_physics['bindings'],
                                 bindings,retained_physics['identities'])
    model=spec.compile();initial_q=model.qpos0.copy()
    for r in asset_reports.values():
        for name,value in r.get('initial_joint_positions',{}).items():
            a=model.jnt_qposadr[model.joint(name).id]
            if model.jnt_type[model.joint(name).id]==mujoco.mjtJoint.mjJNT_BALL:initial_q[a:a+4]=value
            else:initial_q[a]=value
    for b in bindings:
        b['body_id']=model.body(b['body_name']).id
        if 'joint_name' in b:
            jid=model.joint(b['joint_name']).id;b.update(joint_id=jid,qpos_address=int(model.jnt_qposadr[jid]),dof_address=int(model.jnt_dofadr[jid]))
    model.opt.timestep=cfg.timestep_s
    mujoco.mj_saveModel(model,str(folder/'model.mjb'),None)
    (folder/'scene.xml').write_text(spec.to_xml())
    if robot_xml is None or background or observed_supports is not None:
        from .background import write_compiled_membership
        write_compiled_membership(folder,model,bindings,background,ids,support_report)
    linear,angular=estimate_initial_velocities(times,poses,cfg.velocity_sigma_frames)
    initial_v=np.zeros(model.nv)
    for b in bindings:
        if b['kind']=='free_component' and b['reference_scope']=='released_motion_track':
            i=ids.index(b['object_id']);d=b['dof_address'];initial_v[d:d+3]=linear[i]
            # MuJoCo free-joint angular velocity is body-local.
            initial_v[d+3:d+6]=poses[0,i,:3,:3].T@angular[i]
    for asset in asset_reports.values():
        if not asset.get('root_component_id'):continue
        component_frames=(asset.get('source_frame_registration') or {}).get('components',{})
        for oid,name in asset['free_joints'].items():
            i=ids.index(oid);jid=model.joint(name).id;d=model.jnt_dofadr[jid]
            body_from_source=component_frames.get(oid,{}).get('body_from_source_m')
            initial_v[d:d+3],initial_v[d+3:d+6]=native_free_velocity(
                poses[0,i],linear[i],angular[i],body_from_source)
        oid=asset['root_component_id'];i=ids.index(oid)
        m=asset.get('mechanism',{})
        if m.get('kind')=='hinge':
            child=m['child_component_id'];j=ids.index(child);axis_world=poses[0,i,:3,:3]@np.array(m['axis_parent'])
            initial_v[model.jnt_dofadr[model.joint(asset['prefix']+m.get('joint_name','hinge')).id]]=float((angular[j]-angular[i])@axis_world)
        elif m.get('kind')=='slide':
            child=m['child_component_id'];j=ids.index(child);axis_world=poses[0,i,:3,:3]@np.array(m['axis_parent'])
            relative_linear=linear[j]-linear[i]-np.cross(angular[i],poses[0,j,:3,3]-poses[0,i,:3,3])
            initial_v[model.jnt_dofadr[model.joint(asset['prefix']+m.get('joint_name','slide')).id]]=float(relative_linear@axis_world)
        elif m.get('kind')=='detachable_connection':
            child=m['child_component_id'];j=ids.index(child);axis_world=poses[0,i,:3,:3]@np.array(m['axis_parent'])
            turn_rate=float((angular[j]-angular[i])@axis_world)
            relative_linear=linear[j]-linear[i]-np.cross(angular[i],poses[0,j,:3,3]-poses[0,i,:3,3])
            pivot_world=poses[0,i,:3,:3]@np.asarray(m['pivot_parent_m'])+poses[0,i,:3,3]
            relative_linear-=np.cross(turn_rate*axis_world,poses[0,j,:3,3]-pivot_world)
            initial_v[model.jnt_dofadr[model.joint(asset['prefix']+'travel').id]]=float(relative_linear@axis_world)
            if m['connection']!='guide':initial_v[model.jnt_dofadr[model.joint(asset['prefix']+'turn').id]]=turn_rate
        elif m.get('kind')=='flexible_connector':
            from .flexible_connector import flexible_seed
            child=m['child_component_id'];j=ids.index(child);dt=1e-4;predicted=[]
            for k in [i,j]:
                t=poses[0,k].copy();t[:3,3]+=linear[k]*dt;t[:3,:3]=Rotation.from_rotvec(angular[k]*dt).as_matrix()@t[:3,:3];predicted.append(t)
            q1=initial_q.copy()
            for name,value in flexible_seed(m,np.linalg.inv(predicted[0])@predicted[1]).items():
                a=model.jnt_qposadr[model.joint(asset['prefix']+name).id];q1[a:a+4]=value
            differential=np.zeros(model.nv);mujoco.mj_differentiatePos(model,differential,dt,initial_q,q1)
            for name in m['joint_names']:
                a=model.jnt_dofadr[model.joint(asset['prefix']+name).id];initial_v[a:a+3]=differential[a:a+3]
    floating_velocity = _seed_floating_velocities(
        model, initial_q, initial_v, asset_reports, bindings, ids, linear, angular)
    atomic_npz(np.savez_compressed, folder/'CANONICAL_SOURCE.npz',time_s=times,object_ids=motion['object_ids'],object_transforms_world=poses)
    write(folder/'BINDINGS.json',bindings);write(folder/'SUPPORTS.json',support_report);write(folder/'ASSETS.json',asset_reports)
    write(folder/'RECONSTRUCTED_BACKGROUND.json',dict(objects=background,original_task_objects=ids,
        original_task_reference_unchanged=True,estimated_props_not_task_targets=True,
        note='Source-visible registered props enter physics as free bodies. Their pose is an estimate, never a released constant trajectory.'))
    from .source import world_from_source
    write(folder/'PREPARATION.json',dict(prepared=True,settings=asdict(cfg),model_sha256=sha(folder/'model.mjb'),
        scene_display=display,
        restored_template_hand_contacts=restored_hand_contacts,
        world_from_source=world_from_source(motion).tolist(),source_nominal_fps=nominal_fps(motion),source_clock_explicit='source_time_s' in motion,
        source_rewritten=False,physics_shared_by_ik_and_control=True,asset_inventory=inventory,
        velocity_method='Smoothed source derivatives; local free-joint angular convention',
        **({'source_floating_velocity':floating_velocity} if floating_velocity else {}),
        migration='Flash/CHORD support preparation + native articulated assets + shared MuJoCo reset'))
    return dict(prepared=True,model=model,bindings=bindings,initial_qpos=initial_q,initial_qvel=initial_v)


def _seed_floating_velocities(model, qpos, qvel, assets, bindings, ids, linear, angular):
    """Map tracked source twists to the host's existing independent floating layout."""
    import mujoco

    from .mechanisms import tracked_floating_layout
    from .source_frame_registration import source_frame_point_world

    tracked = {row['body_id']: row for row in bindings if row['object_id'] in ids}
    layouts = {}
    for asset in assets.values():
        if asset.get('mechanism', {}).get('kind') != 'native_passive':
            continue
        native = (asset.get('asset_provenance') or {}).get('native', {})
        for names in native.get('floating_coordinates', {}).values():
            if len(names) != 4:
                continue
            names = [asset['prefix'] + name for name in names]
            first = model.joint(names[0]).id
            parent = int(model.body_parentid[model.jnt_bodyid[first]])
            layout = tracked_floating_layout(model, parent, names)
            if layout is not None and layout[0] in tracked and parent in tracked:
                layouts[layout[0]] = names
    if not layouts:
        return []

    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    jacobian = np.empty((6, model.nv))
    report = []
    for body, names in sorted(layouts.items()):
        binding = tracked[body]
        i = ids.index(binding['object_id'])
        point = source_frame_point_world(data, binding, np.zeros(3))
        mujoco.mj_jac(model, data, jacobian[:3], jacobian[3:], point, body)
        addresses = [int(model.jnt_dofadr[model.joint(name).id]) for name in names]
        channels = [*addresses[:3], *range(addresses[3], addresses[3]+3)]
        target = np.concatenate((linear[i], angular[i]))
        residual = target - jacobian @ qvel
        qvel[channels] += np.linalg.solve(jacobian[:, channels], residual)
        difference = target - jacobian @ qvel
        report.append(dict(object_id=binding['object_id'], joints=names,
                           linear_residual_m_s=float(np.linalg.norm(difference[:3])),
                           angular_residual_rad_s=float(np.linalg.norm(difference[3:]))))
    return report


def initialize(model,qpos,qvel,folder,*,cfg=None,measure_installed_scene=False,source_reset=None):
    """One gravity settling phase before an episode, then one immutable checkpoint.

    Objects are never pinned, frozen, teleported back or moved by object drives.
    No settling action is counted as manipulation success. Full before/after
    state and robot hold controls are archived; drift is evidence, not hidden.
    """
    import mujoco
    from agent_retarget.retarget.execution import integration_state,restore_integration_state,ControlExecutor
    cfg=cfg or Settings();folder=Path(folder)
    if source_reset is None:
        data=mujoco.MjData(model);data.qpos[:]=qpos;data.qvel[:]=qvel
    else:
        from agent_retarget.retarget.execution import assert_passive_objects

        if model.nu:
            raise ValueError('An exact Prelude reset requires the compiled object-only scene.')
        data=restore_integration_state(model,source_reset)
        bindings=json.loads((folder/'BINDINGS.json').read_text())
        assert_passive_objects(model,data,bindings)
    joint_ids=model.actuator_trnid[:,0]
    if np.any(model.actuator_trntype!=mujoco.mjtTrn.mjTRN_JOINT) or np.any(model.jnt_type[joint_ids]==mujoco.mjtJoint.mjJNT_FREE):raise ValueError('Only robot scalar joint controls allowed')
    seed_repairs=[]
    for ai,jid in enumerate(joint_ids):
        address=int(model.jnt_qposadr[jid]);value=float(data.qpos[address]);lo,hi=-np.inf,np.inf
        if model.jnt_limited[jid]:lo,hi=model.jnt_range[jid]
        if model.actuator_ctrllimited[ai]:lo=max(lo,model.actuator_ctrlrange[ai,0]);hi=min(hi,model.actuator_ctrlrange[ai,1])
        if lo>hi:raise ValueError('Robot joint and actuator ranges do not intersect')
        bounded=float(np.clip(value,lo,hi))
        if bounded!=value:seed_repairs.append(dict(joint=model.joint(jid).name,original=value,initialized=bounded))
        data.qpos[address]=bounded
    ctrl=data.qpos[model.jnt_qposadr[joint_ids]].copy();data.ctrl[:]=ctrl
    from .mechanisms import MechanismRuntime
    assets=json.loads((folder/'ASSETS.json').read_text()) if (folder/'ASSETS.json').exists() else {}
    runtime=MechanismRuntime(model,list(assets.values()))
    if source_reset is None:
        runtime.initialize(data)
        mujoco.mj_forward(model,data)
    initial=integration_state(model,data)
    before=body_transforms(model,data)
    if measure_installed_scene:
        from .prelude_verifiers import contact_witnesses, material_bindings

        bindings=json.loads((folder/'BINDINGS.json').read_text())
        first_contacts=contact_witnesses(model,data,bindings)
    executor=ControlExecutor(model,data,pre_step=runtime)
    for _ in range(round(cfg.settling_s/model.opt.timestep)):executor.apply(ctrl,1)
    settled=integration_state(model,data)
    # Start episode at time zero while retaining all solved/warmstart variables.
    data.time=0;episode=integration_state(model,data)
    atomic_npz(np.savez_compressed, folder/'INITIALIZATION.npz',source_initial_state=initial,settled_state=settled,
        episode_initial_state=episode,**executor.arrays())
    clones=[restore_integration_state(model,episode) for _ in range(2)]
    from agent_retarget.evaluation import checked_step
    verification_steps = round(cfg.verification_s/model.opt.timestep)
    if model.nv >= 1024 and model.ngeom >= 1000:
        # Two independent trajectories read the same model. Each thread owns
        # its MjData, all time steps and mechanism updates remain sequential
        # within a trajectory, and complete-state parity is computed below.
        from concurrent.futures import ThreadPoolExecutor
        def verify(clone):
            for _ in range(verification_steps):
                runtime(clone)
                checked_step(model,clone)
        with ThreadPoolExecutor(max_workers=len(clones)) as pool:
            list(pool.map(verify,clones))
    else:
        for _ in range(verification_steps):
            for clone in clones:
                runtime(clone)
                checked_step(model,clone)
    parity=float(np.max(np.abs(integration_state(model,clones[0])-integration_state(model,clones[1]))))
    after=body_transforms(model,data);end=body_transforms(model,clones[0])
    bindings=json.loads((folder/'BINDINGS.json').read_text()) if (folder/'BINDINGS.json').exists() else []
    drift={}
    for binding in bindings:
        body=binding['body_id']
        frame=binding.get('body_from_source_m')
        initial_pose=source_pose_from_body(before[body],frame)
        settled_pose=source_pose_from_body(after[body],frame)
        final_pose=source_pose_from_body(end[body],frame)
        drift[binding['object_id']]=dict(settling=pose_difference(initial_pose,settled_pose),
            verification=pose_difference(settled_pose,final_pose))
    measured = {}
    if measure_installed_scene:
        final_data = clones[0]
        mujoco.mj_forward(model,final_data)
        measured['compiled_initialization'] = dict(
            source_reset=first_contacts, after_gravity_hold=contact_witnesses(model,final_data,bindings),
            visual_material_bindings=material_bindings(model,bindings),
            provider='DexAgent contact/subtree utilities and native MuJoCo reset',
            extra_physics_steps=0)
    write(folder/'INITIALIZATION.json',dict(settling_s=cfg.settling_s,verification_s=cfg.verification_s,
        robot_control='Hold initial scalar joint targets' if model.nu else None,
        robot_initial_seed_repairs=seed_repairs,object_external_force=False,object_gravity_compensation=False,
        source_reference_modified=False,object_motion=drift,maximum_penetration_m=executor.maximum_penetration_m,
        maximum_joint_limit_violation=executor.maximum_joint_limit_violation,
        mechanism_runtime=runtime.installed_releases(data),
        paired_nonintervention_max_complete_state_error=parity,paired_nonintervention_identical=parity==0,
        initialization_sha256=sha(folder/'INITIALIZATION.npz'), **measured,
        interpretation='Physics initialization evidence, not task success; settling displacement must be reviewed against object function and source uncertainty.'))
    return episode


def restore(folder):
    import mujoco
    from agent_retarget.retarget.execution import restore_integration_state
    folder=Path(folder);model=mujoco.MjModel.from_binary_path(str(folder/'model.mjb'))
    with np.load(folder/'INITIALIZATION.npz') as z:state=z['episode_initial_state']
    return model,restore_integration_state(model,state)


def body_transforms(model,data):
    import mujoco
    # Pose observation needs kinematics, not another contact/constraint solve.
    # Keep all authoritative warmstart/integration variables untouched.
    observed=mujoco.MjData(model);observed.qpos[:]=data.qpos;mujoco.mj_kinematics(model,observed)
    T=np.tile(np.eye(4),(model.nbody,1,1));T[:,:3,:3]=observed.xmat.reshape(-1,3,3);T[:,:3,3]=observed.xpos;return T


def pose_difference(a,b):
    from scipy.spatial.transform import Rotation
    return dict(translation_m=float(np.linalg.norm(b[:3,3]-a[:3,3])),rotation_deg=float(Rotation.from_matrix(a[:3,:3].T@b[:3,:3]).magnitude()*180/np.pi))
