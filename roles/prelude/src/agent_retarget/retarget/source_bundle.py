"""Complete frozen source inputs for the existing control/replay runner.

Dataset-specific files terminate here. Physical scenes, exact clocks, target
truth and label provenance remain separate; derived contacts never establish
an official operation or a functional-success predicate.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
from agent_retarget.common import copy_frozen_model_artifact
import json,hashlib
import numpy as np
from agent_retarget.scene_init.assets import sha
from agent_retarget.scene_init.pipeline import write,restore,transform_source
from agent_retarget.scene_init.source import source_times
from agent_retarget.scene_init.downstream import canonical_targets,project_configuration


def tracked_scene_bindings(folder, bindings, source_ids):
    """Separate registered passive context from immutable annotated targets.

    An extra simulator body is not an extra ground-truth trajectory. Accept it
    only through the existing reconstruction registration and physical binding;
    arbitrary/duplicated/actuated bodies are never admitted by set subtraction.
    """
    folder=Path(folder);ids=list(map(str,source_ids));bindings=list(bindings)
    background_path=folder/'BACKGROUND_BINDINGS.json'
    if background_path.is_file():bindings+=json.loads(background_path.read_text())
    by_id={b['object_id']:b for b in bindings}
    if len(by_id)!=len(bindings) or len(set(ids))!=len(ids) or not set(ids)<=set(by_id):
        raise ValueError('Prepared bindings omit or duplicate an original source object')
    extras=[b for b in bindings if b['object_id'] not in ids]
    path=folder/'RECONSTRUCTED_BACKGROUND.json'
    if not extras:
        if path.is_file() and json.loads(path.read_text()).get('objects'):
            raise ValueError('Registered background physical bindings are missing')
        return [by_id[oid] for oid in ids],[]
    if not path.is_file():raise ValueError('Additional physical bodies require registered background provenance')
    record=json.loads(path.read_text());rows=record.get('objects',[])
    registrations={r['object_id']:r for r in rows}
    if (len(registrations)!=len(rows) or set(registrations)!={b['object_id'] for b in extras}
            or record.get('original_task_objects')!=ids
            or record.get('original_task_reference_unchanged') is not True
            or record.get('estimated_props_not_task_targets') is not True):
        raise ValueError('Registered background does not match the extra physical bodies and original source scope')
    import mujoco
    from agent_retarget.scene_init.background import fixed_environment, validate_registration
    model=mujoco.MjModel.from_binary_path(str(folder/'model.mjb'))
    assets=json.loads((folder/'ASSETS.json').read_text())
    names=[b['body_name'] for b in bindings]
    if len(set(names))!=len(names):raise ValueError('Multiple source/background identities bind one physical body')
    # Scope this index to one immutable scene binding. Keep per-instance checks.
    installed_meshes = None
    for b in extras:
        r=registrations[b['object_id']];pose=validate_registration(r,ids)
        asset=assets.get(b['object_id'],{})
        authored = r.get('usdcraft_native')
        stationary = (r.get('environment_stationary') is True
                      or r.get('owner_fixed_placement') is True
                      or (authored and r.get('usdcraft_registered_fixed') is True))
        fixed = fixed_environment(r)
        if (fixed and not (stationary and b.get('kind') == 'fixed_environment'
                           and asset.get('passive_removable') is False)):
            raise ValueError('Fixed registration requires the declared stationary physical binding')
        if (b.get('reference_scope')!='estimated_initial_environment_pose'
                or asset.get('registration')!=r
                or (not fixed and (b.get('kind')!='free_component' or asset.get('passive_removable') is not True))):
            raise ValueError('Background must retain its registered, passive initial-pose scope')
        if authored:
            from agent_retarget.scene_init.authored_contacts import _mesh_files, verify_native_contacts
            promoted = {authored['path']: authored['sha256']}
            if (asset.get('usdcraft_native') != authored or r.get('collision_sha256') != promoted
                    or r['collision_paths'] != list(promoted)
                    or asset.get('collision_sha256', promoted) != promoted):
                raise ValueError('Registered background differs from the published USDCraft asset')
            if installed_meshes is None:
                scene_path = folder/'scene.xml'
                scene_digest = sha(scene_path)
                installed_meshes = _mesh_files(scene_path)
            verify_native_contacts(authored, model, installed_meshes,
                                   {b['object_id']: authored['root_link']}, [b])
        else:
            collision_hashes=asset.get('collision_sha256',{})
            if (set(collision_hashes)!=set(r['collision_paths'])
                    or any(sha(p)!=h for p,h in collision_hashes.items())):
                raise ValueError('Registered background collision geometry is not content-bound')
        bid=model.body(b['body_name']).id
        if fixed:
            if b.get('body_id')!=bid or 'joint_name' in b:raise ValueError('Static working surface binding changed')
            parent=bid
            while parent:
                if model.body_jntnum[parent] or model.body_mocapid[parent]>=0:
                    raise ValueError('Observed working surface must be fixed in the environment, not attached to a moving/mocap body')
                parent=int(model.body_parentid[parent])
            for trn,target in zip(model.actuator_trntype,model.actuator_trnid):
                if (int(trn)==int(mujoco.mjtTrn.mjTRN_BODY) and int(target[0])==bid
                        or int(trn)==int(mujoco.mjtTrn.mjTRN_SITE) and int(target[0])>=0 and int(model.site_bodyid[int(target[0])])==bid):
                    raise ValueError('Static working surface may not be actuated')
            if any(int(t) in (int(mujoco.mjtEq.mjEQ_CONNECT),int(mujoco.mjtEq.mjEQ_WELD))
                   and bid in (int(a),int(c)) for t,a,c in zip(model.eq_type,model.eq_obj1id,model.eq_obj2id)):
                raise ValueError('Observed working surface may not use equality attachments')
            data=mujoco.MjData(model);mujoco.mj_forward(model,data)
            if (not np.allclose(data.xpos[bid],pose[:3,3],atol=1e-8,rtol=0)
                    or not np.allclose(data.xmat[bid].reshape(3,3),pose[:3,:3],atol=1e-8,rtol=0)):
                raise ValueError('Observed working surface differs from its compiled native pose')
            continue
        jid=model.joint(b['joint_name']).id
        if (int(model.jnt_bodyid[jid])!=bid or int(model.jnt_type[jid])!=int(mujoco.mjtJoint.mjJNT_FREE)
                or int(model.body_jntnum[bid])!=1
                or b.get('body_id')!=bid or b.get('joint_id')!=jid
                or b.get('qpos_address')!=int(model.jnt_qposadr[jid])
                or b.get('dof_address')!=int(model.jnt_dofadr[jid])):
            raise ValueError('Background registration has a different physical body/joint binding')
        if any(int(t) in (int(mujoco.mjtTrn.mjTRN_JOINT),int(mujoco.mjtTrn.mjTRN_JOINTINPARENT))
               and int(target[0])==jid for t,target in zip(model.actuator_trntype,model.actuator_trnid)):
            raise ValueError('Registered background may not be actuated')
        if any(int(t) in (int(mujoco.mjtEq.mjEQ_CONNECT),int(mujoco.mjtEq.mjEQ_WELD))
               and bid in (int(a),int(c)) for t,a,c in zip(model.eq_type,model.eq_obj1id,model.eq_obj2id)):
            raise ValueError('Registered background may not be attached by equality constraints')
        a=int(model.jnt_qposadr[jid]);q=model.qpos0[a:a+7]
        rotation=np.empty(9);mujoco.mju_quat2Mat(rotation,q[3:])
        if not np.allclose(q[:3],pose[:3,3],atol=1e-8,rtol=0) or not np.allclose(rotation.reshape(3,3),pose[:3,:3],atol=1e-8,rtol=0):
            raise ValueError('Registered initial background pose differs from the compiled model')
    if installed_meshes is not None and sha(scene_path) != scene_digest:
        raise ValueError('Installed scene changed during binding')
    return [by_id[oid] for oid in ids],extras


def inspection_scene_context(folder, *, reference=None):
    """Expose registered physical props without promoting them to GT targets.

    Tracked objects come first in source order, followed by registered scene
    objects. When supplied, the reference must agree with the tracked axis.
    """
    folder=Path(folder)
    bindings=json.loads((folder/'BINDINGS.json').read_text())
    record_path=folder/'RECONSTRUCTED_BACKGROUND.json'
    tracked_ids=[str(b['object_id']) for b in bindings]
    if record_path.is_file():
        record=json.loads(record_path.read_text())
        tracked_ids=record['original_task_objects']
        protocol=folder/'protocol.json'
        if protocol.is_file():
            objects=json.loads(protocol.read_text()).get('objects')
            if isinstance(objects, dict) and set(objects) != set(tracked_ids):
                raise ValueError('Background registration contradicts the prepared source objects')
    tracked,background=tracked_scene_bindings(folder,bindings,tracked_ids)
    if reference is not None:
        if ('object_ids' in reference and list(map(str, reference['object_ids'])) !=
                [str(row['object_id']) for row in tracked]):
            raise ValueError('Native reference object targets do not match the tracked binding order')
        if 'object_poses' in reference:
            poses = reference['object_poses']
            if poses.shape != (len(reference['qpos']), len(tracked), 7) or not np.isfinite(poses).all():
                raise ValueError('Reference has invalid poses for its tracked targets. Scene fixtures require no target channel.')
    if not background:
        return tracked,dict(tracked_reference_objects=tracked_ids,estimated_environment_objects=[])
    entries={r['object_id']:r for r in record['objects']}
    rows=[]
    for binding in background:
        r=entries[binding['object_id']]
        rows.append(dict(object_id=binding['object_id'],body_name=binding['body_name'],
            reference_scope='estimated_initial_environment_pose',is_gt_target=False,body_kind=binding['kind'],scene_geometry_role=r.get('scene_geometry_role'),
            initial_transform_world=r['initial_transform_world'],
            mesh_path=r['mesh_path'],mesh_sha256=r['mesh_sha256'],
            parameter_status=r.get('parameter_status',{}),evidence=r.get('evidence',{}),
            template_geometry=r.get('template_geometry'),
            support_reference=r.get('support_reference'),
            trajectory_semantics=('No supplied GT trajectory. Fixed observed environment working surface, without actuation.' if binding.get('kind')=='fixed_environment' else 'No supplied GT trajectory. Inspection uses the bound configuration; execution uses actual passive dynamics.')))
    return tracked+background,dict(tracked_reference_objects=tracked_ids,
        estimated_environment_objects=rows,registration=str(record_path),
        registration_sha256=sha(record_path),scoring_object_scope_unchanged=True)


class PreparedSource:
    def __init__(self,storage,manifest,key,time_results):
        self.storage=Path(storage).resolve();self.manifest=Path(manifest);self.key=key;self.manifest_sha256=sha(self.manifest)
        records=[]
        for row in json.loads(self.manifest.read_text())['rows']:
            if row['dataset']=='OakInk2':identity='oak_'+hashlib.sha256(row['source_id'].encode()).hexdigest()[:12]
            elif row['dataset']=='HOT3D-Clips':identity='hot3d_'+format(row['clip_id'],'06d')
            else:continue
            if identity==key:records.append(row)
        if len(records)!=1:raise ValueError('Use one exact identity from the frozen source manifest')
        self.selection=records[0];self.dataset=self.selection['dataset'];self.original_source_id=self.selection['source_id']
        self.work=self.storage/'.development/geometry-helpers'
        cohort=json.loads((Path(time_results)/'COHORT.json').read_text())
        if cohort['protocol']['source_manifest_sha256']!=self.manifest_sha256 or cohort['protocol']['id']!='fixed_cohort_60hz_v1':raise ValueError('Screening belongs to another source cohort/protocol')
        self.admission_file=Path(time_results)/'cases'/key/'RESULT.json';screen=json.loads(self.admission_file.read_text())
        if screen['protocol_sha256']!=cohort['protocol_sha256']:raise ValueError('Mixed preprocessing profiles')
        if screen['key']!=key or screen['status'] not in ('admitted','excluded_input'):raise ValueError('Common time screening is absent or has an input/program error')
        self.screen=screen;self.scene=Path(screen['source_scene']);self.admission=screen['admission']
        if self.admission['preprocessing_fps']!=60:raise ValueError('All frozen sources require the common60Hz screening record')
        self.motion_path=None
        if self.dataset=='OakInk2':
            folder=self.storage/'data/oakink2/sequences'/self.original_source_id;self.motion_path=folder/'motion.npz';self.geometry_path=folder/'hand_geometry.npz';self.context_path=folder/'release_task_context.json'
            with np.load(self.motion_path,allow_pickle=False) as z:self.motion={k:z[k] for k in z.files}
            with np.load(self.geometry_path,allow_pickle=False) as z:self.geometry={k:z[k] for k in z.files}
            self.context=json.loads(self.context_path.read_text())
            from .scope import source_scope,scoped_stages
            self.scope=source_scope(self.context,self.motion['frame_ids']);self.stages=scoped_stages(self.context,self.motion['frame_ids'],self.scope)
            self.label_provenance='Official supplied semantic stages/hand roles; privileged offline reference'
            self.official_semantics=True;self.split=self.context['split']
            expected=dict(motion_sha256=sha(self.motion_path),geometry_sha256=sha(self.geometry_path))
            self.meshes={}
            for uid in map(str,self.motion['object_ids']):
                base=self.storage/'data/oakink2/release_objects/object_repair/object_repair/align_ds'/uid;p=base/'model.obj'
                if not p.exists():
                    options=list(base.glob('*.obj'))+list(base.glob('*.ply'))
                    if len(options)!=1:raise ValueError('Missing/ambiguous original geometry: '+uid)
                    p=options[0]
                self.meshes[uid]=p
        else:
            folder=self.work/'hot3d_source_bundles_v1'/('clip-'+format(self.selection['clip_id'],'06d'));self.motion_path=folder/'SOURCE_BUNDLE.npz';self.geometry_path=self.motion_path;self.context_path=folder/'CONTEXT.json'
            with np.load(self.motion_path,allow_pickle=False) as z:self.motion={k:z[k] for k in z.files}
            self.geometry={s+'_joints':self.motion.pop(s+'_joints') for s in ['left','right']};self.context=json.loads(self.context_path.read_text())
            self.label_provenance='Derived GT mesh proximity and hand-object assignment; operation semantics unknown'
            self.official_semantics=False;self.split='train'
            duration=float(source_times(self.motion)[-1]);self.stages=[]
            for i,row in enumerate(self.context['contact_segments']):
                lo=float(row['source_start_s']);hi=min(duration,float(row['source_end_s']))
                if hi<=lo:continue
                roles={s:([lo,hi] if row['hand_objects'].get(s) else None) for s in ['left','right']}
                annotation=dict(primitive='unlabeled_contact',primitive_lh='unlabeled_contact',primitive_rh='unlabeled_contact',interaction_mode=row['mode'],
                    obj_list_lh=[row['hand_objects']['left']] if row['hand_objects'].get('left') else [],obj_list_rh=[row['hand_objects']['right']] if row['hand_objects'].get('right') else [],
                    obj_list=sorted({u for u in row['hand_objects'].values() if u}))
                self.stages.append(dict(segment_id=key+'#contact_'+str(i),annotation=annotation,source_start_s=lo,source_end_s=hi,role_intervals_source_s=roles,
                    description=dict(seg_desc='Geometry-derived contact interval; functional operation unknown'),label_provenance=self.label_provenance,official_semantics=False))
            if not self.stages:self.stages=[dict(segment_id=key+'#unlabeled_source',annotation=dict(primitive='unlabeled_source',obj_list=[],obj_list_lh=[],obj_list_rh=[]),source_start_s=0.,source_end_s=duration,role_intervals_source_s=dict(left=None,right=None),description={},label_provenance=self.label_provenance,official_semantics=False)]
            self.scope=dict(kind='complete_parent',start_s=0.,end_s=duration,parent_duration_s=duration,segment_ids=[s['segment_id'] for s in self.stages],through_segment=None,whole_parent=True,all_objects_preserved=True,source_reset_count=0,official_semantics=False)
            expected=dict(source_bundle_sha256=sha(self.motion_path),context_sha256=sha(self.context_path))
            from agent_retarget.scene_init.asset_registry import normalize_mesh
            reg=self.storage/'data/physical_assets/shared_registry_v1';index=json.loads((reg/'INDEX.json').read_text());bindings=json.loads((self.work/'hot3d_adapter/OBJECT_ASSET_BINDINGS.json').read_text());self.meshes={}
            for uid in map(str,self.motion['object_ids']):
                alias=bindings['bindings'][uid]['alias'];entry=index['aliases'][bindings['namespace']+':'+alias];asset=json.loads((reg/'objects'/entry['content_key']/'ASSET.json').read_text());s=asset['components'][alias]
                if sha(s['path'])!=s['sha256']:raise ValueError('Source geometry changed after registry publication')
                self.meshes[uid]=normalize_mesh(s['path'],reg/'normalized_geometry',s['units_to_m'])
        if self.admission['input_hashes']!=expected:raise ValueError('Source changed after common screening')
        if sha(self.scene/'model.mjb')!=self.admission['physical_model_sha256'] or sha(self.scene/'INITIALIZATION.npz')!=self.admission['initial_state_sha256']:raise ValueError('Physical scene/state changed after screening')
        for uid,path in self.meshes.items():
            if sha(path)!=self.admission['source_meshes_sha256'][uid]:raise ValueError('Geometry changed after screening: '+uid)

    @property
    def duration(self):return float(source_times(self.motion)[-1])

    def sample(self):
        times=source_times(self.motion);labels=[]
        for stage in self.stages:
            for side,suffix in [('left','lh'),('right','rh')]:
                interval=stage.get('role_intervals_source_s',{}).get(side)
                if interval is None:continue
                labels.append(dict(segment_id=stage['segment_id'],hand=side,object_ids=stage['annotation'].get('obj_list_'+suffix) or [],frame_mask=(times>=interval[0])&(times<interval[1]),provenance=self.label_provenance))
        return dict(source_identity=self.key,source_time_s=times.copy(),object_ids=list(map(str,self.motion['object_ids'])),object_transforms=self.motion['object_transforms'].copy(),
            hand_joints_world_m=np.stack([self.geometry['left_joints'],self.geometry['right_joints']],axis=1),source_interaction_labels=labels,label_provenance=self.label_provenance,official_semantics=self.official_semantics)

    def interactions(self):
        if self.official_semantics and getattr(self,'semantics_format','oakink2')=='oakink2':
            from .interaction import compile_interactions
            return compile_interactions(self.context,self.motion['object_ids'])
        if getattr(self,'semantics_format',None)=='explicit_source_intervals':
            return dict(version='dex-source-interval-contract-v1',source_sequence=self.original_source_id,
                tracked_object_ids=list(map(str,self.motion['object_ids'])),stages=self.stages,
                official_truth_immutable=True,official_semantics_available=self.official_semantics,
                **({'physical_scope_projection': self.physical_scope_projection,
                    'original_attribution_preserved_in_bound_context': True}
                   if getattr(self, 'physical_scope_projection', None) else {}),
                label_provenance=self.label_provenance,functional_success_established=False,
                interpretation='Original supplied intervals and labels; no finer contact or functional-success predicate inferred.')
        return dict(version='dex-unlabeled-source-contract-v1',source_sequence=self.key,tracked_object_ids=list(map(str,self.motion['object_ids'])),stages=[],
            official_truth_immutable=False,official_semantics_available=False,label_provenance=self.label_provenance,functional_success_established=False,
            interpretation='Contact intervals support reference conditioning only. No operation, receiving object or functional-success certificate inferred.')

    def validate_truth(self,raw,bindings,stages,scope):
        if self.official_semantics and getattr(self,'semantics_format','oakink2')=='oakink2':
            from .reference_truth import validate_reference_truth
            return validate_reference_truth(raw,self.motion,bindings,self.context,stages,scope=scope)
        from scipy.spatial.transform import Rotation
        ids=list(map(str,self.motion['object_ids']));clock=np.asarray(raw['time_s'])
        if ids!=list(map(str,raw['object_ids'])) or ids!=[b['object_id'] for b in bindings] or scope!=self.scope or stages!=self.stages:raise ValueError('Source identities, scope or derived labels changed')
        if len(clock)<2 or clock[0]!=0 or np.any(np.diff(clock)<=0) or abs(clock[-1]-self.duration)>1e-8:raise ValueError('Incomplete original source clock')
        expected=canonical_targets(self.motion,clock);actual=raw['object_poses']
        if actual.shape!=expected.shape or not np.isfinite(actual).all() or not np.allclose(np.linalg.norm(actual[...,3:],axis=-1),1,atol=1e-7):raise ValueError('Invalid explicit source targets')
        position=float(np.linalg.norm(actual[...,:3]-expected[...,:3],axis=-1).max())
        a=Rotation.from_quat(actual[...,3:].reshape(-1,4)[:,[1,2,3,0]]);b=Rotation.from_quat(expected[...,3:].reshape(-1,4)[:,[1,2,3,0]])
        angle=float((a*b.inv()).magnitude().max())
        if position>1e-8 or angle>1e-6:raise ValueError('Reference changed original object targets')
        return dict(verified=True,objects=len(ids),stages=len(stages),source_duration_s=self.duration,maximum_object_position_difference_m=position,maximum_object_rotation_difference_rad=angle,
            official_semantics_available=self.official_semantics,label_provenance=self.label_provenance,
            scope=('Exact task-physical projection and full original clock; archived raw labels remain unchanged'
                   if getattr(self, 'physical_scope_projection', None)
                   else 'All original source objects/clock and unchanged supplied intervals; no inferred functional-success predicate'))

    def prepare_parent(self,folder):
        import mujoco
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        if getattr(self,'kinematic_parent',None) is not None:
            # Explicit original, pre-execution IK preparation. No conditioned
            # Astra reference, solved robot controls or evaluation is copied.
            for path in self.kinematic_files:
                if sha(path)!=self.kinematic_hashes[str(path)]:
                    raise ValueError('Original kinematic preparation changed')
                with path.open('rb') as src,(folder/path.name).open('wb') as dst:
                    while block:=src.read(8*1024*1024):dst.write(block)
                if sha(folder/path.name)!=sha(path):raise IOError('Kinematic preparation copy changed')
            write(folder/'KINEMATIC_REUSE.json',dict(source=str(self.kinematic_parent),
                input_sha256=self.kinematic_hashes,physical_execution_verified=False,
                solved_robot_controls_loaded=False,agent_conditioning_loaded=False))
            return folder
        if not (self.scene/'ROBOT_REFERENCE.npz').is_file():
            for path in self.scene.iterdir():
                if path.is_file():
                    if path.name == 'CANONICAL_SOURCE.npz':
                        from .prepared_trajectory import reuse_canonical
                        if reuse_canonical(path, folder/path.name, getattr(self, 'record', None)):
                            continue
                    copy_frozen_model_artifact(path,folder/path.name)
            write(folder/'source_scope.json',self.scope);write(folder/'stages.json',self.stages)
            write(folder/'protocol.json',dict(source_sequence=self.key,original_source_id=self.original_source_id,
                dataset=self.dataset,objects={oid:dict(source_mesh=str(path),source_sha256=sha(path)) for oid,path in self.meshes.items()},
                source_motion_sha256=sha(self.motion_path),source_geometry_sha256=sha(self.geometry_path),
                physical_model_sha256=sha(folder/'model.mjb'),initialization_sha256=sha(folder/'INITIALIZATION.npz'),
                target_hand_proposal_owner='retarget',robot_reference_available=False,
                **({'scene_model_scope':'objects_only'} if self.admission.get('scene_model_scope')=='objects_only' else {})))
            return folder
        model,state=restore(self.scene);all_bindings=json.loads((self.scene/'BINDINGS.json').read_text())
        bindings,_=tracked_scene_bindings(self.scene,all_bindings,self.motion['object_ids'])
        from .conditioning import robot_reference_array
        metadata_path = self.scene/'ROBOT_REFERENCE.json'
        metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
        with np.load(self.scene/'ROBOT_REFERENCE.npz', allow_pickle=False) as z:
            clock = z['time_s']
            robot = robot_reference_array(model, z['qpos'],
                actuator_order=metadata.get('coordinate_layout') == 'actuator_order')
        if abs(clock[-1]-self.duration)>1e-8:raise ValueError('Robot reference misses original source endpoint')
        poses = canonical_targets(self.motion,clock)
        assets = json.loads((self.scene/'ASSETS.json').read_text())
        q = project_configuration(model,state.qpos.copy(),robot,poses,bindings,assets,actuator_order=True)
        v = np.zeros((len(q),model.nv))
        for i in range(1,len(q)):mujoco.mj_differentiatePos(model,v[i],clock[i]-clock[i-1],q[i-1],q[i])
        v[0]=v[1]
        for name in ('scene.xml','model.mjb','INITIALIZATION.npz','INITIALIZATION.json','BINDINGS.json','BACKGROUND_BINDINGS.json','ASSETS.json','ASSET_CAPABILITIES.json','SUPPORTS.json','SCENE_MEMBERSHIP.json','RECONSTRUCTED_BACKGROUND.json','COLLISION_PROVIDER.json'):
            source=self.scene/name
            if not source.exists():continue
            copy_frozen_model_artifact(source,folder/name)
            if sha(source)!=sha(folder/name):raise IOError('Preparation copy changed: '+name)
        atomic_npz(np.savez_compressed, folder/'reference.npz',time_s=clock,qpos=q,qvel=v,object_ids=self.motion['object_ids'],object_poses=poses)
        admission=dict(self.admission,source_sequence=self.key,original_diagnostic_preserved_at=str(self.scene/'INPUT_ADMISSION.json'))
        if self.screen is not None:admission['common_protocol_sha256']=self.screen['protocol_sha256']
        else:admission['source_preparation_sha256']=self.manifest_sha256
        write(folder/'INPUT_ADMISSION.json',admission)
        write(folder/'source_scope.json',self.scope);write(folder/'stages.json',self.stages)
        selection=dict(selected='full_source_robot_ik',same_policy_all_sources=True,outcome_based_reference_selection=False,collision_aware=False)
        write(folder/'robot_reference_selection.json',selection)
        protocol=dict(source_sequence=self.key,original_source_id=self.original_source_id,dataset=self.dataset,objects={u:dict(source_mesh=str(p),source_sha256=sha(p)) for u,p in self.meshes.items()},
            scene_sha256=sha(folder/'scene.xml'),reference_sha256=sha(folder/'reference.npz'),physical_model_sha256=sha(folder/'model.mjb'),initialization_sha256=sha(folder/'INITIALIZATION.npz'),
            source_motion_sha256=sha(self.motion_path),source_geometry_sha256=sha(self.geometry_path),context_sha256=sha(self.context_path),source_manifest_sha256=self.manifest_sha256,
            source_scope=self.scope,shared_asset_scene=str(self.scene),input_admission_sha256=sha(folder/'INPUT_ADMISSION.json'),robot_reference_selection_sha256=sha(folder/'robot_reference_selection.json'),
            support_mode='shared-complete-scene',assembly_mode='native-assets',collision_aware_reference=False,label_provenance=self.label_provenance,official_semantics_available=self.official_semantics,
            robot='Original Sharpa bimanual five-finger model',legacy_scene_builder_used=False,object_targets='Exact source body poses, separate from kinematic projection',physical_initial_state_unchanged=True)
        provider=folder/'COLLISION_PROVIDER.json'
        if provider.exists():
            collision=json.loads(provider.read_text())
            protocol.update(collision_provider_sha256=sha(provider),
                collision_profile=collision.get('profile',collision.get('upstream_config')),
                collision_geometry_approximated=True,
                initial_state_origin=collision.get('initial_state_origin','Original frozen preparation; no reinitialization'),
                original_preparation_scene=str(collision.get('original_preparation_scene',self.scene)))
        write(folder/'protocol.json',protocol);return folder


class OriginalPreparedSource(PreparedSource):
    """Original annotated input and a frozen physical preparation, without a cohort.

    Reuse the same full-source adapter for v2 preparations that predate the
    source56 screening protocol. An original admission is required and retained;
    no synthetic 60 Hz screening or solved robot execution is introduced.
    """
    def __init__(self, descriptor):
        self.manifest=Path(descriptor).resolve();self.manifest_sha256=sha(self.manifest)
        record=json.loads(self.manifest.read_text())
        required={'schema','storage','source_id','scene','input_sha256'}
        if not required<=set(record) or not set(record)<=required|{'kinematic_parent'} or record['schema']!='dex-original-preparation-v1':
            raise ValueError('An explicit original source/preparation descriptor is required')
        self.storage=Path(record['storage']).resolve();self.original_source_id=record['source_id']
        self.key='oak_'+hashlib.sha256(self.original_source_id.encode()).hexdigest()[:12]
        self.dataset='OakInk2';self.work=self.storage/'.development/geometry-helpers'
        self.scene=Path(record['scene']).resolve();folder=self.storage/'data/oakink2/sequences'/self.original_source_id
        self.motion_path=folder/'motion.npz';self.geometry_path=folder/'hand_geometry.npz'
        self.context_path=folder/'release_task_context.json';self.admission_file=self.scene/'INPUT_ADMISSION.json'
        with np.load(self.motion_path,allow_pickle=False) as z:self.motion={k:z[k] for k in z.files}
        with np.load(self.geometry_path,allow_pickle=False) as z:self.geometry={k:z[k] for k in z.files}
        self.context=json.loads(self.context_path.read_text());self.split=self.context['split']
        if self.context['source_sequence']!=self.original_source_id:raise ValueError('Original annotation identity mismatch')
        from .scope import source_scope,scoped_stages
        self.scope=source_scope(self.context,self.motion['frame_ids'])
        self.stages=scoped_stages(self.context,self.motion['frame_ids'],self.scope)
        self.label_provenance='Official supplied semantic stages/hand roles; privileged offline reference'
        self.official_semantics=True;self.selection=dict(task_target=self.context['task_target'],official_split=self.split)
        self.screen=None;self.admission=json.loads(self.admission_file.read_text())
        # Keep legacy robot-init/temporal exclusions as diagnostics. Actual
        # source/model/initial-state/asset identities are checked below; the
        # common publisher checks complete source kinematics independently.
        if self.admission.get('task_results_consulted') is not False:
            raise ValueError('Original preparation must be independent of task outcomes')
        expected={'source_motion_sha256':self.motion_path,'human_geometry_sha256':self.geometry_path,
            'source_context_sha256':self.context_path,'physical_model_sha256':self.scene/'model.mjb',
            'initial_state_sha256':self.scene/'INITIALIZATION.npz'}
        for key,path in expected.items():
            if sha(path)!=self.admission[key]:raise ValueError('Original preparation input changed: '+key)
        self.meshes={}
        for uid in map(str,self.motion['object_ids']):
            base=self.storage/'data/oakink2/release_objects/object_repair/object_repair/align_ds'/uid
            path=base/'model.obj'
            if not path.exists():
                options=list(base.glob('*.obj'))+list(base.glob('*.ply'))
                if len(options)!=1:raise ValueError('Missing/ambiguous original geometry: '+uid)
                path=options[0]
            if sha(path)!=self.admission['source_meshes_sha256'][uid]:raise ValueError('Original geometry changed')
            self.meshes[uid]=path
        paths=[self.motion_path,self.geometry_path,self.context_path,self.admission_file,*self.meshes.values()]
        paths += [self.scene/name for name in ('scene.xml','model.mjb','INITIALIZATION.npz',
            'INITIALIZATION.json','BINDINGS.json','ASSETS.json','SUPPORTS.json','ROBOT_REFERENCE.npz',
            'COLLISION_PROVIDER.json','RECONSTRUCTED_BACKGROUND.json','BACKGROUND_BINDINGS.json') if (self.scene/name).is_file()]
        if not {str(p.resolve()) for p in paths}<=set(record['input_sha256']):
            raise ValueError('Original preparation descriptor omits required immutable inputs')
        if any(sha(p)!=signature for p,signature in record['input_sha256'].items()):
            raise ValueError('Original source/preparation changed')
        self.kinematic_parent=None;self.kinematic_files=[];self.kinematic_hashes={}
        if 'kinematic_parent' in record:
            parent=Path(record['kinematic_parent']).resolve()
            names=('model.mjb','scene.xml','INITIALIZATION.npz','INITIALIZATION.json',
                'INPUT_ADMISSION.json','BINDINGS.json','ASSETS.json','SUPPORTS.json',
                'COLLISION_PROVIDER.json','reference.npz','protocol.json','source_scope.json',
                'stages.json','robot_reference_selection.json')
            files=[parent/n for n in names]
            files += [parent/n for n in ('ASSET_CAPABILITIES.json','RECONSTRUCTED_BACKGROUND.json',
                'BACKGROUND_BINDINGS.json','reference_projection.json') if (parent/n).is_file()]
            if not {str(p) for p in files}<=set(record['input_sha256']):
                raise ValueError('Descriptor must bind the entire original kinematic preparation')
            protocol=json.loads((parent/'protocol.json').read_text())
            selection=json.loads((parent/'robot_reference_selection.json').read_text())
            if (protocol.get('source_sequence')!=self.original_source_id
                    or selection.get('selection_before_task_execution') is not True
                    or any(selection.get(k) is not True for k in
                        ('physics_unchanged','canonical_object_targets_unchanged','physical_initial_state_unchanged'))):
                raise ValueError('Reuse requires an original pre-execution IK preparation, not a solved/conditioned trajectory')
            expected={'physical_model_sha256':parent/'model.mjb',
                'initialization_sha256':parent/'INITIALIZATION.npz',
                'source_motion_sha256':self.motion_path,'source_geometry_sha256':self.geometry_path,
                'context_sha256':self.context_path,'reference_sha256':parent/'reference.npz',
                'robot_reference_selection_sha256':parent/'robot_reference_selection.json'}
            if any(protocol.get(k)!=sha(p) for k,p in expected.items()):
                raise ValueError('Kinematic preparation provenance changed')
            for n in ('model.mjb','INITIALIZATION.npz','scene.xml'):
                if sha(parent/n)!=sha(self.scene/n):raise ValueError('Kinematic preparation changes physical inputs')
            with np.load(parent/'reference.npz',allow_pickle=False) as z:raw={k:z[k] for k in z.files}
            bindings=json.loads((parent/'BINDINGS.json').read_text())
            # Original asset assembly order can differ from the immutable
            # motion object axis. The stage adapter already publishes this
            # metadata ordering; inspect the same identity-preserving view here.
            ids=list(map(str,self.motion['object_ids']))
            bindings,_=tracked_scene_bindings(parent,bindings,ids)
            stages=json.loads((parent/'stages.json').read_text());scope=json.loads((parent/'source_scope.json').read_text())
            self.validate_truth(raw,bindings,stages,scope)
            model,_=restore(self.scene)
            if (raw['qpos'].shape!=(len(raw['time_s']),model.nq)
                    or raw['qvel'].shape!=(len(raw['time_s']),model.nv)
                    or not np.isfinite(raw['qpos']).all() or not np.isfinite(raw['qvel']).all()):
                raise ValueError('Incomplete or nonfinite original robot IK')
            self.kinematic_parent=parent;self.kinematic_files=files
            self.kinematic_hashes={str(p):sha(p) for p in files}


def open_provided_source(spec):
    if set(spec)=={'annotated_preparation'}:
        from .annotated_source import AnnotatedPreparedSource
        return AnnotatedPreparedSource(spec['annotated_preparation'])
    if set(spec)=={'original_preparation'}:return OriginalPreparedSource(spec['original_preparation'])
    if set(spec)=={'storage','manifest','key','time_results'}:return PreparedSource(**spec)
    raise ValueError('Unknown original-reference provider fields')
