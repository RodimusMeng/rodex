"""Estimated observation provider for an isolated copy of the existing runner.

Reuses shared scene preparation, robot conventions, budget, optimizer and replay.
It does not impersonate a frozen OakInk/HOT3D record or synthesize a missing hand.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
from agent_retarget.common import copy_frozen_model_artifact
import json
import numpy as np
from agent_retarget.retarget.source_bundle import PreparedSource
from agent_retarget.scene_init.assets import sha
from agent_retarget.scene_init.pipeline import write
from agent_retarget.scene_init.source import source_times,hand_targets,points_to_world


class EstimatedSimSource(PreparedSource):
    def __init__(self,bundle):
        self.bundle=Path(bundle);self.manifest=self.bundle/'BUNDLE.json'
        receipt=json.loads(self.manifest.read_text())
        self.record=receipt
        self.input_condition=receipt.get('input_condition','estimated_RGBD')
        self.additional_original_inputs=dict(receipt.get('additional_original_inputs',{}))
        self.arena_ground=None
        if receipt.get('arena_ground') is not None:
            from .ground import ArenaGround
            self.arena_ground=ArenaGround.from_record(receipt['arena_ground'])
        if receipt.get('estimated_only') is not True or receipt.get('evaluation_truth_loaded') is not False:
            raise ValueError('Only attributed estimated-input bundles are accepted')
        for path,value in receipt['input_sha256'].items():
            if sha(path)!=value:raise ValueError('Frontend changed after source preparation')
        self.observed_scene=Path(receipt['observed_scene'])
        self.diagnostic=bool(receipt.get('diagnostic_candidate',False))
        self.manifest_sha256=sha(self.manifest);self.key=receipt['sequence_id'];self.original_source_id=self.key
        self.motion_path=self.bundle/'MOTION.npz';self.geometry_path=self.bundle/'GEOMETRY.npz';self.context_path=self.bundle/'CONTEXT.json'
        with np.load(self.motion_path) as z:self.motion={k:z[k] for k in z.files}
        if receipt.get('calibration_frame_authority'):
            from .gravity_evidence import load as load_gravity
            authority=receipt['calibration_frame_authority']
            if sha(authority['declaration'])!=authority['declaration_sha256'] or sha(authority['gravity'])!=authority['gravity_sha256']:
                raise ValueError('Native consumer calibration-frame authority changed')
            gravity=load_gravity(authority['gravity'],receipt['metric_manifest'])
            if not np.allclose(self.motion['world_from_source'][2,:3],gravity['direction_camera'],atol=1e-7,rtol=0):
                raise ValueError('Native consumer and supplied source up disagree')
        with np.load(self.geometry_path) as z:self.geometry={k:z[k] for k in z.files}
        if receipt.get('given_initial_state'):
            from agent_retarget.rua.initial_conditions import load,constrain
            state=receipt['given_initial_state']
            if sha(state)!=receipt['given_initial_state_sha256']:raise ValueError('Given initial condition changed')
            value=load(state,source_id=receipt['sequence_id'])
            expected_motion={k:v.copy() for k,v in self.motion.items()};expected_geometry={k:v.copy() for k,v in self.geometry.items()}
            constrain(expected_motion,expected_geometry,value,receipt['observation_source_from_reference_source'],receipt['active_hands'])
            for key in ['object_transforms',*[s+suffix for s in receipt['active_hands'] for suffix in ('_wrist_positions','_wrist_rotations')]]:
                if not np.allclose(self.motion[key][0],expected_motion[key][0],atol=1e-10,rtol=0):raise ValueError('Fixed initial '+key+' changed')
            for side in receipt['active_hands']:
                if not np.allclose(self.geometry[side+'_joints'][0],expected_geometry[side+'_joints'][0],atol=1e-10,rtol=0):raise ValueError('Fixed initial hand geometry changed')
        self.context=json.loads(self.context_path.read_text());self.dataset=self.context.get('dataset','Estimated sensor RGB-D');self.split='evaluation'
        self.active_hands=list(receipt['active_hands'])
        if not self.active_hands or not set(self.active_hands)<=set(['left','right']):raise ValueError('Observed hand roles missing')
        self.label_provenance=self.context['label_provenance'];self.official_semantics=False
        duration=self.duration;ids=list(map(str,self.motion['object_ids']))
        self.stages=[dict(segment_id=self.key+'#estimated_interaction',
            annotation=dict(primitive='unlabeled_manipulation',primitive_rh='unlabeled_manipulation' if 'right' in self.active_hands else None,
                primitive_lh='unlabeled_manipulation' if 'left' in self.active_hands else None,
                obj_list=ids,obj_list_rh=ids if 'right' in self.active_hands else [],obj_list_lh=ids if 'left' in self.active_hands else []),
            source_start_s=0.,source_end_s=duration,role_intervals_source_s={side:[0.,duration] if side in self.active_hands else None for side in ['left','right']},
            description=dict(seg_desc='Complete observed manipulation; action phases are proposed, not annotated truth'),
            label_provenance=self.label_provenance,official_semantics=False)]
        self.scope=dict(kind='complete_parent',start_s=0.,end_s=duration,parent_duration_s=duration,
            segment_ids=[s['segment_id'] for s in self.stages],through_segment=None,whole_parent=True,
            all_objects_preserved=True,source_reset_count=0,official_semantics=False)
        self.meshes={k:Path(v) for k,v in receipt['object_assets'].items()}
        self.scene=self.bundle/'scene';self.screen=dict(protocol_sha256=self.manifest_sha256)
        # Canonical studies share immutable, content-addressed object assets
        # across sources/seeds/attempts. Legacy standalone bundles keep their
        # previous cache scope. This changes reuse, not decomposition settings.
        self.asset_cache=self.bundle.parent.parent/'physical_assets'
        for ancestor in self.bundle.parents:
            if (ancestor/'cases').is_dir() and self.bundle.is_relative_to(ancestor/'cases'):
                self.asset_cache=ancestor/'inputs/rgbd/physical_assets'
                break
        if receipt.get('prepared_asset_cache'):
            cache=receipt['prepared_asset_cache'];proof=Path(cache['receipt'])
            if (sha(proof)!=cache['sha256'] or proof.parent.resolve()!=Path(cache['path']).resolve()):
                raise ValueError('Versioned prepared-asset cache binding changed')
            self.asset_cache=Path(cache['path'])
        selected=self.bundle/'SELECTED_SCENE.json'
        if selected.exists():
            choice=json.loads(selected.read_text());candidate=Path(choice['scene'])
            if (choice['source_bundle_sha256']!=self.manifest_sha256 or
                sha(candidate/'model.mjb')!=choice['model_sha256'] or
                sha(candidate/'INITIALIZATION.npz')!=choice['initialization_sha256'] or
                sha(choice['review'])!=choice['review_sha256'] or
                json.loads(Path(choice['review']).read_text()).get('admitted') is not True):
                raise ValueError('Initial scene selection lacks exact physical verification')
            self.scene=candidate
        if (self.scene/'INITIALIZATION.npz').exists() and self.arena_ground is not None:
            binding=json.loads((self.scene/'OBSERVED_SCENE_BINDING.json').read_text())
            if (binding.get('source_bundle_sha256')!=self.manifest_sha256
                    or binding.get('arena_ground_request')!=receipt['arena_ground']
                    or binding['model_sha256']!=sha(self.scene/'model.mjb')
                    or binding['observed_scene_sha256']!=sha(self.observed_scene)):
                raise ValueError('Ground configuration requires a newly bound scene; cached geometry cannot be silently reused')
        if (self.scene/'ESTIMATED_MESHES.json').exists():
            self.meshes={k:Path(v) for k,v in json.loads((self.scene/'ESTIMATED_MESHES.json').read_text()).items()}
        if receipt.get('given_original_initialization'):
            from agent_retarget.rua.original_initialization import verify
            given=receipt['given_original_initialization'];value=verify(given['path'])
            if sha(given['path'])!=given['sha256']:raise ValueError('Provided original initialization changed')
            # Task-local pose procedures run on an unpublished array revision
            # before its scene is materialized. The supplied immutable scene is
            # already verified above; an existing local scene must be complete.
            if self.scene.exists():
                for name in ('model.mjb','INITIALIZATION.npz','BINDINGS.json','ASSETS.json','SUPPORTS.json'):
                    if sha(self.scene/name)!=value['files'][name]:raise ValueError('Given native scene/start state was replaced: '+name)
            if not np.array_equal(self.motion['world_from_source'],receipt['given_world_from_reference']):
                raise ValueError('Given original world frame changed')
        self.admission=dict(eligible=not self.diagnostic,reasons=['Unpublished RUA candidate; execution is diagnostic'] if self.diagnostic else [],source_kind='estimated_RGBD',
            clock_verified=False,declared_playback_fps=30,full_selected_source=True,
            generation_reference_is_GT=False)
        if receipt.get('scene_model_scope')=='objects_only':
            self.admission.update(scene_model_scope='objects_only',target_hand_proposal_owner='kinematics',
                                  target_hand_ik_executed=False)
        self.admission.update(input_condition=self.input_condition,initial_state_is_GT=bool(receipt.get('given_initial_state')),
            generation_trajectory_after_initial_is_GT=False)

    def sample(self):
        from agent_retarget.scene_init.pipeline import transform_source
        t,poses=transform_source(self.motion)
        hands=np.full((len(t),2,21,3),np.nan)
        for i,side in enumerate(['left','right']):
            if side in self.active_hands:hands[:,i]=points_to_world(self.motion,self.geometry[side+'_joints'])
        ids=list(map(str,self.motion['object_ids']))
        if set(ids)!=set(self.meshes) or poses.shape[1]!=len(ids):
            raise ValueError('Reference pose axis and asset identities differ')
        return dict(source_identity=self.key,source_time_s=t,object_ids=ids,
            object_transforms=poses,hand_joints_world_m=hands,
            source_interaction_labels=[dict(segment_id=self.stages[0]['segment_id'],hand=side,object_ids=list(self.meshes),
                frame_mask=np.ones(len(t),dtype=bool),provenance=self.label_provenance) for side in self.active_hands],
            label_provenance=self.label_provenance,official_semantics=False)

    def validate_truth(self,*args):
        record=super().validate_truth(*args)
        return dict(record,verified_against='Frozen estimated generation reference, NOT motion truth',ground_truth_motion_loaded=False)

    def prepare_parent(self,folder):
        import mujoco
        if not (self.scene/'INITIALIZATION.npz').exists():self.prepare_scene()
        import shutil
        if not (self.scene/'ROBOT_REFERENCE.npz').is_file():
            folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
            for path in self.scene.iterdir():
                if path.is_file():copy_frozen_model_artifact(path,folder/path.name)
            write(folder/'source_scope.json',self.scope);write(folder/'stages.json',self.stages)
            write(folder/'protocol.json',dict(source_sequence=self.key,original_source_id=self.original_source_id,
                dataset=self.dataset,objects={oid:dict(source_mesh=str(path),source_sha256=sha(path)) for oid,path in self.meshes.items()},
                source_motion_sha256=sha(self.motion_path),source_geometry_sha256=sha(self.geometry_path),
                physical_model_sha256=sha(folder/'model.mjb'),initialization_sha256=sha(folder/'INITIALIZATION.npz'),
                reference_kind='Complete attributed source reference; target-hand proposal not yet generated',
                target_hand_proposal_owner='retarget',input_condition=self.input_condition,
                evaluation_reference_kind='estimated_generation_reference',peer_benchmark_comparable=False,
                **({'scene_model_scope':'objects_only'} if self.admission.get('scene_model_scope')=='objects_only' else {})))
            from agent_retarget.rua.trajectory_lineage import ensure
            self.original_guidance_root=getattr(self,'original_guidance_root',None) or folder/'original_guidance'
            ensure(folder,self,self.original_guidance_root)
            return folder
        result=super().prepare_parent(folder)
        shutil.copy2(self.scene/'OBSERVED_SCENE_BINDING.json',Path(folder)/'OBSERVED_SCENE_BINDING.json')
        p=Path(folder)/'protocol.json';record=json.loads(p.read_text())
        if self.record.get('given_original_initialization'):
            from .given_reference_start import preserve
            start=preserve(folder)
            record.update(reference_sha256=start['current_reference_sha256'],
                given_native_reference_start_binding_sha256=sha(Path(folder)/'GIVEN_REFERENCE_START_BINDING.json'))
        record.update(input_condition=self.input_condition,evaluation_reference_kind='estimated_generation_reference',
            peer_benchmark_comparable=False,clock_verification=False,declared_playback_fps=30)
        from agent_retarget.retarget.hand_model import inventory
        model=mujoco.MjModel.from_binary_path(str(Path(folder)/'model.mjb'))
        record['robot']={side: inventory(model,side)['family'] for side in self.active_hands}
        write(p,record)
        from agent_retarget.rua.trajectory_lineage import ensure
        ensure(folder,self,getattr(self,"original_guidance_root",None))
        return result

    def prepare_scene(self):
        if self.record.get('given_original_initialization'):
            from agent_retarget.rua.original_initialization import copy_scene
            copy_scene(self.bundle)
            return
        import mujoco
        from .prepare_physical_assets import prepare
        from agent_retarget.scene_init.pipeline import prepare_scene,initialize
        from agent_retarget.scene_init.downstream import canonical_targets,project_configuration
        self.scene.mkdir(parents=True,exist_ok=False)
        receipt=json.loads(self.manifest.read_text())
        geometry_only = receipt.get('scene_model_scope')=='objects_only'
        robot=None
        if not geometry_only:
            if not receipt.get('robot_template'):
                raise ValueError('Supply an explicit immutable robot-only template; no implicit dataset/runtime lookup')
            robot=Path(receipt['robot_template'])
            if sha(robot)!=receipt['robot_template_sha256']:raise ValueError('Robot template changed')
        collisions={};records={}
        library=receipt.get('physical_assets',{})
        compiled_rigid = receipt.get('compiled_rigid_collisions', {})
        if (set(compiled_rigid) - set(self.meshes)) or (set(compiled_rigid) & set(library)):
            raise ValueError('Each authored collision provider needs one exclusive current object identity')
        for oid,path in self.meshes.items():
            if oid in compiled_rigid:
                binding = compiled_rigid[oid]
                source = Path(binding['path'])
                if sha(source) != binding['sha256']:
                    raise ValueError('The authored rigid collision receipt changed')
                record = json.loads(source.read_text())
                files = record['input_sha256']
                pieces = record['collision_paths']
                if (record.get('schema') != 'dex-usdcraft-compiled-rigid-collision-v1'
                        or Path(record['visual']).resolve() != path.resolve()
                        or str(path.resolve()) not in files or not pieces
                        or str(Path(record['native_urdf']).resolve()) not in files
                        or any(piece not in files for piece in pieces)
                        or any(sha(filename) != signature for filename, signature in files.items())):
                    raise ValueError('The compiled collision pieces do not match the current asset')
                collisions[oid] = [Path(part) for part in pieces]
                records[oid] = dict(provider='usdcraft_compiled_rigid',
                                    collision_receipt=binding, **record)
                continue
            if oid in library:
                record=library[oid]
                for source,signature in record['input_sha256'].items():
                    if sha(source)!=signature:raise ValueError('Registered native physical asset changed')
                records[oid]=dict(provider='native_passive_asset',model_sha256=record['model_sha256'],
                    visual_mesh_sha256=sha(path),evidence=record['evidence'])
                continue
            folder,record=prepare(path,self.asset_cache)
            self.meshes[oid]=Path(record['physical_mesh'])
            collisions[oid]=[Path(x) for x in record['collision_paths']];records[oid]=record
        import os
        background = []
        if assembly := receipt.get('prelude_scene_assembly'):
            from agent_retarget.scene_init.background import load_prelude_assembly

            background = load_prelude_assembly(assembly,receipt['source_manifest'],self.observed_scene)
        if trial := receipt.get('diagnostic_passive_placement'):
            if not self.diagnostic or background:
                raise ValueError('Diagnostic passive placements require an isolated diagnostic estimated scene')
            if sha(trial['path'])!=trial['sha256']:
                raise ValueError('Diagnostic passive placement receipt changed')
            trial_data=json.loads(Path(trial['path']).read_text())
            if (trial_data['scene']['sha256']!=sha(self.observed_scene)
                    or trial_data['source']['sha256']!=sha(receipt['source_manifest'])):
                raise ValueError('Diagnostic passive placement belongs to another source or scene')
            background=trial_data['fixtures']
            if (not background or len({p['object_id'] for p in background})!=len(background)
                    or any(p.get('scene_geometry_role')!='registered_passive_prop'
                           or p.get('placement_scene')!=trial_data['scene'] for p in background)):
                raise ValueError('Use distinct scene-bound passive placement records')
        appearance = json.loads(Path(self.observed_scene).read_text()).get('tracked_asset_appearance')
        result=prepare_scene(robot,self.motion,self.context,self.meshes,collisions,library,self.scene,
                             registered_background=background,
                             observed_supports=self.observed_scene,diagnostic_observed_scene=self.diagnostic,
                             arena_ground=self.arena_ground,activate_hand_contacts=not geometry_only and os.environ.get('DEX_RUA_LIVE_RUNTIME')=='1',
                             tracked_asset_appearance=appearance)
        if not result['prepared']:raise ValueError('Estimated physical scene could not be prepared')
        model=result['model'];q=result['initial_qpos'].copy()
        live=os.environ.get('DEX_RUA_LIVE_RUNTIME')=='1'
        if live and not geometry_only:
            from agent_retarget.retarget.hand_model import verify_object_contact_paths

            contact=verify_object_contact_paths(model,result['bindings'],self.active_hands)
            write(self.scene/'CONTACT_PREFLIGHT.json',dict(active_hands=contact,model_sha256=sha(self.scene/'model.mjb')))
        write(self.scene/'OBSERVED_SCENE_BINDING.json',dict(observed_scene_sha256=sha(self.observed_scene),
            model_sha256=sha(self.scene/'model.mjb'),source_bundle_sha256=self.manifest_sha256,
            arena_ground_request=receipt.get('arena_ground')))
        # Geometry settling precedes target-hand fitting. In a visual-only
        # scene neither neutral template hand has an observed pose yet.
        from agent_retarget.retarget.robot_binding import hands
        robot_hands={} if geometry_only else hands(model)
        if not geometry_only and not set(self.active_hands)<=set(robot_hands):
            raise ValueError('Robot template missing one or more observed hand sides')
        park_geometry_only=live and not receipt.get('given_initial_state')
        parked=set(robot_hands) if park_geometry_only else set(robot_hands)-set(self.active_hands)
        for side in sorted(parked):
            displacement=np.array([-.45 if side=='left' else .45,0.,.35])
            for joint in robot_hands[side]['wrist_joints']:
                if model.jnt_type[joint]==mujoco.mjtJoint.mjJNT_SLIDE:
                    q[model.jnt_qposadr[joint]]=model.jnt_axis[joint]@displacement
        # Native target-hand preparation refits acting wrists from the source.
        initial_v=result['initial_qvel'].copy()
        if receipt.get('given_initial_state'):
            from .rgbd_contract import rigid_transform
            estimate=receipt['initial_velocity_estimate'];ids=estimate['object_ids']
            if (estimate.get('initial_GT_finite_differences_used') is not False
                    or set(ids)!=set(map(str,self.motion['object_ids']))):raise ValueError('Initial velocities require attributed visual estimates')
            rotation=rigid_transform(self.motion['world_from_source'])[:3,:3]
            linear=np.asarray(estimate['linear_reference_mps']);angular=np.asarray(estimate['angular_reference_radps'])
            if linear.shape!=(len(ids),3) or angular.shape!=linear.shape or not np.isfinite([linear,angular]).all():raise ValueError('Invalid visual initial velocity proposal')
            from scipy.spatial.transform import Rotation
            for binding in result['bindings']:
                if binding['object_id'] not in ids or 'joint_id' not in binding:continue
                jid=binding['joint_id']
                if model.jnt_type[jid]!=mujoco.mjtJoint.mjJNT_FREE:continue
                i=ids.index(binding['object_id']);d=int(model.jnt_dofadr[jid]);a=int(model.jnt_qposadr[jid])
                R=Rotation.from_quat(q[a+3:a+7][[1,2,3,0]]).as_matrix()
                initial_v[d:d+3]=rotation@linear[i]
                initial_v[d+3:d+6]=R.T@rotation@angular[i]
            write(self.scene/'INITIAL_VELOCITY_INPUT.json',dict(estimate=estimate,
                policy='Preserve visual derivative estimator; do not differentiate across the given-GT/visual boundary',initial_state_is_not_forced_to_rest=True))
        initialize(model,q,initial_v,self.scene)
        write(self.scene/'TARGET_HAND_PROPOSAL_PENDING.json',dict(owner='retarget',
            reference_motion_sha256=sha(self.motion_path),reference_geometry_sha256=sha(self.geometry_path),
            geometry_model_sha256=sha(self.scene/'model.mjb'),robot_proposal_available=False,
            parked_during_geometry_settling=sorted(parked),parked_hands_are_not_action_targets=park_geometry_only,
            zero_robot_trajectory_fabricated=False))
        write(self.scene/'COLLISION_PROVIDER.json',dict(
            profile='registered-native-and-flash-coacd32' if library else 'flash-coacd32-pinned',objects=records,
            initial_state_origin='geometry_preparation_before_target_hand_adaptation',
            original_preparation_scene=str(self.scene.resolve())))
        if geometry_only:
            self.admission.update(physical_model_sha256=sha(self.scene/'model.mjb'),
                                  initial_state_sha256=sha(self.scene/'INITIALIZATION.npz'))
        write(self.scene/'INPUT_ADMISSION.json',self.admission)
        # Keep mesh provider consistent when a new process reopens this bundle.
        write(self.scene/'ESTIMATED_MESHES.json',{k:str(v) for k,v in self.meshes.items()})


    def prepare_robot_proposal(self, output):
        return prepare_robot_proposal(self, output)


def prepare_robot_proposal(self, output):
    """Adapt the published reference to the native hand without rebuilding geometry."""
    if self.record.get('native_target_proposal'):
        from .native_target_reference import prepare
        return prepare(self,output)
    import time,shutil,mujoco
    from agent_retarget.retarget.conditioning import _robot_channels
    from agent_retarget.retarget.execution import restore_integration_state,integration_state
    from agent_retarget.retarget.kinematic import reference_quality
    from agent_retarget.common import digest
    started=time.monotonic();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    original_scene=self.scene;scene=output/'scene';shutil.copytree(original_scene,scene,copy_function=copy_frozen_model_artifact)
    model=mujoco.MjModel.from_binary_path(str(scene/'model.mjb'))
    with np.load(scene/'INITIALIZATION.npz',allow_pickle=False) as z:initial={k:z[k].copy() for k in z.files}
    data=restore_integration_state(model,initial['episode_initial_state'])
    _,qadr,vadr=_robot_channels(model);qfixed=np.setdiff1d(np.arange(model.nq),qadr);vfixed=np.setdiff1d(np.arange(model.nv),vadr)
    original_q=data.qpos.copy();original_v=data.qvel.copy()
    given=bool(self.record.get('given_original_initialization'))
    if given:
        fit=dict(authority='Given original initialized robot pose; not refitted or zeroed',original_native_state_preserved=True)
    else:
        seed,fit=robot_ik(model,data.qpos.copy(),self.motion,self.geometry,initial=True,active_hands=self.active_hands)
        data.qpos[qadr]=seed[qadr];data.qvel[vadr]=0;data.qacc_warmstart[vadr]=0
    if not np.array_equal(data.qpos[qfixed],original_q[qfixed]) or not np.array_equal(data.qvel[vfixed],original_v[vfixed]):
        raise ValueError('Target-hand preparation changed passive initial state')
    initial['episode_initial_state']=integration_state(model,data)
    shutil.copy2(scene/'INITIALIZATION.npz',scene/'GEOMETRY_INITIALIZATION.npz')
    if not given:atomic_npz(np.savez_compressed, scene/'INITIALIZATION.npz',**initial)
    old_initial=json.loads((scene/'INITIALIZATION.json').read_text())
    write(scene/'INITIALIZATION.json',dict(old_initial,target_hand_owner='retarget',
        robot_initial_state_resolved=True,passive_initial_state_unchanged=True,
        initialization_sha256=digest(scene/'INITIALIZATION.npz'),
        geometry_settling_not_reexecuted=True,original_geometry_initialization_sha256=digest(scene/'GEOMETRY_INITIALIZATION.npz')))
    reference,quality=robot_ik(model,data.qpos.copy(),self.motion,self.geometry,
        initial=False,active_hands=self.active_hands,freeze_passive=True,preserve_initial=given)
    write(scene/'INITIAL_ROBOT_FIT.json',fit)
    atomic_npz(np.savez_compressed, scene/'ROBOT_REFERENCE.npz',**reference)
    return _finish_robot_proposal(self, output, original_scene, scene, model, reference, quality, started)


def _finish_robot_proposal(self, output, original_scene, scene, model, reference, quality, started, retained=None):
    import time
    from agent_retarget.common import digest
    from agent_retarget.retarget.kinematic import reference_quality
    try:
        self.scene=scene
        parent=self.prepare_parent(output/'prepared')
    finally:self.scene=original_scene
    if digest(parent/'model.mjb')!=digest(original_scene/'model.mjb'):raise ValueError('Target-hand preparation rebuilt geometry')
    from .native_target_reference import preserve_native_windows
    if native_windows := preserve_native_windows(self, parent):
        quality['native_windows_retained'] = native_windows
    # IK holds passive coordinates fixed. Grade the complete preview after
    # prepare_parent projects the per-frame object poses into its native state.
    with np.load(parent/'reference.npz',allow_pickle=False) as projected:
        time_s=projected['time_s']
        targets={key:reference[key] for key in reference if key not in ('time_s','qpos','qvel')}
        commands=projected['position_command_targets'] if 'position_command_targets' in projected.files else None
        quality['quality'],_=reference_quality(model,projected['qpos'],time_s,targets,command_targets=commands)
    write(scene/'ROBOT_REFERENCE.json',dict(quality,owner='retarget',not_human_gt=True,
        measured_prepared_reference_sha256=digest(parent/'reference.npz')))
    preparation=dict(stage='retarget',prepared=str(parent),
        original_geometry=str(original_scene),geometry_model_sha256=digest(parent/'model.mjb'),
        source_motion_sha256=digest(self.motion_path),source_geometry_sha256=digest(self.geometry_path),
        original_geometry_initialization_sha256=digest(original_scene/'INITIALIZATION.npz'),
        target_hand_initialization_sha256=digest(parent/'INITIALIZATION.npz'),
        original_passive_initial_qpos_unchanged=True,original_passive_initial_qvel_unchanged=True,
        human_or_object_reference_modified=False,geometry_rebuilt=False,physics_steps=0,wall_s=time.monotonic()-started)
    if retained is not None:
        preparation['retained_robot_proposal']=retained
    write(output/'TARGET_HAND_PREPARATION.json',preparation)
    return parent


def retained_robot_proposal(self, output, receipt):
    """Finish a committed local IK result whose downstream publication failed."""
    import mujoco,time
    from agent_retarget.common import digest
    from agent_retarget.retarget.conditioning import _robot_channels
    from agent_retarget.retarget.execution import restore_integration_state,integration_state
    started=time.monotonic()
    output=Path(output).resolve()
    marker=output/'RETAINED_ROBOT_PROPOSAL.json'
    if receipt!={'path':str(marker),'sha256':digest(marker)}:
        raise ValueError('Retained target-hand proposal scope changed')
    scope=json.loads(marker.read_bytes());original_scene=Path(self.scene).resolve()
    scene=output/'scene'
    if (scope['schema']!='dex-retained-robot-proposal-v1' or scope['original_geometry']!=str(original_scene)
            or scope['source_motion_sha256']!=digest(self.motion_path)
            or scope['source_geometry_sha256']!=digest(self.geometry_path)
            or scope['active_hands']!=list(self.active_hands)
            or self.record.get('given_original_initialization') or (output/'prepared').exists()):
        raise ValueError('Retained IK proposal belongs to a different established source')
    files=('model.mjb','INITIALIZATION.npz','GEOMETRY_INITIALIZATION.npz','INITIAL_ROBOT_FIT.json','ROBOT_REFERENCE.npz')
    actual={name:{'path':str(scene/name),'sha256':digest(scene/name)} for name in files}
    if (scope['artifacts']!=actual or actual['model.mjb']['sha256']!=digest(original_scene/'model.mjb')
            or actual['GEOMETRY_INITIALIZATION.npz']['sha256']!=digest(original_scene/'INITIALIZATION.npz')):
        raise ValueError('Retained IK inputs or original complete result changed')
    fit=json.loads((scene/'INITIAL_ROBOT_FIT.json').read_bytes())
    if (fit.get('active_hands')!=list(self.active_hands)
            or type(fit.get('passive_error')) not in (int,float) or not 0<=fit['passive_error']<=1e-9
            or fit.get('frozen_dofs_eliminated_from_qp') is not True):
        raise ValueError('Retained robot-only initial fit is not bound')
    model=mujoco.MjModel.from_binary_path(str(scene/'model.mjb'))
    _,qadr,vadr=_robot_channels(model)
    qfixed=np.setdiff1d(np.arange(model.nq),qadr)
    with np.load(original_scene/'INITIALIZATION.npz',allow_pickle=False)as z:
        original={name:z[name].copy() for name in z.files}
    with np.load(scene/'INITIALIZATION.npz',allow_pickle=False)as z:
        current={name:z[name].copy() for name in z.files}
    if set(original)!=set(current) or any(not np.array_equal(original[name],current[name]) for name in original if name!='episode_initial_state'):
        raise ValueError('Retained preparation changed source or settled initialization')
    old=restore_integration_state(model,original['episode_initial_state'])
    solved=restore_integration_state(model,current['episode_initial_state'])
    old.qpos[qadr]=solved.qpos[qadr]
    old.qvel[vadr]=0
    old.qacc_warmstart[vadr]=0
    if not np.array_equal(integration_state(model,old),current['episode_initial_state']):
        raise ValueError('Retained initial IK altered nonrobot state')
    with np.load(scene/'ROBOT_REFERENCE.npz',allow_pickle=False)as z:
        reference={name:z[name].copy() for name in z.files}
    duration=float(source_times(self.motion)[-1])
    times=np.arange(int(np.floor(duration/.01))+1)*.01
    if duration-times[-1]>1e-10:times=np.r_[times,duration]
    else:times[-1]=duration
    targets={name:value for side in self.active_hands for name,value in hand_targets(self.motion,self.geometry,side,times).items()}
    q=reference['qpos'];vel=reference['qvel']
    if (set(reference)!={'time_s','qpos','qvel',*targets} or not np.array_equal(times,reference['time_s'])
            or q.shape!=(len(times),model.nq) or vel.shape!=(len(times),model.nv)
            or not np.isfinite(q).all() or not np.isfinite(vel).all()
            or any(not np.array_equal(reference[name],value) for name,value in targets.items())
            or not np.array_equal(q[:,qfixed],np.broadcast_to(solved.qpos[qfixed],q[:,qfixed].shape))):
        raise ValueError('Retained robot reference differs from source targets or passive state')
    expected=np.zeros_like(vel)
    for i in range(1,len(q)):
        mujoco.mj_differentiatePos(model,expected[i],times[i]-times[i-1],q[i-1],q[i])
    expected[0]=expected[1]
    if not np.array_equal(expected,vel):
        raise ValueError('Retained robot reference velocity differs from the original finite difference')
    quality=dict(active_hands=self.active_hands,
        schedule='Same 50 first-frame / 2 subsequent refinements at 100 Hz + endpoint',
        full_source_duration_s=duration,robot_control_executed=False,task_success_claim=False)
    return _finish_robot_proposal(self,output,original_scene,scene,model,reference,quality,started,retained=receipt)

def _source_wrist_reseed(model, seed, hands, targets):
    """Seed virtual wrist translations above the observed first-frame palms."""
    import mujoco
    q = seed.copy()
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    gravity = np.asarray(model.opt.gravity)
    up = -gravity / np.linalg.norm(gravity) if np.linalg.norm(gravity) else np.array([0., 0., 1.])
    for side in hands:
        wrist = hands[side]
        slides = [j for j in wrist['wrist_joints'] if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE]
        addresses = model.jnt_qposadr[slides]
        jacobian = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacobian, None, wrist['site'])
        translation = targets[side + '_palm'][0, :3] + .08 * up - data.site_xpos[wrist['site']]
        values = q[addresses] + np.linalg.solve(jacobian[:, model.jnt_dofadr[slides]], translation)
        for i, joint in enumerate(slides):
            if model.jnt_limited[joint]:
                values[i] = np.clip(values[i], *model.jnt_range[joint])
        q[addresses] = values
    return q


def robot_ik(model,seed,motion,geometry,initial,active_hands,*,freeze_passive=False,preserve_initial=False):
    """Existing Sharpa target map and IK costs, with only observed-hand tasks."""
    import mujoco,mink
    from agent_retarget.retarget.kinematic import collision_limits
    clock=source_times(motion);duration=float(clock[-1])
    times=np.array([0.]) if initial else np.arange(int(np.floor(duration/.01))+1)*.01
    if not initial:
        if duration-times[-1]>1e-10:times=np.r_[times,duration]
        else:times[-1]=duration
    targets={name:value for side in active_hands for name,value in hand_targets(motion,geometry,side,times).items()}
    configuration=mink.Configuration(model,q=seed)
    posture=mink.PostureTask(model,cost=.01);posture.set_target(seed)
    wrists=[mink.FrameTask(frame_name=side+'_palm',frame_type='site',position_cost=.3,orientation_cost=3.,lm_damping=1.) for side in active_hands]
    fingers=[mink.FrameTask(frame_name=n,frame_type='site',position_cost=10.,orientation_cost=0.,lm_damping=1.) for n in targets if n.endswith('_tip')]
    limits=collision_limits(model,restore_penetration=True) if initial else [mink.ConfigurationLimit(model)]
    if initial or freeze_passive:
        from agent_retarget.retarget.pose_constraints import _active_velocity
        from agent_retarget.retarget.robot_binding import hands
        robot=hands(model)
        active_joints=[j for side in active_hands
            for j in robot[side]['wrist_joints']+robot[side]['finger_joints']]
        if any(model.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_SLIDE,mujoco.mjtJoint.mjJNT_HINGE)
               for j in active_joints):
            raise ValueError('Robot-only integration requires scalar hand and wrist joints')
        active_dofs=np.asarray([int(model.jnt_dofadr[j]) for j in active_joints],dtype=int)
        active_qpos=np.asarray([int(model.jnt_qposadr[j]) for j in active_joints],dtype=int)
        fixed_dofs=np.setdiff1d(np.arange(model.nv),active_dofs)
        from agent_retarget.retarget.active_configuration_limit import active_configuration_limit
        limits[0]=active_configuration_limit(model,active_dofs)
    rows=[]
    initial_route = 'wrist_then_full_hand'
    initial_schedule = [200, 300]

    def fit_steps(schedule):
        for count, tasks in schedule:
            for _ in range(count):
                velocity = (_active_velocity(configuration,tasks,.005,limits,active_dofs) if initial or freeze_passive else
                            mink.solve_ik(configuration,tasks,.005,'daqp',damping=1e-5,limits=limits))
                if initial or freeze_passive:
                    # mj_integratePos normalizes passive quaternions even
                    # with exactly zero passive velocity. Integrate only the
                    # active scalar robot joints to retain the signed passive
                    # coordinates byte for byte throughout this robot-only IK.
                    if np.any(velocity[fixed_dofs]):
                        raise ValueError('Robot-only IK produced a nonzero frozen velocity')
                    q=configuration.q.copy()
                    q[active_qpos]+=velocity[active_dofs]*.005
                    configuration.update(q)
                else:
                    configuration.integrate_inplace(velocity,.005)

    for i in range(len(times)):
        if i==0 and preserve_initial:
            rows.append(configuration.q.copy())
            continue
        for wrist in wrists:
            v=targets[wrist.frame_name][i];wrist.set_target(mink.SE3(wxyz_xyz=np.r_[v[3:],v[:3]]))
        for task in fingers:task.set_target(mink.SE3(wxyz_xyz=np.r_[[1.,0.,0.,0.],targets[task.frame_name][i]]))
        full_hand = [posture, *wrists, *fingers]
        if initial:
            try:
                fit_steps([(200, [posture, *wrists]), (300, full_hand)])
            except mink.NoSolutionFound:
                # A palm-only solve can move fingers into a nearby object
                # before their targets guide the fit. Use the original native
                # seed with the existing full-hand targets and same limits.
                configuration.update(seed)
                initial_route = 'full_hand_from_original_seed_after_infeasible_ik'
                initial_schedule = [500]
                try:
                    fit_steps([(500, full_hand)])
                except mink.NoSolutionFound:
                    active = {side:robot[side] for side in active_hands}
                    configuration.update(_source_wrist_reseed(model, seed, active, targets))
                    initial_route = 'full_hand_from_raised_source_wrist_seed'
                    fit_steps([(500, full_hand)])
        else:
            fit_steps([(50 if i==0 else 2, full_hand)])
        rows.append(configuration.q.copy())
    if initial:
        from agent_retarget.retarget.conditioning import _robot_channels
        _, robot_q, _ = _robot_channels(model)
        passive_q = np.setdiff1d(np.arange(model.nq), robot_q)
        error=float(np.max(np.abs(rows[0][passive_q]-seed[passive_q]),initial=0))
        if error>1e-9:raise ValueError('Robot fit moved passive objects')
        rows[0][passive_q]=seed[passive_q]
        return rows[0],dict(schedule=initial_schedule,initialization_solver_route=initial_route,
            passive_error=error,active_hands=active_hands,
            inactive_robot_park='Only unobserved robot hands, mirrored fixed robot-only posture',
            frozen_dofs_eliminated_from_qp=True,collision_phase_signed_distance_restoration=True,
            collision_constraints_from_first_wrist_step=True)
    q=np.asarray(rows);v=np.zeros((len(q),model.nv))
    for i in range(1,len(q)):mujoco.mj_differentiatePos(model,v[i],times[i]-times[i-1],q[i-1],q[i])
    v[0]=v[1]
    return dict(time_s=times,qpos=q,qvel=v,**targets),dict(active_hands=active_hands,
        schedule='Same 50 first-frame / 2 subsequent refinements at 100 Hz + endpoint',
        full_source_duration_s=duration,robot_control_executed=False,task_success_claim=False)
