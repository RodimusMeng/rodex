"""Robot-reference construction tools, separate from full control execution.

Reuse existing object-relative trajectory compilation and native initialization.
Only a new robot reference/initial robot configuration can change. Passive object
initial state, scene/model, observed targets and evaluation protocol remain fixed.
"""
from pathlib import Path
from agent_retarget.common import copy_frozen_model_artifact
import json
import shutil
import time
from copy import deepcopy
import numpy as np
from agent_retarget.rgbd.visual_evidence import digest, write


def canonical_program_bounds(programs, stages, duration, catalog):
    """Canonicalize at most one floating-point ulp at a model-bound scale.

    This is not an evaluation tolerance: physically meaningful excess remains
    invalid. Preserve authored values and expose every numerical adjustment.
    """
    from agent_retarget.retarget.interaction_trajectory import validate_programs
    validate_programs(programs,stages,duration)
    canonical=deepcopy(programs);changes=[]
    for pi,program in enumerate(canonical):
        for wi,point in enumerate(program['waypoints']):
            for name,value in list(point['finger_joint_targets_rad'].items()):
                limits=catalog.get(program['hand'],{}).get(name)
                if limits is None:continue  # Exact field validation below.
                low,high=limits['low_rad'],limits['high_rad']
                bounded=min(max(value,low),high)
                scale=max(1.,abs(low),abs(high))
                ulp=float(np.spacing(np.float64(scale)))
                if bounded!=value and abs(bounded-value)<=ulp:
                    point['finger_joint_targets_rad'][name]=bounded
                    changes.append(dict(program=pi,waypoint=wi,joint=name,source_s=point['source_s'],
                        authored=value,canonical=bounded,absolute_change=abs(bounded-value),machine_ulp=ulp))
    validate_programs(canonical,stages,duration,catalog)
    return canonical,dict(method='At most one float64 ulp at max(1, absolute model joint bounds)',
        changed_values=changes,physical_thresholds_used=False,physical_bounds_changed=False)


def bound(parent):
    parent=Path(parent)
    record=json.loads((parent/'protocol.json').read_text())
    for file,field in [('model.mjb','physical_model_sha256'),('reference.npz','reference_sha256'),
                       ('INITIALIZATION.npz','initialization_sha256')]:
        if digest(parent/file)!=record[field]:raise ValueError('Prepared candidate changed: '+file)
    return record


def initialization_contacts(parent):
    """Attribute position-only initial collisions to the exact compiled pair."""
    import mujoco
    from agent_retarget.retarget.execution import restore_integration_state

    parent=Path(parent)
    model=mujoco.MjModel.from_binary_path(str(parent/'model.mjb'))
    rows={}
    with np.load(parent/'INITIALIZATION.npz',allow_pickle=False) as archive:
        for key in ('source_initial_state','settled_state','episode_initial_state'):
            if key not in archive:
                continue
            data=restore_integration_state(model,archive[key])
            mujoco.mj_fwdPosition(model,data)
            pairs={}
            for contact in data.contact:
                distance=float(contact.dist)
                if distance>=0:
                    continue
                geoms=tuple(sorted((int(contact.geom1),int(contact.geom2))))
                if min(geoms)<0:
                    continue
                if geoms not in pairs or distance<pairs[geoms]['signed_distance_m']:
                    pairs[geoms]=dict(geoms=[model.geom(i).name or f'geom_{i}' for i in geoms],
                        bodies=[model.body(int(model.geom_bodyid[i])).name or 'world' for i in geoms],
                        signed_distance_m=distance,point_world_m=contact.pos.tolist())
            rows[key]=sorted(pairs.values(),key=lambda row:row['signed_distance_m'])[:12]
    return dict(saved_states=rows,physics_steps=0)


def describe(parent, active_hands, indices):
    import mujoco
    from scipy.spatial.transform import Rotation
    from agent_retarget.retarget.interaction_trajectory import joint_catalog
    from agent_retarget.retarget.kinematic import WristPoseSolver
    from agent_retarget.scene_init.bindings import target_poses
    from agent_retarget.retarget.reference_geometry import snapshot
    parent=Path(parent);record=bound(parent)
    model=mujoco.MjModel.from_binary_path(str(parent/'model.mjb'))
    with np.load(parent/'reference.npz',allow_pickle=False) as z:raw={k:z[k] for k in z.files}
    clock=raw['time_s']
    if not indices or len(set(indices))!=len(indices) or any(type(i) is not int or not 0<=i<len(clock) for i in indices):
        raise ValueError('Distinct prepared-reference frame indices required')
    catalog=joint_catalog(model);solver=WristPoseSolver(model)
    from agent_retarget.retarget.source_bundle import inspection_scene_context
    inspection_bindings,scene_context=inspection_scene_context(parent, reference=raw)
    bindings=inspection_bindings[:len(scene_context['tracked_reference_objects'])]
    anchors=target_poses(model,raw,bindings);ids=list(map(str,raw['object_ids']))
    rows=[]
    for i in indices:
        hands={}
        for side in active_hands:
            pos,rot=solver.pose(raw['qpos'][i],side);relative={}
            for oid,anchor in zip(ids,anchors[i]):
                ar=Rotation.from_quat(anchor[[4,5,6,3]])
                relative[oid]=dict(palm_position_object_m=ar.inv().apply(pos-anchor[:3]).tolist(),
                    palm_quaternion_object_wxyz=(ar.inv()*Rotation.from_matrix(rot)).as_quat()[[3,0,1,2]].tolist())
            hands[side]=dict(object_relative=relative,
                finger_joint_targets_rad={name:float(raw['qpos'][i,r['qpos_address']]) for name,r in catalog[side].items()})
        rows.append(dict(reference_frame_index=i,source_time_s=float(clock[i]),hands=hands,
            native_geometry=snapshot(model,raw['qpos'][i],active_hands,inspection_bindings)))
    stages=json.loads((parent/'stages.json').read_text())
    return dict(source_duration_s=float(clock[-1]),reference_frames=len(clock),samples=rows,
        scene_context=scene_context,
        finger_joint_catalog={s:catalog[s] for s in active_hands},
        interaction_intervals=[dict(stage_id=f'stage_{i:03d}',
            role_intervals_source_s=s['role_intervals_source_s'],
            object_ids=s['annotation']['obj_list'],semantics=(record.get('label_provenance',
                s.get('label_provenance','Original source annotations; provenance remains in the bound input receipt'))
                if record.get('input_condition')=='provided_human_reference' else 'estimated interaction hypothesis, not GT')) for i,s in enumerate(stages)],
        initialization=json.loads((parent/'INITIALIZATION.json').read_text()),
        initialization_contacts=initialization_contacts(parent) if 0 in indices else None,
        prepared_reference_executed=False,reference_solution_published=False)


def revise(parent, scene, active_hands, programs, output):
    """Compile a whole-source robot proposal and run the original initial hold.

    This is pre-freeze candidate construction, never state restoration in an
    active episode. Every requested hand path is explicit and source-clocked.
    Failed holds are returned; they are not hidden by changing scene geometry.
    """
    import mujoco
    from agent_retarget.retarget.interaction_trajectory import refine
    from agent_retarget.retarget.robot_binding import hands
    from agent_retarget.retarget.execution import restore_integration_state
    from agent_retarget.scene_init.pipeline import Settings, initialize
    started=time.monotonic()
    parent,scene,output=map(Path,(parent,scene,output));record=bound(parent)
    model=mujoco.MjModel.from_binary_path(str(parent/'model.mjb'))
    with np.load(parent/'reference.npz',allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
    if not programs or not {p['hand'] for p in programs}<=set(active_hands):
        raise ValueError('Reference programs must use observed active hands')
    if any(p['track_actual_object_pose'] or p['warmstart_mix']!=0 for p in programs):
        raise ValueError('Initial reference construction cannot request a live execution controller')
    stages=json.loads((parent/'stages.json').read_text());bindings=json.loads((parent/'BINDINGS.json').read_text())
    from agent_retarget.retarget.interaction_trajectory import joint_catalog
    authored=deepcopy(programs)
    programs,canonicalization=canonical_program_bounds(programs,stages,float(raw['time_s'][-1]),joint_catalog(model))
    edited,report=refine(model,raw,stages,programs,bindings,initialization_open=True)
    robot=hands(model);changed={p['hand'] for p in programs}
    qadr=np.asarray([model.jnt_qposadr[j] for s in changed for j in robot[s]['wrist_joints']+robot[s]['finger_joints']],dtype=int)
    dadr=np.asarray([model.jnt_dofadr[j] for s in changed for j in robot[s]['wrist_joints']+robot[s]['finger_joints']],dtype=int)
    fixed=np.setdiff1d(np.arange(model.nq),qadr)
    if not np.array_equal(edited['qpos'][:,fixed],raw['qpos'][:,fixed]):
        raise ValueError('Reference changed objects or an unrequested robot hand')
    # Derivative updates concern only the requested robot, never passive targets.
    edited['qvel'][:,np.setdiff1d(np.arange(model.nv),dadr)]=raw['qvel'][:,np.setdiff1d(np.arange(model.nv),dadr)]
    edited['qvel'][0,dadr]=edited['qvel'][1,dadr]
    with np.load(parent/'INITIALIZATION.npz',allow_pickle=False) as z:initial=z['source_initial_state'].copy()
    data=restore_integration_state(model,initial);q=data.qpos.copy();q[qadr]=edited['qpos'][0,qadr]
    if not np.array_equal(q[fixed],data.qpos[fixed]):raise ValueError('Passive source initialization changed')
    cfg=Settings(**json.loads((scene/'PREPARATION.json').read_text())['settings'])
    shutil.copytree(parent,output,copy_function=copy_frozen_model_artifact)
    write(output/'REFERENCE_PROGRAMS_AUTHORED.json',authored)
    write(output/'REFERENCE_PROGRAMS.json',programs)
    write(output/'PROGRAM_CANONICALIZATION.json',canonicalization)
    np.savez_compressed(output/'reference.npz',**edited)
    # Same full model, source object velocities, holding controls and durations.
    initialize(model,q,data.qvel.copy(),output,cfg=cfg)
    if digest(output/'model.mjb')!=record['physical_model_sha256']:raise ValueError('Physical model changed')
    selection=dict(selected='rua_full_source_object_relative_robot_program',
        parent_reference_sha256=record['reference_sha256'],programs_sha256=digest(output/'REFERENCE_PROGRAMS.json'),
        authored_programs_sha256=digest(output/'REFERENCE_PROGRAMS_AUTHORED.json'),
        canonicalization_sha256=digest(output/'PROGRAM_CANONICALIZATION.json'),
        source_targets_unchanged=True,physical_model_unchanged=True,initial_robot_configuration_changed=True,
        initial_object_state_unchanged=True,full_source_duration_s=float(raw['time_s'][-1]),
        full_source_frames=len(raw['time_s']),kinematic_compilation=report,
        stage_solution_published=False,full_execution_required=True,construction_wall_s=time.monotonic()-started,
        initialization_cost=dict(settling_microsteps=round(cfg.settling_s/model.opt.timestep),
            verification_microsteps_per_copy=round(cfg.verification_s/model.opt.timestep),verification_copies=2))
    write(output/'robot_reference_selection.json',selection)
    record.update(reference_sha256=digest(output/'reference.npz'),initialization_sha256=digest(output/'INITIALIZATION.npz'),
        robot_reference_selection_sha256=digest(output/'robot_reference_selection.json'),
        physical_initial_state_unchanged=False,initial_object_state_unchanged=True,
        initial_state_origin='RUA pre-freeze robot trajectory program, same source objects and native initialization')
    collision_path=output/'COLLISION_PROVIDER.json'
    if collision_path.exists():
        collision=json.loads(collision_path.read_text())
        collision['initial_state_origin']=record['initial_state_origin']
        write(collision_path,collision)
        record['collision_provider_sha256']=digest(collision_path)
    record['parent_initialization_sha256']=digest(parent/'INITIALIZATION.npz')
    write(output/'protocol.json',record)
    return selection


def solve_pose(parent, active_hands, frame, side, targets, output):
    """A measured robot proposal; parent and physical candidate are never replaced."""
    import mujoco
    from agent_retarget.retarget.pose_constraints import solve
    parent,output=Path(parent),Path(output);record=bound(parent)
    if side not in active_hands:raise ValueError('Pose solve needs an observed active hand')
    with np.load(parent/'reference.npz',allow_pickle=False) as z:
        if type(frame) is not int or not 0<=frame<len(z['time_s']):raise ValueError('Pose request outside full reference')
        seed=z['qpos'][frame].copy();source_s=float(z['time_s'][frame])
    model=mujoco.MjModel.from_binary_path(str(parent/'model.mjb'))
    bindings=json.loads((parent/'BINDINGS.json').read_text())
    output.mkdir(parents=True,exist_ok=False)
    write(output/'REQUEST.json',dict(reference_frame_index=frame,hand=side,targets=targets))
    q,result=solve(model,seed,side,bindings,targets)
    from agent_retarget.retarget.reference_geometry import snapshot
    result.update(reference_frame_index=frame,source_time_s=source_s,native_geometry=snapshot(model,q,[side],bindings))
    np.savez_compressed(output/'PROPOSED_POSE.npz',qpos=q,original_qpos=seed)
    write(output/'RESULT.json',result)
    write(output/'PROVENANCE.json',dict(parent_binding=record,model_modified=False,parent_modified=False,
        method='Existing Mink frame tasks, DAQP, collision/joint/actuator and active-hand bounds',
        input_reference_sha256=digest(parent/'reference.npz'),proposed_pose_sha256=digest(output/'PROPOSED_POSE.npz')))
    if bound(parent)!=record:raise ValueError('Prepared candidate changed during pose solve')
    return result
