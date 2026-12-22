"""Compact native identifiers and localized motion witnesses, never approval."""
from pathlib import Path
import json
import numpy as np


def peak_witnesses(clock,positions,hand_names,interval_s,maximum=6):
    from agent_retarget.retarget.kinematic import PALM_ACCELERATION_LIMIT_MPS2

    t=np.asarray(clock,float);p=np.asarray(positions,float)
    if (t.ndim!=1 or p.shape!=(len(t),len(hand_names),3) or len(t)<3
            or np.any(np.diff(t)<=0) or not np.isfinite(p).all()
            or not 0<=interval_s[0]<interval_s[1]<=t[-1] or not 1<=maximum<=12):
        raise ValueError('Finite current native samples and an explicit source interval required')
    dt=np.diff(t);velocity=np.diff(p,axis=0)/dt[:,None,None]
    acceleration=np.diff(velocity,axis=0)/((dt[:-1]+dt[1:])/2)[:,None,None]
    magnitude=np.linalg.norm(acceleration,axis=-1)
    eligible=np.flatnonzero((t[1:-1]>=interval_s[0])&(t[1:-1]<=interval_s[1]))
    if not len(eligible):raise ValueError('Interval has no complete acceleration stencil')
    witnesses=[]
    for flat in np.argsort(magnitude[eligible].ravel())[::-1][:maximum]:
        row,hand=np.unravel_index(flat,(len(eligible),len(hand_names)));i=int(eligible[row]);frame=i+1
        witnesses.append(dict(hand=hand_names[hand],native_frame=frame,time_s=float(t[frame]),
            acceleration_mps2=float(magnitude[i,hand]),
            adjacent_times_s=t[frame-1:frame+2].tolist(),palm_positions_world_m=p[frame-1:frame+2,hand].tolist(),
            velocities_world_mps=velocity[frame-1:frame+1,hand].tolist(),
            acceleration_world_mps2=acceleration[i,hand].tolist()))
    peak = float(magnitude[eligible].max())
    within_limit = peak <= PALM_ACCELERATION_LIMIT_MPS2
    return dict(interval_s=list(interval_s),maximum_palm_acceleration_mps2=peak,
        acceleration_check=dict(within_limit=within_limit, limit_mps2=PALM_ACCELERATION_LIMIT_MPS2,
                                hands=list(hand_names), interval_s=list(interval_s), acceptance_gate=False),
        witnesses=witnesses,derivative_method='Finite difference of actual palm site positions, same clock and stencil as reference_quality',
        passed=within_limit, pass_scope='diagnostic comparison with the legacy acceleration marker',
        reference_accepted=False)


def inspect(source,preview,interval_s,selected_hands,maximum=6):
    import mujoco
    from agent_retarget.common import digest
    from agent_retarget.retarget.robot_binding import hands
    from agent_retarget.scene_init.source import hand_targets
    root=Path(preview);model=mujoco.MjModel.from_binary_path(str(root/'model.mjb'));data=mujoco.MjData(model);bindings=hands(model)
    active = set(bindings) & set(source.active_hands)
    if not selected_hands or not set(selected_hands) <= active:
        raise ValueError('Native source-motion comparison requires observed active hands. '
                         'Choose from: '+', '.join(sorted(active)))
    with np.load(root/'reference.npz',allow_pickle=False) as z:q=z['qpos'].copy();t=z['time_s'].copy()
    positions=[]
    for row in q:
        data.qpos[:]=row;mujoco.mj_fwdPosition(model,data)
        positions.append([data.site_xpos[bindings[side]['site']].copy() for side in selected_hands])
    result=peak_witnesses(t,positions,selected_hands,interval_s,maximum)
    targets={side:hand_targets(source.motion,source.geometry,side,t)[side+'_palm'] for side in selected_hands}
    dt=np.diff(t)
    centers=(t[:-1]+t[1:])/2
    selected=(t[:-1]<interval_s[1])&(t[1:]>interval_s[0])
    timing={}
    for actor,side in enumerate(selected_hands):
        source_v=np.diff(targets[side][:,:3],axis=0)/dt[:,None]
        native_v=np.diff(np.asarray(positions)[:,actor],axis=0)/dt[:,None]
        timing[side]={}
        for label,velocity in (('estimated_source',source_v),('native',native_v)):
            speed=np.linalg.norm(velocity[selected],axis=1)
            timing[side][label]=dict(median_speed_mps=float(np.median(speed)),
                peak_speed_mps=float(speed.max()),peak_speed_time_s=float(centers[selected][np.argmax(speed)]))
    for witness in result['witnesses']:
        i=witness['native_frame'];side=witness['hand'];joints=bindings[side]['wrist_joints']
        witness['actual_native_wrist_channels']=[dict(name=model.joint(j).name,
            units='m' if model.jnt_type[j]==mujoco.mjtJoint.mjJNT_SLIDE else 'rad',
            adjacent_states=q[i-1:i+2,int(model.jnt_qposadr[j])].tolist()) for j in joints]
        witness['source_wrist_target_world_m']=targets[side][i-1:i+2,:3].tolist()
        source_delta=np.diff(targets[side][i-1:i+2,:3],axis=0)/dt[i-1:i+1,None]
        source_acceleration=(source_delta[1]-source_delta[0])/((dt[i-1]+dt[i])/2)
        witness['source_acceleration_world_mps2']=source_acceleration.tolist()
        witness['source_acceleration_mps2']=float(np.linalg.norm(source_acceleration))
    return dict(result,reference_sha256=digest(root/'reference.npz'),physics_steps=0,
        estimated_source_and_native_timing=timing,
        source_or_robot_states_modified=False,
        interpretation='Use the original RGB to judge starts, holds, releases and timing. Source estimates and native palms have different embodiment frames. Compare motion at the same phase and clock; validate apparent spikes in RGB before repairing a source estimate.')


def inventory(source):
    import mujoco
    from agent_retarget.retarget.robot_binding import hands
    from agent_retarget.retarget.execution import restore_integration_state
    root=Path(source.scene);model=mujoco.MjModel.from_binary_path(str(root/'model.mjb'))
    with np.load(root/'INITIALIZATION.npz',allow_pickle=False) as z:data=restore_integration_state(model,z['episode_initial_state'])
    mujoco.mj_fwdPosition(model,data)
    robot={}
    for side in hands(model):
        robot[side]={actor:[model.geom(g).name for g in range(model.ngeom)
            if (model.geom(g).name or '').startswith('collision_hand_'+side+'_'+actor)]
            for actor in ['thumb','index','middle','ring','pinky','palm']}
    objects=[]
    fixed_scene=[]
    passive_scene=[]
    for binding in json.loads((root/'BINDINGS.json').read_text()):
        body=int(binding['body_id']);rows=[];cloud=[];R=data.xmat[body].reshape(3,3);p=data.xpos[body]
        for g in range(model.ngeom):
            if model.geom_bodyid[g]!=body or (model.geom(g).name or '').endswith('_visual'):continue
            rows.append(model.geom(g).name)
            if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
                mid=int(model.geom_dataid[g]);start=int(model.mesh_vertadr[mid]);count=int(model.mesh_vertnum[mid])
                vertices=model.mesh_vert[start:start+count]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
                cloud.extend((vertices-p)@R)
        fixed = binding.get('kind')=='fixed_environment'
        entry=dict(object_id=str(binding['object_id']),kind=binding.get('kind'),
                   reference_scope=binding.get('reference_scope'),
                   collision_geometries=rows[:32] if fixed else rows,
                   collision_geometry_count=len(rows))
        if cloud:entry['compiled_collision_bounds_object_m']=[np.min(cloud,axis=0).tolist(),np.max(cloud,axis=0).tolist()]
        if fixed:
            fixed_scene.append(dict(scene_entity_id=entry['object_id'], native_body=binding['body_name'],
                compiled_collision_geometry_count=len(rows),position_world_m=p.tolist(),
                rotation_world=R.tolist(),source_pose_track_required=False))
        if not fixed and binding.get('reference_scope')=='estimated_initial_environment_pose':
            passive_scene.append(dict(scene_entity_id=entry['object_id'],native_body=binding['body_name'],
                compiled_collision_geometry_count=len(rows),position_world_m=p.tolist(),
                rotation_world=R.tolist(),source_pose_track_required=False,
                dynamic_response_required=True))
        objects.append(entry)
    return dict(actors=robot,objects=objects,fixed_scene_entities=fixed_scene,passive_scene_entities=passive_scene,
        interpretation='Names and asset-local bounds aid a task-derived contact hypothesis. Fixed scene entities '
                       'are registered in compiled geometry and do not appear in the moving source track list. '
                       'For a fixed entity, the list gives at most the first 32 collision geometry names.',
        future_GT_loaded=False,physics_steps=0,reference_accepted=False)


def passive_support_placement(prepared, support_binding):
    """Measure the actual initialized collision shapes relative to nearby support planes."""
    if not support_binding.get('components'):
        return []
    from agent_retarget.retarget.source_bundle import inspection_scene_context

    prepared = Path(prepared)
    bindings, _ = inspection_scene_context(prepared)
    entities = [row for row in bindings
                if row.get('reference_scope') == 'estimated_initial_environment_pose'
                and row.get('kind') == 'free_component']
    if not entities:
        return []

    import mujoco
    from agent_retarget.scene_init.pipeline import restore

    model, data = restore(prepared)
    result = []
    for entity in entities:
        body = int(entity['body_id'])
        vertices = []
        for geom in range(model.ngeom):
            if (model.geom_bodyid[geom] != body or
                model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH or
                not (model.geom_contype[geom] or model.geom_conaffinity[geom])):
                continue
            mesh = int(model.geom_dataid[geom])
            first = int(model.mesh_vertadr[mesh])
            stop = first + int(model.mesh_vertnum[mesh])
            vertices.append(model.mesh_vert[first:stop] @ data.geom_xmat[geom].reshape(3, 3).T
                            + data.geom_xpos[geom])
        if not vertices:
            continue
        cloud = np.vstack(vertices)
        intervals = {}
        for surface in support_binding['components']:
            boundary = np.asarray(surface['observed_boundary_world_m'])
            normal = np.asarray(surface['outward_normal_world'])
            if not surface.get('contact_masks') or not any(surface['contact_masks']):
                continue
            # A candidate plane must at least overlap the object's XY envelope.
            if (np.any(cloud[:, :2].min(axis=0) > boundary[:, :2].max(axis=0))
                    or np.any(boundary[:, :2].min(axis=0) > cloud[:, :2].max(axis=0))):
                continue
            distance = (cloud - boundary[0]) @ normal
            intervals[surface['component_id']] = [float(distance.min()), float(distance.max())]
        result.append(dict(scene_entity_id=entity['object_id'], native_body=entity['body_name'],
                           source_time_s=0.0, collision_mesh_count=len(vertices),
                           world_collision_bounds_m=[cloud.min(axis=0).tolist(), cloud.max(axis=0).tolist()],
                           signed_extent_along_support_normal_m=intervals,
                           measurement='episode initialization; signed plane offsets do not assert contact',
                           source_pose_track_required=False))
    return result
