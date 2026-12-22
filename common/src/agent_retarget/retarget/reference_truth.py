"""Verify reference object targets and stages against canonical source truth."""
import numpy as np


def official_stages(context,first_frame,fps=120.):
    stages=[]
    for row in context['segments']:
        intervals={hand:None if v is None else [(v[0]-first_frame)/fps,(v[1]-first_frame)/fps]
            for hand,v in row['hand_intervals_half_open'].items()}
        active=[v for v in intervals.values() if v is not None]
        if not active:raise ValueError('Official operation has no hand interval')
        stages.append(dict(segment_id=row['segment_id'],annotation=row['annotation'],
            source_start_s=min(v[0] for v in active),source_end_s=max(v[1] for v in active),
            role_intervals_source_s=intervals,description=row.get('description',{})))
    return stages


def validate_reference_truth(raw,motion,bindings,context,stages,*,scope=None):
    """Robot IK may change. Every object's source pose and every official role may not."""
    from scipy.spatial.transform import Rotation,Slerp
    ids=list(map(str,motion['object_ids']));reference_ids=list(map(str,raw['object_ids']))
    if ids!=reference_ids or ids!=[b['object_id'] for b in bindings]:raise ValueError('Reference must retain every canonical object in original identity order')
    source_time=(motion['frame_ids']-motion['frame_ids'][0])/120.;time=np.asarray(raw['time_s'])
    if scope is not None:
        from .scope import source_scope,scoped_stages
        if scope!=source_scope(context,motion['frame_ids'],scope.get('through_segment')):raise ValueError('Invalid declared source scope')
    endpoint=float(source_time[-1]) if scope is None else scope['end_s']
    if len(time)<2 or np.any(np.diff(time)<=0) or abs(time[0])>1e-10 or abs(time[-1]-endpoint)>1e-8:
        raise ValueError('Reference must cover the original complete monotone source clock')
    world=Rotation.from_euler('x',np.pi/2);maximum_position=maximum_angle=0.
    from agent_retarget.scene_init.bindings import target_poses
    targets=raw.get("object_poses")
    if targets is not None and np.asarray(targets).shape!=(len(time),len(bindings),7):raise ValueError("Canonical target dimensions mismatch")
    for i,b in enumerate(bindings):
        original=motion['object_transforms'][:,i]
        xyz=world.apply(np.stack([np.interp(time,source_time,original[:,c,3]) for c in range(3)],axis=-1))
        quaternion=(world*Slerp(source_time,Rotation.from_matrix(original[:,:3,:3]))(time)).as_quat()[:,[3,0,1,2]]
        actual=targets[:,i] if targets is not None else raw['qpos'][:,b['qpos_address']:b['qpos_address']+7];norm=np.linalg.norm(actual[:,3:],axis=1)
        if np.any(abs(norm-1)>1e-7):raise ValueError('Reference object quaternion is not normalized')
        position=float(np.max(np.linalg.norm(actual[:,:3]-xyz,axis=-1)))
        angle=float(np.max(2*np.arccos(np.clip(abs(np.sum(actual[:,3:]*quaternion,axis=-1)),0,1))))
        maximum_position=max(maximum_position,position);maximum_angle=max(maximum_angle,angle)
        if position>1e-8 or angle>1e-6:raise ValueError('Reference changed canonical object poses: '+b['object_id'])
    expected=official_stages(context,int(motion['frame_ids'][0])) if scope is None else scoped_stages(context,motion['frame_ids'],scope)
    if len(stages)!=len(expected):raise ValueError('Reference omitted or added an official stage')
    for got,want in zip(stages,expected):
        for name in ('segment_id','annotation'):
            if got[name]!=want[name]:raise ValueError('Reference changed official stage '+name)
        for name in ('source_start_s','source_end_s'):
            if abs(got[name]-want[name])>1e-8:raise ValueError('Reference changed official stage clock')
        if 'role_intervals_source_s' in got and got['role_intervals_source_s']!=want['role_intervals_source_s']:
            raise ValueError('Reference changed official per-hand operation intervals')
    return dict(verified=True,objects=len(ids),stages=len(expected),source_duration_s=endpoint,execution_scope=scope,parent_duration_s=float(source_time[-1]),
        maximum_object_position_difference_m=maximum_position,maximum_object_rotation_difference_rad=maximum_angle,
        scope='All original source objects and all official operations/roles/intervals; robot IK is independently diagnosed, not certified as physical success')
