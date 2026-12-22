"""Compare released object pose, target pose and compiled kinematic realization."""

import numpy as np


def inspect_pose_alignment(model, reference, bindings, motion, object_ids, times_s):
    """Measure independent coordinate-transfer and model-projection residuals."""
    from scipy.spatial.transform import Rotation

    from agent_retarget.scene_init.bindings import component_poses
    from agent_retarget.scene_init.downstream import canonical_targets

    clock = reference['time_s']
    wanted = np.asarray(times_s,dtype=float)
    if (wanted.ndim!=1 or not len(wanted) or not np.isfinite(wanted).all()
            or np.any(wanted<clock[0]) or np.any(wanted>clock[-1])):
        raise ValueError('Use source seconds on the native reference clock.')
    indexes = [int(np.argmin(abs(clock-t))) for t in wanted]
    native_times = clock[indexes]
    source_ids = list(map(str,motion['object_ids']))
    tracked_ids = list(map(str,reference['object_ids']))
    absent = sorted(set(object_ids)-set(source_ids))
    unbound = sorted(set(object_ids)-set(tracked_ids))
    actual = component_poses(model,reference['qpos'][indexes],bindings)
    source = canonical_targets(motion,native_times)
    goals = reference['object_poses'][indexes]

    def disagreement(x,y):
        ra=Rotation.from_quat(x[[4,5,6,3]])
        rb=Rotation.from_quat(y[[4,5,6,3]])
        return dict(translation_m=float(np.linalg.norm(x[:3]-y[:3])),
                    rotation_deg=float(np.rad2deg((ra.inv()*rb).magnitude())))

    samples = []
    for j,t in enumerate(native_times):
        objects = []
        for oid in object_ids:
            if oid in absent or oid in unbound:
                continue
            i=tracked_ids.index(oid)
            expected=source[j,source_ids.index(oid)]
            objects.append(dict(object_id=oid,
                source_pose_xyz_wxyz=expected.tolist(),
                published_goal_xyz_wxyz=goals[j,i].tolist(),
                compiled_pose_in_released_mesh_frame_xyz_wxyz=actual[j,i].tolist(),
                released_gt_to_goal=disagreement(expected,goals[j,i]),
                goal_to_compiled=disagreement(goals[j,i],actual[j,i]),
                body_from_released_mesh=bindings[i].get('body_from_source_m'),
                body_name=bindings[i].get('body_name')))
        samples.append(dict(requested_source_s=float(wanted[j]),native_source_s=float(t),objects=objects))
    return dict(samples=samples,objects_without_source_pose=absent,objects_without_compiled_track=unbound,
                coordinate_frame='simulation world, released object local frame, metres and wxyz',
                physics_steps=0)
