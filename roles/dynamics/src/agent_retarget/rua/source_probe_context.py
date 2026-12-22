"""Compare an actual short probe with the same portion of the released source."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from agent_retarget.common import verified_digest
from agent_retarget.scene_init.source import points_to_world, source_times, world_from_source


@lru_cache(maxsize=3)
def _source_tracks(motion_path, motion_sha, geometry_path, geometry_sha):
    if verified_digest(motion_path) != motion_sha or verified_digest(geometry_path) != geometry_sha:
        raise ValueError('Original motion or hand evidence changed')
    with np.load(motion_path, allow_pickle=False) as data:
        required = ('object_ids', 'object_transforms')
        clock_keys = ('source_time_s', 'frame_ids', 'world_from_source')
        wrist_keys = tuple(key for side in ('left', 'right') for key in (
            side+'_wrist_rotations', {'left': 'lh', 'right': 'rh'}[side]+'__pose_coeffs'))
        motion = {key: data[key] for key in (*required, *clock_keys, *wrist_keys) if key in data}
    clock = source_times(motion)
    world = world_from_source(motion)
    with np.load(geometry_path, allow_pickle=False) as data:
        if 'frame_ids' in motion and not np.array_equal(motion['frame_ids'], data['frame_ids']):
            raise ValueError('Source wrist and object clocks differ')
        wrists = {side: points_to_world(motion, data[side+'_joints'][:, 0])
                  for side in ('left', 'right') if side+'_joints' in data}
    return clock, list(map(str, motion['object_ids'])), world @ motion['object_transforms'], world, motion, wrists


def _wrist_axes(motion, world, side, rows):
    field = side+'_wrist_rotations'
    if field in motion:
        return world[:3, :3] @ motion[field][rows]
    field = {'left': 'lh', 'right': 'rh'}[side]+'__pose_coeffs'
    if field not in motion:
        return None
    return world[:3, :3] @ Rotation.from_quat(motion[field][rows,0][:, [1, 2, 3, 0]]).as_matrix()


def observe(source, operation, phase_id, object_id, observations, received):
    """Attach a small source/solver comparison without rendering or replaying."""
    if source.get('source_kind') != 'provided_human_reference' or not observations or operation is None:
        return None
    reference = source.get('reference_artifact', {})
    if reference.get('human_or_object_gt_modified') is not False or not all(reference.get(k) for k in (
            'source_motion', 'source_motion_sha256', 'source_geometry', 'source_geometry_sha256')):
        return None
    clock, ids, objects, world, motion, wrists = _source_tracks(
        reference['source_motion'], reference['source_motion_sha256'],
        reference['source_geometry'], reference['source_geometry_sha256'])
    if object_id not in ids:
        return None
    actual_clock = np.asarray([row['time_s'] for row in observations])
    actual_positions = np.asarray([row['position_m'] for row in observations])
    if actual_clock[0] < clock[0]-1e-8 or actual_clock[-1] > clock[-1]+1e-8:
        raise ValueError('Short-window probe is outside the original GT clock')
    j = ids.index(object_id)
    start = int(np.searchsorted(clock, actual_clock[0], side='left'))
    end = int(np.searchsorted(clock, actual_clock[-1], side='right'))
    indices = np.arange(max(0, start-1), min(len(clock), end+1))
    obj = objects[indices,j]
    source_xyz = obj[:, :3, 3]
    sides = {}
    for side, wrist in wrists.items():
        axes = _wrist_axes(motion, world, side, indices)
        if axes is None:
            continue
        tool_in_wrist = np.einsum('tji,tj->ti', axes, source_xyz - wrist[indices])
        relative = np.swapaxes(axes, 1, 2) @ obj[:, :3, :3]
        angle = np.degrees(Rotation.from_matrix(relative @ relative[0].T).magnitude())
        force = np.array([sum(v[2] for key, v in row['wrenches_world_com'].items() if key.startswith(side))
                         for row in observations])
        i = int(np.argmin(force))
        sides[side] = dict(
            source_object_max_translation_from_window_start_in_wrist_m=float(
                np.linalg.norm(tool_in_wrist - tool_in_wrist[0], axis=1).max()),
            source_object_max_rotation_from_window_start_in_wrist_deg=float(angle.max()),
            simulated_lowest_upward_force_N=float(force[i]), simulated_lowest_force_time_s=float(actual_clock[i]))
    rgb_times = np.asarray(operation.clock)
    frames = sorted({int(np.argmin(abs(rgb_times - time))) for time in (actual_clock[0], actual_clock[-1],
                     *(row['simulated_lowest_force_time_s'] for row in sides.values()))})
    return dict(phase_id=phase_id, object_id=object_id, actual_window_s=[float(actual_clock[0]),float(actual_clock[-1])],
                source_gt=dict(row_interval=[int(indices[0]), int(indices[-1])],
                               world_object_origin_height_range_m=[float(source_xyz[:,2].min()),float(source_xyz[:,2].max())]),
                actual_world_object_origin_height_range_m=[float(actual_positions[:,2].min()),float(actual_positions[:,2].max())],
                right_or_left=sides,
                nearby_original_rgb_frames=[dict(ordinal_index=i, time_s=float(rgb_times[i])) for i in frames],
                original_rgb_already_received=received,
                method='Same source clock. Source measures tracked object and wrist; forces are from the actual simulation. '
                       'Compare each origin within its own convention. Image frame ordinals differ from source GT row indices.')


def bound_goal_effect(operation, original, preflight, measured, *, parent_folder=None, observed_pair=None):
    """Bind each measured source node to genuine same-clock GT. No score or gate."""
    import json
    from .probe_trace import object_pose_tracks, pose_errors, relative_errors
    from .semantic_gt_focus import role_focus
    import mujoco
    folder=Path(preflight['candidate']['prepared'])
    out={}
    nodes={}
    for pid, span in measured['phase_observations'].items():
        if not span.get('samples'):continue
        node=operation.node(pid,())
        goal=node['object_goal']
        roles={r['entity_id']:r.get('roles',[]) for r in goal.get('targets',[]) if r.get('entity_id')}
        actors=[o for o,r in roles.items() if set(r)&{'manipulated','tool'}]
        partners=[o for o,r in roles.items() if set(r)&{'target','receiver'}]
        pairs=list(dict.fromkeys(tuple(x) for x in role_focus(goal)['relative_pairs']))
        if observed_pair and observed_pair not in pairs:pairs.append(observed_pair)
        for rel in node.get('scene_relations',[]):
            a,b=rel.get('subject'),rel.get('reference')
            if a in roles and b in roles and a!=b and (a,b) not in pairs:pairs.append((a,b))
        checks=[{k:c[k] for k in ('id','domain','entity_id','expected','reference') if k in c} for c in node['phase'].get('acceptance_checks',[]) if c.get('domain')=='object_goal']
        nodes[pid]=dict(window_s=span['window_s'],roles=roles,goal_checks=checks,
            change=goal.get('expected_relative_change'),preserve=goal.get('preserve'),
            relative_pairs=pairs)
    out=dict(source_card_sha256=operation.binding['sha256'],nodes=nodes,objects={},scope='Measured short-window evidence; no automatic acceptance. All tracked objects are separate; use raw inputs for complete traces.')
    state=measured.get('visual_state')
    if not state:return dict(out,status='no_pose_archive')
    try:
        if verified_digest(state['path'])!=state['sha256'] or verified_digest(folder/'model.mjb')!=state['model_sha256']:
            raise ValueError('Recorded pose/model identity changed.')
        with np.load(state['path'],allow_pickle=False) as z:
            times=z['time_s']; qpos=z['qpos']
        with np.load(Path(original)/'reference.npz',allow_pickle=False) as z:
            if 'object_poses' not in z:return dict(out,status='no_delivered_object_gt')
            raw={k:z[k] for k in ('time_s','object_ids','object_poses','qpos') if k in z}
        bindings=json.loads((folder/'BINDINGS.json').read_bytes())
        model=mujoco.MjModel.from_binary_path(str(folder/'model.mjb'))
        tracked,poses,goals,_=object_pose_tracks(model,qpos,times,bindings,raw)
        out['unobserved_object_ids']=sorted(set(map(str,raw['object_ids']))-set(tracked))
        for pid, node in nodes.items():
            lo,hi=node['window_s']; ix=np.flatnonzero((times>=lo-1e-9)&(times<=hi+1e-9))
            if not len(ix):continue
            t=times[ix];a=poses[ix];g=goals[ix]
            node['objects']={o:pose_errors(t,a[:,j],g[:,j]) for j,o in enumerate(tracked)}
            node['relative_errors']={a_id+' relative_to '+b_id:relative_errors(t,a[:,tracked.index(a_id)],a[:,tracked.index(b_id)],g[:,tracked.index(a_id)],g[:,tracked.index(b_id)]) for a_id,b_id in node['relative_pairs'] if a_id in tracked and b_id in tracked}
        out['objects']={pid:len(node.get('objects',{})) for pid,node in nodes.items() if node.get('objects')}
        out['status']='measured'
        if parent_folder and (parent_folder/'DRAFT_INPUT.json').is_file():
            # Compare only actual endpoints reached by both controls. A missing parent is not a zero.
            try:
                seal=json.loads((parent_folder/'DRAFT_INPUT.json').read_bytes())
                old=parent_folder/'EXECUTION.json'
                report=json.loads(old.read_bytes())
                if (seal['report']!=verified_digest(old) or seal['source_card']!=operation.binding
                    or seal['reference']['sha256']!=preflight['candidate']['reference_version']
                    or seal['reference']['sha256']!=measured['reference_sha256']
                    or report['input_sha256']['model.mjb']!=state['model_sha256']
                    or report.get('failure') or not report.get('full_source_coverage')
                    or verified_digest(parent_folder/'execution.npz')!=report['input_sha256']['execution.npz']):
                    return out
                with np.load(parent_folder/'execution.npz',allow_pickle=False) as z:
                    old_t=z['reference_source_time_s'];old_q=z['qpos']
                if np.any(np.diff(old_t)<0):return out
                for node in nodes.values():
                    if not node.get('objects'):continue
                    ix=np.flatnonzero((times>=node['window_s'][0]-1e-9)&(times<=node['window_s'][1]+1e-9))
                    end=times[ix[-1]];match=np.flatnonzero(np.abs(old_t-end)<=1e-9)
                    if len(match)!=1:continue
                    ids,prev,goal,_=object_pose_tracks(model,old_q[match],old_t[match],bindings,raw)
                    if ids!=tracked:continue
                    delta={}
                    for j,oid in enumerate(ids):
                        was=pose_errors(old_t[match],prev[:,j],goal[:,j])
                        now=node['objects'][oid]
                        delta[oid]=[now[k]['last']-was[k]['last'] for k in ('position_m','rotation_deg')]
                    node['matched_parent']=dict(preflight_id=preflight['id'],at_s=float(end),
                        delta_error_m_deg=delta,unmeasured_after_s=float(times[-1]))
            except (KeyError,TypeError,OSError,ValueError,IndexError):
                out['parent_comparison']='unavailable'

    except (ValueError,KeyError,IndexError,OSError,TypeError) as exc:
        out['status']='goal_bound_measurement_unavailable'
        out['reason']=str(exc)
    return out
