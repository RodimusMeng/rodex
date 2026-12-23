"""Local native wrist continuity proposals with compiled-geometry rechecks."""
from agent_retarget.storage_pressure import atomic_npz
from collections import defaultdict
from pathlib import Path
import json
import shutil

import numpy as np


def propose(prepared, hand, intervals, max_axis_translation_m, evidence, output, *,
            contact_bands=(), support_clearance=()):
    """Repair a witnessed wrist window without changing raw source arrays or the clock."""
    import mujoco
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    from agent_retarget.common import copy_frozen_model_artifact, digest, dump
    from agent_retarget.retarget.execution import restore_integration_state
    from agent_retarget.retarget.reference_geometry import full_clearance
    from agent_retarget.retarget.robot_binding import hands
    from .native_distance_witness import query, certified_separation_band
    from .native_initial_boundary import command_targets

    prepared, output = Path(prepared), Path(output)
    if not evidence or not 0 < max_axis_translation_m <= .05:
        raise ValueError('Use current event evidence and a wrist-displacement bound of up to 50 mm per axis')
    model = mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    actor = hands(model)[hand]
    joints = np.asarray(actor['wrist_joints'])
    slides = joints[model.jnt_type[joints] == mujoco.mjtJoint.mjJNT_SLIDE]
    qcols, vcols = model.jnt_qposadr[slides], model.jnt_dofadr[slides]
    actuators = np.array([np.flatnonzero(model.actuator_trnid[:,0] == joint)[0] for joint in slides])
    with np.load(prepared/'reference.npz',allow_pickle=False) as data:
        ref = {key: data[key].copy() for key in data.files}
    qpos, times = ref['qpos'], ref['time_s']
    steps = np.diff(times)
    factor = 2 / (steps[:-1] + steps[1:])
    coefficients = np.column_stack((factor/steps[:-1], -factor*(1/steps[:-1]+1/steps[1:]), factor/steps[1:]))

    def acceleration(palm):
        samples = np.stack((palm[:-2], palm[1:-1], palm[2:]), axis=1)
        return np.einsum('ij,ijk->ik', coefficients, samples)

    data = mujoco.MjData(model)
    jac = np.zeros((3, model.nv))
    palm = np.empty((len(times), 3))
    inverse_jacobian = np.empty((len(times), 3, 3))
    for frame, row in enumerate(qpos):
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        palm[frame] = data.site_xpos[actor['site']]
        mujoco.mj_jacSite(model, data, jac, None, actor['site'])
        inverse_jacobian[frame] = np.linalg.inv(jac[:,vcols])
    original = acceleration(palm)
    original_speed = np.linalg.norm(original, axis=1)
    # Keep the initial samples fixed. An observed repair interval may include
    # the actual endpoint, which can otherwise leave its last acceleration
    # stencil with no editable samples.
    indices = sorted({frame for start,stop in intervals for frame in range(3,len(times))
                      if 0 <= start < stop <= times[-1] and start <= times[frame] <= stop})
    if not indices:
        raise ValueError('Provide the witnessed positive-time trajectory windows to adjust')
    index = {frame: column for column,frame in enumerate(indices)}
    size = 3 * len(indices)
    directions = defaultdict(list)
    axes = [*np.eye(3), *-np.eye(3)]
    for frame, row in enumerate(original):
        if any(sample in index for sample in (frame,frame+1,frame+2)):
            directions[frame].extend(axes)
            if original_speed[frame] > 1e-8:
                directions[frame].append(row/original_speed[frame])
    bindings = json.loads((prepared/'BINDINGS.json').read_text())
    object_bodies = {str(item['object_id']): int(item['body_id']) for item in bindings}
    samples = []
    for band in (*contact_bands,*support_clearance):
        start, stop = band['interval_s']
        support = 'support_geometry' in band
        minimum,maximum = (band['minimum_gap_m'],np.inf) if support else band['signed_gap_m']
        target = band['support_geometry'] if support else band['object_geometry']
        try:
            hand_geom = model.geom(band['hand_geometry']).id
            target_geom = model.geom(target).id
        except KeyError as error:
            raise ValueError('Read exact current compiled geometry names for this band') from error
        body = int(model.geom_bodyid[target_geom])
        if support:
            fixed = True
            cursor = body
            while cursor:
                if (model.body_jntnum[cursor] or model.body_mocapid[cursor]>=0
                        or cursor in object_bodies.values()):
                    fixed = False
                    break
                cursor = int(model.body_parentid[cursor])
            if not fixed or not (model.geom_contype[target_geom] or model.geom_conaffinity[target_geom]):
                raise ValueError('Select a compiled colliding fixed workspace surface for support_clearance')
        elif body != object_bodies.get(band['object_id']):
            raise ValueError('The target geometry does not belong to the named object')
        if (not band['hand_geometry'].startswith('collision_hand_'+hand+'_')
                or target.endswith('_visual')
                or not all(np.isfinite([minimum, start, stop]))
                or (not support and not np.isfinite(maximum))
                or not minimum < maximum):
            raise ValueError('Specify a finite signed gap bound for the selected hand and current surface')
        selected = np.flatnonzero((start <= times) & (times <= stop))
        if (not len(selected) or any(frame not in index for frame in selected)
                or not any(lo <= start < stop <= hi for lo,hi in intervals)):
            raise ValueError('Keep each contact band inside an editable witnessed wrist window')
        samples.extend((frame,(hand_geom,target_geom),minimum,maximum) for frame in selected)
    base = full_clearance(model,qpos,times,[hand],bindings)
    limit = base['gross_penetration_bound_m']
    collision_cuts = []
    affected_acceleration = np.array(sorted(directions))
    base_failed = {row['frame'] for row in base['failed_frame_witnesses']}
    repair_clearance = bool(base_failed.intersection(index))

    def solve():
        rows, cols, values, bounds = [], [], [], []

        def constrain(terms, bound):
            row = len(bounds)
            bounds.append(float(bound))
            for column, value in terms:
                rows.append(row)
                cols.append(column)
                values.append(float(value))

        for frame, vectors in directions.items():
            for vector in vectors:
                terms = [(2*size, -1)]
                for sample, weight in zip((frame,frame+1,frame+2),coefficients[frame]):
                    if sample in index:
                        terms.extend((3*index[sample]+axis,weight*vector[axis]) for axis in range(3))
                constrain(terms,-np.dot(vector,original[frame]))
        for col in range(size):
            constrain([(col,1),(size+col,-1)],0)
            constrain([(col,-1),(size+col,-1)],0)
        for frame, normal, minimum in collision_cuts:
            constrain([(3*index[frame]+axis,-normal[axis]) for axis in range(3)],-minimum)
        for frame in indices:
            for coord, actuator in enumerate(actuators):
                low, high = -np.inf, np.inf
                if model.jnt_limited[slides[coord]]:
                    low, high = model.jnt_range[slides[coord]]
                if model.actuator_ctrllimited[actuator]:
                    command_low, command_high = model.actuator_ctrlrange[actuator]
                    low, high = max(low,command_low), min(high,command_high)
                jacobian = inverse_jacobian[frame,coord]
                if np.isfinite(high):
                    constrain([(3*index[frame]+axis,jacobian[axis]) for axis in range(3)],
                              high-qpos[frame,qcols[coord]])
                if np.isfinite(low):
                    constrain([(3*index[frame]+axis,-jacobian[axis]) for axis in range(3)],
                              qpos[frame,qcols[coord]]-low)
        a = coo_matrix((values,(rows,cols)),shape=(len(bounds),2*size+1)).tocsr()
        distance = max_axis_translation_m
        return linprog(np.r_[np.zeros(size),np.full(size,.005),1.],A_ub=a,b_ub=np.asarray(bounds),
            bounds=[(-distance,distance)]*size+[(0,distance)]*size+[(57,None)],method='highs')

    def gap(values,pair):
        data.qpos[:] = values
        mujoco.mj_fwdPosition(model,data)
        return mujoco.mj_geomDistance(model,data,*pair,.08,None)

    certified_gaps = []

    def observed_gap(pose, pair, *, band=None, frame=None):
        data.qpos[:] = pose
        mujoco.mj_fwdPosition(model,data)
        result = query(model,data,*pair)
        if result['kind'] != 'native_signed_surface_distance':
            if band is not None:
                certified = certified_separation_band(model, data, *pair, result, *band)
                if certified is not None:
                    certified_gaps.append(dict(frame=int(frame), source_time_s=float(times[frame]),
                        hand_geometry=model.geom(pair[0]).name, target_geometry=model.geom(pair[1]).name,
                        requested_minimum_m=band[0], requested_maximum_m=band[1] if np.isfinite(band[1]) else None,
                        **certified))
                    return None
            raise ValueError('Native distance is unresolved for this material pair. Supply a measured alternative pair or a justified release-clearance range; an unknown distance cannot establish contact.')
        return result['distance_m']

    def add_clearance_cuts(positions, correction, witnesses):
        for witness in witnesses:
            frame = witness['frame']
            if frame not in index:
                continue
            pair = tuple(model.geom(witness[name]).id for name in ('hand_geom','target_geom'))
            distance = gap(positions[frame], pair)
            normal = np.zeros(3)
            for axis in range(3):
                moved = positions[frame].copy()
                moved[qcols] += 1e-5 * inverse_jacobian[frame,:,axis]
                normal[axis] = (gap(moved,pair)-distance)/1e-5
            if np.linalg.norm(normal) > 1e-4:
                collision_cuts.append((frame, normal, -limit + .0008 - distance + normal @ correction[frame]))

    def contact_cuts(positions, correction):
        violations = 0
        certified_gaps.clear()
        for frame, pair, minimum, maximum in samples:
            distance = observed_gap(positions[frame], pair, band=(minimum,maximum), frame=frame)
            if distance is None or minimum-1e-6 <= distance <= maximum+1e-6:
                continue
            gradient = np.zeros(3)
            for axis in range(3):
                probe = positions[frame].copy()
                probe[qcols] += 1e-5 * inverse_jacobian[frame,:,axis]
                gradient[axis] = (observed_gap(probe, pair)-distance)/1e-5
            if np.linalg.norm(gradient) < 1e-4:
                raise ValueError('Wrist translation cannot resolve this witnessed contact band; consider the active articulation.')
            baseline = distance - gradient@correction[frame]
            collision_cuts.append((frame,gradient,minimum-baseline))
            if np.isfinite(maximum):
                collision_cuts.append((frame,-gradient,baseline-maximum))
            violations += 1
        return violations

    if repair_clearance:
        add_clearance_cuts(qpos, np.zeros_like(palm), base['failed_frame_witnesses'])

    for attempt in range(16):
        solution = solve()
        if not solution.success:
            raise ValueError('No feasible bounded wrist change. Recheck the region or other acting joints.')
        correction = np.zeros_like(palm)
        correction[indices] = solution.x[:size].reshape(-1,3)
        measured = acceleration(palm+correction)
        speed = np.linalg.norm(measured,axis=1)
        remaining = [i for i in np.flatnonzero(speed>solution.x[-1]+.15) if i in directions]
        for frame in remaining:
            directions[frame].append(measured[frame]/speed[frame])
        if remaining and attempt+1<16:
            continue
        candidate = qpos.copy()
        candidate[:,qcols] += np.einsum('nij,nj->ni',inverse_jacobian,correction)
        if contact_cuts(candidate, correction):
            continue
        clearance = full_clearance(model,candidate,times,[hand],bindings)
        current_failed = {row['frame'] for row in clearance['failed_frame_witnesses']}
        local_before = float(original_speed[affected_acceleration].max())
        local_after = float(speed[affected_acceleration].max())
        improves_motion = local_after < local_before - 1e-7
        repairs_window = repair_clearance and current_failed < base_failed
        if current_failed <= base_failed and (improves_motion or repairs_window):
            break
        previous = len(collision_cuts)
        add_clearance_cuts(candidate, correction, clearance['failed_frame_witnesses'])
        if len(collision_cuts)==previous:
            raise ValueError('The bounded wrist-only proposal did not improve motion at acceptable clearance')
    else:
        raise ValueError('No useful bounded wrist proposal after checking exact clearance')

    offset = candidate[:,qcols] - qpos[:,qcols]
    qvel = ref['qvel'].copy()
    qvel[1:,vcols] += np.diff(offset,axis=0) / steps[:,None]
    with np.load(prepared/'INITIALIZATION.npz',allow_pickle=False) as state:
        initial = restore_integration_state(model,state['episode_initial_state'])
    commands = command_targets(model,candidate,initial.ctrl)
    if 'position_command_targets' in ref:
        commands = ref['position_command_targets'].copy()
        commands[:,actuators] += offset
        edited = np.abs(offset)>0
        for column,actuator in enumerate(actuators):
            if model.actuator_ctrllimited[actuator]:
                commands[edited[:,column],actuator] = np.clip(
                    commands[edited[:,column],actuator],*model.actuator_ctrlrange[actuator])
    ref.update(qpos=candidate,qvel=qvel,position_command_targets=commands)
    parent = output/'prepared'
    shutil.copytree(prepared,parent,copy_function=copy_frozen_model_artifact)
    atomic_npz(np.savez_compressed, parent/'reference.npz',**ref)
    protocol = json.loads((parent/'protocol.json').read_text())
    protocol['reference_sha256'] = digest(parent/'reference.npz')
    dump(parent/'protocol.json',protocol)
    receipt = output/'NATIVE_WRIST_CONTINUITY.json'
    dump(receipt,dict(source_native_prepared=str(prepared),hand=hand,evidence=evidence,intervals_s=intervals,
        input_sha256={str(prepared/n):digest(prepared/n) for n in ('reference.npz','model.mjb','INITIALIZATION.npz','BINDINGS.json')},
        maximum_reference_translation_m=float(np.linalg.norm(correction,axis=1).max()),
        original_palm_acceleration_mps2=float(original_speed.max()),
        candidate_palm_acceleration_mps2=float(np.linalg.norm(measured,axis=1).max()),
        edited_window_palm_acceleration_mps2=dict(before=local_before, after=local_after),
        edited_window_clearance_improved=repairs_window,
        original_invalid_clearance_frames=base['invalid_frame_count'],
        candidate_invalid_clearance_frames=clearance['invalid_frame_count'],
        contact_bands=list(contact_bands),support_clearance=list(support_clearance),
        exact_contact_samples=len(samples)-len(certified_gaps),
        certified_separation_samples=certified_gaps,
        physical_rollout=False,accepted=False))
    return parent,receipt
