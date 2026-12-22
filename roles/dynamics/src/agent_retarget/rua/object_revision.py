"""Object-frame planning evidence shared by ordinary and restored sessions."""
from functools import lru_cache
from pathlib import Path
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation

from agent_retarget.common import verified_digest
from agent_retarget.retarget.source_bundle import inspection_scene_context


@lru_cache(maxsize=8)
def _body_data(root, identities):
    import mujoco
    model = mujoco.MjModel.from_binary_path(str(root/'model.mjb'))
    bindings, scene = inspection_scene_context(root)
    objects = {}
    gravity = model.opt.gravity
    for row in bindings:
        if 'body_id' not in row:
            continue
        b = int(row['body_id'])
        geoms = range(int(model.body_geomadr[b]), int(model.body_geomadr[b]+model.body_geomnum[b]))
        friction = {tuple(model.geom_friction[g]) for g in geoms
                    if model.geom_contype[g] or model.geom_conaffinity[g]}
        objects[str(row['object_id'])] = dict(body=model.body(b).name,
            component_mass_kg=float(model.body_mass[b]), com_body_m=model.body_ipos[b].tolist(),
            principal_inertia_kg_m2=model.body_inertia[b].tolist(), inertial_frame_quat_wxyz=model.body_iquat[b].tolist(),
            weight_world_N=(model.body_mass[b]*gravity).tolist(),
            component_geom_friction=[list(x) for x in sorted(friction)],
            source='compiled root body; inspect_operation_load resolves composite mass, joint limits and contact pairs')
    return objects, list(map(str,scene['tracked_reference_objects']))


@lru_cache(maxsize=4)
def _trajectory(path, reference_version):
    with np.load(path,allow_pickle=False) as data:
        ids = list(map(str, data['object_ids'])) if 'object_ids' in data else None
        if 'object_poses' in data:
            return data['time_s'], data['object_poses'], ids
        if 'object_transforms_world' in data:
            transforms = data['object_transforms_world']
            if transforms.ndim != 4 or transforms.shape[-2:] != (4, 4):
                raise ValueError('Invalid world object transform axes')
            rotations = transforms[:, :, :3, :3]
            if (not np.isfinite(transforms).all()
                    or not np.allclose(transforms[:, :, 3], [0, 0, 0, 1], atol=1e-6)
                    or not np.allclose(rotations.swapaxes(-1, -2) @ rotations, np.eye(3), atol=1e-4)
                    or not np.allclose(np.linalg.det(rotations), 1, atol=1e-4)):
                raise ValueError('Source object transformations must be finite and rigid')
            quats = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_quat()
            poses = np.concatenate((transforms[:, :, :3, 3], quats[:, [3, 0, 1, 2]].reshape(rotations.shape[:2] + (4,))), axis=-1)
            return data['time_s'], poses, ids
    return None


def node_context(prepared, window=None):
    if prepared is None:
        return dict(status='awaiting_compiled_scene')
    root=Path(prepared)
    if not all((root/f).is_file() for f in ('model.mjb','BINDINGS.json')):
        return dict(status='awaiting_compiled_scene')
    files=tuple((name,verified_digest(root/name)) for name in
                ('model.mjb','BINDINGS.json','RECONSTRUCTED_BACKGROUND.json','protocol.json') if (root/name).is_file())
    objects, tracked=_body_data(root,files)
    result=dict(model_sha256=dict(files)['model.mjb'],objects=objects,
        sources={'grasp_topology':'original RGB and source nodes','physical_properties':'compiled component',
                 'actual_support':'measured target contact wrench in actual control or independent replay'},
        inspect=['inspect_operation_environment','inspect_operation_load','inspect_object_operation_response'])
    if window is None:
        return result
    sequence = None
    kind=json.loads((root/'protocol.json').read_bytes()).get('input_condition') if (root/'protocol.json').is_file() else None
    provided_object_reference = kind in ('provided_human_reference', 'object_GT_with_estimated_hands')
    sources = ('reference.npz', 'CANONICAL_SOURCE.npz') if provided_object_reference else ('reference.npz',)
    for name in sources:
        path = root / name
        if path.is_file():
            version = verified_digest(path)
            sequence = _trajectory(path, version)
            if sequence is not None:
                break
    if sequence is None:
        result['reference_basis'] = 'no measured or estimated source pose channel; use RGB and visibility'
        return result
    clock,poses,ids=sequence
    if (clock.ndim != 1 or not len(clock) or not np.isfinite(clock).all()
            or np.any(np.diff(clock) <= 0)):
        raise ValueError('Invalid original object trajectory clock')
    if ids is not None and ids != tracked:
        raise ValueError('Canonical target identity differs from compiled bindings')
    if poses.shape != (len(clock),len(tracked),7):
        raise ValueError('Canonical pose shape differs from the registered clock and tracked bodies')
    result.update(reference_file=name,reference_version=version,reference_basis='provided trajectory' if provided_object_reference else 'estimated trajectory',
                  coordinate_frame='world, m and wxyz; component origin and COM are distinct',selected_samples=[])
    if not provided_object_reference:
        result['uncertainty'] = 'Estimated generation reference; inspect original source observations and per-node confidence. Numerical uncertainty is unknown unless supplied.'
    for t in sorted(set(map(float,window))):
        i=int(np.argmin(abs(clock-t)))
        positions={}
        for k,oid in enumerate(tracked):
            pose=poses[i,k]
            rotation=Rotation.from_quat(pose[[4,5,6,3]])
            positions[oid]=dict(origin_m=pose[:3].tolist(),quat_wxyz=pose[3:].tolist(),
                com_m=(pose[:3]+rotation.apply(objects[oid]['com_body_m'])).tolist())
        relative={}
        if len(positions)<=8:
            for oid,obj in positions.items():
                relative[oid]={}
                for rid,reference in positions.items():
                    if rid==oid:
                        continue
                    rr=Rotation.from_quat(np.array(reference['quat_wxyz'])[[1,2,3,0]]).inv()
                    rot=rr*Rotation.from_quat(np.array(obj['quat_wxyz'])[[1,2,3,0]])
                    relative[oid][rid]=dict(origin_in_receiver_m=rr.apply(np.subtract(obj['origin_m'],reference['origin_m'])).tolist(),
                        com_in_receiver_m=rr.apply(np.subtract(obj['com_m'],reference['origin_m'])).tolist(),
                        orientation_in_receiver_wxyz=rot.as_quat()[[3,0,1,2]].tolist())
        result['selected_samples'].append(dict(requested_time_s=t,sample_time_s=float(clock[i]),objects=positions,relative=relative))
    return result


MEASURES=('point_projection_m','radial_distance_m','axis_alignment_cos','hand_force_N','environment_force_N','hand_torque_Nm','partner_force_N','partner_torque_Nm','joint_position')
REDUCTIONS=('minimum','maximum','first','last','mean')


def validate_checks(checks, phase, windows, following=None):
    if not isinstance(checks,list) or not checks:
        raise ValueError('Supply local_checks for the failed object effect and its dependent action, with source/model-backed numeric bounds.')
    phases=set()
    for row in checks:
        if not isinstance(row,dict):
            raise ValueError('Each local check must be a structured measurement with its phase, object quantity, window and bound.')
        pid=row.get('phase_id')
        if pid not in (phase,following) or pid not in windows:
            raise ValueError('local_checks.phase_id must identify the current or following source phase.')
        phases.add(pid)
        if row.get('measure') in ('partner_force_N','partner_torque_Nm') and row.get('reference_object_id','world')=='world':
            raise ValueError('Choose the compiled contact partner for the measured load.')
        if row.get('measure')=='joint_position' and not row.get('functional_joint'):
            raise ValueError('Specify the compiled functional_joint for its measured travel in rad or m.')
        interval=row['window_s']
        if (len(interval)!=2 or not all(type(x) in (float,int) and math.isfinite(x) for x in interval) or
                not windows[pid][0]<=interval[0]<=interval[1]<=windows[pid][1]):
            raise ValueError('local_checks.window_s must lie on its own source phase.')
        if row['measure'] not in MEASURES or row['reduce'] not in REDUCTIONS:
            raise ValueError('Choose a published object-local measurement and reduction.')
        if not str(row.get('basis','')).strip() or not any(k in row for k in ('min','max')):
            raise ValueError('Provide a source/model-based bound and its basis.')
        for key in ('min','max'):
            if key in row and (type(row[key]) not in (float,int) or not math.isfinite(row[key])):
                raise ValueError('Specify a finite object measurement bound.')
        if row.get('min',-math.inf)>row.get('max',math.inf):
            raise ValueError('The lower local response bound exceeds the upper bound.')
        for key in ('axis','object_point_m','reference_point_m','object_axis'):
            if key not in row and key!='axis':
                continue
            v=np.asarray(row.get(key),dtype=float)
            if v.shape!=(3,) or not np.isfinite(v).all() or (key in ('axis','object_axis') and not np.isclose(np.linalg.norm(v),1.,atol=1e-5)):
                raise ValueError('Give finite XYZ local points in metres and unit axes: '+key)
        if row['measure']=='axis_alignment_cos' and 'object_axis' not in row:
            raise ValueError('An alignment check requires object_axis in target-body coordinates.')
    if not any(row['measure'] in ('point_projection_m','radial_distance_m','axis_alignment_cos','joint_position') and row['phase_id']==phase for row in checks):
        raise ValueError('Give an observed motion, pose or joint result on the target phase as well as any force predictions.')
    if phase not in phases or (following and following not in phases):
        raise ValueError('Include a local check on the failed phase and its successor '+str(following))


def _source_check_requirements(node):
    claims = {item['id']: item for item in node['phase'].get('acceptance_checks', [])}
    goals = {key for key, item in claims.items()
             if item['domain'] == 'object_goal' and item['expected'].get('authority') != 'unknown'}
    containment = {rel['subject'] for rel in node.get('scene_relations', [])
                   if rel.get('kind') == 'containment'
                   and rel.get('requirement', {}).get('authority') in ('observed', 'inferred')}
    return claims, goals, containment


def planning_contract(operation, timeline, phase_id):
    """Report the checks the existing local-plan validators consume, before an edit."""
    current = operation.node(phase_id, ('dynamics',))
    following = next_dependency(current.get('object_goal'), timeline, phase_id)
    related = {phase_id: current}
    if following and following != phase_id:
        related[following] = operation.node(following, ('dynamics',))
    phases = []
    for pid, node in related.items():
        claims, goals, containment = _source_check_requirements(node)
        checks = []
        for key in sorted(goals):
            claim = claims[key]
            item = dict(source_check_id=key, object_id=claim['entity_id'],
                        expected=claim['expected'].get('statement'))
            if claim['entity_id'] in containment:
                receivers = sorted({rel['reference'] for rel in node.get('scene_relations', [])
                                    if rel['kind'] == 'containment' and rel['subject'] == claim['entity_id']
                                    and rel.get('requirement', {}).get('authority') in ('observed', 'inferred')})
                item['receiver_ids'] = receivers
                item['measurements'] = ['point_projection_m', 'radial_distance_m']
                item['same_functional_point_and_instant'] = True
                item['frame'] = 'named receiver'
            checks.append(item)
        phases.append(dict(phase_id=pid, time_s=list(timeline[pid]['time_s']), object_goals=checks,
                           allowed_source_check_ids=sorted(claims)))
    return dict(
        preflight_phase_id=phase_id, dependent_phase_id=following, local_checks=phases,
        decision_window_s=list(timeline[phase_id]['time_s']),
        motion_measures=['point_projection_m', 'radial_distance_m', 'axis_alignment_cos', 'joint_position'],
        load_measurements=list(k for k in MEASURES if k.endswith(('_N', '_Nm'))),
        follow_up=('For a local hypothesis, start with the first failed effect and its dependency. '
                   'Give the measured pose or travel and, where it explains the failure, the measured load. '
                   'Choose bounds and local points from the compiled scene and source evidence. '
                   'Other phases can be added before complete independent replay.'),
    )


def validate_source_checks(checks, nodes):
    """Tie each material claim to its own source phase before the real-control probe."""
    for pid, node in nodes.items():
        rows = [row for row in checks if row['phase_id'] == pid]
        claims, goals, containment = _source_check_requirements(node)
        cited = {row.get('source_check_id') for row in rows} - {None}
        if cited - claims.keys():
            raise ValueError(f'{pid}: cite IDs from this node: {sorted(claims)}')
        pose_claims = {row.get('source_check_id') for row in rows if row['measure'] in
                       ('point_projection_m','radial_distance_m','axis_alignment_cos','joint_position')}
        if goals and not goals.intersection(pose_claims):
            raise ValueError(f'{pid}: bind a local measurement to the reviewed object goal using source_check_id: {sorted(goals)}')
        # A reviewed containment relation is already structured in the source card.
        # Use its subject and phase, never an object-name or action-name heuristic.
        active = {key for key in cited & goals if claims[key]['entity_id'] in containment}
        for key in active:
            linked = [row for row in rows if row.get('source_check_id') == key]
            if not any(aperture_pair(depth, linked) for depth in linked):
                raise ValueError(f'{pid}/{key}: source containment requires signed depth and lateral clearance at the same functional point and instant in the receiver frame')
        for row in rows:
            assertion = row.get('assertion', 'observation')
            if assertion not in ('observation', 'inside_opening', 'sustained_support'):
                raise ValueError('Unknown local object assertion')
            if assertion == 'observation':
                continue
            if claims and row.get('source_check_id') not in claims:
                raise ValueError(f'{pid}: identify the source check for {assertion}')
            if row.get('reference_object_id', 'world') == 'world':
                raise ValueError(f'{pid}: identify the compiled receiver for {assertion}')
            if assertion == 'sustained_support':
                if (row['measure'] != 'partner_force_N' or row['reduce'] != 'minimum'
                        or row.get('min', 0) <= 0 or row['window_s'][0] >= row['window_s'][1]):
                    raise ValueError('Measure minimum positive load from the named support across the release window')
                continue
            if (row['measure'] != 'point_projection_m' or 'object_point_m' not in row
                    or 'reference_point_m' not in row or row['reduce'] not in ('first','last')):
                raise ValueError('For inside_opening, measure the functional point depth at an endpoint in the receiver frame')
            # The radial constraint is conservative for a noncircular opening: use an
            # inscribed clear radius derived from the compiled rim at the chosen point.
            if not aperture_pair(row, rows, inside=True):
                raise ValueError('inside_opening needs bounded lateral clearance at the same point, rim and instant; cite the usable aperture in basis')


def aperture_pair(depth, rows, inside=False):
    if (depth['measure'] != 'point_projection_m' or depth.get('reference_object_id','world') == 'world'
            or 'reference_point_m' not in depth or 'object_point_m' not in depth
            or depth['reduce'] not in ('first','last')):
        return False
    fields = ('phase_id','source_check_id','reference_object_id','reference_point_m',
              'object_point_m','window_s','reduce')
    peers = [side for side in rows if all(side.get(k) == depth.get(k) for k in fields)]
    if any(side['measure'] == 'radial_distance_m'
           and (not inside or side.get('max',0) > 0)
           and abs(np.dot(side['axis'],depth['axis'])) > 1-1e-8 for side in peers):
        return True
    # A rectangular or polygonal aperture can use lateral intervals instead of a circle.
    tangents = [side['axis'] for side in peers if side['measure'] == 'point_projection_m'
                and 'min' in side and 'max' in side
                and abs(np.dot(side['axis'], depth['axis'])) < 1e-8]
    return len(tangents) >= 2 and np.linalg.matrix_rank(np.array(tangents), tol=1e-6) >= 2


def evaluate_checks(checks, observations):
    """Project functional points and wrenches onto an explicitly named partner frame."""
    out=[]
    for check in checks:
        values=[]
        times=[]
        for row in observations:
            if not check['window_s'][0] <= row['time_s'] <= check['window_s'][1]:
                continue
            q=np.array(row['quaternion_wxyz'])
            rot=Rotation.from_quat(q[[1,2,3,0]])
            frame=check.get('reference_object_id','world')
            ref=row['partner_frames'][frame] if frame!='world' else ([0,0,0],[1,0,0,0])
            rr=Rotation.from_quat(np.asarray(ref[1])[[1,2,3,0]])
            axis=rr.apply(check['axis'])
            point=np.asarray(row['position_m'])+rot.apply(check.get('object_point_m',[0,0,0]))
            origin=np.asarray(ref[0])+rr.apply(check.get('reference_point_m',[0,0,0]))
            offset=point-origin
            measure=check['measure']
            if measure=='joint_position':
                v=row['functional_joints'][check['functional_joint']]
            elif measure=='point_projection_m':
                v=offset@axis
            elif measure=='radial_distance_m':
                v=np.linalg.norm(offset-(offset@axis)*axis)
            elif measure=='axis_alignment_cos':
                v=rot.apply(check['object_axis'])@axis
            else:
                groups=row['wrenches_world_com']
                hand=sum((np.asarray(w) for g,w in groups.items() if g.startswith(('right_','left_'))),np.zeros(6))
                environment=sum((np.asarray(w) for g,w in groups.items() if not g.startswith(('right_','left_'))),np.zeros(6))
                wrench=(np.asarray(row['partner_wrenches_world_com'][frame]) if measure.startswith('partner_')
                        else environment if measure=='environment_force_N' else hand)
                if measure.endswith('_Nm'):
                    v=(wrench[3:]+np.cross(np.asarray(row['wrench_origin_world_m'])-origin,wrench[:3]))@axis
                else:
                    v=wrench[:3]@axis
            values.append(float(v))
            times.append(row['time_s'])
        if not values:
            raise ValueError('No control endpoint in '+str(check['window_s'])+'; use the bracketing source samples.')
        result={'first':values[0],'last':values[-1],'minimum':min(values),'maximum':max(values),'mean':float(np.mean(values))}[check['reduce']]
        reducer=check['reduce']
        index={'first':0,'last':-1,'minimum':int(np.argmin(values)),'maximum':int(np.argmax(values))}.get(reducer)
        out.append(dict(check=check,samples=len(values),value=result,
            measured_window_s=[times[0],times[-1]], extremum_or_endpoint_s=times[index] if index is not None else None,
            supported=(math.isfinite(result) and check.get('min',-math.inf)<=result<=check.get('max',math.inf)
                       and (check.get('assertion') != 'sustained_support' or len(values) >= 2))))
    return out



def analysis_object(spec):
    """The component whose force or response explains the proposed control."""
    decision = spec.get('object_response_decision') or {}
    return decision.get('analysis_object_id', spec['object_id'])


def validate_analysis_object(object_id, source_node, compiled_ids):
    reviewed = {target['entity_id'] for target in source_node['object_goal']['targets']}
    if object_id not in compiled_ids or object_id not in reviewed:
        raise ValueError('Choose analysis_object_id from the reviewed source objects present in this compiled phase.')


def check_plan(spec, edits, known, paid_findings, *, parent_replayed=False, initial_control=False):
    """Bind an actual changed control to the physical evidence of its affected node."""
    phase=spec['phase_id']
    if not edits and not initial_control:
        return []
    decision=spec.get('object_response_decision') or {}
    if not decision:
        return [f'{phase}: identify failure_window_s, diagnosis, control_hypothesis, expected_object_response, verification_window_s and local_checks in object_response_decision.']
    start,end=decision['failure_window_s']
    matched=[]
    for evidence in known:
        times=evidence.get('interval_s') or [evidence.get('source_time_s')]*2
        physical=(evidence.get('report_kind')=='object_operation_response' or
                  evidence.get('evidence_kind') in ('target_load_hypothesis','actual_independent_replay'))
        if physical and evidence.get('object_id')==analysis_object(spec) and all(t is not None for t in times) and times[0]<=end and start<=times[1]:
            matched.append(evidence)
    problems=[]
    if not matched and not paid_findings:
        problems.append(f'{phase}: inspect_operation_load for the target on the parent failure window, inspect_object_operation_response on the bound replay, or reference the signed job via plan.phases[].workbench_evidence[].physical_measurement.path for this object/window (object_id, window_s, numeric value, unit).')
    demand = any(item.get('evidence_kind') == 'target_load_hypothesis' for item in matched)
    demand |= any(item['measured_object'].get('quantity') == 'required_hand_wrench_component'
                  and item['measured_object']['unit'] in ('N','N*m','N·m') for item in paid_findings)
    scenarios = {scenario['label'] for item in matched if item.get('evidence_kind') == 'target_load_hypothesis'
                 for scenario in item.get('scenarios', [])}
    selection = decision.get('load_scenario')
    if (selection is not None or len(scenarios) > 1) and selection not in scenarios:
        problems.append(f'{phase}: select load_scenario from the cited support assumptions {sorted(scenarios)}; use its required_hand_wrench_world in the control hypothesis.')
    if not demand:
        problems.append(f'{phase}: cite inspect_operation_load for the target and failure window, or a signed required_hand_wrench_component (N or N*m) from the workbench. Explain how the contact and driver supply the required component after support.')
    actual = any(item.get('evidence_kind') == 'actual_independent_replay' for item in matched)
    actual |= any(item.get('basis') == 'parent_replay' for item in paid_findings)
    if parent_replayed and not actual:
        problems.append(f'{phase}: the parent has a replay. Cite a measured target response on the failure window from that replay before choosing new control.')
    return problems


def measured_finding(finding, spec):
    """Read a selected scalar from a small signed workbench output, without rerunning its program."""
    ref=finding.get('physical_measurement')
    if not ref:
        return None
    # workbench_finding seals REQUEST, RESULT, the verified artifact, then
    # optionally EXECUTION. The execution receipt is provenance, not the measurement.
    import hashlib
    seals=finding['seals']
    if len(seals)!=(4 if finding['basis']=='parent_replay' else 3):
        raise ValueError('Expected the workbench measurement seal for this evidence basis.')
    artifact=seals[2]
    path=Path(artifact['path'])
    if path.stat().st_size>4*1024*1024:
        raise ValueError('Publish a small numerical summary from the workbench and cite its result.')
    payload=path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=artifact['sha256']:
        raise ValueError('The workbench measurement differs from the sealed artifact.')
    row=json.loads(payload)
    for i,key in enumerate(ref['path']):
        try:
            row=row[key]
        except (KeyError,IndexError,TypeError) as error:
            raise ValueError(f'physical_measurement.path[{i}]={key!r} does not select a field in the declared job artifact.') from error
    if not isinstance(row,dict) or row.get('object_id')!=analysis_object(spec) or not isinstance(row.get('unit'),str) or not row['unit']:
        raise ValueError('Physical workbench entry needs the matching object_id, unit, numeric value and source window_s.')
    value=row.get('value')
    times=row.get('window_s',[])
    fail=spec['object_response_decision']['failure_window_s']
    if type(value) not in (int,float) or not math.isfinite(value) or not isinstance(times,list) or len(times)!=2 or not all(type(t) in (int,float) and math.isfinite(t) for t in times) or times[0]>times[1] or times[0]>fail[1] or times[1]<fail[0]:
        raise ValueError('Workbench result must contain a finite measured value from the stated object failure window.')
    return row


def affects_motion(edit, interval):
    """Ignore carried-through zero commands, including an exact exported prefix."""
    knots=np.asarray(edit['delta_waypoints'],dtype=float)
    lo,hi=interval
    if len(knots)<2 or knots[-1,0]<lo or knots[0,0]>hi:
        return False
    if 'sampled_command_targets' in edit:
        active=(knots[:,0]>=lo)&(knots[:,0]<=hi)
        return bool(np.any(knots[active,1]!=0))
    spans=(knots[:-1,0]<hi)&(knots[1:,0]>lo)
    return bool(np.any(spans & ((knots[:-1,1]!=0)|(knots[1:,1]!=0))))


def next_dependency(source_goal, timeline, pid):
    bound=(source_goal or {}).get('next_dependency') or {}
    if bound.get('phase_id') in timeline:
        return bound['phase_id']
    ids=list(timeline)
    idx=ids.index(pid)
    return ids[idx+1] if idx+1<len(ids) else None


@lru_cache(maxsize=3)
def _original_motion(path,checksum):
    from agent_retarget.scene_init.source import source_times,world_from_source
    if verified_digest(path)!=checksum:
        raise ValueError('Sealed source object trajectory changed')
    with np.load(path,allow_pickle=False) as archive:
        fields={key:archive[key] for key in ('source_time_s','world_from_source','object_ids','object_transforms')}
    clock=source_times(fields)
    return clock,list(map(str,fields['object_ids'])),world_from_source(fields) @ fields['object_transforms']


def source_object_samples(descriptor,frames,indices):
    """Only the already-authorized released trajectory, keyed to the actual RGB clock."""
    path=descriptor['motion']
    checksum=descriptor['input_sha256'][path]
    if verified_digest(path)!=checksum:
        raise ValueError('Source motion changed since approved preparation')
    clock,ids,world=_original_motion(path,checksum)
    result=dict(motion_sha256=checksum,compiled=node_context(descriptor.get('scene')),samples=[],
                authority='GT object transforms in metres, paired to RGB time. Compiled COM and material are simulation properties; human forces are unknown.')
    for index in sorted(set(indices)):
        time=frames[index]['time_s']
        if time<clock[0]-1e-7 or time>clock[-1]+1e-7:
            raise ValueError(f'Source RGB frame {index} falls outside its object clock')
        insertion=int(np.searchsorted(clock,time))
        idx=min({max(0,insertion-1),min(len(clock)-1,insertion)},key=lambda k:abs(float(clock[k])-time))
        result['samples'].append(dict(rgb_frame=index,rgb_time_s=time,gt_row=idx,gt_time_s=float(clock[idx]),
            exact_clock_match=bool(abs(time-clock[idx])<1e-7),objects={
                oid:dict(origin_world_m=world[idx,k,:3,3].tolist(),orientation_world_wxyz=Rotation.from_matrix(world[idx,k,:3,:3]).as_quat()[[3,0,1,2]].tolist())
                for k,oid in enumerate(ids)}))
    return result
