"""Evaluate independent control replay; never import planner reward decisions."""
import numpy as np
from agent_retarget.evaluation import rotation_error_deg, quaternion_matrix


def evaluate(model, execution, reference_qpos, bindings, replay, stages, duration_s, thresholds, *, observations=None, functional_thresholds=None, point_sets=None, score_clock=None, reference_object_poses=None, interaction_contract=None, object_geometry=None):
    count = len(execution['qpos'])
    complete = bool(count and execution['time_s'][-1] >= duration_s - model.opt.timestep - 1e-9)
    physical = bool(complete and replay['verified'] and
        replay['maximum_penetration_m'] <= thresholds['maximum_penetration_m'] and
        replay['maximum_joint_limit_violation'] <= thresholds['maximum_joint_limit_violation'])
    if not count:return dict(full_source_coverage=False,physical_valid=False,functional_success=False,
        failure='empty_execution',object_tracking={},stages=[],independent_control_replay=replay,
        source_duration_s=duration_s,observed_control_steps=0)
    actual = execution['qpos']; reference = reference_qpos[:count]
    from agent_retarget.scene_init.bindings import component_poses
    actual_poses=component_poses(model,actual,bindings)
    reference_poses=component_poses(model,reference,bindings) if reference_object_poses is None else np.asarray(reference_object_poses)[:count]
    objects = {}
    for i,obj in enumerate(bindings):
        oid=obj['object_id'];a=actual_poses[:,i];r=reference_poses[:,i]
        position = np.linalg.norm(a[:,:3]-r[:,:3], axis=1)
        rotation = rotation_error_deg(a[:,3:],r[:,3:])
        objects[oid] = dict(mean_position_m=float(position.mean()), p95_position_m=float(np.quantile(position,.95)),
            mean_rotation_deg=float(rotation.mean()), final_position_m=float(position[-1]), final_rotation_deg=float(rotation[-1]),
            position_error_m=position.tolist(), rotation_error_deg=rotation.tolist())
        if point_sets is not None:
            points=point_sets[len(objects)-1]
            actual_surface=np.einsum('tij,kj->tki',quaternion_matrix(a[:,3:]),points)+a[:,None,:3]
            reference_surface=np.einsum('tij,kj->tki',quaternion_matrix(r[:,3:]),points)+r[:,None,:3]
            add=np.linalg.norm(actual_surface-reference_surface,axis=-1).mean(axis=1)
            expected=len(reference_qpos)
            objects[oid].update(surface_add_mean_m=float(add.mean()),surface_add_m=add.tolist(),
                surface_add_auc_10cm=float(np.clip(1-add/.1,0,1).sum()/expected),
                all_frames_tracking_3cm_30deg=bool(complete and np.all(position<=thresholds['position_m']) and np.all(rotation<=thresholds['rotation_deg'])),
                geometry_metric='Fixed area-weighted original-mesh points, seed 0; no symmetry alignment; missing tail earns zero AUC')
            if score_clock is not None:
                widths=np.diff(np.r_[0.,np.asarray(score_clock)])
                if len(widths)!=len(reference_qpos) or np.any(widths<=0):raise ValueError('Invalid source-time evaluation clock')
                objects[oid].update(surface_add_auc_10cm=float(np.dot(np.clip(1-add/.1,0,1),widths[:count])/np.sum(widths)),
                    source_time_weighted_mean_position_m=float(np.average(position,weights=widths[:count])),
                    source_time_weighted_mean_rotation_deg=float(np.average(rotation,weights=widths[:count])),
                    geometry_metric='Fixed area-weighted mesh points; source-time weighted AUC, missing source tail earns zero; no symmetry alignment')
    # Never certify a hold from a root-only archive that omitted the actual load path.
    contact_gaps = {}
    if functional_thresholds is not None and observations is not None:
        from ..contact_observation import normalized_contact_records
        observations = normalized_contact_records(model, bindings, observations)
        for oid in objects:
            statuses = {row.get(oid, {}).get('contact_coverage', 'missing_object') for row in observations}
            missing = statuses - {'compiled_rigid_component', 'legacy_single_body_reclassified'}
            if missing:
                contact_gaps[oid] = sorted(missing)
    all_observations = observations
    results = []
    contracts={s['segment_id']:s for s in (interaction_contract or {}).get('stages',[])}
    mapping={b['object_id']:b for b in bindings}
    for stage in stages:
        contract=contracts.get(stage['segment_id'])
        needed = set(stage['annotation'].get('obj_list') or [])
        for side in ('lh', 'rh'):
            needed.update(stage['annotation'].get('obj_list_'+side) or [])
        for role in (contract or {}).get('official_roles', {}).values():
            for group in role.get('contact_groups', []):
                needed.update(group)
        relation = (contract or {}).get('relation') or {}
        needed.update(relation.get('manipulated_objects', []))
        for pair in relation.get('candidates', []):
            if isinstance(pair, dict) and 'lid' in pair:
                needed.add(pair['lid'])
        gaps = {oid: contact_gaps[oid] for oid in needed if oid in contact_gaps}
        observations = None if gaps else all_observations
        from .relation_predicates import terminal_deadline,terminal_indices
        deadlines={oid:terminal_deadline(stages,stage['segment_id'],oid,stage['source_end_s'],duration_s) for oid in objects}
        def hold_group(side, oid):
            if contract is None:return [oid]
            return next((g for g in contract['official_roles'][side]['contact_groups'] if oid in g),[oid])
        primitive = stage['annotation']['primitive']
        lo, hi = stage['source_start_s'], stage['source_end_s']
        rows = np.flatnonzero((execution['time_s'] >= max(lo, hi - .2)) & (execution['time_s'] <= hi + model.opt.timestep))
        moved = stage['annotation'].get('obj_list') or []
        supported = primitive in ('rearrange','hold') and all(oid in objects for oid in moved) and bool(moved)
        detail = {}
        for oid in moved:
            object_rows=rows
            if oid not in objects: continue
            o = objects[oid]
            if primitive=='rearrange' and functional_thresholds is not None:
                object_rows=terminal_indices(execution['time_s'],lo,hi,functional_thresholds['settle_window_s'],deadline=deadlines[oid])
            if not len(object_rows):continue
            detail[oid] = dict(position_m=float(np.max(np.asarray(o['position_error_m'])[object_rows])),
                               rotation_deg=float(np.max(np.asarray(o['rotation_error_deg'])[object_rows])))
        # Local rigid relocation certificate; complete mechanical tasks have separate gates.
        passed = bool(physical and len(detail) == len(moved) and len(rows) and all(
            d['position_m'] <= thresholds['position_m'] and d['rotation_deg'] <= thresholds['rotation_deg']
            for d in detail.values())) if supported else None
        results.append(dict(segment_id=stage['segment_id'], primitive=primitive,
            supported_predicate=supported, local_rigid_relocation_success=passed, objects=detail,
            unavailable_load_evidence=gaps,
            failure=None if passed else ('unregistered_task_mechanism' if not supported else 'stage_endpoint_or_physical_gate')))
        certificate={}
        if supported and observations is not None and functional_thresholds is not None:
            from .predicates import rigid_relocation,sustained_hold
            mapping={b['object_id']:b for b in bindings}
            for oid in moved:
                roles={}
                for side,suffix in [('left','lh'),('right','rh')]:
                    if oid in (stage['annotation'].get('obj_list_'+suffix) or []):
                        roles[side]=stage.get('role_intervals_source_s',{}).get(side) or [lo,hi]
                if primitive=='hold':certificate[oid]=sustained_hold(model,execution,reference,mapping[oid],observations,functional_thresholds,role_intervals=roles,pose_thresholds=thresholds,reference_pose=reference_poses[:,bindings.index(mapping[oid])],contact_groups={side:hold_group(side,oid) for side in roles})
                else:certificate[oid]=rigid_relocation(model,execution,reference,mapping[oid],observations,lo,hi,functional_thresholds,role_intervals=roles,reference_pose=reference_poses[:,bindings.index(mapping[oid])],terminal_deadline_s=deadlines[oid],pose_thresholds=thresholds)
        results[-1].update(interaction_certificate=certificate,
            functional_success=bool(passed and all(c['passed'] for c in certificate.values())) if certificate else None)
        if not supported and contract is not None and observations is not None and functional_thresholds is not None and object_geometry is not None and point_sets is not None:
            from .relation_predicates import evaluate_relation
            relational=evaluate_relation(model,execution,actual_poses,reference_poses,bindings,stage,contract,
                observations,functional_thresholds,thresholds,object_geometry,point_sets,deadlines=deadlines)
            results[-1]['relation_certificate']=relational
            results[-1]['supported_predicate']=relational['registered']
            results[-1]['functional_success']=bool(physical and relational['passed']) if relational['registered'] else None
            results[-1]['failure']=None if results[-1]['functional_success'] else relational.get('reason','relation_certificate_or_physical_gate')
        # A hand holding a container during another hand's lid operation still
        # has a hold obligation. The main primitive must not hide that role.
        holds={}
        if observations is not None and functional_thresholds is not None:
            from .predicates import sustained_hold
            mapping={b['object_id']:b for b in bindings}
            for side,suffix in [('left','lh'),('right','rh')]:
                if stage['annotation'].get('primitive_'+suffix)!='hold':continue
                interval=stage.get('role_intervals_source_s',{}).get(side)
                for oid in stage['annotation'].get('obj_list_'+suffix) or []:
                    if oid not in mapping or interval is None:
                        holds[side+':'+oid]=dict(passed=False,reason='official_hold_identity_or_interval_missing')
                        continue
                    binding=mapping[oid]
                    holds[side+':'+oid]=sustained_hold(model,execution,reference,binding,observations,functional_thresholds,
                        role_intervals={side:interval},pose_thresholds=thresholds,
                        reference_pose=reference_poses[:,bindings.index(binding)],contact_groups={side:hold_group(side,oid)})
        results[-1]['official_role_hold_certificates']=holds
        if any(c['passed'] is False for c in holds.values()):results[-1]['functional_success']=False
        extra={}
        if primitive!='rearrange' and observations is not None and functional_thresholds is not None:
            from .predicates import rigid_relocation
            for side,suffix in [('left','lh'),('right','rh')]:
                if stage['annotation'].get('primitive_'+suffix)!='rearrange':continue
                interval=stage.get('role_intervals_source_s',{}).get(side)
                for oid in stage['annotation'].get('obj_list_'+suffix) or []:
                    if oid not in mapping or interval is None:
                        extra[side+':'+oid]=dict(passed=False,reason='official_relocation_identity_or_interval_missing');continue
                    binding=mapping[oid]
                    extra[side+':'+oid]=rigid_relocation(model,execution,reference,binding,observations,*interval,functional_thresholds,
                        role_intervals={side:interval},reference_pose=reference_poses[:,bindings.index(binding)],terminal_deadline_s=terminal_deadline(stages,stage['segment_id'],oid,interval[1],duration_s),pose_thresholds=thresholds)
        results[-1]['additional_role_relocation_certificates']=extra
        if any(c['passed'] is False for c in extra.values()):results[-1]['functional_success']=False
    end_preserved = bool(objects and all(o['final_position_m'] <= thresholds['position_m'] and
        o['final_rotation_deg'] <= thresholds['rotation_deg'] for o in objects.values()))
    registered = bool(results and all(s['supported_predicate'] for s in results))
    outcomes=[s['functional_success'] for s in results]
    functional=(bool(physical and end_preserved and all(outcomes)) if registered and all(x is not None for x in outcomes) else None)
    # A known physical failure remains a failure even when the mechanism is unknown.
    if not physical or not end_preserved or any(value is False for value in outcomes):functional=False
    return dict(full_source_coverage=complete, physical_valid=physical, functional_success=functional,
        local_full_source_relocation_success=bool(physical and end_preserved and all(s['local_rigid_relocation_success'] for s in results)) if all(s['primitive'] in ('hold','rearrange') for s in results) else None,
        final_scene_pose_preserved=end_preserved, object_tracking=objects, stages=results,
        independent_control_replay=replay, functional_predicate='Official assembly contact groups with per-component pose obligations; independent relocation, hold and source-defined relational certificates. Placement requires release, stability and support from the official receiving body. Containment also checks the original mesh envelope; removable contact assemblies distinguish demonstrated open/closed states. Untracked targets and native joint closure remain unregistered',
        functional_thresholds=functional_thresholds,
        thresholds=thresholds, source_duration_s=duration_s, observed_control_steps=count)
