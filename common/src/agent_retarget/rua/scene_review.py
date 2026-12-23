"""Scene measurements, evidence helpers and authenticated publication readers."""
from pathlib import Path
import json
import hashlib
import numpy as np

from agent_retarget.rgbd.visual_evidence import digest, write
from .program import Tool, ToolFeedbackError


def restore_image_namespace(rows, prefix, scope):
    restored={}
    for item in rows:
        record=dict(item['record']);path=Path(item['path'])
        if digest(path)!=record['image_sha256']:raise ValueError('Prepared review image changed')
        old=record['image_handle'];record.update(original_image_handle=old,image_handle=prefix+old,handle_scope=scope)
        if record['image_handle'] in restored:raise ValueError('Duplicate image identity within one origin scope')
        restored[record['image_handle']]=dict(record=record,path=path)
    return restored


def engineering_review_evidence(previous, observations):
    """Resolve the exact prior request's images and consumed queries, without rendering."""
    previous=Path(previous).resolve();session=previous/'session'
    state=json.loads((session/'SESSION.json').read_text())
    public=json.loads((session/f'round_{len(state["rounds"]):03d}/model/input.json').read_text())
    candidates={r['image_handle']:p for r,p in zip(observations.image_records(),
        observations.broker_images([r['image_handle'] for r in observations.image_records()]))}
    for name in ('INHERITED_REVIEW_INPUT.json','ENGINEERING_REVIEW_STATE.json'):
        path=previous/name
        if not path.is_file():continue
        packet=json.loads(path.read_text())
        if name=='INHERITED_REVIEW_INPUT.json':
            source=Path(packet['path'])
            if digest(source)!=packet['sha256']:raise ValueError('Original preloaded scene evidence changed')
            rows=restore_image_namespace(json.loads(source.read_text())['images'],'preloaded_','Original prepared input package').values()
        else:rows=packet['images']
        candidates.update({r['record']['image_handle']:Path(r['path']) for r in rows})
    # Completed deliveries retain citation authority. Validate their pixel paths for future
    # explicit recall, as well as the attachments in the interrupted request.
    from .image_delivery import verify_received_images
    from .session_continuation import round_folders
    previous_models = [folder/'model' for folder in round_folders(session, (row['round'] for row in state['rounds']))]
    pending=session/f'round_{len(state["rounds"]):03d}'/'model'
    images={}
    for model_dir in previous_models+[pending]:
        attached=model_dir/'ATTACHED_IMAGES.json'
        if not attached.is_file():
            continue
        packet=json.loads(attached.read_bytes())
        if packet['model_input_sha256']!=digest(model_dir/'input.json'):
            raise ValueError('Prior scene attachment refers to another request')
        sent=json.loads((model_dir/'input.json').read_bytes())['context']['attached_images']
        if [item['record'] for item in packet['images']]!=sent:
            raise ValueError('Original image catalogue differs from the dispatched input')
        if model_dir!=pending and verify_received_images(model_dir/'RECEIVED_IMAGES.json')!=sent:
            raise ValueError('Previous successful image delivery is inconsistent')
        for item in packet['images']:
            record=item['record'];path=Path(item['path'])
            if digest(path)!=record['image_sha256']:
                raise ValueError('Archived scene-review pixels changed')
            handle=record['image_handle']
            if handle in images and images[handle]['record']!=record:
                raise ValueError('A restored review handle names different observations')
            candidates[handle]=path
            images[handle]=dict(record=record,path=path)
    for record in public['context']['attached_images']:
        handle=record['image_handle'];path=Path(candidates.get(handle,previous/(handle+'.jpg')))
        if digest(path)!=record['image_sha256']:raise ValueError('Prior scene-review image identity changed')
        images[handle]=dict(record=record,path=path)
    # Successful source inspections include the host's preload. Failed scene
    # calls also consume a query before validation; geometry calls consume one
    # only after successful page validation. Keep these original semantics.
    queries=len(observations._events)
    for row in state['rounds']:
        for call in row['execution'].get('tool_calls',[]):
            ok=call.get('feedback',{}).get('ok') is True
            queries+=(call['name']=='inspect_scene' and not ok) or (call['name']=='inspect_geometry' and ok)
    return state,images,queries


def review_packet_images(rows, quality_order):
    """Restore original observations and compiled views belonging to the current work order."""
    images = {}
    previous_frames = set()
    for handle, item in rows.items():
        record = item['record']
        path = Path(item['path'])
        if handle != record['image_handle'] or digest(path) != record['image_sha256']:
            raise ValueError('Changed inherited scene-review image')
        if (quality_order and record.get('kind') == 'source_scene_comparison'
                and record.get('quality_order_sha256') != quality_order['sha256']):
            previous_frames.add(record['frame_index'])
            continue
        images[handle] = dict(record=record, path=path)
    return images, sorted(previous_frames)


def coverage_decision(value, seen, inventory, required_frames):
    """Validate witnessed coverage, not a model's ungrounded 'scene OK'."""
    if value['state'] != 'ready':
        return False, 'Inspect the source and both visual/collision scene views, then complete the inventory.'
    witnessed = {r['frame_index'] for r in seen if r.get('kind') == 'source_scene_comparison'}
    if not set(required_frames) <= witnessed:
        return False, 'Inspect the requested whole-timeline overview, including the source endpoints.'
    rows = value['entities']
    if not rows or len({r['entity'] for r in rows}) != len(rows):
        return False, 'Use a nonempty inventory with unique scene entity names.'
    citation_errors = []
    for label, finding in [(row['entity'], row) for row in rows] + [('initialization', value['initialization'])]:
        frames = set(finding['evidence_frames'])
        missing = sorted(frames - witnessed)
        if not frames or missing:
            citation_errors.append(f"{label}: missing comparison frames {missing}" if frames
                                   else f"{label}: no comparison cited")
    if citation_errors:
        return False, ('; '.join(citation_errors) + f'. Delivered source/compiled comparison frames: {sorted(witnessed)}. '
                       'Use delivered comparisons that show this finding in evidence_frames. '
                       'Cite supplementary original views separately in the explanation; request a new comparison if needed.')
    known = {r['body'] for r in inventory['bodies']}
    for row in rows:
        if not set(row['model_bodies']) <= known:
            return False, 'Bind represented entities to real model bodies, not invented identities.'
        if row['status'] == 'represented' and not row['model_bodies']:
            return False, 'A represented entity requires a real body binding.'
        if row['status'] == 'missing' and row['model_bodies']:
            return False, 'A missing entity has no model body; use incorrect for a wrong proxy.'
        if row['status'] != 'represented' and row['task_relevant'] and not row['required_change'].strip():
            return False, 'Specify the concrete geometry/registration evidence needed to repair the task-relevant gap.'
    return True, 'Review recorded. Only represented task-relevant geometry can be published; no dynamics certified.'



def geometry_findings(value):
    """Separate reconstruction findings from source/reference/init diagnostics."""
    geometry_domains = {'scene_geometry', 'mixed_or_unresolved'}
    return [row for row in value.get('entities', [])
        if row.get('assessment_domain', 'scene_geometry') in geometry_domains
        and row['task_relevant'] and row['status'] != 'represented']


def distinct_reconstruction_requests(findings):
    """Coalesce duplicate work while retaining source names, handles and frames."""
    unique = {}
    for finding in findings:
        key = (
            finding.get('assessment_domain'), finding.get('status'),
            tuple(sorted(finding.get('model_bodies', ()))),
            finding.get('explanation'), finding.get('required_change'),
            finding.get('card_entity'), tuple(finding.get('scene_quality_fields', ())),
        )
        first = unique.get(key)
        if first is None:
            unique[key] = dict(finding)
            continue
        first['evidence_frames'] = sorted(set(first.get('evidence_frames', ())) |
                                          set(finding.get('evidence_frames', ())))
        alias = {k: finding[k] for k in ('entity', 'review_entity_handle', 'geometry_function')
                 if k in finding}
        if alias and alias != {k: first[k] for k in alias if k in first}:
            aliases = first.setdefault('related_findings', [])
            if alias not in aliases:
                aliases.append(alias)
    return list(unique.values())


def gross_initialization_drift(initialization, clock, poses, object_ids):
    """Catch large settling failures while comparing with motion on the same source window."""
    from scipy.spatial.transform import Rotation

    settling=initialization.get('settling_s')
    observed=initialization.get('object_motion',{})
    if not isinstance(settling,(int,float)) or not np.isfinite(settling) or settling<=0:
        raise ValueError('Live scene review needs its measured initialization settling record')
    window=int(np.searchsorted(clock,clock[0]+settling,side='left'))
    poses=poses[:min(len(clock),window+1)]
    findings=[]
    for index,object_id in enumerate(map(str,object_ids)):
        record=observed.get(object_id,{}).get('settling')
        if record is None:
            raise ValueError('Initialization report omits tracked object '+object_id)
        actual_position=float(record['translation_m'])
        actual_angle=float(record['rotation_deg'])
        if not np.isfinite([actual_position,actual_angle]).all():
            raise ValueError('Initialization drift is nonfinite for '+object_id)
        xyz=poses[:,index,:3]
        rotations=Rotation.from_quat(poses[:,index,3:][:,[1,2,3,0]])
        source_position=float(np.linalg.norm(xyz-xyz[0],axis=1).max())
        source_angle=float(np.degrees((rotations[0].inv()*rotations).magnitude()).max())
        if actual_position-source_position>.04 or actual_angle-source_angle>25:
            findings.append(dict(object_id=object_id,settling_s=float(settling),
                actual_translation_m=actual_position,source_translation_m=source_position,
                actual_rotation_deg=actual_angle,source_rotation_deg=source_angle))
    return findings


def measure_initialization_hold(model, prepared, bindings, settling_s, *, maximum=True):
    """Measure the currently compiled scene from its actual reset and hold controls."""
    import mujoco
    from scipy.spatial.transform import Rotation
    from ..evaluation import checked_step
    from ..retarget.execution import restore_integration_state
    from ..scene_init.mechanisms import MechanismRuntime

    if not isinstance(settling_s,(int,float)) or not 0<settling_s<=2:
        raise ValueError('Expected a short declared scene settling interval for initialization review')
    with np.load(prepared/'INITIALIZATION.npz',allow_pickle=False) as archive:
        data=restore_integration_state(model,archive['episode_initial_state'])
    assets=prepared/'ASSETS.json'
    records=json.loads(assets.read_text()).values() if assets.exists() else ()
    runtime=MechanismRuntime(model,list(records))
    mujoco.mj_kinematics(model,data)
    indices=[int(row['body_id']) for row in bindings]
    xyz=data.xpos[indices].copy()
    rot=Rotation.from_matrix(data.xmat[indices].reshape(-1,3,3))
    distance=np.zeros(len(indices))
    angle=np.zeros(len(indices))
    def observe():
        mujoco.mj_kinematics(model,data)
        np.maximum(distance,np.linalg.norm(data.xpos[indices]-xyz,axis=1),out=distance)
        rotations=Rotation.from_matrix(data.xmat[indices].reshape(-1,3,3))
        np.maximum(angle,np.degrees((rot.inv()*rotations).magnitude()),out=angle)
    for _ in range(round(settling_s/model.opt.timestep)):
        runtime(data)
        checked_step(model,data)
        if maximum:
            observe()
    if not maximum:
        observe()
    return dict(settling_s=settling_s,object_motion={
        row['object_id']:dict(settling=dict(translation_m=float(d),rotation_deg=float(a)))
        for row,d,a in zip(bindings,distance,angle)})


def prelude_object_reset_scope(prepared, frozen):
    """Recognize object-only initialization only for the exact reviewed binary and state."""
    admission_path = str(prepared/'INPUT_ADMISSION.json')
    if admission_path not in frozen:
        return None
    admission = json.loads(Path(admission_path).read_bytes())
    if not (admission.get('target_hand_ik_executed') is False
            and admission.get('target_hand_proposal_owner') == 'kinematics'
            and admission.get('scene_model_scope') == 'objects_only'):
        return None
    model_sha = frozen.get(str(prepared/'model.mjb'))
    reset_sha = frozen.get(str(prepared/'INITIALIZATION.npz'))
    if not (model_sha and reset_sha and admission.get('physical_model_sha256') == model_sha
            and admission.get('initial_state_sha256') == reset_sha):
        raise ValueError('Object-only Prelude admission does not bind the reviewed binary and reset')
    return dict(admission_sha256=frozen[admission_path], model_sha256=model_sha,
                initial_state_sha256=reset_sha)


def verify_live_provided_scene(reference):
    """Require successful current-model scene coverage and initialization, even on reuse."""
    path=reference.get('scene_review')
    if reference.get('scene_coverage_passed') is not True or not path:
        raise ValueError('Live provided reference requires a passing scene and initialization review')
    signature=reference['input_sha256'].get(str(Path(path).resolve()))
    if signature!=digest(path):
        raise ValueError('Live scene review changed after publication')
    review=json.loads(Path(path).read_text())
    if review.get('passed') is not True or review.get('initialization_passed') is not True:
        raise ValueError('Review the actual compiled initialization and repair any source-scene failures')
    from .prelude_scene_owner import KIND, verify_decision
    if review.get('scene_acceptance_kind') == KIND:
        verify_decision(review,prepared=reference['prepared'],manifest=reference['manifest'],
                        source_card=reference.get('source_task_card'))
        return
    root=Path(reference['prepared'])
    recorded={digest_ for filename,digest_ in review['input_sha256'].items()
              if Path(filename).name in ('model.mjb','INITIALIZATION.npz')}
    if not {digest(root/name) for name in ('model.mjb','INITIALIZATION.npz')}<=recorded:
        raise ValueError('Live scene acceptance belongs to another model or reset')


def decision_row_feedback(row, decisions):
    if row['assessment_domain'] != 'scene_geometry':
        return None
    handle = row.get('review_entity_handle')
    for decision in decisions:
        if (decision['entity'] == row['entity'] and decision.get('review_entity_handle') == handle
                and decision['relations'] == row['functional_relations']):
            return None
    recorded = [(d['entity'], d['relations']) for d in decisions if d.get('review_entity_handle') == handle]
    return (f"Missing matching assess_scene_relevance decision for {row['entity']!r} with handle {handle!r} "
            f"and relations {row['functional_relations']}. Recorded names and relations for this handle: "
            f"{recorded}. Preserve the exact assessed name in the submitted row or assess a changed entity.")


def review_handle_feedback(prior_findings, entity_rows, decisions, witnessed_handles=()):
    """Identify which prior scene findings still need a bound independent verdict."""
    from collections import Counter
    counts=Counter(row.get('review_entity_handle') for row in entity_rows)
    decision_handles={row.get('review_entity_handle') for row in decisions} | set(witnessed_handles)
    missing=[handle for handle in prior_findings if not counts[handle]]
    repeated=[handle for handle in prior_findings if counts[handle]>1]
    unassessed=[handle for handle in prior_findings if counts[handle]==1 and handle not in decision_handles]
    if not (missing or repeated or unassessed):
        return None
    issues=[]
    for label,handles in (('Missing final row',missing),('Repeated final rows',repeated),('Missing independent decision',unassessed)):
        if handles:
            items=', '.join(f"{h} ({prior_findings[h]['entity']})" for h in handles)
            issues.append(f"{label}: {items}")
    return ('. '.join(issues)+'. Use the original review_entity_handle in both the '
            'assess_scene_relevance tool call and exactly one final entity row. '
            'A newly observed entity may use null; an existing prior finding may not.')


def protected_geometry_findings(protected,inventory,value):
    """Keep prior witnessed required roles bound to compiled and reviewed bodies."""
    bindings={b['object_id']:b.get('body_name') for b in inventory.get('physical_bindings',[])}
    known={b['body'] for b in inventory.get('bodies',[])}
    represented=[r for r in value.get('entities',[]) if r.get('assessment_domain')=='scene_geometry'
        and r.get('task_relevant') is True and r.get('status')=='represented']
    objects=(inventory.get('registered_background') or {}).get('objects',[]);gaps=[]
    for handle,old in protected.items():
        body_names=set(old.get('model_bodies',[])) & known
        for row in objects:
            if row.get('evidence',{}).get('scene_review_entity_handle')==handle:
                body=bindings.get(row.get('object_id'))
                if body in known:body_names.add(body)
        if body_names and any(body_names & set(r.get('model_bodies',[])) for r in represented):continue
        gaps.append(dict(entity=old['entity'],role=old['role'],task_relevant=True,assessment_domain='scene_geometry',
            status='uncertain',model_bodies=sorted(body_names),evidence_frames=old['evidence_frames'],
            geometry_function='Preserve the original source-witnessed functional scene role',
            explanation='The original review identified this required relation; the new compiled body and independent review did not establish its representation. The original conclusion remains unchanged.',
            required_change='Bind the original entity handle to actual geometry and independently inspect its role and initial relation; a contrary conclusion requires new evidence and an independent review.',
            prior_review_entity_handle=handle))
    return gaps


def numerical_geometry_findings(report):
    """Consume actual measurements; a semantic positive cannot replace them."""
    bound=float(report['profile']['maximum_surface_error_m']);findings=[]
    if not np.isfinite(bound) or bound<=0 or not report.get('objects'):raise ValueError('Missing frozen geometry profile or object measurements')
    from agent_retarget.scene_init.functional_collision import valid_audit_row
    if report.get('dexagent'):
        from agent_retarget.scene_init.dexagent_admission import scope_findings
        findings.extend(scope_findings(report))
    for uid,row in report['objects'].items():
        if row.get('admission') == 'dexagent_task_contact':
            check = report['dexagent']['objects'][uid]
            if row['complete'] != bool(check['ok'] and row.get('admission_basis')) or row['body'] != check['body'] or row['collision_components'] != check['collision_components']:
                raise ValueError('Source admission is inconsistent with the installed geometry')
            continue
        if report.get('source_task_card') and valid_audit_row(row):
            continue
        surface=row.get('surface',{});void=row.get('free_space',{});material=row.get('material') or {}
        # Visual vertex identity is a separate diagnostic. Physical evidence
        # is measured on the bound collision union in the same source frame.
        distances=[surface.get(k) for k in ('maximum_source_to_collision_distance_m','maximum_collision_to_source_distance_m')]
        collision_identity = surface.get('collision_identity')
        if collision_identity is None:
            collision_bound = (not void.get('collision_identity') and not material.get('collision_identity')
                and surface.get('collision_sha256')==void.get('collision_sha256')==material.get('collision_sha256'))
        else:
            evidence = Path(collision_identity['path'])
            collision_bound = (collision_identity==void.get('collision_identity')==material.get('collision_identity')
                               and evidence.is_file() and digest(evidence)==collision_identity['sha256'])
            if collision_bound:
                identity = json.loads(evidence.read_bytes())
                collision_bound = (identity['compiled_model_sha256']==report['model_sha256']
                                   and identity['object_id']==uid and identity['source_sha256']==surface.get('source_sha256')
                                   and bool(identity['collision_sha256']))
        valid=bool(collision_bound and all(v is not None and np.isfinite(v) and 0<=v<=bound for v in distances)
            and surface.get('geometry_error_bound_m')==bound and surface.get('source_sample_count',0)>0 and surface.get('collision_sample_count',0)>0
            and surface.get('measurement_protocol')=='union_boundary_material_and_profile_void_v3'
            and void.get('source_void_clearance_m')==bound and void.get('probe_count',0)>0
            and 0<=void.get('trusted_source_void_count',-1)<=void.get('probe_count',0) and void.get('trusted_void_occupied_count')==0
            and void.get('measurement_protocol')=='union_boundary_material_and_profile_void_v3'
            and bool(void.get('probe_source')) and Path(void['probe_source']).is_file() and digest(void['probe_source'])==void.get('probe_source_sha256')
            and material.get('measurement_protocol')==void.get('measurement_protocol')
            and material.get('passed') is True and material.get('material_classification_reliable') is True
            and material.get('geometry_error_bound_m')==bound and material.get('source_material_clearance_m')==bound
            and material.get('probe_count')==void.get('probe_count')
            and 0<=material.get('trusted_source_material_count',-1)<=material.get('probe_count',-1)
            and material.get('missing_trusted_material_count')==0
            and material.get('probe_source')==void.get('probe_source')
            and material.get('probe_source_sha256')==void.get('probe_source_sha256')
            and material.get('source_sha256')==surface.get('source_sha256')==void.get('source_sha256')
            and row.get('qualified_provider_verified') is True)
        if not valid:
            collision_witness = dict(
                object_id=uid, compiled_body=row['body'], model_sha256=report.get('model_sha256'),
                occupied_void_count=void.get('trusted_void_occupied_count'),
                occupied_void_examples=void.get('violation_details', {}).get('examples', [])[:4],
                missing_material_count=material.get('missing_trusted_material_count'),
                missing_material_examples=material.get('violation_details', {}).get('examples', [])[:4],
                visual_alignment_diagnostic=row.get('visual_alignment_diagnostic'),
                source_to_collision_m=distances[0], collision_to_source_m=distances[1],
                measurement_unavailable=row.get('missing') if not surface else None)
            findings.append(dict(entity='Source-faithful collision representation: '+uid,role='Tracked source geometry',
                assessment_domain='scene_geometry',task_relevant=True,status='incorrect' if row.get('actual_geometry_within_bound') is False else 'uncertain',
                model_bodies=[row['body']],evidence_frames=[],geometry_function='Preserve the source contact surfaces and declared free space used by the action.',
                explanation='The installed body has a collision witness or is missing a bound collision measurement.',
                required_change='Use the witness coordinates in this body frame and the task interfaces to localize the failed collider. Reuse verified unchanged assets and repair only the affected contact surface, opening, or installation.',
                collision_witness=collision_witness))
    return findings



def compact_evidence(value):
    """Summarize large component provenance maps, never numerical measurements."""
    if isinstance(value,list):return [compact_evidence(v) for v in value]
    if not isinstance(value,dict):return value
    result={}
    for key,item in value.items():
        if key in ('collision_sha256','files_sha256','input_sha256') and isinstance(item,dict) and not {'component_or_input_count','sealed_map_sha256'}<=set(item):
            result[key]=dict(component_or_input_count=len(item),sealed_map_sha256=hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest(),
                scope='Complete map retained in immutable host evidence; model receives identity/count, not thousands of component paths')
        elif key in ('collision_paths','collision_component_paths') and isinstance(item,list):
            result[key]=dict(component_count=len(item),sealed_paths_sha256=hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest())
        elif key=='compiled_collision_components' and isinstance(item,list):
            result[key]=dict(component_count=len(item),sealed_components_sha256=hashlib.sha256(
                json.dumps(item,sort_keys=True).encode()).hexdigest(),
                scope='Full compiled component bindings retained in the host geometry audit')
        else:result[key]=compact_evidence(item)
    return result


def audit_measurement_page(report, object_id, section, start, count):
    """Page physically bound component metadata without flooding model context."""
    if object_id not in report['objects']:
        raise ToolFeedbackError('Choose an object listed in the current numerical geometry measurements')
    row=report['objects'][object_id]
    if section=='installed_contact':
        if not report.get('dexagent'):
            raise ToolFeedbackError('This retained audit predates the installed-contact section')
        return dict(object_id=object_id,section=section,
                    measurements=compact_evidence(report['dexagent']['objects'][object_id]))
    if section=='compiled_collision_components':
        components=row.get(section,[])
        total=len(components)
        return dict(object_id=object_id,section=section,start=start,total=total,
                    next_start=start+count if start+count<total else None,
                    components=components[start:start+count])
    if section not in ('surface','free_space','material'):
        raise ToolFeedbackError('Unknown numerical geometry section')
    return dict(object_id=object_id,section=section,measurements=compact_evidence(row.get(section) or {}))


def model_geometry_roles(roles):
    value=dict(roles)
    for key in ('collision_geom_ids','independent_visual_geom_ids','collider_fallback_geom_ids'):
        items=value.get(key)
        if isinstance(items,list) and len(items)>32:
            value[key]=dict(geometry_count=len(items),sealed_ids_sha256=hashlib.sha256(json.dumps(items).encode()).hexdigest())
    return value


def review_inventory_context(inventory,limit=8):
    """Bound model context; retain complete geometry in the host inventory."""
    result=dict(inventory);bodies=[]
    for original in inventory['bodies']:
        body=dict(original);geoms=original['collision_geometries'];n=len(geoms)
        if original.get('geometry_details_truncated') and original.get('collision_geometry_count',0)>n:
            bodies.append(body);continue
        indices=sorted(set(np.linspace(0,n-1,min(n,limit)).astype(int).tolist())) if n else []
        body['collision_geometries']=[dict(geoms[i],geometry_index=i) for i in indices]
        body['collision_geometry_count']=n
        body['geometry_details_truncated']=len(indices)<n
        body['geometry_detail_tool']='inspect_geometry'
        body['geometry_detail_scope']='Representative context only; full actual geometry remains in host MODEL_INVENTORY and numerical surface/void audit'
        bodies.append(body)
    result['bodies']=bodies
    if 'geometry_view_roles' in result:result['geometry_view_roles']=model_geometry_roles(result['geometry_view_roles'])
    return compact_evidence(result)


def scene_evidence_context(source_inventory, inventory, observation_context):
    """Disambiguate original availability, delivered bodies and fitted estimates."""
    bindings={b['object_id']:b for b in inventory.get('physical_bindings',[])}
    compiled={b['body'] for b in inventory.get('bodies',[])}
    background=inventory.get('registered_background') or {}
    estimates=[]
    for row in background.get('objects',[]):
        binding=bindings.get(row.get('object_id'),{})
        body=binding.get('body_name')
        collision=row.get('collision_provider') or {}
        estimates.append(dict(object_id=row.get('object_id'),compiled_body=body if body in compiled else None,
            reference_scope=binding.get('reference_scope'),registration_accepted=row.get('registration_accepted'),
            estimated_not_source_gt=True,observed_view_iou=row.get('multi_view_silhouette_iou'),
            mean_silhouette_iou=row.get('mean_silhouette_iou'),minimum_silhouette_iou=row.get('minimum_silhouette_iou'),
            mean_mask_reprojection_iou=row.get('mean_mask_reprojection_iou'),minimum_mask_reprojection_iou=row.get('minimum_mask_reprojection_iou'),
            initialization=row.get('initialization'),surface_evidence=row.get('surface_evidence'),
            registration_evidence=row.get('evidence'),geometry_evidence={k:collision.get(k) for k in
                ('method','scope','maximum_sampled_surface_error_m','production_admission')}))
    source_inventory=source_inventory or {}
    return compact_evidence(dict(
        primary_observation_calibration=dict(calibration_source=observation_context.get('calibration_source'),
            world_calibration_supplied=observation_context.get('world_calibration_supplied'),
            scope='This observation manifest only; absence here does not negate separately bound original source cameras.'),
        original_source=dict(calibration_kind=source_inventory.get('calibration_kind'),
            camera_inventory=source_inventory.get('camera_inventory'),
            original_scene_availability=source_inventory.get('original_scene_availability'),
            scope='Original supplied assets/camera availability, not the complete current reconstructed model.'),
        compiled_environment_estimates=estimates,
        interpretation='Registration and estimated geometry are evidence, not ground truth or proof of hidden surface/cavity or geometry acceptance. Original asset absence does not mean a compiled estimated body is absent.',
        functional_scope='Inspect manipulated objects, source-established initial/final containers and supports, and obstacles that could materially affect the interaction. Unrelated objects may be omitted with witnessed rationale; unresolved relevance remains uncertain, not automatically irrelevant.',
        work_surface_policy='A shared physical work plane may represent a table only with source-bound coordinates, scale, coverage and contact. Preserve actual steps, recesses and movable supports. Do not guess height or change physics.',
        destination_policy='Inventory a destination when source observations or the bound task establish one. If no separate destination is observed or required, record that uncertainty or absence without inventing a missing entity. Actual unresolved support or observed geometry remains a finding.'))


def geometry_inventory_page(inventory,body_name,start,count):
    if type(start) is not int or type(count) is not int or start<0 or not 1<=count<=16:
        raise ValueError('Request one bounded geometry page of at most16 rows')
    matches=[b for b in inventory['bodies'] if b['body']==body_name]
    if len(matches)!=1:raise ValueError('Choose one actual model body')
    geoms=matches[0]['collision_geometries']
    if start>=len(geoms):raise ValueError('Geometry page starts beyond the body catalogue')
    stop=min(start+count,len(geoms))
    return dict(body=body_name,total_collision_geometries=len(geoms),geometries=[dict(geoms[i],geometry_index=i) for i in range(start,stop)],
        next_start=stop if stop<len(geoms) else None,scope='Actual compiled geom properties, not a mesh/cavity certificate')


def geometry_view_roles(model):
    """Separate delivered appearance from actual colliders using model roles.

    Group numbers alone are not semantic identities. A collidable geom is hidden
    in the visual pane when its body has a separately visible noncolliding geom;
    collider-only bodies remain visible with an explicit evidence fallback.
    """
    rgba=model.geom_rgba.copy()
    collidable=(np.asarray(model.geom_contype)!=0)|(np.asarray(model.geom_conaffinity)!=0)
    independent=(~collidable)&(rgba[:,3]>0)
    visual_bodies=set(map(int,np.asarray(model.geom_bodyid)[independent]))
    separate=np.array([int(body) in visual_bodies for body in model.geom_bodyid])
    fallback=collidable&~separate
    visual=rgba.copy();visual[collidable&separate,3]=0
    visual[fallback,3]=1
    collision=np.zeros_like(rgba);collision[collidable]=[.55,.73,.86,1.]
    return visual,collision,dict(
        method='Actual contact masks and independent visible geometry on the same body; geom groups do not determine roles',
        independent_visual_geom_ids=np.flatnonzero(independent).tolist(),
        collision_geom_ids=np.flatnonzero(collidable).tolist(),
        collider_fallback_geom_ids=np.flatnonzero(fallback).tolist(),
        collider_fallback_body_ids=sorted(set(map(int,np.asarray(model.geom_bodyid)[fallback]))),
        fallback_meaning='These bodies have no independent visible geometry; their collider is shown for coverage only, not as source appearance or shape-fidelity proof')


def functional_pair_review_evidence(order,source,prepared,numeric,audit_path):
    """Give an independent scene reviewer signed evidence for the actual mating pair."""
    from .functional_pair_author import supported_order_profile
    from .prelude_delivery import read

    record=read(order)
    jobs=[row for row in record['jobs'] if row['case']==source.original_source_id]
    if len(jobs)!=1 or not supported_order_profile(record['gateway_provider_arguments']):
        raise ValueError('Functional-pair scene review belongs to another source or author order')
    job=jobs[0]
    model_sha=digest(prepared/'model.mjb')
    bindings=json.loads((prepared/'BINDINGS.json').read_bytes())
    meshes=job['meshes']
    if len(meshes)<2 or not set(meshes)<=set(source.meshes):
        raise ValueError('Functional-pair review requires actual distinct source components')
    fixed={str(Path(order['path']).resolve()):order['sha256']}
    files={}

    def attach(name,ref):
        path=Path(ref['path']).resolve()
        if digest(path)!=ref['sha256']:
            raise ValueError('Functional-pair review evidence changed: '+name)
        files[name]=path
        fixed[str(path)]=ref['sha256']

    rows={}
    for index,(uid,ref) in enumerate(meshes.items()):
        if digest(source.meshes[uid])!=ref['sha256']:
            raise ValueError('Functional-pair review does not bind the original component mesh')
        attach(f'functional_pair_component_{index:02d}.obj',ref)
        bound=[b for b in bindings if b['object_id']==uid]
        if len(bound)!=1:
            raise ValueError('Functional-pair component has no unique current compiled body')
        rows[uid]=dict(source_mesh=ref,compiled_body=bound[0]['body_name'],compiled_body_id=bound[0]['body_id'])
        if numeric is not None:
            if numeric['model_sha256']!=model_sha or uid not in numeric['objects']:
                raise ValueError('Functional pair numerical geometry is not from this current model')
            current=numeric['objects'][uid]
            rows[uid]['current_individual_geometry']=dict(complete=current.get('complete'),
                source_import_equivalent=current.get('source_import_equivalent'),
                collision_components=current.get('collision_components'),
                measured_surface_to_compiled_m=current.get('surface',{}).get('maximum_source_to_collision_distance_m'),
                measured_compiled_to_source_m=current.get('surface',{}).get('maximum_collision_to_source_distance_m'),
                void_occupied=current.get('free_space',{}).get('trusted_void_occupied_count'),
                missing_material=current.get('material',{}).get('missing_trusted_material_count'))
    if len({row['compiled_body_id'] for row in rows.values()})!=len(rows):
        raise ValueError('Different functional source components cannot share one compiled body')
    for key,value in job.items():
        if isinstance(value,dict) and 'path' in value and 'sha256' in value:
            attach(f'functional_pair_{key}{Path(value["path"]).suffix or ".json"}',value)
    counterexample=job.get('measured_counterexample')
    measured={}
    diagnostic_handles={}
    if counterexample:
        measured=read(counterexample)
        if measured.get('source',source.original_source_id)!=source.original_source_id:
            raise ValueError('Functional-pair counterexample belongs to a different source')
        for index,(name,ref) in enumerate(measured.get('evidence',{}).items()):
            if isinstance(ref,dict) and 'path' in ref and 'sha256' in ref:
                path=Path(ref['path'])
                handle=f'functional_pair_evidence_{index:02d}{path.suffix or ".json"}'
                attach(handle,ref);diagnostic_handles[name]=handle
    context=dict(order=order,source=source.original_source_id,current_candidate_model_sha256=model_sha,
        current_compiled_bindings_sha256=digest(prepared/'BINDINGS.json'),
        current_geometry_audit_sha256=digest(audit_path) if audit_path else None,components=rows,
        original_operation=job['operation'],counterexample={name:measured[name] for name in
            ('measured_contacts','reason','next_required_geometry_rule') if name in measured},
        evidence_scope='Signed previous or original-source functional mating evidence, not a verdict on this current candidate. Individual source surface fidelity and pairwise functional clearance are separate observations.',
        independent_review='Inspect these actual named compiled components and their seating, functional cavity and interface. Determine whether the reported pair defect remains or is resolved; preserve positive and negative evidence and any uncertainty. Do not assume a prior defect still applies to a changed candidate, and do not infer functional fit from individual shape fidelity. Retarget and independent dynamics remain separate.',
        workbench_handles=list(files),diagnostic_evidence_handles=diagnostic_handles)
    return context,files,fixed
