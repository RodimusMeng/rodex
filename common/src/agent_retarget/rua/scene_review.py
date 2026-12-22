"""Source/scene coverage review before a provided reference is published.

Dataset object annotations are a tracking inventory, not a guarantee that the
container, support, obstacle or robot initialization is represented. Reuse the
normal program session and observation broker; no trajectories, physics or GT
are editable here. Findings become an explicit upstream reconstruction request.
"""
from agent_retarget.case_phase_timing import timed
from pathlib import Path
from .prelude_scene_scope import AUXILIARY_REFINEMENT
import json
import hashlib
import os
import numpy as np

from agent_retarget.rgbd.observation_tools import ObservationTools
from agent_retarget.rgbd.observations import load as load_manifest, read_frame
from agent_retarget.rgbd.visual_evidence import digest, write
from .program import Tool, ToolFeedbackError
from .observe import obj
from .session import run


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


@timed("prelude.scene_review")
def review(manifest, prepared, output, *, max_rounds=4, before_model_call=None,
           preload_overview=False, max_frames=24, reserve_source_frames=None, prepare_only=False, preloaded_input=None, prior_review_output=None, source_bundle=None, geometry_audit_path=None,require_numeric_geometry=False,continuation_evidence=None,prior_findings_path=None,evidence_packet=None,quality_order=None,functional_pair_order=None,source_task_card=None,checkpoint_review=False,resume_checkpoint=False,construction_first=False,functional_verifiers=()):
    """Review immutable original RGB and the exact prepared geometry/IK.

    The diagnostic views intentionally use the existing free camera rather than
    pretending it is calibrated to RGB. Both visual meshes and *actual* collision
    geometry are shown. Rendering calls mj_forward only, never mj_step.
    """
    import mujoco
    from PIL import Image, ImageDraw
    manifest, prepared, output = map(lambda p: Path(p).resolve(), (manifest, prepared, output))
    if continuation_evidence is not None and (prior_review_output is None or preloaded_input is not None or prepare_only):
        raise ValueError('Engineering review continuation needs its original review workspace, without fresh preload or preparation')
    from . import scene_review_checkpoint as checkpoint
    if resume_checkpoint and (not checkpoint_review or prior_review_output is not None or preloaded_input is not None or prepare_only):
        raise ValueError('An exact checkpoint belongs to the same independent scene reviewer')
    # Geometry and observation configuration are written before the first reviewer exists.
    # Restore the untouched tool workspace while keeping normal role recovery for any issued call.
    # The first construction pass may have written only deterministic pair evidence.
    construction_bootstrap = (construction_first and resume_checkpoint and output.is_dir()
                              and {p.name for p in output.iterdir()} <= {'pair_geometry','SCENE_REVIEW.json'}
                              and (not (output/'SCENE_REVIEW.json').exists() or
                                   json.loads((output/'SCENE_REVIEW.json').read_bytes()).get('status')=='construction_required'))
    resume_bootstrap = resume_checkpoint and (construction_bootstrap or checkpoint.unstarted_observation_workspace(output))
    if resume_bootstrap:
        resume_checkpoint = False
    try:
        restored_status, initial_checkpoint = checkpoint.resume_state(output) if resume_checkpoint else (None,None)
    except (ValueError, OSError, KeyError, AssertionError) as exc:
        raise checkpoint.Pending(f'Cannot resume the retained scene reviewer: {exc}') from exc
    output.mkdir(parents=True, exist_ok=resume_checkpoint or resume_bootstrap)
    paths = [manifest] + [prepared/n for n in
        ('model.mjb', 'INITIALIZATION.npz', 'BINDINGS.json', 'protocol.json')]
    if (prepared/'reference.npz').is_file():
        paths.append(prepared/'reference.npz')
    elif source_bundle is None:
        raise ValueError('A geometry-only scene review needs the original coarse reference bundle')
    for name in ('SUPPORTS.json', 'BACKGROUND_BINDINGS.json', 'RECONSTRUCTED_BACKGROUND.json', 'COLLISION_PROVIDER.json', 'ASSETS.json', 'INPUT_ADMISSION.json', 'INITIALIZATION.json'):
        if (prepared/name).is_file():
            paths.append(prepared/name)
    frozen = {str(p): digest(p) for p in paths}
    prior_entities={};protected={};prior_model_hashes=set()
    if prior_findings_path is not None:
        from .scene_relevance import protected_findings
        prior_path=Path(prior_findings_path).resolve();prior=json.loads(prior_path.read_text())
        prior_entities=prior['entities'];protected=protected_findings(prior_entities)
        frozen[str(prior_path)]=digest(prior_path)
        if prior.get('source_review_path'):
            source_path=Path(prior['source_review_path']).resolve()
            if digest(source_path)!=prior.get('source_review_sha256'):raise ValueError('Original source review changed')
            frozen[str(source_path)]=digest(source_path)
            source_review=json.loads(source_path.read_text())
            prior_model_hashes={h for name,h in source_review.get('input_sha256',{}).items() if Path(name).name=='model.mjb'}
    source_inventory=None
    if source_bundle is not None:
        from agent_retarget.retarget.stage_source import load as load_source,receipt
        from agent_retarget.retarget.source_observations import source_geometry_inventory
        source=load_source(source_bundle);source_inventory=source_geometry_inventory(source,prepared)
        source_file,_=receipt(source_bundle)
        frozen.update(source_inventory['input_sha256']);frozen[str(source_file.resolve())]=digest(source_file)
    numeric=None;numeric_gaps=[]
    approximate_members = set()
    if geometry_audit_path is not None:
        numeric=json.loads(Path(geometry_audit_path).read_text())
        if numeric.get('model_sha256')!=digest(prepared/'model.mjb'):raise ValueError('Numerical geometry evidence belongs to another compiled model')
        if source_inventory is not None and set(numeric['objects'])!={r['object_id'] for r in source_inventory['assets']}:raise ValueError('Numerical geometry evidence omits source objects')
        frozen[str(Path(geometry_audit_path).resolve())]=digest(geometry_audit_path)
        if numeric.get('source_task_card'):
            from agent_retarget.scene_init.functional_collision import rigid_solid_members
            from .prelude_semantic_handoff import SourceOperation
            if source_task_card != numeric['source_task_card']:
                raise ValueError('Numerical geometry belongs to another reviewed source task card')
            scoped_operation = SourceOperation(source_task_card, manifest)
            permitted = rigid_solid_members(scoped_operation)
            if numeric.get('dexagent'):
                from agent_retarget.scene_init.dexagent_admission import validate_installed_inputs
                validate_installed_inputs(numeric, prepared, scoped_operation)
            for uid, row in numeric['objects'].items():
                if 'rigid_solid' not in row:
                    continue
                scope = permitted.get(uid)
                if (not scope or row.get('retarget_nodes') != scope['nodes']
                        or not (scope['approximate'] or row['rigid_solid'].get('exact_convex_source') is True)):
                    raise ValueError('Rigid solid admission does not cover this tracked object and its operation nodes')
                if row['rigid_solid'].get('exact_convex_source') is False:
                    approximate_members.add(uid)
            frozen[source_task_card['path']] = source_task_card['sha256']
        numeric_gaps=numerical_geometry_findings(numeric)
    elif require_numeric_geometry:raise ValueError('RUA1 reconstruction acceptance requires actual source/compiled surface and free-space measurements')
    quality = None
    if quality_order:
        from .provided_scene_quality import ReviewViews
        if source_bundle is None:
            raise ValueError('Provided scene quality requires its original calibrated source bundle')
        quality = ReviewViews(quality_order, source, manifest)
        frozen.update(quality.frozen)
    pair_context=None;pair_inputs={}
    if functional_pair_order is not None and prior_review_output is not None:
        # A new evidence contract cannot silently change a historical resumed
        # review's frozen context, source clock, or previously paid request.
        saved=json.loads((Path(prior_review_output).resolve()/'session/CONTEXT.json').read_bytes())
        if 'functional_pair_evidence' not in saved:
            functional_pair_order=None
    if functional_pair_order is not None:
        if source_bundle is None:
            raise ValueError('Functional-pair review requires its original source bundle')
        pair_context,pair_inputs,pair_fixed=functional_pair_review_evidence(functional_pair_order,source,prepared,numeric,geometry_audit_path)
        frozen.update(pair_fixed)
    operation = None
    mating_binding, mating_report = None, None
    audit_in_session = True
    inherited_packet = None
    if prior_review_output is not None:
        inherited_packet = Path(prior_review_output)/'REVIEW_PROTOCOL.json'
    elif preloaded_input is not None:
        inherited_packet = Path(preloaded_input)
    if source_inventory is not None:
        from .pair_mating_evidence import installed_audit, review_gaps
        origin = output
        if inherited_packet:
            inherited = json.loads(inherited_packet.read_bytes())['input_sha256']
            prior_pairs = [Path(p) for p in inherited if Path(p).name == 'PAIR_MATING_AUDIT.json']
            audit_in_session = bool(prior_pairs)
            if prior_pairs:
                origin = prior_pairs[0].parents[2]
        from .prelude_semantic_handoff import SourceOperation
        operation = SourceOperation(source_task_card,manifest) if source_task_card else None
        mating_binding, mating_report = installed_audit(source, prepared, origin, (numeric or {}).get('profile'),operation)
        if mating_binding and audit_in_session:
            frozen[mating_binding['path']] = mating_binding['sha256']
            numeric_gaps.extend(review_gaps(mating_report, approximate_members=approximate_members))
    measured_functions, source_mating_diagnostics = {}, []
    if functional_verifiers:
        if not operation or not numeric or not numeric.get('dexagent') or source_inventory is None:
            raise ValueError('Functional workbench evidence requires the signed source and current numerical geometry')
        from .prelude_functional_verifier import verified, unresolved_geometry, separate_raw_mating_findings
        measured_functions, function_inputs = verified(functional_verifiers, prepared, operation, numeric,
                                                         source.original_source_id)
        frozen.update(function_inputs)
        numeric_gaps = unresolved_geometry(numeric_gaps, measured_functions)
        numeric_gaps, source_mating_diagnostics = separate_raw_mating_findings(numeric_gaps, measured_functions,operation,installed_audit=mating_report)
    construction_members = None
    compiled_model = None
    initial_hold = None
    construction_preflight = ((construction_first or bool((numeric or {}).get('dexagent')))
                              and numeric is not None and operation is not None
                              and not (resume_checkpoint or prior_review_output or preloaded_input or prepare_only)
                              and not (output/'session').exists())

    def construction_return(findings):
        from agent_retarget.common import dump
        from .prelude_construction import negative_receipt
        frozen[operation.binding['path']] = operation.binding['sha256']
        result = negative_receipt(frozen, distinct_reconstruction_requests(findings))
        result['compiled_construction_members'] = construction_members
        audit_path = str(Path(geometry_audit_path).resolve())
        result['numerical_geometry_evidence'] = dict(path=audit_path, sha256=frozen[audit_path])
        if mating_binding:
            result['installed_mating_geometry'] = mating_binding
        dump(output/'SCENE_REVIEW.json', result)
        return result

    if construction_preflight:
        from .prelude_construction import missing_member_orders
        findings = list(numeric_gaps)
        by_body = {row['body']:(uid,row) for uid,row in numeric['objects'].items()}
        for item in findings:
            bodies=item.get('model_bodies',[])
            if len(bodies)!=1 or bodies[0] not in by_body:
                continue
            uid,row=by_body[bodies[0]]
            if row.get('admission') == 'dexagent_task_contact':
                from agent_retarget.scene_init.dexagent_admission import contact_evidence
                evidence = contact_evidence(numeric, uid)
                item['measured_geometry'] = evidence
                counterexamples = evidence.get('task_window', {}).get('witnesses', ())
                item['evidence_frames'] = sorted(set(item.get('evidence_frames', ())) |
                                                 {w['frame'] for w in counterexamples if w['kind'] == 'material_interference'})
                continue
            item['measured_geometry']=dict(object_id=uid,allowed_surface_error_m=numeric['profile']['maximum_surface_error_m'],
                source_to_collision_m=row.get('surface',{}).get('maximum_source_to_collision_distance_m'),
                collision_to_source_m=row.get('surface',{}).get('maximum_collision_to_source_distance_m'),
                occupied_void_points=row.get('free_space',{}).get('trusted_void_occupied_count'),
                missing_material_points=(row.get('material') or {}).get('missing_trusted_material_count'),
                provider_verified=row.get('qualified_provider_verified'),missing=row.get('missing'))
        from .prelude_construction import compiled_members
        compiled_model = mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
        construction_members = compiled_members(operation,prepared,compiled_model)
        findings.extend(missing_member_orders(operation,prepared,source.meshes,compiled=construction_members))
        if findings:
            return construction_return(findings)
        if os.environ.get('DEX_RUA_LIVE_RUNTIME') == '1' and receipt(source_bundle)[1].get('source_kind') == 'provided_human_reference':
            from agent_retarget.retarget.source_bundle import inspection_scene_context
            from agent_retarget.scene_init.downstream import canonical_targets
            from agent_retarget.scene_init.source import source_times

            initial_report = json.loads((prepared/'INITIALIZATION.json').read_bytes())
            bindings, _ = inspection_scene_context(prepared)
            measured = measure_initialization_hold(compiled_model, prepared, bindings, initial_report.get('settling_s'))
            initial_hold = measured
            if (prepared/'reference.npz').is_file():
                with np.load(prepared/'reference.npz', allow_pickle=False) as archive:
                    clock, poses, ids = archive['time_s'], archive['object_poses'], archive['object_ids']
            else:
                full_clock = source_times(source.motion)
                end = int(np.searchsorted(full_clock, full_clock[0] + measured['settling_s'])) + 1
                clock = full_clock[:end]
                poses, ids = canonical_targets(source.motion, clock), source.motion['object_ids']
            initialization_failures = gross_initialization_drift(measured, clock, poses, ids)
            if initialization_failures:
                bodies = {row['object_id']: row['body_name'] for row in bindings}
                findings = [dict(
                    entity=row['object_id'], role='tracked_target', task_relevant=True,
                    assessment_domain='scene_geometry', status='incorrect',
                    model_bodies=[bodies[row['object_id']]], evidence_frames=[0],
                    geometry_function='Preserve the source initial support and functional assembly.',
                    explanation=f"{row['object_id']} moves beyond the observed source window during actual reset settling.",
                    required_change='Inspect compiled contacts, the initial pose, support and assembly; rebuild only the responsible geometry or binding and remeasure reset.',
                    measured_initialization=row
                ) for row in initialization_failures]
                return construction_return(findings)
    task_scoped = construction_preflight
    if resume_checkpoint and (output/'session/CONTEXT.json').is_file():
        context_receipt = json.loads((output/'session/CONTEXT.json').read_bytes())
        task_scoped = context_receipt.get('scene_task_scoped_acceptance') is True
    initial_input_sha256 = dict(frozen)
    from .review_protocol import specification, bind as bind_review_protocol
    limits = specification('scene_integrity', maximum_source_frames=max_frames, maximum_queries=3)
    max_frames = limits['maximum_source_frames']
    maximum_queries = limits['maximum_observation_queries']
    sensors = load_manifest(manifest)
    if continuation_evidence is not None:
        import shutil
        old_observations=Path(prior_review_output).resolve()/'observations'
        if any(not (q/'MANIFEST.json').is_file() for q in old_observations.glob('query_*')):
            raise ValueError('Restore all original cached observation receipts before continuation; do not render them again')
        shutil.copytree(old_observations,output/'observations')
    object_reset = prelude_object_reset_scope(prepared, frozen)
    previous_context = (Path(prior_review_output) if prior_review_output is not None else output)/'session/CONTEXT.json'
    if object_reset and previous_context.is_file() and not json.loads(previous_context.read_bytes()).get('prelude_object_reset'):
        raise ValueError('Use the object-only scene review contract for the actual migrated input, without attaching a prior robot-scene review session')
    observation_prompt = ('Verify original demonstrated scene coverage and object initialization before retarget.'
                          if object_reset else
                          'Verify original demonstrated scene coverage and robot initialization before retarget.')
    restore_observations = continuation_evidence is not None or resume_checkpoint or (resume_bootstrap and not construction_bootstrap)
    observations = ObservationTools(manifest, output/'observations',
        prompt=observation_prompt,
        max_queries=maximum_queries, max_frames=max_frames, resume=restore_observations)
    model = compiled_model if compiled_model is not None else mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    if object_reset and (model.nu or any(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, side+'_palm') >= 0
                                         for side in ('left','right'))):
        raise ValueError('An object-only Prelude binary must contain no robot actuators or palm sites')
    from agent_retarget.retarget.media_scene import hide_noncolliding_planes
    hidden = hide_noncolliding_planes(model)
    visual_rgba,collision_rgba,view_roles=geometry_view_roles(model)
    data = mujoco.MjData(model)
    with np.load(prepared/'INITIALIZATION.npz', allow_pickle=False) as archive:
        from agent_retarget.retarget.execution import restore_integration_state
        initial_qpos = restore_integration_state(model, archive['episode_initial_state']).qpos.copy()
    if (prepared/'reference.npz').is_file():
        with np.load(prepared/'reference.npz', allow_pickle=False) as archive:
            clock = archive['time_s'].copy()
            qpos = archive['qpos'].copy()
            original_poses = archive['object_poses'].copy()
            original_ids = archive['object_ids'].copy() if 'object_ids' in archive.files else None
    else:
        from agent_retarget.scene_init.downstream import canonical_targets, project_configuration
        from agent_retarget.scene_init.source import source_times
        clock = source_times(source.motion)
        original_ids = np.asarray(source.motion['object_ids'])
        original_poses = canonical_targets(source.motion, clock)
        members = {b['object_id']:b for b in json.loads((prepared/'BINDINGS.json').read_bytes())}
        ordered = [members[str(uid)] for uid in original_ids]
        assets = json.loads((prepared/'ASSETS.json').read_bytes())
        parked = np.broadcast_to(initial_qpos,(len(clock),len(initial_qpos)))
        qpos = project_configuration(model,initial_qpos,parked,original_poses,ordered,assets)
    targets = original_poses[..., :3]
    from agent_retarget.retarget.source_bundle import inspection_scene_context
    bindings, background_context = inspection_scene_context(prepared)
    bodies = []
    for i in range(model.nbody):
        geoms = np.flatnonzero(model.geom_bodyid == i)
        if not len(geoms):
            continue
        bodies.append(dict(body=model.body(i).name or f'body_{i}', body_id=i,
            collision_geometries=[dict(name=model.geom(int(g)).name or f'geom_{g}',
                type=int(model.geom_type[g]), size_m=model.geom_size[g].tolist(),
                position_body_m=model.geom_pos[g].tolist(),quaternion_body_wxyz=model.geom_quat[g].tolist(),
                contype=int(model.geom_contype[g]),conaffinity=int(model.geom_conaffinity[g]),group=int(model.geom_group[g]))
                for g in geoms if model.geom_contype[g] or model.geom_conaffinity[g]],
            source_objects=[b['object_id'] for b in bindings if int(b['body_id']) == i and b['object_id'] in background_context['tracked_reference_objects']],
            estimated_environment_objects=[b['object_id'] for b in bindings if int(b['body_id']) == i and b['object_id'] not in background_context['tracked_reference_objects']]))
    inventory = dict(bodies=bodies, physical_bindings=bindings,geometry_view_roles=view_roles,
        source_object_bindings=[b for b in bindings if b['object_id'] in background_context['tracked_reference_objects']],
        bound_background_context=background_context,
        supports=json.loads((prepared/'SUPPORTS.json').read_text()) if (prepared/'SUPPORTS.json').is_file() else None,
        registered_background=json.loads((prepared/'RECONSTRUCTED_BACKGROUND.json').read_text())
            if (prepared/'RECONSTRUCTED_BACKGROUND.json').is_file() else None,
        source_annotations_do_not_certify_scene_coverage=True)
    inherited_inventory = (Path(prior_review_output) if prior_review_output is not None else output)/'MODEL_INVENTORY.json'
    if construction_members is None and (resume_checkpoint or prior_review_output) and inherited_inventory.is_file():
        construction_members=json.loads(inherited_inventory.read_bytes()).get('compiled_construction_members')
        if construction_members is not None:
            from .prelude_construction import compiled_members
            if construction_members != compiled_members(operation,prepared,model):
                raise ValueError('Compiled member inventory changed since the original review')
    if construction_members is not None:
        inventory['compiled_construction_members']=construction_members
    write(output/'MODEL_INVENTORY.json', inventory)
    count = len(sensors['frames'])
    required = sorted(set(np.linspace(0, count-1, min(8, count)).astype(int).tolist()))
    initial_report=json.loads((prepared/'INITIALIZATION.json').read_text()) if (prepared/'INITIALIZATION.json').exists() else {}
    live_original=False
    if source_bundle and os.environ.get('DEX_RUA_LIVE_RUNTIME')=='1':
        from agent_retarget.retarget.stage_source import receipt

        live_original=receipt(source_bundle)[1].get('source_kind')=='provided_human_reference'
    initialization_failures=[]
    if live_original:
        measured = initial_hold if initial_hold is not None else measure_initialization_hold(
            model, prepared, bindings, initial_report.get('settling_s'))
        initialization_failures=gross_initialization_drift(measured,clock,original_poses,original_ids)
    admission_report=json.loads((prepared/'INPUT_ADMISSION.json').read_text()) if (prepared/'INPUT_ADMISSION.json').exists() else {}
    context = observations.context()
    if construction_members is not None:
        context['compiled_construction_members'] = construction_members
    if object_reset:
        context['prelude_object_reset'] = object_reset
        context['object_reset_review_contract'] = (
            'Judge initialization.status on scene entities only: source object pose, assembly, '
            'support, containment, stability, and object-to-object interference. Preserve adverse '
            'evidence on these conditions. Prelude checks object geometry and initialization. '
            'Use the human demonstration to understand contacts and the objects\' required function. '
            'Robot placement, robot contact, IK and grasp success belong to downstream kinematics.')
    if live_original:
        context['formal_initialization_gate']=dict(gross_drift=initialization_failures,
            scope='Original motion versus measured scene settling on the same initial window',
            repair='Inspect source-facing support and functional assembly, then recompile and remeasure initial contacts. Keep source GT unchanged.')
    context.update(scene_inventory=review_inventory_context(inventory), required_overview_frames=required,
        evidence_scope='Original RGB/available Depth versus prepared scene and kinematic reference, NOT execution',
        mutable_objects=['Scene-coverage findings and reconstruction requests only'],
        read_only=['Source observations', 'Source trajectory', 'Prepared model/reference/initialization'],
        inspection_limits=f'{max_frames} source frames; fixed diagnostic camera differs from source camera; hidden surfaces cannot be certified by appearance',
        geometry_contract='Reconstruction is judged independently from source-trajectory solvability, GT tracking loss, task success and executed controls: source observations/assets/calibration define shapes, dimensions, units/frames, parts, cavities, poses and collision approximation. Scene inventory follows the declared source scene, not only a swept path. Functional geometric approximations retain the existing geometry specification; do not invent stricter thresholds.',
        reference_authority='Strong original human/object GT is read-only. Unit/frame/clock conversion is explicit. A kinematic anomaly calls for import/geometry/frame/detector diagnosis and RSI evidence, never automatic smoothing, offsets or contact projection of GT. The kinematic stage prepares the target hand for native dynamics.',
        initialization_diagnostics={k:initial_report[k] for k in ('maximum_penetration_m','paired_nonintervention_identical','joint_limit_violations','object_motion','settling_s','verification_s','robot_initial_seed_repairs','source_object_initialization_origin','source_first_pose_checks','new_state_pose_checks','settled_state_scope','robot_integration_channels_preserved','initialization_condition_changed') if k in initial_report},
        initialization_diagnostics_scope=initial_report.get('diagnostics_scope','Original bound source-scene initialization record'),
        original_input_admission={k:admission_report[k] for k in ('eligible','reasons','thresholds','provider','provider_commit','preprocessing_scene_objects','tracked_source_objects','source_features') if k in admission_report},
        domain_policy='Geometry verdict is independent. Report robot initialization and kinematic-reference concerns separately; absence of source hand visibility does not invalidate an existing numerical initialization record. Preserve old negative evidence without redrawing it.')
    if quality:
        if task_scoped:
            context['scene_task_scoped_acceptance'] = True
        context['source_scene_quality'] = quality.order
        context['source_scene_quality_instruction'] = (
            'Compare each physical member in the card with the actual compiled scene. '
            'Use the paired calibrated views with identical image framing, check visible finish, '
            'outline, functional parts and joins, and placement including fixed/free status. '
            'Record cosmetic differences such as UV alignment, print, hue and seams as visible_finish notes. '
            + ('For a blocking issue, identify the source node or time window, body or working surface, and specific effect on grasp, support, fit, clearance, placement or motion. '
               'A change of outline away from the working surface is a note if the working geometry and placement are demonstrated. '
               'For flat support already supplied at the correct height and extent, use the installed work surface and source landmarks. '
               'A separate pad, finish or drawn edge is unnecessary unless it changes a physical interaction. Report each causal defect once. '
               if task_scoped else '')
            + 'Use a functional geometry, placement or identification finding only when the difference actually impedes this operation; cite the consequence. '
            'Inventory all task-relevant objects and retain physical checks for support, clearance and working surfaces. '
            'Official mesh alone does not certify appearance. Preserve genuine uncertainty for occlusions.')
        context['compiled_members'] = {b['body']: dict(
            joint_types=[int(model.jnt_type[j]) for j in range(model.njnt) if model.jnt_bodyid[j] == b['body_id']],
            display_materials=[dict(geom=model.geom(int(g)).name, material_id=int(model.geom_matid[g]),
                            rgba=model.geom_rgba[g].tolist()) for g in np.flatnonzero(
                            (model.geom_bodyid==b['body_id']) & (visual_rgba[:,3]>0))[:12]])
            for b in bodies if b['source_objects'] or b['estimated_environment_objects']}
        context['inspection_limits'] = f'{max_frames} source frames; matched primary/alternative views plus diagnostic collision'
    context['geometry_view_roles']=model_geometry_roles(view_roles)
    if source_inventory is not None:context['bound_source_geometry_inventory']={k:v for k,v in source_inventory.items() if k!='input_sha256'}
    if prior_review_output is None:
        # A fresh independent review may see this clarification. Existing
        # sessions retain their exact frozen context and original conclusions.
        context['scene_evidence_scopes']=scene_evidence_context(source_inventory,inventory,context)
        if prior_findings_path is not None:
            from .scene_relevance import prior_findings
            context['prior_source_scene_findings']=prior_entities
            context['protected_prior_scene_findings']=protected
            context['required_prior_entity_handles']={
                h:dict(entity=row['entity'],role=row['role'],source_frames=row['evidence_frames'])
                for h,row in prior_findings(prior_entities).items()}
    else:
        saved_context=json.loads((Path(prior_review_output).resolve()/'session/CONTEXT.json').read_text())
        if 'scene_evidence_scopes' in saved_context:
            current=scene_evidence_context(source_inventory,inventory,context)
            if current!=saved_context['scene_evidence_scopes']:
                raise ValueError('Original scene evidence clarification changed')
            context['scene_evidence_scopes']=current
            if 'prior_source_scene_findings' in saved_context:
                if prior_findings_path is None or saved_context['prior_source_scene_findings']!=prior_entities or saved_context['protected_prior_scene_findings']!=protected:
                    raise ValueError('Retained original scene findings changed')
                context['prior_source_scene_findings']=prior_entities
                context['protected_prior_scene_findings']=protected
    if numeric is not None:
        if numeric.get('dexagent'):
            gate = numeric['dexagent']
            context['dexagent_collision_evidence'] = dict(
                policy=gate['identity']['policy'], local_budget=gate['collision_budget'],
                admission={uid:row['admission_basis'] for uid,row in numeric['objects'].items()},
                scope='Installed exterior, local density and measured receiver properties. Pair fit, support and articulated function use the corresponding scene evidence.',
                detail='inspect_numerical_geometry')
        if numeric.get('dexagent'):
            from agent_retarget.scene_init.dexagent_admission import contact_evidence
            context['numerical_geometry_measurements'] = dict(complete=numeric['complete'],
                objects={uid:contact_evidence(numeric, uid) for uid in numeric['objects']},
                full_audit_sha256=digest(geometry_audit_path), missing_or_failed=numeric_gaps)
        else:
            context['numerical_geometry_measurements']=compact_evidence(dict(profile=numeric['profile'],objects={uid:{k:v for k,v in row.items() if k not in ('surface','free_space')} for uid,row in numeric['objects'].items()},
            surface_and_void={uid:dict(surface={k:v for k,v in row.get('surface',{}).items() if k not in ('collision_sha256','probe_source')},
                free_space={k:v for k,v in row.get('free_space',{}).items() if k not in ('collision_sha256','probe_source')}) for uid,row in numeric['objects'].items()},
            missing_or_failed=numeric_gaps,full_audit_sha256=digest(geometry_audit_path),
            scope='Actual deterministic geometry evidence; semantic review cannot waive missing/failed measurements. Geometry is independent of target-hand or task execution. '
                  'Component maps are summarized; use inspect_numerical_geometry for object-level details.'))
    functional_method='scene_evidence_scopes' in context
    if functional_method and prior_review_output is not None:
        # Retain earlier tool decisions as evidence, never replay their programs.
        import shutil
        previous_decisions=Path(prior_review_output).resolve()/'functional_relevance'
        if previous_decisions.is_dir():
            for path in sorted(previous_decisions.glob('decision_*.json')):
                frozen[str(path)]=digest(path)
            shutil.copytree(previous_decisions,output/'functional_relevance')
            for path in sorted((output/'functional_relevance').glob('decision_*.json')):
                frozen[str(path)]=digest(path)
    images = {}
    extra_inputs=dict(pair_inputs)
    if mating_binding and audit_in_session:
        from .pair_mating_evidence import compact
        context['installed_mating_geometry'] = compact(mating_report)
        extra_inputs['installed_mating_geometry.json'] = Path(mating_binding['path'])
    if measured_functions:
        context['functional_verifier_evidence'] = measured_functions
        for index, row in enumerate(measured_functions.values()):
            extra_inputs[f'functional_verifier_{index:02d}.json'] = Path(row['measurements']['path'])
    if pair_context is not None:
        context['functional_pair_evidence']=pair_context
    if evidence_packet:
        proof=Path(evidence_packet['path'])
        if digest(proof)!=evidence_packet['sha256']:raise ValueError('Changed evidence packet')
        packet=json.loads(proof.read_text())
        if packet['model_sha256']!=digest(prepared/'model.mjb'):raise ValueError('Parent model differs')
        frozen[str(proof)]=digest(proof)
        for name,row in packet['files'].items():
            path=Path(row['path'])
            if digest(path)!=row['sha256']:raise ValueError('Changed evidence input '+name)
            frozen[str(path)]=row['sha256']
            extra_inputs[name]=path
        restored, prior_order_frames = review_packet_images(packet['images'], quality_order)
        images.update(restored)
        if prior_order_frames:
            context['comparison_frames_from_prior_order'] = dict(frames=prior_order_frames,
                instruction='Use the current overview and inspect_scene for any additional comparisons '
                            'needed on this work order. These prior frames do not certify its current geometry.')
        context['same_role_prior_review']={k:packet[k] for k in ('source','parent_session_sha256','history','parent_result','builder_result','question','official_program','objects')}
        context['available_source_evidence']=list(extra_inputs)
        context['calibrated_originals']=[row['record'] for row in images.values()]
    prior_calls = 0
    rgba = model.geom_rgba.copy()
    camera = mujoco.MjvCamera(); camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = np.median(targets.reshape(-1, 3), axis=0)
    camera.distance = max(.7, float(np.linalg.norm(np.ptp(targets.reshape(-1, 3), axis=0))) * 1.3)
    camera.azimuth = -45; camera.elevation = -40

    def verify():
        if any(digest(p) != h for p, h in frozen.items()):
            raise ValueError('Scene-review inputs changed; reconstruct into a new upstream version')

    inspect_query_count=0
    def source_frame_allowance():
        seen = {row['record']['frame_index'] for row in images.values()}
        seen.update(row['frame_index'] for row in observations.image_records())
        return dict(observed_frames=sorted(seen), additional_unique_frames=max_frames-len(seen),
                    remaining_inspection_queries=maximum_queries-inspect_query_count)

    def inspect_scene(indices, reason):
        nonlocal inspect_query_count
        verify()
        if inspect_query_count>=maximum_queries:raise ValueError('Independent review query allowance exhausted')
        inspect_query_count+=1
        allowance = source_frame_allowance()
        existing = set(allowance['observed_frames'])
        if len(existing | set(indices)) > max_frames:
            raise ValueError(f"Independent review source-frame budget exhausted. "
                             f"Observed indices {sorted(existing)}, additional unique frames "
                             f"{allowance['additional_unique_frames']}, remaining inspection queries "
                             f"{allowance['remaining_inspection_queries']}.")
        if reserve_source_frames is not None:reserve_source_frames(indices)
        source = observations.inspect_frames(indices, reason)
        source['remaining_queries'] = maximum_queries-inspect_query_count
        source['remaining_frames'] = max_frames-len(existing|set(indices))
        source['budget_scope'] = 'Original logical review, including inherited source frames and queries'
        rows = []
        display_capacity = max(10000, 2 * model.ngeom)
        with mujoco.Renderer(model, height=480, width=640, max_geom=display_capacity) as renderer:
            for index in indices:
                t = float(sensors['frames'][index]['source_time_s'])
                r = int(np.argmin(abs(clock-t)))
                # First comparison is the actual initial configuration, not the
                # first IK frame disguised as the initialized physics state.
                data.qpos[:] = initial_qpos if index == 0 else qpos[r]
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)
                canvas = Image.new('RGB', (1280, 1024), (12, 20, 28)); draw = ImageDraw.Draw(canvas)
                rgb, _ = read_frame(manifest, sensors, index)
                canvas.paste(Image.fromarray(rgb).resize((640, 480)), (0, 32))
                for collision, offset in ((False, (0, 544)), (True, (640, 544))):
                    model.geom_rgba[:] = collision_rgba if collision else visual_rgba
                    options = mujoco.MjvOption(); options.geomgroup[:] = 1
                    renderer.update_scene(data, camera=camera, scene_option=options)
                    canvas.paste(Image.fromarray(renderer.render()), offset)
                model.geom_rgba[:] = rgba
                draw.text((8, 8), f'ORIGINAL RGB | frame={index} | source t={t:.4f}s', fill='white')
                label='INITIAL STATE' if index == 0 else f'KINEMATIC REFERENCE | t={clock[r]:.4f}s | NOT EXECUTION'
                if object_reset:
                    label = ('OBJECT RESET' if index == 0 else
                             f'SOURCE OBJECT POSE | t={clock[r]:.4f}s')
                if view_roles['collider_fallback_body_ids']:label+=' | COLLIDER FALLBACK: see inventory'
                draw.text((8, 520),label,fill='white')
                draw.text((648, 520), 'ACTUAL COLLISION GEOMETRY | same state | NOT EXECUTION', fill='white')
                draw.text((648, 40), 'Diagnostic view differs from original camera.\nCompare identity, containment, support and clearance.\nNo physical rollout or task success is shown.', fill='white')
                paired_cameras = []
                if quality:
                    model.geom_rgba[:] = visual_rgba
                    try:
                        pairs, paired_cameras = quality.render(index, renderer, data, camera,
                                                               manifest.parent/sensors['frames'][index]['rgb'])
                    finally:
                        model.geom_rgba[:] = rgba
                    height = sum(pair[0].height + 26 for pair in pairs)
                    aligned = Image.new('RGB',(1280,height+514),(12,20,28))
                    labeler = ImageDraw.Draw(aligned)
                    top = 0
                    for (original, compiled), proof in zip(pairs, paired_cameras):
                        labeler.text((8,top+4),f"Source F{index} {proof['camera']}",fill='white')
                        labeler.text((648,top+4),f"Compiled scene | {proof['camera']} | {label}",fill='white')
                        aligned.paste(original,(0,top+26))
                        aligned.paste(compiled,(640,top+26))
                        top += original.height+26
                    aligned.paste(canvas.crop((0,510,1280,1024)), (0,top))
                    canvas = aligned
                handle = f'scene_comparison_{index:06d}'; path = output/(handle+'.jpg')
                canvas.save(path, quality=93)
                penetrating = [dict(geom_a=model.geom(int(c.geom1)).name,
                    geom_b=model.geom(int(c.geom2)).name, signed_distance_m=float(c.dist))
                    for c in data.contact if c.dist < 0]
                penetrating.sort(key=lambda x: x['signed_distance_m'])
                record = dict(image_handle=handle, image_sha256=digest(path),
                    frame_index=index, source_time_s=t, reference_time_s=float(clock[r]),
                    kind='source_scene_comparison', state_kind='initialization' if index == 0 else 'kinematic_reference',
                    physics_executed=False,visual_roles=model_geometry_roles(view_roles))
                if quality:
                    record['quality_cameras'] = paired_cameras
                    record['quality_order_sha256'] = quality_order['sha256']
                images[handle] = dict(path=path, record=record)
                rows.append(dict(record, deepest_contacts=penetrating[:12], contact_count=len(data.contact)))
        verify()
        return dict(original=source, comparisons=rows, contacts_are_kinematic_not_forces=True)

    def inspect_geometry(body_name,start,count):
        nonlocal inspect_query_count
        verify()
        if inspect_query_count>=maximum_queries:raise ValueError('Independent review query allowance exhausted')
        value=geometry_inventory_page(inventory,body_name,start,count)
        inspect_query_count+=1
        return dict(value,remaining_queries=maximum_queries-inspect_query_count)

    def records():
        rows={r['record']['image_handle']:r['record'] for r in images.values()}
        rows.update({r['image_handle']:r for r in observations.image_records()})
        return list(rows.values())

    def image_paths(handles):
        result = []
        for handle in handles:
            if handle in images:
                row = images[handle]
                if digest(row['path']) != row['record']['image_sha256']:
                    raise ValueError('Scene comparison image changed')
                result.append(row['path'])
            else:
                result.extend(observations.broker_images([handle]))
        return result

    def inspect_scene_materials():
        """Read actual compiled visual material, UV and texture facts including background."""
        from .scene_appearance import bound_visuals
        verify()
        materials=bound_visuals(prepared,source.meshes if source_bundle is not None else {})
        return dict(objects=materials,model_sha256=digest(prepared/'model.mjb'),
            scope='Exact installed material and collider inventory, not a source appearance verdict. Minor pure finish differences never replace functional geometry checks.')

    def inspect_scene_material_roi(object_id, geom, comparison_handle, camera_name, polygon, reason):
        """Measure a proposed ROI using one exact original camera actually received by this role."""
        nonlocal inspect_query_count
        from .scene_review_received import received_scene_evidence
        from .scene_rgb_projection import inspect_source_roi
        from agent_retarget.retarget.source_observations import export_calibrated_views
        verify()
        if inspect_query_count>=maximum_queries:
            raise ValueError('Independent review query allowance exhausted')
        eligible={r['image_handle']:r for r in records() if r.get('kind') in ('source_scene_comparison','original_calibrated_scene_view')}
        received=received_scene_evidence(output/'session',eligible,[comparison_handle])
        if comparison_handle not in received:
            raise ValueError('Select an actually delivered calibrated scene comparison or original RGB handle')
        record=received[comparison_handle];frame_index=record['frame_index']
        if record.get('kind')=='source_scene_comparison':
            camera_proof=next((r for r in record.get('quality_cameras',[]) if r['camera']==camera_name),None)
            if camera_proof is None:
                raise ValueError('Select an original camera listed on this received paired comparison')
        else:
            if record.get('view_id')!=camera_name:
                raise ValueError('Selected original image belongs to another source camera')
            camera_proof=None
        serial=len(images);folder=output/'material_inspection'/f'roi_{serial:03d}'
        folder.mkdir(parents=True,exist_ok=True)
        packet=Path(export_calibrated_views(source,folder/'calibration',frame_index,camera_names=[camera_name]))
        payload=json.loads(packet.read_text())
        if payload['source_id']!=source.original_source_id:
            raise ValueError('Material diagnostic loaded a foreign source')
        view=next(v for v in payload['views'] if v['view_id']==camera_name)
        if view['source_frame_index']!=frame_index or not np.isclose(view['source_time_s'],record['source_time_s'],rtol=0,atol=1e-7):
            raise ValueError('Material diagnostic camera clock differs from the received scene comparison')
        if camera_proof is not None:
            if (view['source_frame_id']!=camera_proof['source_frame_id']
                    or view['archive_encoded_sha256']!=camera_proof['original_sha256']
                    or not np.allclose(view['intrinsics'],camera_proof['intrinsics'],rtol=0,atol=1e-9)
                    or not np.allclose(np.linalg.inv(np.asarray(view['camera_from_world'])),camera_proof['world_from_camera'],rtol=0,atol=1e-9)):
                raise ValueError('Material projection does not use the same original RGB and calibrated camera as the received comparison')
        elif view['image_sha256']!=record['image_sha256']:
            raise ValueError('Original material image is not the received image')
        proof=inspect_source_roi(source,prepared,object_id,geom,view,polygon,folder/'comparison.png')
        handle=f'scene_material_projection_{serial:03d}'
        item=dict(image_handle=handle,image_sha256=digest(folder/'comparison.png'),
            frame_index=frame_index,source_time_s=view['source_time_s'],kind='actual_scene_material_projection',
            object_id=object_id,view_id=camera_name)
        images[handle]=dict(path=folder/'comparison.png',record=item)
        frozen[str(packet)]=digest(packet);frozen[str(Path(view['image']))]=view['image_sha256']
        inspect_query_count+=1
        return dict(proof,image=item,source_calibration_packet=dict(path=str(packet),sha256=digest(packet)),
                    reason=reason,remaining_queries=maximum_queries-inspect_query_count,
                    geometry_or_scene_pass_certified=False)

    def assess_scene_relevance(entity,role,relations,evidence_handles,reason,model_bodies,review_entity_handle,requested_action,work_plane_candidate,support_geometry=None):
        from .scene_relevance import assess
        verify()
        from .scene_review_received import relevance_evidence
        originals = {r['image_handle'] for r in observations.image_records()}
        eligible = {r['image_handle']: r for r in records()
                    if r['image_handle'] in originals
                    or r.get('kind') in ('source_scene_comparison', 'original_calibrated_scene_view')}
        evidence_handles, seen, supplementary = relevance_evidence(output/'session', eligible, evidence_handles)
        rows={r['body']:r for r in review_inventory_context(inventory)['bodies']}
        if not set(model_bodies)<=set(rows):raise ValueError('Choose actual compiled bodies or leave model_bodies empty')
        if review_entity_handle is not None and review_entity_handle not in prior_entities:
            raise ValueError(f'Unknown retained original review entity handle {review_entity_handle!r}. Available prior handles: {sorted(prior_entities)}. Use null for an entity without a prior review handle.')
        result=assess(entity,role,relations,evidence_handles,reason,requested_action,work_plane_candidate,support_geometry=support_geometry,observed=seen,
            tracked_object_ids=(r['object_id'] for r in (source_inventory or {}).get('assets',[])),
            compiled_geometry=[rows[b] for b in model_bodies],protected_entity=protected.get(review_entity_handle),review_entity_handle=review_entity_handle)
        if (work_plane_candidate or support_geometry == 'reuse_installed_face') and model_bodies:
            from .scene_support_planes import installed_support_faces
            result['installed_support_faces'] = installed_support_faces(prepared,model_bodies)
        if support_geometry == 'reuse_installed_face' and not any(
                face['world_welded'] and face['angle_to_up_rad'] < np.deg2rad(5)
                for face in result.get('installed_support_faces',{}).get('faces',())):
            raise ToolFeedbackError('Bind the existing level support body. If its height, coverage or functional edge is deficient, describe the difference observed at the object instead.')

        if supplementary:
            result['supplementary_diagnostics'] = [
                {key: row[key] for key in ('image_handle', 'image_sha256', 'origin_job', 'origin_result_sha256')}
                for row in supplementary]
        image_paths(evidence_handles)
        folder=output/'functional_relevance';folder.mkdir(exist_ok=True)
        path=folder/f'decision_{len(list(folder.glob("decision_*.json"))):03d}.json';write(path,result)
        return dict(result,decision_handle=path.stem)

    def inspect_initial_containment(container_object_id,source_object_ids):
        from .initial_containment import inspect
        if source_inventory is None:raise ValueError('A bound original source is required')
        verify()
        matches=[r for r in (inventory.get('registered_background') or {}).get('objects',[]) if r.get('object_id')==container_object_id]
        mapped={r['object_id']:r for r in bindings}
        if len(matches)!=1 or container_object_id not in mapped:raise ValueError('Choose a bound estimated container in the actual model')
        row=matches[0];mesh=Path(row['mesh_path']).resolve()
        if digest(mesh)!=row['mesh_sha256']:raise ValueError('Registered container geometry changed')
        frozen[str(mesh)]=digest(mesh)
        objects=[]
        for uid in source_object_ids:
            if uid not in source.meshes or uid not in mapped:raise ValueError('Choose original bound manipulated objects')
            path=Path(source.meshes[uid]).resolve();objects.append(dict(object_id=uid,body=mapped[uid]['body_name'],mesh=str(path),sha256=digest(path)))
        with np.load(prepared/'INITIALIZATION.npz',allow_pickle=False) as archive:
            from agent_retarget.retarget.execution import restore_integration_state
            initial=restore_integration_state(model,archive['episode_initial_state'])
        value=inspect(model,initial,mapped[container_object_id]['body_name'],mesh,row['mesh_sha256'],objects)
        folder=output/'initial_containment';folder.mkdir(exist_ok=True)
        path=folder/f'diagnostic_{len(list(folder.glob("diagnostic_*.json"))):03d}.json';write(path,value)
        frozen[str(path)]=digest(path)
        return dict(value,diagnostic_handle=path.stem)

    frame = dict(type='integer', minimum=0, maximum=count-1)
    cited = dict(type='array', minItems=1, uniqueItems=True, items=frame)
    text = dict(type='string', minLength=1)
    entity_fields=dict(entity=text, role=text, task_relevant=dict(type='boolean'),
        assessment_domain=dict(enum=['scene_geometry','source_reference_diagnostic','robot_initialization','mixed_or_unresolved']),
        status=dict(enum=['represented', 'missing', 'incorrect', 'uncertain']),
        model_bodies=dict(type='array', uniqueItems=True, items=text), evidence_frames=cited,
        geometry_function=text, explanation=text, required_change=dict(type='string'))
    if functional_method:
        from .scene_relevance import RELATIONS,VALUES
        handle_schema=dict(type=['string','null'])
        if prior_review_output is None:
            handle_schema['enum']=[*prior_entities,None]
        elif continuation_evidence is not None:
            # Continue under the original row contract, including its finite entity IDs.
            original_contract=json.loads((Path(prior_review_output)/'session/OUTPUT_CONTRACT.json').read_bytes())
            published=original_contract['properties']['entities']['items']['properties']['review_entity_handle']
            if 'enum' in published and published['enum']!=[*prior_entities,None]:
                raise ValueError('Original review entity handles no longer match the bound findings')
            handle_schema=published
        entity_fields.update(review_entity_handle=handle_schema,
            functional_relations=obj({name:dict(enum=list(VALUES)) for name in RELATIONS}))
    entity = obj(entity_fields)
    schema = obj(dict(state=dict(enum=['working', 'ready']),
        entities=dict(type='array', minItems=1, items=entity),
        initialization=obj(dict(status=dict(enum=['consistent', 'incorrect', 'uncertain']),
            evidence_frames=cited, explanation=text)),
        limitations=dict(type='array', items=text)))
    if quality:
        from .provided_scene_quality import check_schema, issues
        schema['properties']['member_checks'] = check_schema(quality.order,frame)
        schema['required'].append('member_checks')
    if measured_functions:
        schema['properties']['functional_verifier_checks'] = dict(type='array', minItems=len(measured_functions),
            maxItems=len(measured_functions), items=obj(dict(object_id=dict(enum=sorted(measured_functions)),
                relations=dict(type='array', uniqueItems=True, items=text),
                status=dict(enum=['verified','blocked','unresolved']), reason=text)))
        schema['required'].append('functional_verifier_checks')
    def accept(value, seen):
        verify()
        if measured_functions and not functional_verdicts_witnessed(value.get('functional_verifier_checks', ())):
            return False, 'Use inspect_functional_verifier before deciding each measured source relation.'
        accepted,feedback=coverage_decision(value, seen, inventory, required)
        if accepted and quality:
            try:
                issues(quality.order,value['member_checks'],
                       [r for r in seen if r.get('quality_order_sha256') == quality_order['sha256']],
                       {b['body'] for b in inventory['bodies']},
                       task_scoped=task_scoped)
            except ValueError as error:
                return False,str(error)
        if not accepted or not functional_method:return accepted,feedback
        from .scene_relevance import prior_findings
        decisions=[json.loads(p.read_text()) for p in sorted((output/'functional_relevance').glob('decision_*.json'))]
        required_handles=prior_findings(prior_entities)
        witnessed_members = {}
        if task_scoped and quality and construction_members:
            for check in value['member_checks']:
                members = construction_members.get(check['entity_id'], ())
                actual = frozenset(member['body_name'] for member in members
                                   if member['collision_geom_id_ranges'])
                if (actual and len(actual) == len(members) and actual == frozenset(check['model_bodies'])
                        and all(check['results'][key]['status'] == 'ready'
                                for key in ('working_geometry', 'placement'))):
                    witnessed_members[check['entity_id']] = (actual, set(check['frames']))
        # A repaired member's existing, independent, same-model check can also
        # answer its original work order. A different body, role or unwitnessed
        # frame still needs its own source evidence.
        witnessed_handles = set()
        for row in value['entities']:
            handle = row.get('review_entity_handle')
            prior = prior_entities.get(handle, {})
            member_key = prior.get('card_entity')
            if member_key is None:
                continue
            member = witnessed_members.get(member_key)
            if (member and row['task_relevant'] and row['status'] == 'represented'
                    and row.get('assessment_domain') == 'scene_geometry'
                    and frozenset(row['model_bodies']) == member[0]
                    and member[1].intersection(row['evidence_frames'])
                    and any(v == 'yes' for v in row['functional_relations'].values())
                    and all(row['functional_relations'].get(k) == 'yes' for k,v in
                            (prior.get('functional_relations') or {}).items() if v == 'yes')
                    and not any(d.get('review_entity_handle') == handle for d in decisions)):
                witnessed_handles.add(handle)
        if feedback_text := review_handle_feedback(required_handles, value['entities'], decisions, witnessed_handles):
            return False,feedback_text
        for row in value['entities']:
            relations=row['functional_relations']
            if any(v=='yes' for v in relations.values()) and not row['task_relevant']:
                return False,'A source-confirmed functional relation must remain task relevant.'
            # The accepted member check already cites delivered paired RGB and
            # exact compiled geometry. Prior handles, omissions and new defects
            # still require the relevance tool's explicit witness.
            if row.get('review_entity_handle') in witnessed_handles:
                continue
            if (row.get('review_entity_handle') is None and row['status'] == 'represented'
                    and row['task_relevant'] and any(frozenset(row['model_bodies']) == bodies
                                                     for bodies, _ in witnessed_members.values())):
                continue
            if feedback_text := decision_row_feedback(row, decisions):
                return False, feedback_text
        for handle in required_handles:
            if handle in witnessed_handles:
                continue
            rows=[r for r in value['entities'] if r.get('review_entity_handle')==handle]
            matching=[d for d in decisions if d.get('review_entity_handle')==handle]
            if any(v=='yes' for v in rows[0]['functional_relations'].values()) and not any(d['decision']=='retain' for d in matching):
                return False,'A confirmed original functional relation requires a retained decision.'
        tracked_bodies={r.get('body_name') for r in inventory.get('source_object_bindings',[])}
        for row in value['entities']:
            if row.get('assessment_domain')!='scene_geometry' or row['task_relevant'] or row['status']=='represented':continue
            if set(row['model_bodies']) & tracked_bodies:
                return False,'A source-tracked object cannot be omitted as unrelated.'
            matches=[d for d in decisions if d['entity']==row['entity'] and d['decision'] in ('omit_candidate','unknown')
                and d.get('review_entity_handle')==row.get('review_entity_handle')]
            if not matches:
                return False,'Call assess_scene_relevance with source evidence before a conditional omission; retain unknown risks.'
            handle=row.get('review_entity_handle')
            if handle in prior_entities:
                seen_frames={r['image_handle']:r.get('frame_index') for r in seen}
                new_frame=any(type(seen_frames.get(e['image_handle'])) is int and seen_frames[e['image_handle']] not in set(prior_entities[handle].get('evidence_frames',[]))
                    for d in matches for e in d['evidence'] if e['image_handle'] in seen_frames)
                changed_model=bool(prior_model_hashes and digest(prepared/'model.mjb') not in prior_model_hashes)
                if not (new_frame or changed_model):
                    return False,'A changed conclusion needs new source evidence or a new compiled scene and independent review.'
        return True,feedback
    if preloaded_input is not None:
        packet_path=Path(preloaded_input).resolve();packet=json.loads(packet_path.read_text())
        if packet.get('schema')!='dex-source-scene-review-input-v1' or packet.get('passed') is not None:raise ValueError('An unjudged real review-input package is required')
        if packet.get('input_sha256')!=frozen or packet.get('required_frames')!=required:raise ValueError('Prepared review images belong to another source or scene version')
        images.update(restore_image_namespace(packet['images'],'preloaded_','Original prepared input package'))
        inherited={row['record']['frame_index'] for row in images.values()}
        if len(inherited)>max_frames:raise ValueError('Prepared source frames exceed this review allowance')
        frozen[str(packet_path)]=digest(packet_path)
        frozen.update({str(row['path']):row['record']['image_sha256'] for row in packet['images']})
        write(output/'INHERITED_REVIEW_INPUT.json',dict(path=str(packet_path),sha256=digest(packet_path),images=len(images),source_frames=sorted(inherited),prior_verdict=None,not_a_model_call=True))
    if continuation_evidence is not None:
        previous=Path(prior_review_output).resolve()
        state,restored,inspect_query_count=engineering_review_evidence(previous,observations)
        prior_calls=state['model_calls']
        original_cap=json.loads((previous/'session/SESSION_POLICY.json').read_text())['max_rounds']
        if max_rounds!=original_cap-prior_calls or not 0<max_rounds or inspect_query_count>maximum_queries:
            raise ValueError('Retain the original remaining model and observation allocation')
        images.update(restored)
        frames=sorted({r['record']['frame_index'] for r in images.values()})
        if len(frames)>max_frames:raise ValueError('Inherited source frames exceed the original allowance')
        if reserve_source_frames is not None:reserve_source_frames(frames)
        context['execution_continuation']=dict(reason='Explicit host engineering continuation; retained original review, not exact resume',
            prior_model_calls=prior_calls,remaining_model_calls=max_rounds,inspect_queries_already_used=inspect_query_count,
            inspect_queries_remaining=maximum_queries-inspect_query_count,source_frames_already_seen=frames,
            completed_tools_replayed=False,substantive_answers_redrawn=False)
        write(output/'ENGINEERING_REVIEW_STATE.json',dict(images=[dict(record=r['record'],path=str(r['path'])) for r in images.values()],
            prior_output=str(previous),inspect_queries_already_used=inspect_query_count,source_frames=frames,
            completed_tools_replayed=False,substantive_answers_redrawn=False))
    elif prior_review_output is not None:
        previous=Path(prior_review_output).resolve();state=json.loads((previous/'session/SESSION.json').read_text())
        history=state['rounds'];prior_calls=state['model_calls']
        host_image_failure=state.get('error') in {'ValueError: Image evidence identity changed','ValueError: Image handles and broker attachments differ'}
        unanswered_transport=(not history and str(state.get('error','')).startswith('RuntimeError: Astra call failed'))
        if state.get('stage')!='reference.scene_review' or state.get('status')!='infrastructure_or_transport_error' or not (host_image_failure or unanswered_transport):
            raise ValueError('Only a terminated host failure or completely unanswered transport request may continue')
        prior_policy=json.loads((previous/'session/SESSION_POLICY.json').read_text())
        original_cap=prior_policy['max_rounds']
        if not 0<=len(history)<=prior_calls<original_cap or (not history and not unanswered_transport) or any(r.get('accepted_by_host') or r.get('execution',{}).get('value',{}).get('state')=='ready' for r in history):
            raise ValueError('Preserve all answers; no ready or exhausted review may be redrawn')
        if max_rounds!=original_cap-prior_calls:raise ValueError('Continuation retains every spent attempt and the original model-call cap')
        original_context=json.loads((previous/'session/CONTEXT.json').read_text())
        original_context['scene_inventory']=review_inventory_context(original_context['scene_inventory'])
        if 'geometry_view_roles' in original_context:original_context['geometry_view_roles']=model_geometry_roles(original_context['geometry_view_roles'])
        if original_context!=context:raise ValueError('Source/context changed beyond deterministic inventory representation repair')
        old_protocol=json.loads((previous/'REVIEW_PROTOCOL.json').read_text())
        if old_protocol.get('input_sha256')!=initial_input_sha256:raise ValueError('Continuation source/model/reference/numerical evidence identity changed')
        if unanswered_transport and (list((previous/'session').rglob('decision.json')) or list((previous/'session').glob('round_*/program'))):
            raise ValueError('A retained answer or any program/tool side effect cannot use unanswered transport restoration')
        if json.loads((previous/'session/OUTPUT_CONTRACT.json').read_text())!=schema:raise ValueError('Original independent review output contract changed')
        prior_files={}
        def bind(path):prior_files[str(path)]=digest(path)
        from agent_retarget import decision_call
        if unanswered_transport:
            attempts=[]
            failures={}
            for archive in sorted((previous/'session').glob('round_*/model/transport/failure_*.json')):
                failure=json.loads(archive.read_text());original=failure['original_call']
                failures[original['request_uid']]=(original,failure['error']);bind(archive)
            for call in sorted((previous/'session').glob('round_*/model/call.json')):
                ledger=json.loads(call.read_text());error=json.loads((call.parent/'error.json').read_text())
                failures[ledger['request_uid']]=(ledger,error)
            for receipt in sorted((previous/'session').glob('round_*/model/requests/*.json')):
                ledger=json.loads(receipt.read_text());folder=receipt.parent.parent
                if not ledger.get('provider_invocation_committed'):continue
                retained=failures.get(ledger.get('request_uid'))
                if (ledger.get('status')!='transport_failed' or retained is None or retained[0]!=ledger
                        or not isinstance(retained[1],dict) or 'raw_response' not in retained[1] or retained[1]['raw_response'] is not None
                        or decision_call.retry_kind(folder)!='empty_transport'):
                    raise ValueError('Representation repair requires complete receipts for only unanswered empty transport failures')
                if any((folder/name).exists() for name in ('decision.json','response.json','raw_response.txt','response_retention.json')):
                    raise ValueError('A substantive response cannot be redrawn')
                for file,field in (('input.json','input_sha256'),('prompt.txt','prompt_sha256'),('schema.json','schema_sha256'),('api_schema.json','api_schema_sha256')):
                    if digest(folder/file)!=ledger[field]:raise ValueError('Original unanswered request bytes changed')
                for file in folder.rglob('*'):
                    if file.is_file():bind(file)
                attempts.append(dict(request_uid=ledger.get('request_uid'),status=ledger['status'],usage=ledger.get('usage'),network_dispatch=ledger.get('network_dispatch')))
            if len(attempts)!=prior_calls:raise ValueError('Inherited request ledger does not match all spent attempts')
            context['unanswered_transport_attempts']=attempts
        for i,row in enumerate(history):
            folder=previous/f'session/round_{i:03d}';ledger=json.loads((folder/'model/call.json').read_text());decision_call.audit_provenance(folder/'model',ledger)
            decision=json.loads((folder/'model/decision.json').read_text());execution=json.loads((folder/'program/RESULT.json').read_text())
            if decision['program']!=row['program'] or decision['explanation']!=row['explanation'] or execution!=row['execution'] or (folder/'program/program.py').read_text()!=row['program']:raise ValueError('Prior actual answer/program/feedback changed')
            for q in (folder/'model/decision.json',folder/'model/call.json',folder/'model/raw_response.txt',folder/'model/response.json',folder/'model/prompt.txt',folder/'model/input.json',folder/'program/RESULT.json',folder/'program/program.py'):bind(q)
        for folder in (previous/'session').glob('round_*'):
            if int(folder.name.split('_')[1])>=len(history) and (folder/'model/decision.json').exists():raise ValueError('A subsequent substantive answer cannot be redrawn')
        restored=ObservationTools(manifest,previous/'observations',prompt=observation_prompt,max_queries=maximum_queries,max_frames=max_frames,resume=True)
        inspect_query_count=len(restored._events)
        for record,path in zip(restored.image_records(),restored.broker_images([r['image_handle'] for r in restored.image_records()])):
            record=dict(record);record['original_image_handle']=record['image_handle'];record['image_handle']='prior_tool_'+record['image_handle'];record['handle_scope']='Prior completed inspect_scene source result';images[record['image_handle']]=dict(record=record,path=Path(path));bind(path)
        def walk(value):
            if isinstance(value,dict):
                if value.get('kind')=='source_scene_comparison' and 'image_sha256' in value:yield value
                for item in value.values():yield from walk(item)
            elif isinstance(value,list):
                for item in value:yield from walk(item)
        for row in history:
            for record in walk(row['execution']):
                record=dict(record);path=previous/(record['image_handle']+'.jpg')
                if digest(path)!=record['image_sha256']:raise ValueError('Prior actual comparison changed')
                record['original_image_handle']=record['image_handle'];record['image_handle']='prior_tool_'+record['image_handle'];record['handle_scope']='Prior completed inspect_scene comparison';images[record['image_handle']]=dict(record=record,path=path);bind(path)
        if len({r['record']['frame_index'] for r in images.values()})>max_frames:raise ValueError('Inherited source observations exceed the original allowance')
        context['review_continuation']=dict(reason='Unanswered transport representation continuation, not an exact replay' if unanswered_transport else 'Host image handle namespace repair, not an exact transport retry or new independent review',prior_model_calls=prior_calls,remaining_model_calls=max_rounds,complete_prior_rounds=history,prior_handle_scopes=[dict(current_handle=k,original_handle=v['record'].get('original_image_handle'),scope=v['record'].get('handle_scope'),sha256=v['record']['image_sha256']) for k,v in images.items()],completed_tools_replayed=False,substantive_answers_redrawn=False)
        for name in ('SESSION.json','CONTEXT.json','TOOLS.json','OUTPUT_CONTRACT.json','SESSION_POLICY.json'):bind(previous/'session'/name)
        frozen.update(prior_files)
        context['review_continuation'].update(source_frame_limit=max_frames,source_frames_already_seen=sorted({r['record']['frame_index'] for r in images.values()}),inspect_queries_already_used=inspect_query_count,inspect_queries_remaining=maximum_queries-inspect_query_count)
        write(output/'HOST_REVIEW_CONTINUATION.json',dict(prior_output=str(previous),input_sha256=prior_files,prior_model_calls=prior_calls,remaining_model_calls=max_rounds,original_total_limit=original_cap,source_frame_union=sorted({r['record']['frame_index'] for r in images.values()}),raw_history_unchanged=True,handle_namespace_repaired=True,completed_tools_replayed=False,unanswered_transport_representation=unanswered_transport))
    if resume_checkpoint:
        first = checkpoint.load(output, initial_checkpoint, 'initial')
        if first['inputs'] != frozen:
            raise checkpoint.Pending('The restored scene reviewer needs its original compiled input identity')
        rows = restored_status['rounds']
        latest = (checkpoint.load(output,rows[-1]['host_checkpoint'],f'round_{len(rows)-1:03d}') if rows else first)
        if latest.get('functional_decisions',{}) != checkpoint.functional_decisions(output):
            raise checkpoint.Pending('Functional relevance decisions changed after the last completed review program')
        if latest['observations'] != observations.image_records():
            raise checkpoint.Pending('The source observation ledger changed after the last completed review program')
        observations.broker_images([item['image_handle'] for item in latest['observations']])
        images.update(latest['images'])
        frozen.update(latest['inputs'])
        inspect_query_count = latest['queries']
        context['inspection_allowance_at_start'] = checkpoint.read(output/'session/CONTEXT.json')['inspection_allowance_at_start']
    else:
        if preload_overview and preloaded_input is None and continuation_evidence is None:
            inspect_scene(required,'Host-preloaded complete-source overview for the independent reviewer')
        context['inspection_allowance_at_start'] = source_frame_allowance()
        if checkpoint_review:
            initial_checkpoint = checkpoint.save(output,'initial',images,observations,inspect_query_count,frozen)
    if checkpoint_review:
        context['initial_scene_checkpoint'] = initial_checkpoint
    if prepare_only:
        if not preload_overview:raise ValueError('A review input package requires actual overview images')
        packet=dict(schema='dex-source-scene-review-input-v1',status='awaiting_independent_review',passed=None,
            context=context,output_schema=schema,required_frames=required,input_sha256=frozen,
            images=[dict(record=r,path=str(path)) for r,path in zip(records(),image_paths([r['image_handle'] for r in records()]))],
            hidden_display_planes=hidden,model_calls=0,physics_executed=False,source_changed=False,
            scope='Actual original observations and new scene/initialization/kinematic/collision views, not a reviewer verdict or dynamics success')
        write(output/'REVIEW_INPUT.json',packet);return packet
    prior_protocol=(Path(prior_review_output).resolve()/'REVIEW_PROTOCOL.json') if prior_review_output is not None else None
    prior_method=(json.loads(prior_protocol.read_text()).get('method_steps') if prior_protocol is not None and prior_protocol.is_file() else None)
    spec = bind_review_protocol(output, 'scene_integrity', initial_input_sha256, inherited_model_calls=prior_calls,prior_method_steps=prior_method,
        maximum_new_calls=max_rounds, maximum_source_frames=max_frames, maximum_queries=maximum_queries)
    frozen[str(output/'REVIEW_PROTOCOL.json')] = digest(output/'REVIEW_PROTOCOL.json')
    request_calls=restored_status['model_calls'] if restored_status else 0
    def reserve_request():
        nonlocal request_calls
        if request_calls>=spec['maximum_new_model_calls']:raise ValueError('Original independent-review actual request allowance exhausted')
        if before_model_call is not None:before_model_call()
        request_calls+=1
    def functional_verdicts_witnessed(rows):
        if len(rows) != len(measured_functions) or {row['object_id'] for row in rows} != measured_functions.keys():
            return False
        for row in rows:
            measured = measured_functions[row['object_id']]
            if (set(row['relations']) != set(measured['relations']) or not row['reason'].strip()
                    or not (output/'functional_verifier_reads'/measured['receipt']['sha256']).is_file()):
                return False
        return True

    review_tools=[Tool('inspect_review_allowance',
            'Read the current shared inspection-query balance and observed frame indices. Reading the balance consumes no inspection query.',
            source_frame_allowance, obj({}), dict(type='object')),
            Tool('inspect_scene', 'Inspect original RGB/Depth and exact scene visual/collision geometry; first source frame shows actual initialization, later frames show IK reference, never executed dynamics.',
            inspect_scene, obj(dict(indices=dict(type='array', minItems=1, maxItems=8,
                uniqueItems=True, items=frame), reason=text)), dict(type='object')),
            Tool('inspect_geometry','Read at most16 actual collision geom descriptors from one known body. Shares the original three-query allowance with image inspection. The complete source/compiled numerical audit remains visible; representative context is explicitly incomplete.',
                inspect_geometry,obj(dict(body_name=dict(type='string'),start=dict(type='integer',minimum=0),count=dict(type='integer',minimum=1,maximum=16))),dict(type='object'))]
    # Historical paid sessions keep their exact tool contract; new independent
    # reviews get the same grounded material observations as the builder.
    if continuation_evidence is None:
        review_tools.append(Tool('inspect_scene_materials','Read exact installed material/UV/texture and collider inventory for tracked and background scene members. This read is not appearance approval or an inspection-query charge.',inspect_scene_materials,obj({}),dict(type='object')))
        if source_bundle is not None:
            polygon=dict(type='array',minItems=3,maxItems=48,items=dict(type='array',minItems=2,maxItems=2,items=dict(type='number',minimum=0,maximum=1)))
            review_tools.append(Tool('inspect_scene_material_roi','Compare one original ROI to the actual member projection in a delivered calibrated camera. Cyan is actual native outline; amber is your selected ROI. Includes measured overlap, no UV requirement; no source identity, hidden surface or functional certification. Shares the existing inspection-query allowance.',inspect_scene_material_roi,obj(dict(object_id=text,geom=text,comparison_handle=text,camera_name=text,polygon=polygon,reason=text)),dict(type='object')))
    if source_mating_diagnostics:
        context['source_mating_diagnostics'] = dict(findings=source_mating_diagnostics,
            instruction='Source pose discrepancies remain recorded. Inspect the same installed part pair and its sealed actual removal and seating tests before deciding function.')
    if measured_functions:
        def inspect_functional_verifier(object_id):
            if object_id not in measured_functions:
                raise ToolFeedbackError('Choose a registered function verifier subject')
            from .prelude_delivery import read
            row = measured_functions[object_id]
            payload = read(row['measurements'])
            seen = output/'functional_verifier_reads'/row['receipt']['sha256']
            seen.parent.mkdir(exist_ok=True)
            from agent_retarget.common import dump
            dump(seen, dict(object_id=object_id, measurement=row['measurements'], receipt=row['receipt']))
            return dict(binding=row, observations=payload)
        review_tools.append(Tool('inspect_functional_verifier',
            'Inspect an executed workbench verifier for this exact scene and source relation. Compare its recorded scope '
            'and physical measurements to original video before making an independent decision.',
            inspect_functional_verifier,obj(dict(object_id=dict(enum=sorted(measured_functions)))),dict(type='object')))
    if numeric is not None:
        def inspect_numerical_geometry(object_id,section,start,count):
            if digest(geometry_audit_path)!=frozen[str(Path(geometry_audit_path).resolve())]:
                raise ValueError('Frozen numerical geometry audit changed')
            return audit_measurement_page(numeric,object_id,section,start,count)

        review_tools.append(Tool('inspect_numerical_geometry',
            'Read frozen source-bound geometry audit fields or at most eight actual collision component bindings. '
            'Use the current object ID and an offset for components. This read cannot change the numerical verdict.',
            inspect_numerical_geometry,
            obj(dict(object_id=text,section=dict(enum=['surface','free_space','material','compiled_collision_components']+(['installed_contact'] if numeric.get('dexagent') else [])),
                     start=dict(type='integer',minimum=0),count=dict(type='integer',minimum=1,maximum=8))),dict(type='object')))
    if functional_method:
        from .scene_relevance import arguments
        relevance_arguments = arguments()
        relevance_arguments['properties']['review_entity_handle'] = handle_schema.copy()
        description='Cite at least one delivered original observation for each case. Delivered workbench images may be added as supplementary measurements. Assess retain, conditional omission or unknown; omission never certifies clearance. No geometry or pass is certified.'
        if continuation_evidence is not None:
            old_tools=json.loads((Path(prior_review_output)/'session/TOOLS.json').read_bytes())
            retained=next(t for t in old_tools if t['name']=='assess_scene_relevance')
            original_actions=retained['arguments']['properties']['requested_action']['enum']
            if not set(original_actions)<=set(relevance_arguments['properties']['requested_action']['enum']):
                raise ValueError('Original review action is unavailable in the current host')
            relevance_arguments['properties']['requested_action']={'enum':original_actions}
            if retained['arguments']!=relevance_arguments:
                raise ValueError('Original review tool contract changed')
            description=retained['description']
        review_tools.append(Tool('assess_scene_relevance',description,assess_scene_relevance,relevance_arguments,dict(type='object')))
        if source_inventory is not None:
            review_tools.append(Tool('inspect_initial_containment','Measure sampled source surfaces, registered container shape, actual compiled initial body frames and contacts. Envelope/void sampling does not certify a functional cavity; inspect original calibrated views and opening as well. No physics step or GT editing.',inspect_initial_containment,obj(dict(container_object_id=text,source_object_ids=dict(type='array',minItems=1,maxItems=8,uniqueItems=True,items=text))),dict(type='object')))
    workbench_inputs=lambda:{name:prepared/name for name in
        ('BINDINGS.json','SUPPORTS.json','ASSETS.json','INITIALIZATION.json','reference.npz','model.mjb') if (prepared/name).is_file()} | extra_inputs
    result = restored_status if resume_checkpoint and restored_status['status'] == 'stage_complete' else run(
        stage='reference.scene_review', context=context, tools=review_tools, resume=resume_checkpoint,
        checkpoint_after_program=(lambda i:checkpoint.save(output,f'round_{i:03d}',images,observations,inspect_query_count,frozen)) if checkpoint_review else None,
        case_inputs=workbench_inputs if source_bundle is not None else None,
        output_schema=schema, instructions=(
            AUXILIARY_REFINEMENT + ' Use retain_with_assumption for an evidenced auxiliary fit. Mark a represented and functionally adequate member ready, recording any estimated dimension in its finding. Any measured support failure or obstruction remains a geometry finding. '
            'Inspect the required whole-timeline overview first, then read inspect_review_allowance before selecting more frames or compiled geometry. When all unique frames are allocated, use the supplied observations and available geometry tools and record unresolved evidence. '
            'Build the declared source-scene geometry inventory from ORIGINAL IMAGES/assets/calibration, not just tracked IDs or the swept path. '
            'Use the exact same entity string, review_entity_handle and relations in assess_scene_relevance and the final entity row. Put source asset IDs in the explanation if they are absent from the assessed name. '
            'In entity and initialization evidence_frames cite only received source_scene_comparison frames, including earlier rounds of this review. '
            'Reference calibrated originals by handle in the explanation for additional source evidence. '
            'Assign assessment_domain explicitly. Keep scene geometry independent from source-reference and target-robot initialization diagnostics. '
            'Do not reject a shape because a reference is hard to retarget or because an overlap occurs along unchanged GT; inspect the actual mesh/frame/pose representation first. '
            'Strong source GT is immutable; never recommend smoothing, offsets or contact projection to accommodate a scene. '
            + (context['object_reset_review_contract'] + ' ' if object_reset else '')
            + ('Include manipulated objects, source-established initial/final containers and supports, and potentially significant obstacles; distinguish supported omissions from unknown relevance. ' if functional_method else 'Include manipulated objects, their initial containers, destinations, supports and obstacles, and distinguish decorations. ')
            + 'Bind each represented entity to actual model bodies. Check walls, openings, cavities, support height, '
            + ('object clearance and whether source interactions are geometrically expressible in the collision model. '
               if object_reset else
               'hand placement, clearance and whether source interactions are physically expressible in the collision model. ')
            +
            'A thin disk can support an object but cannot represent a cup cavity. Appearance alone cannot certify hidden geometry. '
            + ('For every required_prior_entity_handles entry, reassess the original relation and use its stable handle '
               'in the decision and exactly one final entity row. A negative finding keeps the same handle. '
               if context.get('required_prior_entity_handles') else '')
            + (' Read inspect_functional_verifier for each bound object. Independently verify or reject each measured relation '
               'with original RGB, source geometry and the physical result. A command receipt proves execution, not correctness. '
               'Retain conflicts with unchanged GT and distinguish a measured feasible placement from an invalid pose. '
               if measured_functions else '')
            + 'For missing/incorrect relevant entities specify the missing asset, placement/calibration or geometry evidence needed; '
            'do not invent a pose or call the scene complete because all tracked IDs are present. '
            'Do not change source intent or advise easier actions to compensate for a scene error. '
            'model_calls_remaining includes this call. Request new images while a later round can receive them. On the final call use received evidence to record the inventory, including uncertain or missing geometry and initialization findings. Return ready when the review inventory is complete, including negative findings. Return working for an incomplete inventory.'
            + (' A current, passing member_check on the exact compiled body is sufficient for a represented entity with no prior handle. Use assess_scene_relevance for omissions, failed or unresolved entities, and prior handles. ' if functional_method and task_scoped else
                ' Call assess_scene_relevance on observed entities. ' if functional_method else '')
            + ('Apply scene_evidence_scopes: retain uncertainty; a source-supported common plane may represent the work surface, without inventing an unobserved destination.' if functional_method else '')),
        output=output/'session', accept=accept, image_records=records, image_paths=image_paths,
        max_rounds=original_cap if continuation_evidence is not None else spec['maximum_new_model_calls'],
        program_wall_s=spec['program_wall_s'], before_model_call=reserve_request,
        max_transport_retries=(json.loads((Path(prior_review_output).resolve()/'session/TRANSPORT_POLICY.json').read_text())['maximum_extra_requests_per_logical_round'] if continuation_evidence is not None else 0),
        **(dict(continuation_from=Path(prior_review_output).resolve()/'session',continuation_evidence=continuation_evidence)
            if continuation_evidence is not None else {}))
    verify()
    value = result.get('value') or {}
    inventory_complete=result['status']=='stage_complete'
    provisional=[];provisional_round=None
    if not inventory_complete:
        from .session_continuation import round_folder
        known={r['body'] for r in inventory['bodies']}
        for row in reversed(result.get('rounds',[])):
            execution=row['execution'];partial=execution.get('value')
            if not execution.get('ok') or not isinstance(partial,dict):continue
            folder=round_folder(output/'session',row['round'])
            request=json.loads((folder/'model/input.json').read_text())
            witnessed={r['frame_index'] for r in request['context']['attached_images']
                if r.get('kind')=='source_scene_comparison'}
            provisional=[r for r in geometry_findings(partial) if r.get('evidence_frames')
                and set(r['evidence_frames'])<=witnessed and set(r.get('model_bodies',[]))<=known]
            provisional_round=row['round'];break
    if mating_binding and not audit_in_session:
        # Preserve the exact historical reviewer session. Host findings still govern publication.
        numeric_gaps.extend(review_gaps(mating_report, approximate_members=approximate_members))
        frozen[mating_binding['path']] = mating_binding['sha256']
    gaps = geometry_findings(value)+numeric_gaps+protected_geometry_findings(protected,inventory,value)
    functional_decisions = value.get('functional_verifier_checks', ())
    if measured_functions:
        from .prelude_functional_verifier import approvals_passed
        if not functional_verdicts_witnessed(functional_decisions) or not approvals_passed(measured_functions, functional_decisions):
            for uid, evidence in measured_functions.items():
                verdict = next((row for row in functional_decisions if row['object_id']==uid), {})
                if verdict.get('status')=='verified' and functional_verdicts_witnessed(functional_decisions):
                    continue
                gaps.append(dict(entity=uid,role='Functional interface',task_relevant=True,
                    assessment_domain='scene_geometry',status='uncertain',
                    model_bodies=[numeric['objects'][uid]['body']],evidence_frames=evidence['frames'],
                    geometry_function='Confirm the source function on the compiled candidate.',
                    explanation=verdict.get('reason') or 'Compiled workbench evidence awaits an independent conclusion.',
                    required_change='Resolve the uncovered source relation with a same-model measurement.'))
        for row in measured_functions.values():
            seen = output/'functional_verifier_reads'/row['receipt']['sha256']
            if seen.is_file():
                frozen[str(seen)] = digest(seen)
    if inventory_complete and quality:
        gaps.extend(issues(quality.order,value['member_checks'],
            [r for r in records() if r.get('quality_order_sha256') == quality_order['sha256']],
            {b['body'] for b in inventory['bodies']},
            task_scoped=task_scoped))
    for row in provisional:
        if row not in gaps:gaps.append(row)
    # Keep historical reviewers' signed output while coalescing new repair work.
    if construction_first and prior_review_output is None:
        gaps = distinct_reconstruction_requests(gaps)
    geometry_passed=bool(result['status'] == 'stage_complete' and not gaps)
    initialization_passed=(not initialization_failures and value.get('initialization',{}).get('status')=='consistent'
                           if live_original else None)
    passed=geometry_passed and (not live_original or initialization_passed is True)
    decision_files=sorted((output/'functional_relevance').glob('decision_*.json')) if functional_method else []
    decision_records=[dict(path=str(p),sha256=digest(p),decision=json.loads(p.read_text())) for p in decision_files]
    frozen.update({row['path']:row['sha256'] for row in decision_records})
    report = dict(schema='dex-source-scene-coverage-v2', status=result['status'], passed=passed,
        geometry_coverage_passed=geometry_passed, geometry_acceptance_independent_of_reference_and_execution=True,
        initialization_passed=initialization_passed, initialization_failures=initialization_failures,
        required_numerical_geometry_measurements=require_numeric_geometry,numerical_geometry_findings=numeric_gaps,
        numerical_geometry_evidence=dict(path=str(Path(geometry_audit_path).resolve()),sha256=digest(geometry_audit_path)) if geometry_audit_path is not None else None,
        reference_diagnostics=[r for r in value.get('entities', []) if r.get('assessment_domain') in ('source_reference_diagnostic','mixed_or_unresolved')],
        initialization_review=value.get('initialization'), initialization_is_not_geometry_acceptance=True,
        inventory_complete=inventory_complete,
        inventory_scope='Completed witnessed reviewer inventory' if inventory_complete else 'Incomplete initial review; retained witnessed findings and numerical gaps are reconstruction hypotheses, not a complete scene inventory',
        provisional_findings=provisional,provisional_source_round=provisional_round,
        review=value, reconstruction_requests=gaps, scene_revision_required=bool(gaps or initialization_passed is False),
        functional_scene_decisions=decision_records,
        input_sha256=frozen, session_sha256=digest(output/'session/SESSION.json'),
        images=[r['record'] for r in images.values()], hidden_display_planes=hidden,
        source_changed=False, physics_executed=False, gt_metrics=False,
        scope='Source-scene geometry review; source-reference and robot-initialization diagnostics are separate, no trajectory/dynamics success judgment',
        model_calls=result['model_calls'] if continuation_evidence is not None else prior_calls+result['model_calls'],prior_model_calls=prior_calls,
        continuation_model_calls=result['model_calls']-prior_calls if continuation_evidence is not None else result['model_calls'],model_call_limit=prior_calls+max_rounds,
        source_frame_limit=max_frames,source_frame_union=sorted({r['frame_index'] for r in records()}),
        review_protocol=dict(path=str(output/'REVIEW_PROTOCOL.json'),sha256=digest(output/'REVIEW_PROTOCOL.json')))
    if measured_functions:
        from .prelude_delivery import bind
        report['functional_verifier_evidence'] = dict(measurements=measured_functions, decisions=functional_decisions,
            independent_reads={uid:bind(path) for uid,row in measured_functions.items()
                if (path := output/'functional_verifier_reads'/row['receipt']['sha256']).is_file()})
    if object_reset:
        report['prelude_object_reset'] = object_reset
    if source_mating_diagnostics:
        report['source_mating_diagnostics'] = source_mating_diagnostics
    if mating_binding:
        report['installed_mating_geometry'] = mating_binding
    if quality:
        report['source_scene_quality'] = quality_order
        report['finish_notes'] = [dict(entity_id=row['entity_id'], **row['results']['visible_finish'])
                                  for row in value.get('member_checks', [])
                                  if row['results']['visible_finish']['status'] != 'ready']
    if pair_context is not None:
        report['functional_pair_evidence']=dict(order=functional_pair_order,
            current_candidate_model_sha256=pair_context['current_candidate_model_sha256'],
            current_geometry_audit_sha256=pair_context['current_geometry_audit_sha256'],
            components=pair_context['components'],evidence_scope=pair_context['evidence_scope'])
    write(output/'SCENE_REVIEW.json', report)
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    for name in ('manifest', 'prepared', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    result = review(**vars(args))
    print(json.dumps({k: result[k] for k in ('status', 'passed', 'scene_revision_required')}))
