"""Close scene acceptance in the Prelude owner without a second model session."""
import json
from pathlib import Path

from .prelude_delivery import bind, dump, read

KIND = 'prelude_owner_functional_acceptance'
PLACEMENT_LIMIT_M = 0.05



def source_to_episode_displacement(model, prepared, operation, members):
    """Measure already integrated reset displacement before the ordinary stability hold."""
    import numpy as np
    from agent_retarget.retarget.execution import restore_integration_state
    from agent_retarget.scene_init.pipeline import body_transforms
    from .prelude_scene_scope import scope_by_id

    approved = scope_by_id(operation.card)
    active = {uid for uid, value in approved.items()
              if value['relevance'] in ('tracked_target', 'passive_dynamic', 'fixed_physical')}
    if not active:
        return {}
    with np.load(Path(prepared)/'INITIALIZATION.npz', allow_pickle=False) as saved:
        source, episode = [body_transforms(model, restore_integration_state(model, saved[key]))
                           for key in ('source_initial_state', 'episode_initial_state')]
    result = {}
    for uid in sorted(active & members.keys()):
        for member in members[uid]:
            bid = member['body_id']
            vector = episode[bid, :3, 3] - source[bid, :3, 3]
            result[member['object_id']] = dict(entity_id=uid, body=member['body_name'],
                translation_m=float(np.linalg.norm(vector)), world_displacement_m=vector.tolist(),
                start_world_m=source[bid, :3, 3].tolist(), settled_world_m=episode[bid, :3, 3].tolist())
    return result

def mating_receipt(verdict):
    """Reuse only the physical measurement covered by this published decision."""
    found=verdict.get('installed_mating_geometry')
    if found and verdict.get('input_sha256',{}).get(found['path'])==found['sha256']:
        return found
    return None


def accept(publication, numeric_path, output, *, owner=None, functional_verifiers=(),
           check_source_interfaces=False, retained_pair=None, owner_signoff=None):
    """Use bound source and physical evidence to return acceptance or specific findings."""
    import mujoco

    from agent_retarget.retarget.source_bundle import inspection_scene_context
    from agent_retarget.retarget.stage_source import load
    from agent_retarget.scene_init.dexagent_admission import validate_installed_inputs
    from .pair_mating_evidence import installed_audit, review_gaps
    from .prelude_construction import compiled_members, missing_member_orders
    from .prelude_functional_verifier import separate_raw_mating_findings, unresolved_geometry, verified
    from .prelude_semantic_handoff import SourceOperation
    from .scene_review import (
        distinct_reconstruction_requests, measure_initialization_hold,
        numerical_geometry_findings, prelude_object_reset_scope,
    )

    prepared, output = Path(publication['prepared']).resolve(), Path(output).resolve()
    manifest = Path(publication['manifest'])
    operation = SourceOperation(publication['source_task_card'],manifest)
    names = ('model.mjb','INITIALIZATION.npz','INITIALIZATION.json','BINDINGS.json','protocol.json',
             'INPUT_ADMISSION.json','SCENE_MEMBERSHIP.json')
    frozen = {str(prepared/name):bind(prepared/name)['sha256'] for name in names}
    if any(publication['input_sha256'].get(path)!=signature for path,signature in frozen.items()):
        raise ValueError('The Prelude owner must verify its actual published model and reset')
    for ref in (operation.binding,bind(manifest)):
        if publication['input_sha256'].get(ref['path'])!=ref['sha256']:
            raise ValueError('The scene owner result has a different source card or original frame manifest')
        frozen[ref['path']]=ref['sha256']
    scope=prelude_object_reset_scope(prepared,frozen)
    if not scope:
        raise ValueError('Prelude owner acceptance requires the robot-free compiled scene')
    if owner_signoff is not None and owner is None:
        raise ValueError('A scene sign-off requires the request of the active Prelude owner')
    if owner is not None:
        if bind(owner['path'])!=owner:
            raise ValueError('The case owner input or checkpoint changed')
        frozen[owner['path']]=owner['sha256']
    path=output/'SCENE_REVIEW.json'
    numeric = bind(numeric_path)
    if path.is_file():
        previous=read(bind(path))
        prior_seals = [entry['receipt'] for entry in previous.get('functional_verifier_evidence',{}).get('measurements',{}).values()]
        if (previous.get('prelude_object_reset')!=scope or previous.get('numerical_geometry_evidence')!=numeric
                or previous.get('owner')!=(owner or operation.binding)
                or sorted(prior_seals,key=lambda x:x['path'])!=sorted(functional_verifiers,key=lambda x:x['path'])
                or (check_source_interfaces and 'source_interface_measurements' not in previous)
                or previous.get('owner_signoff') != owner_signoff
                or not verify_owner_record(previous)):
            raise ValueError('The retained owner decision belongs to a different model, reset or evidence')
        return previous
    source = load(publication['bundle'])
    model = mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
    if model.nu or any(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,side+'_palm') >= 0
                       for side in ('left','right')):
        raise ValueError('Prelude owner acceptance requires the robot-free compiled scene')
    report = read(numeric)
    if not report.get('dexagent') or report.get('source_task_card') != operation.binding:
        raise ValueError('Use actual DexAgent-scale numerical evidence for the same source')
    validate_installed_inputs(report,prepared)
    frozen[numeric['path']]=numeric['sha256']
    numerical = numerical_geometry_findings(report)
    measured, evidence = verified(functional_verifiers,prepared,operation,report,source.original_source_id)
    frozen.update(evidence)
    pair, mating = installed_audit(source,prepared,output,report['profile'],
                                   operation=operation,retained=retained_pair)
    pair_gaps = review_gaps(mating) if mating else []
    if pair:
        frozen[pair['path']]=pair['sha256']
    pair_gaps, diagnostics = separate_raw_mating_findings(pair_gaps,measured,operation,installed_audit=mating)
    members = compiled_members(operation,prepared,model)
    findings = unresolved_geometry(numerical,measured)+pair_gaps
    findings.extend(missing_member_orders(operation,prepared,source.meshes,compiled=members))
    bindings, _ = inspection_scene_context(prepared)
    # Match the Stage 2 verifier's endpoint drift and orientation limits, but
    # restore this project's actual installed integration state and mechanisms.
    hold = measure_initialization_hold(model,prepared,bindings,2.0,maximum=False)
    initial_failures = [
        dict(object_id=uid, settling_s=hold['settling_s'], **row['settling'])
        for uid,row in hold['object_motion'].items()
        if row['settling']['translation_m']>=.05 or row['settling']['rotation_deg']>=30.
    ]
    bodies = {row['object_id']:row['body_name'] for row in bindings}
    initial_placement = source_to_episode_displacement(model,prepared,operation,members)
    for uid, placement in initial_placement.items():
        if placement['translation_m'] >= PLACEMENT_LIMIT_M:
            findings.append(dict(entity=placement['entity_id'],role='Source initial support',task_relevant=True,
                assessment_domain='scene_geometry',status='incorrect',model_bodies=[placement['body']],
                evidence_frames=[0],geometry_function='Preserve the source placement while the object settling state is established',
                explanation='The object moved beyond the Stage 2 placement scale before the episode began.',
                required_change='Check actual initial contact and support in the source pose. Preserve released RGB and GT.',
                source_to_settled_displacement=placement))
    for failure in initial_failures:
        uid=failure['object_id']
        findings.append(dict(entity=uid,role='Source initial support',task_relevant=True,
            assessment_domain='scene_geometry',status='incorrect',model_bodies=[bodies[uid]],evidence_frames=[0],
            geometry_function='Stable source initial placement and physical support',
            explanation='Actual settled object displacement or inclination exceeds the DexAgent Stage 2 verifier scale.',
            required_change='Use the current model to locate the unsupported object or obstruction and retain successful assets.',
            measured_initialization=failure))
    for uid,row in measured.items():
        if owner_signoff is None and not row['evidence_available']:
            findings.append(dict(entity=uid,role='Functional interface',task_relevant=True,
                assessment_domain='scene_geometry',status='uncertain',model_bodies=[bodies[uid]],evidence_frames=row['frames'],
                geometry_function='Verified scene function',explanation='The submitted workbench trial did not pass.',
                required_change='Address the measured functional failure in the retained case workbench.'))
    source_interfaces = []
    if check_source_interfaces:
        from .prelude_vessel_wall import check
        source_interfaces = check(operation,model,prepared,members)
        for measured_wall in source_interfaces:
            if measured_wall['payload_sized_sidewall_gap']:
                findings.append(dict(entity=measured_wall['entity'],role='Receiver working surface',
                    task_relevant=True,assessment_domain='scene_geometry',status='incorrect',
                    model_bodies=[measured_wall['holder']],evidence_frames=measured_wall['source_frames'],
                    geometry_function=measured_wall['source_statement'],
                    explanation='The enabled collision wall has payload-scale side gaps at multiple working heights.',
                    required_change='Patch the sidewall in its original local frame. Preserve mouth clearance, bottom support and visual assets.',
                    source_relation_id=measured_wall['relation_id'],compiled_interface_measurement=measured_wall))
    findings = distinct_reconstruction_requests(findings)
    if any(bind(path)['sha256']!=signature for path,signature in frozen.items()):
        raise ValueError('The owner scene or its evidence changed during acceptance')
    passed = not findings and (owner_signoff is None or bool(owner_signoff))
    status = ('stage_complete' if passed else
              'construction_required' if findings else 'owner_signoff_pending')
    result = dict(schema='dex-source-scene-coverage-v2',scene_acceptance_kind=KIND,
        status=status,
        owner=owner or operation.binding,source=source.original_source_id,model_calls=0,
        independent_review_executed=False,inventory_complete=True,passed=passed,
        geometry_coverage_passed=passed,initialization_passed=not initial_failures and
        all(p['translation_m']<PLACEMENT_LIMIT_M for p in initial_placement.values()),
        initialization_failures=initial_failures,initialization_measurements=hold,
        source_initialization_placement=dict(limit_m=PLACEMENT_LIMIT_M,measurements=initial_placement,physics_steps=0),
        scene_revision_required=not passed,
        input_sha256=frozen,numerical_geometry_evidence=numeric,required_numerical_geometry_measurements=True,
        numerical_geometry_findings=numerical,installed_mating_geometry=pair,
        prelude_object_reset=scope,source_mating_diagnostics=diagnostics,
        reconstruction_requests=findings,compiled_construction_members=members,
        review=dict(initialization={'status':'consistent' if (not initial_failures and
                        all(p['translation_m']<PLACEMENT_LIMIT_M for p in initial_placement.values())) else 'incorrect'},
                    accepted_by='Prelude owner and executable scene checks',
                    source_reference_unchanged=True),images=[],
        scope='Scene geometry and task-relevant object feasibility in the Prelude owner. No additional model reviewer.',
        source_changed=False,physics_executed=True,gt_metrics=False)
    if owner_signoff is not None:
        result['owner_signoff'] = owner_signoff
    if check_source_interfaces:
        result['source_interface_measurements'] = source_interfaces
    if measured:
        result['functional_verifier_evidence']=dict(measurements=measured)
    dump(path,result)
    return result


def verify_owner_record(record):
    if (record.get('scene_acceptance_kind')!=KIND or record.get('model_calls')!=0
            or record.get('independent_review_executed') is not False
            or not record.get('prelude_object_reset') or not record.get('owner')):
        return False
    return all(bind(path)['sha256']==signature for path,signature in record['input_sha256'].items())
