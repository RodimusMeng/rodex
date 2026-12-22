"""Publish sealed native execution and the actual process exit witness."""
from pathlib import Path
import fcntl
import json
import os
import tempfile
import time

from agent_retarget.common import digest, dump


def record_exit(case, returncode, command, *, wait_witness=None):
    """Host callback after Popen.wait, or its archived lease wait receipt."""
    case=Path(case).resolve()
    if type(returncode) is not int or not case.is_dir():
        raise ValueError('An actual process return code and existing task are required')
    path=case/'provenance/PROCESS_EXIT.json'
    value=dict(case=str(case),returncode=returncode,command=list(command),source='host_after_process_wait')
    if wait_witness is not None:
        wait_witness=Path(wait_witness).resolve()
        waited=json.loads(wait_witness.read_text())
        if waited.get('state') not in ('complete','failed') or waited.get('returncode')!=returncode:
            raise ValueError('A live or inconsistent lease cannot certify process termination')
        value.update(source='archived_host_lease_after_process_wait',
            wait_witness=str(wait_witness),wait_witness_sha256=digest(wait_witness))
    if path.exists():
        if json.loads(path.read_text())!=value:raise ValueError('Process exit evidence cannot be overwritten')
    else:dump(path,value)
    return path


def _alias(source, destination):
    """Keep frozen paths intact; a hard link does not duplicate media storage."""
    source, destination=Path(source),Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if not destination.is_file() or digest(destination)!=digest(source):
            raise ValueError('Existing canonical artifact conflicts with the sealed stage')
        return
    fd,name=tempfile.mkstemp(prefix=destination.name+'.',suffix='.partial',dir=destination.parent)
    os.close(fd);temporary=Path(name);temporary.unlink()
    try:
        try:os.link(source,temporary)
        except OSError:temporary.symlink_to(os.path.relpath(source,destination.parent))
        os.replace(temporary,destination)
    finally:
        if temporary.exists() or temporary.is_symlink():temporary.unlink()


def _bind_execution_contacts(execution_dir, receipt, bound):
    from ..retarget.contact_evidence import ReplayContacts

    signed = receipt['input_sha256']
    bindings = {}
    if 'CONTACTS.json' in signed:
        path = execution_dir/'CONTACTS.json'
        bindings = (ReplayContacts(path, signed['CONTACTS.json']).bindings if ReplayContacts.is_indexed(path)
                    else {str(path): signed['CONTACTS.json']})
        for member, signature in bindings.items():
            bound(member, expected_sha256=signature)
    if 'OPERATION_CONTACTS.json' in signed:
        bound(execution_dir/'OPERATION_CONTACTS.json', expected_sha256=signed['OPERATION_CONTACTS.json'])
    return bindings


def _native_evidence(flow, bound, *, task_path=None, verified_inputs=None):
    path = flow.get('native_dynamics_result')
    if not path or not Path(path).is_file():
        if flow['status']=='native_dynamics_complete':
            raise ValueError('Completed native dynamics has no result artifact')
        return None, False, None, None
    result = bound(path)
    report = json.loads(result.read_text())
    execution_dir = result.parent/'execution'
    execution = json.loads(bound(execution_dir/'EXECUTION.json').read_text())
    if report['execution'] != execution:
        raise ValueError('Native result and replay report disagree')
    if (report.get('source_review') or {}).get('schema') == 'native-owner-source-assessment-v1':
        if flow['status'] != 'native_dynamics_complete':
            return result, False, None, None
        from .native_publication import bound_file, verify_completed_stage
        stage = bound(flow['native_operation_cycle']).parent
        native_input = json.loads(bound(stage/'NATIVE_DYNAMICS_INPUT.json').read_text())
        edges = [edge for edge in flow['edges'] if edge['destination'] == 'native_dynamics']
        if len(edges) != 1 or task_path is None or verified_inputs is None:
            raise ValueError('Owner publication requires its original task and kinematic handoff')
        edge = dict(path=edges[0]['artifact'], sha256=edges[0]['sha256'])
        if delivery := native_input.get('kinematic_delivery'):
            if edge != delivery:
                raise ValueError('The task flow points to another kinematic delivery')
            handoff = json.loads(bound_file(delivery).read_text())['prelude_input']
        else:
            handoff = edge
        reference = bound_file(handoff)
        if handoff['sha256'] != native_input['reference_sha256']:
            raise ValueError('The task flow points to another source reference')
        verified = verify_completed_stage(task_path, reference, stage)
        if (verified['native_result'] != dict(path=str(result), sha256=digest(result)) or
                not verified.get('owner_semantic_acceptance') or flow.get('source_review_outcome') != 'preserved'):
            raise ValueError('The task flow does not match the original owner selection')
        verified_inputs.update(verified['input_sha256'])
        return result, True, None, None
    if flow.get('native_operation_status'):
        round_file = bound(result.parent/'OPERATION_ROUND.json')
        operation_round = json.loads(round_file.read_text())
        for entry in [operation_round['result'], operation_round['trial_input'],
                      *operation_round['phase_measurement_files'],
                      operation_round['contact_report'], operation_round['source_review']]:
            if entry is not None and digest(bound(entry['path'])) != entry['sha256']:
                raise ValueError('Native operation round evidence changed')
        trial_input = json.loads(Path(operation_round['trial_input']['path']).read_text())
        preflight = trial_input['preflight']
        if (digest(bound(preflight['path'])) != preflight['sha256'] or
                operation_round['result']['sha256'] != digest(result) or
                bool(operation_round['ready']) != (flow['native_operation_status'] == 'verified')):
            raise ValueError('Native operation result does not match the staged preflight and verdict')
    for name in ('model.mjb','execution.npz','protocol.json'):
        bound(execution_dir/name, expected_sha256=execution['input_sha256'][name])
    contact_bindings = _bind_execution_contacts(execution_dir, execution, bound)
    complete = bool(execution['full_source_coverage'] and execution['independently_replayed']
                    and execution['replay']['verified'] and not execution['failure'])
    if flow['status']=='native_dynamics_complete' and not complete:
        raise ValueError('Completed native dynamics requires verified full replay')
    if not complete or report.get('source_review') is None:
        return result, complete, None, None
    review_dir = result.parent/'source_review'
    review = json.loads(bound(review_dir/'SOURCE_REVIEW.json').read_text())
    if review != report['source_review'] or review['outcome'] != flow.get('source_review_outcome'):
        raise ValueError('Native source review does not match the task')
    video = bound(review_dir/'media/result.mp4')
    seal = bound(review_dir/'media/VIDEO_SOURCE.json')
    media = json.loads(seal.read_text())
    for name in ('EXECUTION.json','model.mjb','execution.npz','protocol.json'):
        path = execution_dir/name
        if review['input_sha256'].get(str(path))!=digest(path):
            raise ValueError('Native review does not bind the actual execution')
    if len(contact_bindings) > 1 and any(review['input_sha256'].get(path) != sha
                                         for path, sha in contact_bindings.items()):
        raise ValueError('Native review does not bind the signed endpoint archive and its members')
    from .review_protocol import source_outcome
    if (review['input_sha256'].get(str(video))!=digest(video)
            or review['input_sha256'].get(str(seal))!=digest(seal)
            or media['video_sha256']!=digest(video)
            or media['execution_sha256']!=execution['input_sha256']['execution.npz']
            or source_outcome(review)!=review['outcome']):
        raise ValueError('Native review does not bind the replay video')
    return result, complete, video, seal


def publish(case, *, process_exit=None):
    case=Path(case).resolve()
    flow_path=case/'provenance/DATAFLOW.json'
    if not flow_path.exists():flow_path=case/'DATAFLOW.json'
    flow=json.loads(flow_path.read_text())
    if flow['status']=='running':
        raise ValueError('A live/incomplete task cannot publish a final result')
    if flow.get('execution_route') != 'native_dynamics':
        raise ValueError('Publication requires the native dynamics route')
    task_path=case/'provenance/TASK.json'
    if not task_path.exists():task_path=case/'TASK.json'
    task=json.loads(task_path.read_text())
    if not task.get('name','').strip():raise ValueError('A result requires its actual task name')
    process_exit=Path(process_exit) if process_exit is not None else case/'provenance/PROCESS_EXIT.json'
    if not process_exit.is_file():raise ValueError('Actual process termination must be verified before publication')
    started=time.monotonic()
    (case/'provenance').mkdir(exist_ok=True)
    with (case/'provenance/publication.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        hashes={str(p):digest(p) for p in (flow_path,task_path)}
        cost_path=case/'provenance/COST.json'
        if cost_path.is_file():
            cost=json.loads(cost_path.read_text())
            if flow.get('cost')!=cost['summary']:raise ValueError('Published cost and task summary differ')
            hashes[str(cost_path)]=digest(cost_path)
            for path,signature in cost['input_sha256'].items():
                if digest(path)!=signature:raise ValueError('Underlying cost evidence changed')
                hashes[path]=signature
        def bound(path, *, expected_sha256=None):
            path=Path(path).resolve()
            if not path.is_relative_to(case) or not path.is_file():
                raise ValueError('Published stage artifacts must belong to this case')
            signature = digest(path)
            if expected_sha256 is not None and signature != expected_sha256:
                raise ValueError(f'Native replay artifact changed: {path.name}')
            hashes[str(path)] = signature
            return path
        path=bound(process_exit);exit_record=str(path.relative_to(case));ended=json.loads(path.read_text())
        if Path(ended['case']).resolve()!=case or type(ended['returncode']) is not int:
            raise ValueError('Process exit witness belongs to another case')
        code=ended['returncode']
        if ended.get('wait_witness'):
            witness=Path(ended['wait_witness'])
            if digest(witness)!=ended['wait_witness_sha256']:
                raise ValueError('Archived host wait evidence changed')
            hashes[str(witness)]=digest(witness)
        native_result, native_complete, native_video, native_seal = _native_evidence(
            flow, bound, task_path=task_path, verified_inputs=hashes)
        expected_failure=flow['status'] in ('reference_failed','native_dynamics_incomplete')
        process_ok=code==0 or (code==1 and expected_failure)
        known_status=flow['status']=='native_dynamics_complete' or expected_failure
        error=not known_status or not process_ok
        from .cost import record_recomputation
        recompute_path=record_recomputation(case)
        recompute=None
        if recompute_path is not None:
            recompute=json.loads(recompute_path.read_text())
            hashes[str(recompute_path)]=digest(recompute_path)
            hashes.update(recompute['input_sha256'])
        result_path=case/'metrics/RESULT.json';publication=case/'provenance/PUBLICATION.json'
        prior=json.loads(publication.read_text()) if publication.exists() else None
        if prior:
            if prior['input_sha256']!=hashes or prior['publisher_sha256']!=digest(__file__):
                raise ValueError('Published task evidence changed; use an explicit new publication version')
            for path,signature in prior['output_sha256'].items():
                if digest(path)!=signature:raise ValueError('Canonical published artifact changed')
            return json.loads(result_path.read_text())
        if native_video is not None:
            _alias(native_video,case/'videos/result.mp4')
            _alias(native_seal,case/'videos/VIDEO_SOURCE.json')
        result=dict(schema='dex-rua-case-result-v1',name=task['name'],pipeline_status=flow['status'],
            offline_repair_status=flow.get('offline_repair_status'),
            retarget_execution_outcome=flow.get('retarget_execution_outcome'),
            source_review_outcome=flow.get('source_review_outcome'),
            retarget_conditioning=flow.get('retarget_conditioning'),
            published_reference=flow.get('published_reference'),
            library_attribution=flow.get('library_attribution'),
            algorithm='native_dynamics',
            evidence_scope=task.get('evidence_scope','RUA task'),
            entries=[],canonical_execution_entry=None,
            canonical_selection='The recorded native reference and verified independent replay',
            offline_repair_result=None,
            execution_artifacts_complete=native_complete,process_exit_verified=code is not None,
            process_returncode=code,process_exit_record=exit_record,infrastructure_or_execution_error=error,
            delivery_complete=bool(process_ok and not error and native_complete),
            stage_goal_complete=False,
            task_success=flow.get('task_success'),whole_architecture_complete=False,
            reference_truth='Original-reference tracking and estimated-reference tracking remain separate; robot IK is not human GT',
            canonical_video='videos/result.mp4' if native_video is not None else None,
            dataflow=str(flow_path.relative_to(case)),end_to_end_wall_s=flow.get('end_to_end_wall_s'),
            cost=flow.get('cost'),
            recomputation_cost= None if recompute is None else recompute['summary'],
            recomputation_cost_record=None if recompute_path is None else str(recompute_path.relative_to(case)),
            max_recoveries=task.get('max_recoveries',1 if task.get('recovery') else 0),
            recovery_attempts=flow.get('recovery_attempts',[]),recovery_stop_reason=flow.get('recovery_stop_reason'),
            cost_scope='Task wall clock includes its actual stages; cached upstream preparation remains separately attributed in task inputs',
            publication_wall_s=time.monotonic()-started,scientific_values_modified=False)
        result['native_dynamics_result']=str(native_result.relative_to(case)) if native_result else None
        dump(result_path,result)
        outputs=[result_path]+([case/'videos/result.mp4',case/'videos/VIDEO_SOURCE.json'] if result['canonical_video'] else [])
        dump(publication,dict(schema='dex-rua-publication-v1',input_sha256=hashes,
            publisher_sha256=digest(__file__),output_sha256={str(p):digest(p) for p in outputs},
            original_stage_paths_preserved=True,metrics_and_controls_unchanged=True))
        return result
