"""Publish sealed staged results without moving or rewriting their evidence.

Legacy tasks publish the last complete retarget execution in chronological
order. Offline repair publishes the exact frozen public selection, retaining
the baseline and every rejected candidate as separate entries. A process-exit witness is separate from a solver
result; a later crash cannot be hidden by an earlier successful RESULT file.
"""
from pathlib import Path
import fcntl
import json
import math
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


def _native_evidence(flow, bound):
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


def _offline_selection(case, flow, rows, bound):
    """Bind an already made public choice; never select using private scores."""
    selection = flow['offline_repair_result']
    if not isinstance(selection, dict):
        raise ValueError('Offline repair selection must be a frozen result')
    records = [stage for stage in flow.get('stages', []) if
               stage.get('stage') == 'offline_repair' and stage.get('artifact')]
    if not records:
        raise ValueError('Offline selection lacks its frozen repair result artifact')
    matching = []
    for record in records:
        path = bound(record['artifact'])
        if record.get('sha256') != digest(path):
            raise ValueError('Frozen offline repair result changed')
        if json.loads(path.read_text()) == selection:
            matching.append(path)
    if len(matching) != 1:
        raise ValueError('Dataflow does not identify exactly one frozen offline result')
    selected = Path(selection['selected_candidate']).resolve()
    baseline = Path(selection['baseline_candidate']).resolve()
    if any(not p.is_relative_to(case) or not p.is_dir() for p in (selected, baseline)):
        raise ValueError('Offline selected and baseline candidates must belong to this case')
    if flow.get('selected_candidate') and Path(flow['selected_candidate']).resolve() != selected:
        raise ValueError('Task and repair disagree about the selected candidate')
    entries = [(i, row) for i, row in enumerate(rows) if row['stage'] == 'independent_evaluation'
               and row['complete']]
    matches = [(i, row) for i, row in entries if
               (case/row['metrics']).resolve().parent.parent == selected]
    if len(matches) != 1 or not any((case/row['metrics']).resolve().parent.parent == baseline
                                   for _, row in entries):
        raise ValueError('Offline choice requires actual complete selected and baseline evaluation evidence')
    index, row = matches[0]
    public = selection.get('selected_public_selection', {})
    agreement = row.get('provided_reference_agreement') or row.get('estimated_reference_agreement')
    if (public.get('private_gt_used') is not False or public.get('official_task_success') is not None
            or type(public.get('physical_valid')) is not bool
            or (public.get('source_review_passed') is not None and type(public['source_review_passed']) is not bool)
            or public['physical_valid'] != row['physical_valid']
            or public['source_review_passed'] != row.get('source_video_review_passed')
            or not isinstance(agreement, dict)):
        raise ValueError('Frozen public selection differs from selected execution metrics')
    for key in ('mean_position_m', 'mean_rotation_rad'):
        value = public.get(key)
        if (type(value) not in (float, int) or not math.isfinite(value) or value < 0
                or value != agreement.get(key)):
            raise ValueError('Frozen public tracking agreement differs from selected execution metrics')
    review_path = selected/'source_review/SOURCE_REVIEW.json'
    if review_path.is_file():
        review = json.loads(bound(review_path).read_text())
        if review.get('passed') != public['source_review_passed']:
            raise ValueError('Selected source review and frozen choice disagree')
        for path, signature in review['input_sha256'].items():
            if digest(path) != signature:
                raise ValueError('Selected original-source review changed')
    elif public['source_review_passed'] is not None:
        raise ValueError('A recorded public source-review verdict needs its original-source review')
    elif public.get('source_review_outcome') != 'incomplete':
        raise ValueError('A missing source review must remain explicitly incomplete')
    if flow['status'] == 'repaired_main_path_complete':
        if (selection.get('status') != 'repaired_main_path_complete' or selected == baseline
                or not public['physical_valid'] or not public['source_review_passed']):
            raise ValueError('Repair completion does not match its frozen selected execution')
    elif selection.get('status') == 'repaired_main_path_complete' and flow['status'] in (
            'retarget_failed','source_fidelity_violated','physical_checks_failed','source_evidence_incomplete'):
        raise ValueError('Failed task status contradicts the frozen repair result')
    return index, dict(selection, result_artifact=str(matching[0].relative_to(case)))


def publish(case, *, process_exit=None):
    case=Path(case).resolve()
    flow_path=case/'provenance/DATAFLOW.json'
    if not flow_path.exists():flow_path=case/'DATAFLOW.json'
    flow=json.loads(flow_path.read_text())
    if flow['status']=='running':
        raise ValueError('A live/incomplete task cannot publish a final result')
    if flow['status']=='repaired_main_path_complete' and 'offline_repair_result' not in flow:
        raise ValueError('Offline completion requires a frozen repair selection')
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
        rows=[];selected=None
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
        native = flow.get('execution_route') == 'native_dynamics'
        native_result, native_complete, native_video, native_seal = (
            _native_evidence(flow, bound) if native else (None,False,None,None))
        manifest_sha=None
        for stage in flow.get('stages',[]):
            if stage['stage'] not in ('reference_evaluation','independent_evaluation'):continue
            for candidate in stage.get('candidates',[]):
                row=dict(stage=stage['stage'],group=stage.get('group','reference'),
                    revision=stage.get('revision',0),candidate=candidate['candidate'],complete=False,
                    failure=candidate.get('failure'),counts_as_additional_source=False)
                rows.append(row)
                if not candidate.get('complete'):continue
                metric=bound(candidate['metrics']);video=bound(candidate['video']);seal=bound(candidate['video_source'])
                value=json.loads(metric.read_text());media=json.loads(seal.read_text())
                if manifest_sha is None:
                    reference_plan=Path(task['reference_plan']).resolve()
                    if task['input_sha256'].get(str(reference_plan))!=digest(reference_plan):
                        raise ValueError('Original task input plan changed')
                    source=json.loads(reference_plan.read_text());manifest=Path(source['manifest']).resolve()
                    if source['input_sha256'].get(source['manifest'])!=digest(manifest):
                        raise ValueError('Original observation manifest changed')
                    hashes.update({str(reference_plan):digest(reference_plan),str(manifest):digest(manifest)})
                    manifest_sha=digest(manifest)
                if candidate.get('metrics_sha256',digest(metric))!=digest(metric):
                    raise ValueError('Stage metrics changed after evaluation')
                execution=metric.parent.parent/'execution'
                report_path=bound(execution/'EXECUTION.json');report=json.loads(report_path.read_text())
                if (not report.get('full_source_coverage') or not report.get('independently_replayed')
                        or not report.get('replay',{}).get('verified') or report.get('failure')):
                    raise ValueError('Complete independently replayed execution is required')
                required=[report_path]+[bound(execution/n) for n in ('model.mjb','execution.npz','protocol.json')]
                _bind_execution_contacts(execution, report, bound)
                for path in required:
                    if value.get('input_sha256',{}).get(str(path))!=digest(path):
                        raise ValueError('Metrics do not bind this actual complete execution')
                for path,signature in value.get('input_sha256',{}).items():
                    if digest(path)!=signature:raise ValueError('Evaluation reference or execution changed')
                    hashes[path]=signature
                if (media.get('video_sha256')!=digest(video) or media.get('video_frames',0)<1
                        or media.get('source_manifest_sha256')!=manifest_sha
                        or media.get('model_sha256')!=digest(execution/'model.mjb')
                        or media.get('execution_sha256')!=digest(execution/'execution.npz')):
                    raise ValueError('Movie is not sealed against this actual archive')
                count=media['video_frames'];times=media.get('render_times_s',[]);states=media.get('execution_state_indices',[])
                duration=value['source_duration_s'];fps=media.get('fps',0)
                if not math.isfinite(duration) or duration<=0 or not math.isfinite(fps) or fps<=0:
                    raise ValueError('A finite complete source clock and declared display rate are required')
                if (count!=math.ceil(duration*fps)+1 or len(times)!=count or len(states)!=count or not times
                        or any(not math.isfinite(t) or abs(t-min(i/fps,duration))>1e-7 for i,t in enumerate(times))
                        or any(type(i) is not int for i in states) or abs(times[0])>1e-7
                        or abs(times[-1]-value['source_duration_s'])>1e-7
                        or states[-1]!=report['control_frames']-1
                        or any(a>b for a,b in zip(times,times[1:]))
                        or min(states)<-1 or max(states)>=report['control_frames']):
                    raise ValueError('Movie omits the complete source clock or final committed state')
                row.update(complete=True,metrics=str(metric.relative_to(case)),video=str(video.relative_to(case)),
                    video_source=str(seal.relative_to(case)),physical_valid=value['physical_valid'],
                    reference_kind=value['reference_kind'],source_duration_s=value['source_duration_s'],
                    control_frames=report['control_frames'],source_video_review_passed=value.get('source_video_review_passed'),
                    provided_reference_agreement=value.get('provided_reference_agreement'),
                    estimated_reference_agreement=value.get('estimated_reference_agreement'),
                    search_cost=value.get('search_cost'),task_success=value.get('task_success'))
                if candidate.get('peer_metrics'):
                    peer_path=bound(candidate['peer_metrics']);peer=json.loads(peer_path.read_text())
                    for path,signature in peer['input_sha256'].items():
                        if digest(path)!=signature:raise ValueError('Original-reference benchmark evidence changed')
                        hashes[path]=signature
                    row['peer_metrics']=str(peer_path.relative_to(case))
                    row['peer_tracking']=peer['variants'][peer['primary_variant']]
                    row['exact_dexagent_clip_match']=peer['exact_dexagent_clip_match']
                if stage['stage']=='independent_evaluation':selected=len(rows)-1
        offline=None
        if 'offline_repair_result' in flow:
            selected,offline=_offline_selection(case,flow,rows,bound)
        # A full replay/video is necessary but does not establish that the
        # independent functional review actually finished. Bind the selected
        # candidate's own review and its immutable session and scientific input.
        review_outcome = 'incomplete'
        if selected is not None:
            row = rows[selected]
            candidate_dir = (case/row['metrics']).resolve().parent.parent
            review_path = candidate_dir/'source_review/SOURCE_REVIEW.json'
            if review_path.is_file():
                from .review_protocol import source_outcome
                review = json.loads(bound(review_path).read_text())
                inputs = review.get('input_sha256')
                review_stage = review_path.parent.resolve()
                session = Path(review.get('session_path', review_stage/'session/SESSION.json')).resolve()
                if session.name != 'SESSION.json' or not session.is_relative_to(review_stage):
                    raise ValueError('Source review session escaped its original stage')
                required = [manifest] + [candidate_dir/'execution'/n for n in
                    ('EXECUTION.json','model.mjb','execution.npz','protocol.json')]
                if not isinstance(inputs, dict) or any(inputs.get(str(p)) != digest(p) for p in required):
                    raise ValueError('Source review does not bind this selected execution')
                for path, signature in inputs.items():
                    if digest(path) != signature:
                        raise ValueError('Selected source review input changed')
                    hashes[path] = signature
                if session.parent != review_stage/'session':
                    receipt = session.parent/'CONTINUATION.json'
                    if not receipt.is_file() or inputs.get(str(receipt)) != digest(receipt):
                        raise ValueError('Continued source review lacks its sealed lineage')
                    lineage = json.loads(receipt.read_text()).get('input_sha256')
                    if not isinstance(lineage, dict) or not lineage or any(inputs.get(k) != v for k, v in lineage.items()):
                        raise ValueError('Source review continuation evidence is not bound')
                if not session.is_file() or review.get('session_sha256') != digest(session):
                    raise ValueError('Source review session identity changed or missing')
                bound(session)
                session_state = json.loads(session.read_text())
                review_outcome = source_outcome(review)
                if (session_state.get('stage') != 'reference.source_review'
                        or session_state.get('status') != 'stage_complete'
                        or session_state.get('value') != review.get('review')):
                    review_outcome = 'incomplete'
                if review.get('passed') != row.get('source_video_review_passed'):
                    raise ValueError('Selected metrics and source review disagree')
            row['source_review_outcome'] = review_outcome
        review_complete = review_outcome in ('preserved', 'violated')
        if flow['status'] == 'source_evidence_incomplete':
            review_complete = False
        expected_failure=flow['status'] in ('retarget_failed','reference_failed','reference_revision_budget_exhausted',
            'native_dynamics_incomplete',
            'source_fidelity_violated','physical_checks_failed','source_evidence_incomplete')
        process_ok=code==0 or (code==1 and expected_failure)
        known_status=flow['status'] in ('main_path_complete','recovered_main_path_complete','repaired_main_path_complete',
                                      'native_dynamics_complete') or expected_failure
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
        if selected is not None:
            row=rows[selected]
            _alias(case/row['video'],case/'videos/result.mp4')
            _alias(case/row['video_source'],case/'videos/VIDEO_SOURCE.json')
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
            algorithm=('native_dynamics' if native else
                flow.get('algorithm','stock' if task.get('retarget_options',{}).get('search_mode','stock')=='stock' else 'programmed')),
            evidence_scope=task.get('evidence_scope','RUA task'),
            entries=rows,canonical_execution_entry=selected,
            canonical_selection=('The recorded native reference and verified independent replay' if native else
                'Exact frozen offline public selection; no private-score reselection' if offline else
                'Last complete retarget execution in chronological order; not best-of'),
            offline_repair_result=offline,
            execution_artifacts_complete=selected is not None or native_complete,process_exit_verified=code is not None,
            process_returncode=code,process_exit_record=exit_record,infrastructure_or_execution_error=error,
            delivery_complete=bool(process_ok and not error and (native_complete or (selected is not None and review_complete))),
            stage_goal_complete=bool(selected is not None and process_ok and not error and review_complete and
                flow['status'] in ('main_path_complete','recovered_main_path_complete','repaired_main_path_complete')),
            task_success=flow.get('task_success'),whole_architecture_complete=False,
            reference_truth='Original-reference tracking and estimated-reference tracking remain separate; robot IK is not human GT',
            canonical_video='videos/result.mp4' if selected is not None or native_video is not None else None,
            dataflow=str(flow_path.relative_to(case)),end_to_end_wall_s=flow.get('end_to_end_wall_s'),
            cost=flow.get('cost'),
            recomputation_cost= None if recompute is None else recompute['summary'],
            recomputation_cost_record=None if recompute_path is None else str(recompute_path.relative_to(case)),
            max_recoveries=task.get('max_recoveries',1 if task.get('recovery') else 0),
            recovery_attempts=flow.get('recovery_attempts',[]),recovery_stop_reason=flow.get('recovery_stop_reason'),
            cost_scope='Task wall clock includes its actual stages; cached upstream preparation remains separately attributed in task inputs',
            publication_wall_s=time.monotonic()-started,scientific_values_modified=False)
        if native:
            result['native_dynamics_result']=str(native_result.relative_to(case)) if native_result else None
        dump(result_path,result)
        outputs=[result_path]+([case/'videos/result.mp4',case/'videos/VIDEO_SOURCE.json'] if result['canonical_video'] else [])
        dump(publication,dict(schema='dex-rua-publication-v1',input_sha256=hashes,
            publisher_sha256=digest(__file__),output_sha256={str(p):digest(p) for p in outputs},
            original_stage_paths_preserved=True,metrics_and_controls_unchanged=True))
        return result
