"""One task: construct real controls, inherit them, execute and evaluate.

This entry connects the implemented main path. Recovery, dynamic sampling and
RSI are not silently represented by successful no-op stages. The per-task
dataflow contains only stages and artifacts that actually ran.
"""
from pathlib import Path
import json
import time
import os
import subprocess
import sys
import shutil

from agent_retarget.rgbd.visual_evidence import write
from agent_retarget.common import verified_digest as digest
from .session import implementation_identity


def provided_handoff(first, reference_dir):
    """Consume the actual immutable RUA1 publication, including a scene revision."""
    from agent_retarget.retarget.upstream import PROVIDED, load
    declared = first.get('handoff')
    if not isinstance(declared, str) or not declared:
        raise ValueError('RUA1 provided-reference delivery has no published path')
    path = Path(declared).resolve()
    if not path.is_relative_to(Path(reference_dir).resolve()) or not path.is_file():
        raise ValueError('RUA1 handoff must be published within its managed reference stage')
    if first.get('handoff_sha256') != digest(path):
        raise ValueError('RUA1 provided-reference publication identity changed')
    record = json.loads(path.read_text())
    if record.get('schema') != PROVIDED or record.get('source_kind') not in ('provided_human_reference','estimated_reference'):
        raise ValueError('RUA1 publication is not an original provided-reference handoff')
    # Existing loader checks the complete source/object/clock/physical binding,
    # allowed source receipt and public input authority; no weaker parallel gate.
    load(path)
    return path



def reference_handoff(first, reference_dir):
    """One publication boundary for every RUA1 revision and source adapter."""
    if first.get('handoff_kind') in ('provided_reference','kinematic_reference'):
        if first.get('stage_delivery_complete') is not True:
            raise ValueError('RUA1 reference delivery is incomplete')
        return provided_handoff(first, reference_dir)
    from agent_retarget.retarget.upstream import load
    # Compatibility for an already executed historical publication; new
    # publishers supply their actual path instead of selecting by revision ID.
    declared = first.get('handoff') or first.get('solution')
    if declared is None and first.get('physical_reference_complete') is True:
        declared = str(Path(reference_dir)/'solution/SOLUTION.json')
    if not isinstance(declared, str):
        raise ValueError('RUA1 has not published a reference handoff')
    path = Path(declared).resolve()
    if not path.is_relative_to(Path(reference_dir).resolve()) or not path.is_file():
        raise ValueError('RUA1 handoff must remain in its managed reference stage')
    expected=first.get('handoff_sha256', first.get('solution_sha256'))
    if expected != digest(path):
        raise ValueError('RUA1 published reference identity changed')
    record=json.loads(path.read_text())
    if record.get('schema')!='dex-executed-solution-v1':
        raise ValueError('Unknown RUA1 historical publication type')
    load(path)
    return path


def published_reference(binding, source_plan):
    """Validate an existing RUA1 publication through the normal handoff loader.

    This is a host input binding, not a reference retry or another pipeline.
    The original stage remains read-only, including its answers and accounting.
    """
    if not isinstance(binding,dict) or set(binding)!={'delivery','sha256'}:
        raise ValueError('Published reference requires its exact delivery path and SHA256')
    path=Path(binding['delivery']).resolve();source_plan=Path(source_plan).resolve()
    if path.name!='REFERENCE_DELIVERY.json' or digest(path)!=binding['sha256']:
        raise ValueError('Published RUA1 delivery identity changed')
    first=json.loads(path.read_text());stage=path.parent
    provider=stage/'PROVIDER_PLAN.json';plan=json.loads(source_plan.read_text())
    if json.loads(provider.read_text())!=plan:
        raise ValueError('Published RUA1 provider plan differs from this task source plan')
    for name,signature in plan['input_sha256'].items():
        if digest(name)!=signature:raise ValueError('Published RUA1 original source input changed')
    # A sealed annotation/asset-reuse plan may explicitly omit scene review.
    # Reuse exactly its original acceptance contract; do not invent a passed
    # review or require a new paid RUA1 stage only because this is a rerun.
    if (first.get('status')=='stage_complete' and first.get('stage_delivery_complete') is True
            and first.get('handoff_kind') in ('provided_reference','kinematic_reference')
            and first.get('scene_review') is None and first.get('scene_coverage_passed') is None
            and not plan.get('scene_review') and not plan.get('scene_completion')
            and not plan.get('reconstruction_audit_required')):
        handoff=reference_handoff(first,stage)
        record=json.loads(handoff.read_text())
        from agent_retarget.retarget.contracts import validate_protocol
        if (Path(record['manifest']).resolve()!=Path(plan['manifest']).resolve()
                or json.loads(Path(record['protocol']).read_text())['config']!=validate_protocol(plan['protocol'])):
            raise ValueError('Published reference differs from original observations or protocol')
        fixed={str(p):digest(p) for p in (path,provider,handoff)}
        fixed.update(record['input_sha256'])
        proof=dict(delivery=str(path),delivery_sha256=digest(path),provider_plan=str(provider),
            provider_plan_sha256=digest(provider),source_plan=str(source_plan),source_plan_sha256=digest(source_plan),
            handoff=str(handoff),handoff_sha256=digest(handoff),scene_coverage_passed=None,
            scene_review_status='Not required by original frozen source-reuse plan',
            prior_reference_model_calls=first.get('model_calls'),new_reference_model_calls=0,
            reference_recomputed=False,original_stage_read_only=True,prior_cost_unknown=True)
        return first,stage,fixed,proof
    if (first.get('status')!='stage_complete' or first.get('stage_delivery_complete') is not True
            or first.get('scene_coverage_passed') is not True
            or first.get('handoff_kind') not in ('provided_reference','kinematic_reference')):
        raise ValueError('Published RUA1 requires completed scene acceptance and reference delivery')
    handoff=reference_handoff(first,stage)  # Includes upstream.load's complete identity checks.
    record=json.loads(handoff.read_text())
    review_path=Path(first['scene_review']).resolve()
    if (record.get('scene_coverage_passed') is not True
            or Path(record.get('scene_review','')).resolve()!=review_path
            or record['input_sha256'].get(str(review_path))!=digest(review_path)):
        raise ValueError('Published handoff does not bind its accepted scene review')
    reviewed=json.loads(review_path.read_text())
    if reviewed.get('status')!='stage_complete' or reviewed.get('passed') is not True:
        raise ValueError('Published scene review is not a completed acceptance')
    for name,signature in reviewed['input_sha256'].items():
        if digest(name)!=signature:raise ValueError('Published scene-review evidence changed')
    for filename in ('model.mjb','INITIALIZATION.npz'):
        actual=Path(record['prepared'])/filename
        if digest(actual) not in {h for n,h in reviewed['input_sha256'].items() if Path(n).name==filename}:
            raise ValueError('Published scene review belongs to another model or initialization')
    if Path(record['manifest']).resolve()!=Path(plan['manifest']).resolve():
        raise ValueError('Published reference source observations differ from the original task')
    from agent_retarget.retarget.contracts import validate_protocol
    if json.loads(Path(record['protocol']).read_text())['config']!=validate_protocol(plan['protocol']):
        raise ValueError('Published reference changed the original task protocol')
    fixed={str(p):digest(p) for p in (path,provider,handoff,review_path)}
    # Attribute prior work separately; absent usage/cost is unknown, never zero.
    cost=next((p for p in (stage/'provenance/COST.json',stage/'COST.json') if p.is_file()),None)
    if cost:fixed[str(cost)]=digest(cost)
    proof=dict(delivery=str(path),delivery_sha256=digest(path),provider_plan=str(provider),
        provider_plan_sha256=digest(provider),source_plan=str(source_plan),source_plan_sha256=digest(source_plan),
        handoff=str(handoff),handoff_sha256=digest(handoff),scene_coverage_passed=True,
        prior_reference_model_calls=first.get('model_calls'),new_reference_model_calls=0,
        prior_reference_cost_record=str(cost) if cost else None,
        prior_reference_cost_sha256=digest(cost) if cost else None,
        scene_review=str(review_path),scene_review_sha256=digest(review_path),
        prior_cost_unknown=cost is None,reference_recomputed=False,original_stage_read_only=True)
    return first,stage,fixed,proof


def collect_stage_artifacts(folder, source_manifest):
    from agent_retarget.retarget.estimated_evaluation import evaluate
    from agent_retarget.retarget.reference_media import render
    folder=Path(folder)
    rows = []
    for candidate in sorted((folder/'candidates').glob('candidate_*')):
        path = candidate/'execution/EXECUTION.json'
        if not path.exists():
            continue
        report = json.loads(path.read_text())
        if not report['full_source_coverage'] or not report['independently_replayed'] or report.get('failure'):
            rows.append(dict(candidate=candidate.name, complete=False, failure=report.get('failure')))
            continue
        metric_path = candidate/'metrics/METRICS.json'
        if metric_path.exists():
            metrics = json.loads(metric_path.read_text())
            if any(digest(p) != h for p,h in metrics['input_sha256'].items()):
                raise ValueError('Published metrics inputs changed')
        else:
            metrics = evaluate(candidate, candidate/'metrics')
        peer = None
        if (candidate/'inputs/SOURCE.json').is_file():
            from agent_retarget.retarget.dexagent_evaluation import evaluate as evaluate_peer
            peer = evaluate_peer(candidate)
        media = candidate/'source_review/media'
        if not (media/'VIDEO_SOURCE.json').exists():
            media = candidate/'videos'
        if not (media/'VIDEO_SOURCE.json').exists():
            render(source_manifest, candidate, media)
        video_source = json.loads((media/'VIDEO_SOURCE.json').read_text())
        if digest(media/'result.mp4') != video_source['video_sha256']:
            raise ValueError('Archived execution video changed')
        rows.append(dict(candidate=candidate.name, complete=True, physical_valid=metrics['physical_valid'],
            metrics=str(candidate/'metrics/METRICS.json'), metrics_sha256=digest(candidate/'metrics/METRICS.json'),
            video=str(media/'result.mp4'), video_source=str(media/'VIDEO_SOURCE.json'),
            reference_kind=metrics.get('reference_kind'),
            provided_reference_agreement_available='provided_reference_agreement' in metrics,
            peer_metrics=str(candidate/'metrics/dexagent/METRICS.json') if peer else None,
            original_object_tracking_metrics=bool(peer),
            gt_metrics_scope='Original object pose tracking only; no operation-success truth' if peer else None,
            gt_metrics=bool(peer), task_success=None))
    return rows


def close_interrupted_stages(flow, collect, *, elapsed):
    """Retain completed artifacts when a stage raises after its numerical work.

    This is host finalization, not recovery or a model retry. Failures in
    artifact publication are separately recorded and cannot mask the original
    exception. Only still-running stage records are closed.
    """
    latest = {}
    for row in flow['stages']:
        if row.get('stage') in ('prelude','kinematic_retarget','native_dynamics','reference', 'retarget', 'recovery', 'retarget_continuation', 'offline_repair'):
            latest[(row['stage'], row.get('workspace'))] = row
    for (stage, workspace), row in latest.items():
        if row['state'] != 'running':
            continue
        revision = row.get('revision', 0)
        flow['stages'].append(dict(stage=stage, workspace=workspace, revision=revision,
            state='infrastructure_or_execution_error', elapsed_wall_s=elapsed,
            error=flow['error']))
        for attempt in flow.get('recovery_attempts', []):
            if attempt['cycle'] == revision and stage == 'recovery':
                attempt['status'] = 'infrastructure_or_execution_error'
            elif attempt['cycle'] == revision and stage == 'retarget_continuation':
                attempt['continuation_status'] = 'infrastructure_or_execution_error'
        if not workspace or stage in ('prelude','kinematic_retarget','native_dynamics'):
            continue
        # Partial recovery segments are intentionally not whole-source metrics.
        # Their actual scope remains in the recovery stage's sealed records.
        try:
            candidates = collect(Path(workspace))
        except Exception as error:
            flow.setdefault('artifact_finalization_errors', []).append(dict(
                workspace=workspace, error=f'{type(error).__name__}: {error}'))
            continue
        if candidates:
            group = ('reference' if stage == 'reference' else 'offline_repair' if stage == 'offline_repair' else 'recovery' if stage in
                     ('recovery', 'retarget_continuation') else
                     'first_attempt' if 'first_execution_revision' not in flow else 'reference_revision')
            if stage == 'retarget' and 'first_execution_revision' not in flow:
                flow['first_execution_revision'] = revision
                flow['first_attempt_status'] = 'infrastructure_or_execution_error'
            flow['stages'].append(dict(stage='reference_evaluation' if stage == 'reference' else
                'independent_evaluation', state='recorded', candidates=candidates,
                group=group, revision=revision, workspace=workspace,
                source_consistent=False, finalized_after_stage_error=True,
                elapsed_wall_s=elapsed))
    flow['task_success'] = None



class OfflineRepairUnavailable(ValueError):
    """This valid task outcome is outside the first offline repair interface."""

    def __init__(self, message, *, disposition='unsupported_baseline'):
        super().__init__(message)
        self.disposition = disposition


def _unanswered_repair_budget(stage, baseline, solution, options):
    """Retain a terminal, unanswered prior repair and its original deadline."""
    from agent_retarget import decision_call
    stage=Path(stage).resolve(); baseline=Path(baseline).resolve(); solution=Path(solution).resolve()
    if not stage.is_relative_to(baseline.parents[2]/'offline_repair'):
        raise ValueError('Prior repair must belong to the original baseline case')
    result=json.loads((stage/'REPAIR_RESULT.json').read_text())
    snapshot=json.loads((stage/'provenance/TASK_SNAPSHOT.json').read_text())
    budget=json.loads((stage/'provenance/BUDGET.json').read_text())
    if (result.get('status')!='infrastructure_or_execution_error' or result.get('rounds')!=[] or result.get('candidates')!=[]
            or Path(result['baseline_candidate']).resolve()!=baseline or Path(result['selected_candidate']).resolve()!=baseline
            or Path(snapshot['source']).resolve()!=solution or Path(snapshot['baseline']).resolve()!=baseline
            or budget.get('limits')!=options or budget.get('model_calls')!=1):
        raise ValueError('Prior repair is not the same unanswered original-baseline attempt')
    session=stage/'rounds/round_00/session'; state=json.loads((session/'SESSION.json').read_text())
    model=session/'round_000/model'; call=json.loads((model/'call.json').read_text())
    if (state.get('status')!='infrastructure_or_transport_error' or state.get('rounds')!=[] or state.get('model_calls')!=1
            or decision_call.retry_kind(model) not in ('empty_transport','provider_rejection')):
        raise ValueError('Prior request has a substantive answer or is not a terminated transport failure')
    if list(session.glob('round_*/model/call.json'))!=[model/'call.json']:
        raise ValueError('Cannot discard additional prior requests')
    if list(stage.glob('evidence/baseline/query_*.json')):
        raise ValueError('Prior agent evidence queries must be retained, not restarted')
    for f in stage.rglob('*'):
        if f.is_dir() and f.name in {'candidates','hypotheses','drafts','recipes','programs','experience_calls'} and any(f.iterdir()):
            raise ValueError('Prior repair has a scientific side effect')
        if f.is_file() and f.name in {'decision.json','response.json','raw_response.txt','program.py','RESULT.json'}:
            raise ValueError('Prior repair has an existing response or program')
    for name,key in (('input.json','input_sha256'),('schema.json','schema_sha256'),('api_schema.json','api_schema_sha256'),('prompt.txt','prompt_sha256')):
        if digest(model/name)!=call[key]:raise ValueError('Prior request input changed')
    requests=list((model/'requests').glob('*.json'))
    if len(requests)!=1 or json.loads(requests[0].read_text())!=call or requests[0].stem!=call['request_uid']:
        raise ValueError('Prior request accounting changed')
    for image in call.get('evidence_images',[]):
        if digest(stage/'evidence/baseline'/f"{image['handle']}.jpg")!=image['sha256']:
            raise ValueError('Prior request image changed')
    for path,signature in snapshot['input_sha256'].items():
        if digest(path)!=signature:raise ValueError('Prior scientific input changed')
    receipt_files=[stage/'REPAIR_RESULT.json',stage/'provenance/TASK_SNAPSHOT.json',session/'SESSION.json',model/'call.json',model/'error.json',requests[0],*[model/n for n in ('input.json','schema.json','api_schema.json','prompt.txt')]]
    return stage/'provenance/BUDGET.json',receipt_files


def _user_repair_request(candidate, request_path):
    """Host-supplied request is not an independent source-review verdict."""
    if request_path is None:return None
    candidate=Path(candidate).resolve(); path=Path(request_path).resolve()
    value=json.loads(path.read_text())
    required={'schema','request','baseline_execution_sha256','baseline_model_sha256','scene_scope'}
    if (set(value)!=required or value['schema']!='dex-explicit-user-repair-request-v1'
            or not isinstance(value['request'],str) or not value['request'].strip()
            or value['scene_scope']!='original_frozen_scene'
            or value['baseline_execution_sha256']!=digest(candidate/'execution/execution.npz')
            or value['baseline_model_sha256']!=digest(candidate/'execution/model.mjb')):
        raise ValueError('Explicit user request does not bind this exact execution and old scene')
    return value


def _failed_baseline(candidate, *, user_repair_request=None):
    """Only completed manipulation evidence may enter the offline repair loop."""
    from .offline_contracts import complete
    candidate = Path(candidate).resolve()
    report_path = candidate/'execution/EXECUTION.json'
    report = json.loads(report_path.read_text())
    if not complete(report):
        raise ValueError('Offline repair requires complete independent physical replay, not a program fault or prefix')
    if report.get('execution_sha256') != digest(candidate/'execution/execution.npz'):
        raise ValueError('Offline baseline execution changed')
    protocol = json.loads((candidate/'execution/protocol.json').read_text())['config']
    import math
    physical_values = [report['replay'][k] for k in ('maximum_penetration_m','maximum_joint_limit_violation')]
    if any(not math.isfinite(v) or v < 0 for v in physical_values):
        raise ValueError('Offline baseline has invalid physical measurements')
    physical_failure = any(report['replay'][k] > protocol['physical_thresholds'][k] for k in
            ('maximum_penetration_m','maximum_joint_limit_violation'))
    request=_user_repair_request(candidate,user_repair_request)
    review_path = candidate/'source_review/SOURCE_REVIEW.json'
    if not review_path.is_file():
        if physical_failure or request is not None:
            return report, None
        raise OfflineRepairUnavailable('Offline baseline needs a recorded source-fidelity failure; missing review is not task failure')
    review = json.loads(review_path.read_text())
    if any(digest(p) != h for p,h in review['input_sha256'].items()):
        raise ValueError('Offline baseline source review changed')
    if physical_failure:
        return report, review
    from .review_protocol import source_outcome
    outcome = source_outcome(review)
    if outcome in ('undetermined', 'incomplete') and request is not None:
        return report, review
    if outcome in ('undetermined', 'incomplete'):
        raise OfflineRepairUnavailable(
            'Source fidelity is '+outcome+'; inspect existing full contact/visual evidence within its original allocation, not a presumed manipulation failure',
            disposition='source_evidence_incomplete')
    if review.get('passed') is not False:
        raise OfflineRepairUnavailable('Offline baseline must retain its actual failed source review')
    if outcome != 'violated':
        raise OfflineRepairUnavailable('Offline repair needs a witnessed source-interaction violation')
    return report, review


def _run_offline_repair(solution, baseline, folder, flow, plan, options,
                        event, artifacts, *, development=False, infrastructure_carry=None, user_repair_request=None, prior_budget=None):
    """Final evaluators run only after repair; their results never go to RUA."""
    from .offline_repair import repair
    _failed_baseline(baseline,user_repair_request=user_repair_request)
    folder, baseline = Path(folder).resolve(), Path(baseline).resolve()
    flow['algorithm'] = 'stock+offline_repair'
    flow['edges'].append(dict(source='retarget', destination='offline_repair',
        artifact=str(baseline/'execution/EXECUTION.json'),
        sha256=digest(baseline/'execution/EXECUTION.json'),
        payload='Complete failed execution and public source evidence; original initial state, no private evaluator feedback'))
    event('offline_repair', 'running', workspace=str(folder))
    carry_args = {'infrastructure_carry':infrastructure_carry} if infrastructure_carry else {}
    if user_repair_request is not None:carry_args['user_repair_request']=user_repair_request
    if prior_budget is not None:carry_args['prior_budget']=prior_budget
    result = repair(solution, baseline, folder, options=options,
        robot_type=plan['robot_type'], embodiment_type=plan['embodiment_type'],
        world_batch_size=plan['world_batch_size'], experience=plan.get('experience'),
        development=development, **carry_args)
    flow['offline_repair_result'] = result
    event('offline_repair', result['status'], workspace=str(folder),
          artifact=str(folder/'REPAIR_RESULT.json'), sha256=digest(folder/'REPAIR_RESULT.json'))
    rows = artifacts(folder)
    event('independent_evaluation', 'recorded', candidates=rows,
        workspace=str(folder), group='offline_repair',
        source_consistent=result['status']=='repaired_main_path_complete')
    selected = Path(result['selected_candidate']).resolve()
    if selected != baseline and not selected.is_relative_to(folder/'candidates'):
        raise ValueError('Offline repair selected an unregistered external candidate')
    if result['status'] == 'repaired_main_path_complete':
        from .offline_contracts import complete
        report = json.loads((selected/'execution/EXECUTION.json').read_text())
        review = json.loads((selected/'source_review/SOURCE_REVIEW.json').read_text())
        matching = [r for r in rows if r['candidate'] == selected.name and r.get('complete')]
        if (selected == baseline or not complete(report) or review.get('passed') is not True
                or not matching or not matching[0]['physical_valid']
                or any(digest(p)!=h for p,h in review['input_sha256'].items())):
            raise ValueError('Repair completion must identify a new full physical execution with passed original-source review')
        flow['status'] = 'repaired_main_path_complete'
    elif result['status'] in ('infrastructure_or_execution_error', 'infrastructure_or_transport_error'):
        flow['status'] = 'infrastructure_or_execution_error'
    else:
        from .review_protocol import source_outcome
        review_path=selected/'source_review/SOURCE_REVIEW.json'
        outcome=source_outcome(json.loads(review_path.read_text()) if review_path.is_file() else None)
        flow['source_review_outcome']=outcome
        selected_report=json.loads((selected/'execution/EXECUTION.json').read_text())
        thresholds=json.loads((selected/'execution/protocol.json').read_text())['config']['physical_thresholds']
        physical_failure=any(selected_report['replay'][k]>thresholds[k] for k in ('maximum_penetration_m','maximum_joint_limit_violation'))
        flow['status']='physical_checks_failed' if physical_failure else ('source_fidelity_violated' if outcome=='violated' else 'source_evidence_incomplete')
    flow['selected_candidate'] = str(selected)
    flow['independent_source_increment'] = 0
    flow['task_success'] = None
    return result


def offline_repair_case(case, repair_plan, output, *, development=False, user_repair_request=None, prior_budget=None):
    """Explicit new offline repair experiment over one named sealed baseline.

    This is neither transport continuation nor a fresh independent source.
    The original failed process and all its evidence remain unchanged.
    """
    from .offline_contracts import configuration
    from agent_retarget.retarget.upstream import load as load_upstream
    case, repair_plan, output = (Path(p).resolve() for p in (case, repair_plan, output))
    configuration_record = json.loads(repair_plan.read_text())
    if set(configuration_record) != {'baseline_candidate', 'solution', 'options'}:
        raise ValueError('Name the exact baseline_candidate, RUA1 solution and offline options; no automatic best-attempt selection')
    options = configuration(configuration_record['options'])
    def original_path(value):
        path = (case/value).resolve()
        if not path.is_relative_to(case):
            raise ValueError('Repair source must belong to the declared original case')
        return path
    baseline = original_path(configuration_record['baseline_candidate'])
    solution = original_path(configuration_record['solution'])
    task_path, flow_path = case/'provenance/TASK.json', case/'provenance/DATAFLOW.json'
    original = json.loads(task_path.read_text())
    old_flow = json.loads(flow_path.read_text())
    process_exit = case/'provenance/PROCESS_EXIT.json'
    exited = json.loads(process_exit.read_text())
    if (old_flow['status'] == 'running' or type(exited.get('returncode')) is not int
            or Path(exited['case']).resolve() != case):
        raise ValueError('Original process must be terminal before preparing offline repair')
    if not original.get('name', '').strip():
        raise ValueError('A named original task is required')
    if original.get('development',False) != development:
        raise ValueError('Offline repair must preserve the original library development mode')
    source_options = original.get('retarget_options', {})
    if source_options.get('search_mode', 'stock') != 'stock' or source_options.get('eigen_spec'):
        raise ValueError('This offline experiment preserves the original stock solver')
    if any(digest(p)!=h for p,h in original['input_sha256'].items()):
        raise ValueError('Original task, source plan or frozen library changed')
    _failed_baseline(baseline,user_repair_request=user_repair_request)
    source, _ = load_upstream(solution)
    source_plan = Path(original['reference_plan']).resolve()
    manifest = json.loads(source_plan.read_text())['manifest']
    if Path(source['manifest']).resolve() != Path(manifest).resolve():
        raise ValueError('RUA1 handoff does not match the original source plan')
    if original.get('experience'):
        library = str(Path(original['experience']).resolve())
        if original['input_sha256'].get(library) != digest(library):
            raise ValueError('Repair cannot replace the original frozen library')
    if output == case or case.is_relative_to(output):
        raise ValueError('Offline repair must use a new output directory')
    output.mkdir(parents=True, exist_ok=False)
    frozen = dict(original['input_sha256'])
    baseline_files=[task_path,flow_path,process_exit,repair_plan,solution,
        baseline/'execution/EXECUTION.json',baseline/'execution/execution.npz']
    if (baseline/'source_review/SOURCE_REVIEW.json').is_file():
        baseline_files.append(baseline/'source_review/SOURCE_REVIEW.json')
    old_review_session=baseline/'source_review/session'
    if old_review_session.is_dir():
        baseline_files.extend(p for p in old_review_session.rglob('*') if p.is_file() and p.name in {'SESSION.json','call.json','error.json','decision.json','response.json','raw_response.txt','program.py','RESULT.json'})
    if user_repair_request is not None:baseline_files.append(Path(user_repair_request).resolve())
    if prior_budget is not None:
        prior_budget,prior_receipts=_unanswered_repair_budget(prior_budget,baseline,solution,options)
        baseline_files.extend([prior_budget,*prior_receipts])
    frozen.update({str(p):digest(p) for p in baseline_files})
    package = implementation_identity()
    plan = {k:original[k] for k in ('name','reference_plan','robot_type','embodiment_type',
        'world_batch_size','program_wall_s')}
    if original.get('experience'):plan['experience']=original['experience']
    plan.update(retarget_options=dict(search_mode='stock',offline_repair=options),recovery=False,
        max_recoveries=0,max_reference_revisions=0)
    write(output/'provenance/TASK.json', dict(plan,input_sha256=frozen,
        package_source_sha256=package,development=development,algorithm='stock+offline_repair'))
    write(output/'provenance/OFFLINE_REPAIR_SOURCE.json', dict(original_case=str(case),
        original_status=old_flow['status'],original_returncode=exited['returncode'],
        original_error_retained=old_flow.get('error'),baseline_candidate=str(baseline),
        original_solution=str(solution),original_cost=(str(case/'provenance/COST.json')
            if (case/'provenance/COST.json').exists() else None),
        original_cost_sha256=(digest(case/'provenance/COST.json')
            if (case/'provenance/COST.json').exists() else None),
        independent_source_increment=0,transport_retry=False,input_sha256=frozen))
    flow = dict(schema='dex-rua-task-dataflow-v1', name=plan['name'], status='running',
        algorithm='stock+offline_repair', input_route='existing_complete_failed_baseline',
        stages=[],edges=[],task_success=None,whole_architecture_complete=False,
        first_attempt_status=old_flow.get('first_attempt_status',old_flow['status']),
        original_case_status=old_flow['status'],original_process_returncode=exited['returncode'],
        first_execution_revision=0,max_recoveries=0,recovery_attempts=[],independent_source_increment=0)
    began = time.monotonic()
    def event(stage,state,**fields):
        if implementation_identity()!=package or any(digest(p)!=h for p,h in frozen.items()):
            raise RuntimeError('Offline task implementation or original inputs changed')
        flow['stages'].append(dict(stage=stage,state=state,elapsed_wall_s=time.monotonic()-began,**fields))
        write(output/'provenance/DATAFLOW.json',flow)
    def artifacts(folder):
        rows=collect_stage_artifacts(folder,manifest)
        if any(r.get('original_object_tracking_metrics') for r in rows):
            flow['original_reference_tracking_metrics_available']=True
        return rows
    try:
        # Own copies allow normal case-scoped publication, while original review
        # and movie retain their hashes. Evaluation is regenerated for the new
        # file paths only after the repair model has finished its work.
        baseline_stage=output/'stages/retarget/baseline'
        copied=baseline_stage/'candidates'/baseline.name
        def exclude(path,names):
            path=Path(path)
            if path==baseline:return [n for n in ('metrics','prepared') if n in names]
            if path==baseline/'source_review':return [n for n in names if n not in ('SOURCE_REVIEW.json','media')]
            return []
        shutil.copytree(baseline,copied,symlinks=True,ignore=exclude)
        (copied/'prepared').symlink_to((baseline/'prepared').resolve(),target_is_directory=True)
        write(output/'provenance/REUSED_EXECUTION.json',dict(
            copy=str(copied/'execution/EXECUTION.json'),original=str(baseline/'execution/EXECUTION.json'),
            sha256=digest(baseline/'execution/EXECUTION.json'),new_physical_execution=False))
        flow['edges'].append(dict(source='reference',destination='offline_repair',artifact=str(solution),
            sha256=digest(solution),payload='Original complete RUA1 handoff and fixed task; no new reconstruction'))
        event('retarget','baseline_reused',workspace=str(baseline_stage),
            original_workspace=str(baseline.parent.parent),original_case_status=old_flow['status'])
        _run_offline_repair(solution,copied,output/'stages/retarget/offline_repair',flow,
            plan,options,event,artifacts,development=development,user_repair_request=user_repair_request,prior_budget=prior_budget)
        first_rows=artifacts(baseline_stage)
        # Preserve chronology in the evaluation view: first attempt precedes
        # repair, even though official scoring happens after model decisions.
        row=dict(stage='independent_evaluation',state='recorded',candidates=first_rows,
            group='first_attempt',workspace=str(baseline_stage),source_consistent=False,
            reused_execution=True,elapsed_wall_s=time.monotonic()-began)
        position=next((i for i,r in enumerate(flow['stages']) if r['stage']=='independent_evaluation'),len(flow['stages']))
        flow['stages'].insert(position,row)
        flow['final_task_metrics_available']=False
        flow['estimated_reference_is_gt']=False
        return flow
    except Exception as exc:
        flow.update(status='infrastructure_or_execution_error',error=f'{type(exc).__name__}: {exc}')
        close_interrupted_stages(flow,artifacts,elapsed=time.monotonic()-began)
        if not any(r.get('group')=='first_attempt' for r in flow['stages']):
            try:
                retained=artifacts(output/'stages/retarget/baseline')
                if retained:flow['stages'].insert(0,dict(stage='independent_evaluation',state='recorded',
                    group='first_attempt',candidates=retained,source_consistent=False,reused_execution=True,
                    workspace=str(output/'stages/retarget/baseline'),elapsed_wall_s=time.monotonic()-began))
            except Exception as publication_error:
                flow.setdefault('artifact_finalization_errors',[]).append(dict(
                    workspace=str(output/'stages/retarget/baseline'),error=str(publication_error)))
        raise
    finally:
        flow['end_to_end_wall_s']=time.monotonic()-began
        from .cost import record as record_cost
        try:flow['cost']=record_cost(output,wall_s=flow['end_to_end_wall_s'])
        except Exception as exc:
            flow['cost']=dict(wall_s=flow['end_to_end_wall_s'],request_accounting_complete=False,
                token_accounting_complete=False,error_type=type(exc).__name__)
        write(output/'provenance/DATAFLOW.json',flow)
        flow['evidence_graph']=write_graph(flow,output/'provenance/DATAFLOW.mmd')
        write(output/'provenance/DATAFLOW.json',flow)



def _predecision_retry_state(case, *, user_repair_request=None):
    """Narrow, read-only admission for an unsent missing-settings request."""
    import math
    case=Path(case).resolve(); stage=case/'stages/retarget/offline_repair'
    read=lambda p:json.loads(Path(p).read_text())
    task=read(case/'provenance/TASK.json'); flow=read(case/'provenance/DATAFLOW.json')
    ended=read(case/'provenance/PROCESS_EXIT.json')
    if (flow.get('status')!='infrastructure_or_execution_error' or ended.get('returncode')!=1
            or Path(ended['case']).resolve()!=case or task.get('algorithm') not in (None,'stock+offline_repair')):
        raise ValueError('Retry requires a terminated offline repair infrastructure failure in this same case')
    for p,h in task['input_sha256'].items():
        if digest(p)!=h:raise ValueError('Original task/scientific inputs changed before retry')
    if user_repair_request is not None:
        request=Path(user_repair_request).resolve()
        if task['input_sha256'].get(str(request))!=digest(request):
            raise ValueError('Retry must bind the original host user request')
    result=read(stage/'REPAIR_RESULT.json')
    snapshot=read(stage/'provenance/TASK_SNAPSHOT.json')
    source_path=case/'provenance/OFFLINE_REPAIR_SOURCE.json'
    source=(read(source_path) if source_path.exists() else dict(original_solution=snapshot['source'],input_sha256={}))
    for p,h in source['input_sha256'].items():
        if digest(p)!=h:raise ValueError('Original repair source changed before retry')
    if (result.get('status')!='infrastructure_or_execution_error' or result.get('rounds')!=[]
            or result.get('candidates')!=[] or result.get('selected_candidate')!=result.get('baseline_candidate')):
        raise ValueError('Retry cannot discard prior hypotheses, model rounds or scientific candidates')
    baseline=Path(result['baseline_candidate']).resolve(); solution=Path(source['original_solution']).resolve()
    if (not (baseline.is_relative_to(case/'stages/retarget/baseline') or baseline.is_relative_to(case/'stages/retarget/revision_00/candidates'))
            or snapshot['source']!=str(solution) or snapshot['baseline']!=str(baseline)):
        raise ValueError('Retry must use the original explicit baseline and RUA1 handoff')
    _failed_baseline(baseline,user_repair_request=user_repair_request)
    for p,h in snapshot['input_sha256'].items():
        if digest(p)!=h:raise ValueError('Predecision snapshot numerical/library inputs changed')
    for folder in stage.rglob('*'):
        if folder.is_dir() and folder.name in {'candidates','hypotheses','drafts','recipes','programs','experience_calls'}:
            if any(folder.iterdir()):raise ValueError('An existing scientific side effect cannot be restarted')
        if folder.is_file() and folder.name in {'decision.json','response.json','raw_response.txt','program.py','RESULT.json'}:
            raise ValueError('A substantive model answer or executed program forbids this retry')
    if list(stage.glob('evidence/baseline/query_*.json')):
        raise ValueError('Agent evidence-tool calls already occurred')
    session=stage/'rounds/round_00/session'
    if list(stage.glob('rounds/*/session/SESSION.json'))!=[session/'SESSION.json']:
        raise ValueError('Only the first unsent model decision may restart')
    state=read(session/'SESSION.json')
    if (state.get('stage')!='retarget.offline_repair' or state.get('status')!='infrastructure_or_transport_error'
            or state.get('rounds')!=[] or state.get('model_calls')!=1):
        raise ValueError('Session already produced substantive progress or is still live')
    model=session/'round_000/model'
    if list(session.glob('round_*/model/call.json'))!=[model/'call.json']:
        raise ValueError('More than the initial decision was attempted')
    call=read(model/'call.json'); error=read(model/'error.json')
    reason=call.get('transport_error')
    pre_send=(reason=='Cannot load Astra settings.json: FileNotFoundError' and all(call.get(k) is None for k in ('base_url','model','usage')))
    from agent_retarget import decision_call
    sent_empty=(decision_call.retry_kind(model)=='empty_transport' and type(call.get('request_started_at_unix_s')) in (int,float) and math.isfinite(call['request_started_at_unix_s']) and call.get('usage') is None)
    if (call.get('status')!='transport_failed' or error!={'error':reason,'raw_response':None} or not (pre_send or sent_empty)):
        raise ValueError('Only a proved unanswered transport failure is eligible')
    requests=list((model/'requests').glob('*.json'))
    if len(requests)!=1 or read(requests[0])!=call or requests[0].stem!=call['request_uid']:
        raise ValueError('Original failed request accounting is absent or inconsistent')
    for name,key in (('input.json','input_sha256'),('schema.json','schema_sha256'),
                     ('api_schema.json','api_schema_sha256'),('prompt.txt','prompt_sha256')):
        if digest(model/name)!=call[key]:raise ValueError('Original failed request bytes changed')
    # Images actually attached to that unsent request must also remain bound.
    for image in call.get('evidence_images',[]):
        file=stage/'evidence/baseline'/f"{image['handle']}.jpg"
        if digest(file)!=image['sha256']:raise ValueError('Original predecision observation changed')
    budget_path=stage/'provenance/BUDGET.json';budget=read(budget_path)
    replay=read(stage/'provenance/BASELINE_REPLAY.json')
    from .offline_contracts import configuration
    options=configuration(task['retarget_options']['offline_repair'])
    if (task['retarget_options']['search_mode']!='stock' or task.get('recovery')
            or task.get('max_recoveries') or task.get('max_reference_revisions')
            or budget['limits']!=options or budget['model_calls']<1):
        raise ValueError('Retry cannot alter scientific mode or declared budgets')
    r0=replay['microsteps']; work=budget['work']
    if (replay.get('verified') is not True or not work
            or any(row!=dict(kind='independent_baseline_replay',reserved_microsteps=r0,actual_microsteps=r0,status='complete') for row in work)
            or budget.get('unknown_cost_not_refunded')
            or budget['new_known_microsteps']!=r0*len(work) or budget['new_charged_microsteps']!=r0*len(work)):
        raise ValueError('Only already-charged complete baseline replays may be inherited')
    started=budget.get('started_unix_s',budget_path.stat().st_mtime-budget['wall_s'])
    if (not isinstance(started,(int,float)) or not math.isfinite(started)
            or time.time()<started or time.time()>=started+options['wall_s']):
        raise ValueError('Original absolute repair deadline is invalid or exhausted')
    return dict(task=task,flow=flow,source=source,stage=stage,baseline=baseline,
                solution=solution,options=options,started_unix_s=started,original_request_sent=sent_empty)


def retry_before_first_decision(case, *, user_repair_request=None):
    """Resume the same experiment without redrawing any scientific decision.

    Old receipts retain their bytes and original path identities in an explicit
    relocation map. The original deadline, request and replay costs carry over.
    """
    import fcntl
    case=Path(case).resolve()
    # Existing publication lock also prevents archive/republication races.
    with (case/'provenance/publication.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=_predecision_retry_state(case,user_repair_request=user_repair_request)
        task,old_flow,stage=state['task'],state['flow'],state['stage']
        root=case/'logs/infrastructure'
        serial=1
        while (root/f'predecision_retry_{serial:03d}').exists():serial+=1
        archive=root/f'predecision_retry_{serial:03d}'
        paths=[stage]
        for name in ('DATAFLOW.json','DATAFLOW.mmd','COST.json','PROCESS_EXIT.json','PUBLICATION.json'):
            p=case/'provenance'/name
            if p.exists():paths.append(p)
        for name in ('videos','metrics','index.html'):
            p=case/name
            if p.exists() or p.is_symlink():paths.append(p)
        before={}
        for p in paths:
            for f in ([p] if p.is_file() else p.rglob('*')):
                if f.is_file():before[str(f)]=digest(f)
        archive.mkdir(parents=True)
        moves=[]
        try:
            for p in paths:
                target=archive/p.relative_to(case)
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.move(str(p),str(target));moves.append((p,target))
        except Exception:
            for origin,target in reversed(moves):
                shutil.move(str(target),str(origin))
            raise
        relocated={p:str(archive/Path(p).relative_to(case)) for p in before}
        if any(digest(relocated[p])!=h for p,h in before.items()):
            raise RuntimeError('Archived infrastructure receipts changed during relocation')
        prior=archive/stage.relative_to(case)
        receipt=dict(schema='dex-predecision-infrastructure-carry-v1',original_case=str(case),
            prior_stage=str(prior),original_stage_path=str(stage),started_unix_s=state['started_unix_s'],
            budget_path=str(prior/'provenance/BUDGET.json'),
            budget_sha256=digest(prior/'provenance/BUDGET.json'),
            baseline_replay_path=str(prior/'provenance/BASELINE_REPLAY.json'),
            baseline_replay_sha256=digest(prior/'provenance/BASELINE_REPLAY.json'),
            task_snapshot_path=str(prior/'provenance/TASK_SNAPSHOT.json'),
            task_snapshot_sha256=digest(prior/'provenance/TASK_SNAPSHOT.json'),
            path_relocations=relocated,input_sha256={relocated[p]:h for p,h in before.items()},
            task_sha256=digest(case/'provenance/TASK.json'),original_package_sha256=task['package_source_sha256'],
            current_package_sha256=implementation_identity(),model_answers_discarded=0,
            scientific_attempt_increment=0,new_seed=False,model_requests_cost_reset=False,
            already_completed_baseline_replay_reused=True,exact_transport_retry=False,original_request_sent=state['original_request_sent'])
        carry=archive/'CARRY.json';write(carry,receipt)
        # Copies of the old failed flow remain in the archive; canonical flow
        # carries its history plus an explicit host infrastructure-retry event.
        flow=json.loads(json.dumps(old_flow));flow.update(status='running',task_success=None)
        flow.pop('error',None);flow.pop('cost',None);flow.pop('evidence_graph',None)
        flow['infrastructure_retry_count']=serial
        flow.setdefault('infrastructure_retries',[]).append(dict(receipt=str(carry),sha256=digest(carry)))
        write(case/'provenance/DATAFLOW.json',flow)
    package=implementation_identity(); began=time.monotonic()
    previous_wall=float(old_flow.get('end_to_end_wall_s',0))
    frozen={**task['input_sha256'],str(case/'provenance/TASK.json'):digest(case/'provenance/TASK.json'),
            str(carry):digest(carry)}
    manifest=json.loads(Path(task['reference_plan']).read_text())['manifest']
    def event(name,status,**fields):
        if implementation_identity()!=package or any(digest(p)!=h for p,h in frozen.items()):
            raise RuntimeError('Same-attempt retry changed task inputs or frozen runtime')
        flow['stages'].append(dict(stage=name,state=status,
            elapsed_wall_s=previous_wall+time.monotonic()-began,**fields))
        write(case/'provenance/DATAFLOW.json',flow)
    def artifacts(folder):return collect_stage_artifacts(folder,manifest)
    try:
        event('infrastructure_retry','predecision_only',artifact=str(carry),sha256=digest(carry),
            original_error=old_flow.get('error'),prior_stage=str(prior),scientific_attempt_increment=0,original_request_sent=state['original_request_sent'])
        _run_offline_repair(state['solution'],state['baseline'],stage,flow,task,state['options'],
            event,artifacts,development=task.get('development',False),infrastructure_carry=carry,user_repair_request=user_repair_request)
        return flow
    except Exception as exc:
        flow.update(status='infrastructure_or_execution_error',error=f'{type(exc).__name__}: {exc}')
        close_interrupted_stages(flow,artifacts,elapsed=previous_wall+time.monotonic()-began)
        raise
    finally:
        flow['end_to_end_wall_s']=previous_wall+time.monotonic()-began
        from .cost import record as record_cost
        try:flow['cost']=record_cost(case,wall_s=flow['end_to_end_wall_s'])
        except Exception as exc:
            flow['cost']=dict(wall_s=flow['end_to_end_wall_s'],request_accounting_complete=False,
                token_accounting_complete=False,error_type=type(exc).__name__)
        write(case/'provenance/DATAFLOW.json',flow)
        flow['evidence_graph']=write_graph(flow,case/'provenance/DATAFLOW.mmd')
        write(case/'provenance/DATAFLOW.json',flow)


def pipeline(plan_path, output, *, resume_reference=False, reference_runtime=None, resume_source_package=None,
             development=False, reference_engineering_cache=None, reference_engineering_state=None, resume_prelude=False):
    """Serialize work on a single episode, including explicit same-Prelude recovery."""
    import fcntl
    options=dict(resume_reference=resume_reference,reference_runtime=reference_runtime,
                 resume_source_package=resume_source_package,development=development,
                 reference_engineering_cache=reference_engineering_cache,reference_engineering_state=reference_engineering_state)
    output = Path(output).resolve()
    if os.environ.get('DEX_RUA_LIVE_RUNTIME') != '1':
        if resume_prelude:
            raise ValueError('Prelude continuation requires the live three-stage runtime')
        return _run_pipeline(plan_path,output,**options)
    output.parent.mkdir(parents=True,exist_ok=True)
    with (output.parent/f'.{output.name}.pipeline.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('This episode already has an active pipeline owner') from exc
        from agent_retarget.case_phase_timing import case_scope
        with case_scope(output):
            return _run_pipeline(plan_path,output,resume_prelude=resume_prelude,**options)


def _run_pipeline(plan_path, output, *, resume_prelude=False, resume_reference=False, reference_runtime=None,
                  resume_source_package=None, development=False, reference_engineering_cache=None,reference_engineering_state=None):
    from .reference import reference
    plan_path, output = Path(plan_path).resolve(), Path(output).resolve()
    plan = json.loads(plan_path.read_text())
    route=plan.get('execution_route')
    if resume_reference:
        historical_layout = (output/'TASK.json').is_file()
        saved_flow=output/('DATAFLOW.json' if historical_layout else 'provenance/DATAFLOW.json')
        if saved_flow.is_file():
            recorded_route = json.loads(saved_flow.read_text()).get('execution_route')
            if recorded_route is not None and route is not None and route != recorded_route:
                raise ValueError('Requested execution route differs from the retained task')
            route = recorded_route if recorded_route is not None else route
            if route is None:
                if not historical_layout:
                    raise ValueError('Retained modern task has no execution route; establish its original route before resuming')
                route = 'legacy_rua2'
    if route is None:
        route='native_dynamics'
    if route not in ('native_dynamics','legacy_rua2'):
        raise ValueError('Unknown execution route')
    if route=='legacy_rua2' and os.environ.get('DEX_RUA_LIVE_RUNTIME')=='1':
        raise ValueError('RUA2 reproduction uses --mode archive; live RUA publishes through native dynamics')
    required={'name','reference_plan'}
    legacy_fields={'robot_type','embodiment_type','world_batch_size','program_wall_s'}
    if os.environ.get('DEX_RUA_LIVE_RUNTIME')=='1':
        obsolete = set(plan) & (legacy_fields | {'retarget_options','recovery','max_recoveries','max_reference_revisions'})
        if obsolete:
            raise ValueError('Live plans use native dynamics. Move hand and physics settings to the reference plan '
                             'and remove retired task fields: '+', '.join(sorted(obsolete)))
    if route=='legacy_rua2':
        required |= legacy_fields
    if not required <= set(plan) or not set(plan) <= required | legacy_fields | {'retarget_options', 'experience', 'recovery', 'max_recoveries', 'max_reference_revisions','published_reference','library_attribution','execution_route','native_dynamics_baseline'}:
        raise ValueError('Explicit task, reference plan, hand and host capacity are required')
    options = plan.get('retarget_options', {}) if route=='legacy_rua2' else {}
    if not isinstance(options, dict) or not set(options) <= {'eigen_spec', 'search_mode', 'offline_repair', 'prior_execution'}:
        raise ValueError('Unknown host retarget provider option')
    options = {'search_mode': 'stock', **options}
    repair_options = options.pop('offline_repair', None)
    if repair_options is not None:
        from .offline_contracts import configuration
        repair_options = configuration(repair_options)
        if options['search_mode'] != 'stock' or plan.get('recovery') or plan.get('max_recoveries', 0):
            raise ValueError('Offline repair requires stock search and excludes failure-state recovery')
    if options['search_mode'] not in ('stock', 'programmed'):
        raise ValueError('Host search mode must be stock or programmed')
    if options['search_mode'] == 'stock' and options.get('eigen_spec') is not None:
        raise ValueError('An Eigen provider requires the explicit programmed search experiment')
    if not isinstance(plan['name'], str) or not plan['name'].strip():
        raise ValueError('Every task needs a nonempty name')
    source_plan = Path(plan['reference_plan']).resolve()
    revisions = plan.get('max_reference_revisions', 0) if route=='legacy_rua2' else 0
    if type(revisions) is not int or revisions < 0 or type(plan.get('recovery', False)) is not bool:
        raise ValueError('Explicit nonnegative revision budget and boolean recovery policy required')
    recoveries=plan.get('max_recoveries',1 if plan.get('recovery') else 0) if route=='legacy_rua2' else 0
    if type(recoveries) is not int or recoveries<0 or (recoveries and not plan.get('recovery')):
        raise ValueError('Recovery needs a fixed nonnegative host count and explicit recovery permission')
    experience = plan.get('experience')
    if experience:
        from .experience import load as load_experience
        load_experience(experience, allow_candidate=development)
    fixed = {str(p):digest(p) for p in (plan_path, source_plan)}
    attribution=plan.get('library_attribution')
    if attribution is not None:
        if not isinstance(attribution,dict) or set(attribution)!={'path','sha256'}:
            raise ValueError('Stage-library attribution needs its explicit host path and hash')
        path=Path(attribution['path']).resolve()
        if digest(path)!=attribution['sha256']:raise ValueError('Stage-library attribution changed')
        value=json.loads(path.read_text())
        for name,signature in value['input_sha256'].items():
            if digest(name)!=signature:raise ValueError('Attributed stage-library evidence changed')
        fixed[str(path)]=digest(path)
        fixed.update(value['input_sha256'])
    reused=None
    if plan.get('published_reference') is not None:
        if resume_reference:raise ValueError('Completed publication reuse is separate from transport continuation')
        reused=published_reference(plan['published_reference'],source_plan)
        fixed.update(reused[2])
    if options.get('prior_execution') is not None:
        prior=Path(options['prior_execution']).resolve()
        required=[prior/'execution'/n for n in ('EXECUTION.json','model.mjb','execution.npz','protocol.json')]
        required.append(prior/'prepared/reference.npz')
        fixed.update({str(p):digest(p) for p in required})
    if experience:
        fixed[str(Path(experience).resolve())] = digest(experience)
    package = implementation_identity()
    legacy = resume_reference and (output/'TASK.json').exists()
    reference_dir = output/'reference' if legacy else output/'stages/reference/revision_00'
    retarget_dir = output/'retarget' if legacy else output/'stages/retarget/revision_00'
    native_dir = output/'stages/native_dynamics/revision_00'
    task_file = output/'TASK.json' if legacy else output/'provenance/TASK.json'
    flow_file = output/'DATAFLOW.json' if legacy else output/'provenance/DATAFLOW.json'
    began = time.monotonic()
    if reference_engineering_state is not None and reference_engineering_cache is None:
        raise ValueError('Engineering state needs the validated original provider cache')
    if reference_engineering_cache is not None and not resume_reference:
        raise ValueError('Engineering recovery must continue an existing same-input pipeline')
    if resume_prelude:
        if resume_reference or reference_runtime or resume_source_package or reused or route!='native_dynamics':
            raise ValueError('Retained Prelude review requires its original route and package')
        original=json.loads(task_file.read_bytes())
        expected_task = dict(plan,input_sha256=fixed,package_source_sha256=package,development=development)
        migration = None
        if original != expected_task:
            # A primary-issued continuation pins both immutable releases and this exact failed checkpoint.
            binding = os.environ.get('OAK_PRELUDE_RELEASE_HANDOFF')
            if not binding or not os.environ.get('OAK_PRELUDE_RELEASE_HANDOFF_SHA256'):
                raise ValueError('Resume the original Prelude task with its frozen inputs and runtime')
            path = Path(binding).resolve(strict=True)
            if digest(path) != os.environ['OAK_PRELUDE_RELEASE_HANDOFF_SHA256']:
                raise ValueError('Prelude release handoff changed')
            record = json.loads(path.read_bytes())
            prior = Path(record['parent_release']).resolve(strict=True)
            running = Path(__file__).resolve().parents[3]
            if (prior.name != 'runtime_release_'+record['parent_sha256'][:20]
                    or digest(prior/'RELEASE_MANIFEST.json') != record['parent_sha256']
                    or running.name != 'runtime_release_'+record['release_sha256'][:20]
                    or digest(running/'RELEASE_MANIFEST.json') != record['release_sha256']
                    or (expected_task | {'package_source_sha256':implementation_identity(prior/'src/agent_retarget')}) != original
                    or record['case'] != str(output.parent) or record['task_sha256'] != digest(task_file)
                    or record['plan_sha256'] != digest(source_plan)):
                raise ValueError('Prelude migration changed task, source, route or release')
            for name, signature in record['retained'].items():
                artifact = Path(name).resolve(strict=True)
                if not artifact.is_relative_to(output) or digest(artifact)!=signature:
                    raise ValueError('Retained Prelude artifact changed: '+name)
            migration=dict(path=str(path),sha256=digest(path),parent_release=record['parent_sha256'],release=record['release_sha256'])
        flow=json.loads(flow_file.read_bytes())
        if migration:
            # A subsequent same-version continuation preserves the original task receipt and migration.
            history=flow.setdefault('prelude_release_handoffs',[])
            if migration not in history:
                if digest(flow_file)!=record['failure_sha256']:
                    raise ValueError('Prelude migration requires its recorded failed flow')
                history.append(migration)
        latest=next((e for e in reversed(flow['stages']) if e['stage'] in ('prelude','kinematic_retarget','native_dynamics')),None)
        workspace=output/'stages/prelude'
        compiled_weak = any(workspace.glob('estimated_assembly/*/COMPILED_INPUT.json'))
        compiled_provided = ((workspace/'RESULT.json').is_file() and (reference_dir/'INPUT.json').is_file()
                             and (reference_dir/'prepared/model.mjb').is_file())
        raw_ledger = workspace.with_name(workspace.name+'_raw')/'RAW_PLAN_ORIGIN.json'
        raw_binding = json.loads(source_plan.read_bytes()).get('oakink2_raw')
        raw_preparation = bool(raw_binding and raw_ledger.is_file() and
            json.loads(raw_ledger.read_bytes()) == dict(plan_sha256=digest(source_plan),source=raw_binding))
        if (not latest or latest['stage']!='prelude' or flow.get('status') not in
                ('running','prelude_incomplete','infrastructure_or_execution_error')
                or not (compiled_weak or compiled_provided or raw_preparation)
                or (output/'stages/kinematic_retarget').exists() or native_dir.exists()
                or (reference_dir/'session').exists()):
            raise ValueError('No interrupted Prelude compiled-scene review can be resumed for this episode')
        old_wall=flow.get('end_to_end_wall_s',0.)
        flow.update(status='running')
        flow.pop('error',None)
    elif resume_reference:
        original = json.loads(task_file.read_text())
        if {k:original[k] for k in plan} != plan or original['input_sha256'] != fixed:
            raise ValueError('Pipeline continuation cannot change its task or frozen inputs')
        if (native_dir if route=='native_dynamics' else retarget_dir).exists():
            raise ValueError('An existing downstream stage cannot be silently repeated')
        prior = json.loads((reference_dir/'session/SESSION.json').read_text())
        if reference_engineering_cache is None and prior['status'] != 'infrastructure_or_transport_error':
            raise ValueError('Only the terminal transport failure may resume here')
        if reference_runtime is None or resume_source_package is None:
            raise ValueError('Declare the reference host runtime and original frozen package')
        runtime = Path(reference_runtime).resolve()
        origin = Path(resume_source_package).resolve()
        if not (runtime/'src/agent_retarget/rua/reference.py').is_file() or not (origin/'rua/reference.py').is_file():
            raise ValueError('Reference runtime or original source package is missing')
        flow = json.loads(flow_file.read_text())
        old_wall = flow.get('end_to_end_wall_s', 0.)
        if reference_engineering_cache is not None:
            from .reference_engineering import validate_cache
            cache_path=Path(reference_engineering_cache).resolve()
            cache=validate_cache(cache_path,source_plan)
            restore=json.loads(Path(next(p for p in cache['engineering_input_sha256'] if Path(p).name=='RESTORATION.json')).read_text())
            if Path(restore['original_stage']).resolve()!=reference_dir:
                raise ValueError('Engineering cache belongs to another original reference stage')
            if reference_engineering_state is not None:
                state_record=json.loads(Path(reference_engineering_state).read_text())
                source_stage=Path(state_record['origin']).resolve()
                if not source_stage.is_relative_to(reference_dir):
                    raise ValueError('Restored state must belong to this original reference stage')
                reference_dir=reference_dir/('engineering_'+str(len(list(reference_dir.glob('engineering_*')))+1).zfill(3))
            else:reference_dir=reference_dir/'engineering_001'
            if reference_dir.exists():raise ValueError('Existing engineering stage cannot be repeated')
        flow.update(status='running');flow.pop('error',None)
        serial = len(list((output/'provenance').glob('CONTINUATION_*.json')))+1
        write(output/'provenance'/f'CONTINUATION_{serial:03d}.json', dict(
            current_pipeline_package_sha256=package,
            reference_runtime_package_sha256=implementation_identity(runtime/'src/agent_retarget'),
            original_reference_package_sha256=implementation_identity(origin),
            original_task_sha256=digest(task_file), input_sha256=fixed,
            prior_logical_rounds=len(prior['rounds']), physical_state_resume=False,
            prepared_artifacts_reused=True, new_source_or_seed=False,
            downstream_implementation_revision=True))
        if reference_engineering_cache is not None:
            write(output/'provenance'/f'ENGINEERING_{serial:03d}.json',dict(
                cache=str(cache_path),cache_sha256=digest(cache_path),
                original_sessions=cache['original_sessions'],prior_provider_counts=cache['prior_provider_counts'],
                stage=str(reference_dir),model_batch_limit=json.loads(source_plan.read_text()).get('max_rounds',4),
                numerical_budget_reset=False,original_answers_and_costs_retained=True,
                reason='A previously rejected host primitive now produced new numerical evidence; resume the same reference workbench.'))
    else:
        if reference_runtime is not None or resume_source_package is not None:
            raise ValueError('Reference runtime overrides require explicit transport continuation')
        output.mkdir(parents=True, exist_ok=False)
        write(task_file, dict(plan, input_sha256=fixed, package_source_sha256=package, development=development))
        flow = dict(schema='dex-rua-task-dataflow-v1', name=plan['name'], status='running',
            edges=[], stages=[], task_success=None, whole_architecture_complete=False,
            execution_route=route,search_mode=options['search_mode'] if route=='legacy_rua2' else None,
            max_recoveries=recoveries,recovery_attempts=[])
        old_wall = 0.
        if attribution is not None:
            path=output/'provenance/LIBRARY_ATTRIBUTION.json'
            write(path,dict(source=str(Path(attribution['path']).resolve()),source_sha256=attribution['sha256'],value=value))
            flow['library_attribution']=dict(path=str(path),sha256=digest(path),
                meaning='Explicit stage-specific library bindings; no full-bundle or unchanged-condition equivalence inferred')
    flow.setdefault('max_recoveries',recoveries)
    flow.setdefault('recovery_attempts',[])

    def event(stage, state, **fields):
        if implementation_identity() != package or any(digest(p) != h for p,h in fixed.items()):
            raise RuntimeError('Task implementation or frozen plan changed during execution')
        if stage == 'reference': fields.setdefault('workspace', str(reference_dir))
        elif stage == 'retarget': fields.setdefault('workspace', str(retarget_dir))
        elif stage == 'recovery': fields.setdefault('workspace', str(output/'stages/recovery'/f'revision_{fields.get("revision",0):02d}'))
        elif stage == 'retarget_continuation': fields.setdefault('workspace', str(output/'stages/retarget'/f'after_recovery_{fields.get("revision",0):02d}'))
        flow['stages'].append(dict(stage=stage, state=state, elapsed_wall_s=old_wall+time.monotonic()-began, **fields))
        write(flow_file, flow)

    def artifacts(folder):
        rows = collect_stage_artifacts(folder, json.loads(source_plan.read_text())['manifest'])
        if any(r.get('original_object_tracking_metrics') for r in rows):
            flow['original_reference_tracking_metrics_available'] = True
        return rows

    try:
        source_config=json.loads(source_plan.read_text())
        formal = os.environ.get('DEX_RUA_LIVE_RUNTIME') == '1' and route == 'native_dynamics'
        prelude_dir = output/'stages/prelude'
        kinematic_dir = output/'stages/kinematic_retarget/revision_00'
        prepared_scene = None
        if formal:
            flow['responsible_stages'] = ['prelude', 'kinematic_retarget', 'native_dynamics']
            if reused is None and not resume_reference:
                from .prelude import prepare_pipeline_input

                if resume_prelude and migration and record.get('compiled_scene_revision'):
                    from .compiled_scene_revision import reopen
                    source_plan,prelude_dir,reference_dir=reopen(record,output,source_plan)
                event('prelude','running',workspace=str(prelude_dir),**({'resumed_scene_review':True} if resume_prelude else {}))
                intake = prepare_pipeline_input(source_plan, prelude_dir, reference_dir,
                                                experience=experience, development=development)
                if 'plan' not in intake:
                    flow['status'] = 'prelude_incomplete'
                    flow['reconstruction_requests'] = intake['intake'].get('reconstruction_requests',[])
                    event('prelude', intake['intake'].get('status','incomplete'), workspace=str(prelude_dir),
                          checkpoint=intake.get('checkpoint'), reason=intake['intake'].get('reason'),
                          retained_sessions=intake['intake'].get('retained_sessions',[]),
                          checkpoint_owner=intake['intake'].get('checkpoint_owner'))
                    return flow
                handoff = intake['plan']
                source_plan = Path(handoff['path'])
                flow['provided_prelude'] = handoff
                prepared_scene = intake.get('delivery')
                if prepared_scene is not None:
                    event('prelude', prepared_scene['status'], workspace=str(reference_dir),
                          work='compiled_scene', scene_review=prepared_scene.get('scene_review'),
                          source_plan=handoff, scene_coverage_passed=prepared_scene.get('scene_coverage_passed'))
                    if prepared_scene['status'] != 'stage_complete':
                        flow['status'] = 'prelude_incomplete'
                        flow['reconstruction_requests'] = prepared_scene.get('reconstruction_requests', [])
                        return flow
                else:
                    event('prelude','stage_complete',workspace=str(prelude_dir),artifact=handoff,compiled_scene=intake.get('source_scene'))
            elif resume_reference and 'provided_prelude' in flow:
                handoff = flow['provided_prelude']
                if digest(handoff['path']) != handoff['sha256']:
                    raise ValueError('Resume requires the verified Prelude plan')
                source_plan = Path(handoff['path'])
        stage_owner = 'kinematic_retarget' if formal else 'reference'
        owner_workspace = reference_dir if not formal or prepared_scene is None else kinematic_dir
        estimated_scene_pending = (formal and not resume_reference and reused is None and prepared_scene is None
                                   and not json.loads(source_plan.read_bytes()).get('prelude_compiled_geometry'))
        if not estimated_scene_pending and not (formal and reused is not None):
            event(stage_owner, 'running', workspace=str(owner_workspace))
        if resume_reference:
            if reference_engineering_cache is not None:
                first=reference(source_plan,reference_dir,experience=experience,development=development,
                    engineering_cache=cache_path,engineering_state=reference_engineering_state)
            else:
            # Stage contexts and versions remain separate. Only the original
            # reference host reconstruction runs under its frozen numerical
            # runtime; the current retarget agent consumes the published edge.
                environment = dict(os.environ)
                existing = environment.get('PYTHONPATH','').split(os.pathsep)
                vendor = [p for p in existing if p and 'spider' in p]
                environment['PYTHONPATH'] = os.pathsep.join([str(runtime/'src'), *vendor])
                entry=Path(__file__).resolve().parents[1]/'runtime_entry.py'
                command = [sys.executable,str(entry),'--source-root',str(runtime/'src'),'reference',
                    '--plan',str(source_plan),'--output',str(reference_dir),
                    '--resume-transport','--resume-source-package',str(origin)]
                log = output/'logs'/f'reference_transport_{serial:03d}.log'
                log.parent.mkdir(parents=True,exist_ok=True)
                with log.open('x') as stream:
                    process = subprocess.Popen(command,env=environment,stdout=stream,stderr=subprocess.STDOUT)
                    event(stage_owner if formal else 'reference.transport_process','running',workspace=str(reference_dir),pid=process.pid,
                        command=command,runtime_package_sha256=implementation_identity(runtime/'src/agent_retarget'))
                    code = process.wait()
                if code:
                    raise RuntimeError('Reference transport continuation exited with code '+str(code))
                first = json.loads((reference_dir/'session/SESSION.json').read_text())
        elif reused is not None:
            first,reference_dir,_,proof=reused
            write(output/'provenance/PUBLISHED_REFERENCE.json',proof)
            flow['published_reference']=proof
            event('prelude' if formal else stage_owner,'publication_reused',workspace=str(reference_dir),
                artifact=proof['delivery'],sha256=proof['delivery_sha256'],
                new_model_calls=0,original_stage_read_only=True)
        elif prepared_scene is not None:
            first = prepared_scene
        else:
            def review_estimated_scene(plan, adapter, prepared):
                from .prelude import review_compiled_estimate
                result = review_compiled_estimate(plan,adapter,prepared,prelude_dir)
                event('prelude','stage_complete' if result['passed'] else result.get('status','scene_revision_required'),
                      workspace=str(prelude_dir),compiled_scene=result)
                if result['passed']:
                    event('kinematic_retarget','running',workspace=str(owner_workspace))
                return result
            first = reference(source_plan, reference_dir, experience=experience, development=development,
                              prelude_scene_owner=review_estimated_scene if estimated_scene_pending else None)
            if formal and first['status'] in ('scene_revision_required','scene_review_checkpoint_pending'):
                flow['status'] = 'prelude_incomplete'
                flow['reconstruction_requests'] = first['reconstruction_requests']
                return flow
        provided_reuse = first.get('handoff_kind') in ('provided_reference','kinematic_reference')
        if not formal or first['status'] != 'stage_complete':
            event(stage_owner, first['status'], workspace=str(owner_workspace),
                  physical_reference_complete=first['physical_reference_complete'],
                  mode=first.get('reference_mode', 'trajectory_construction'))
        flow['input_route'] = 'prelude_scene_to_kinematics' if formal else 'rua1_reference_handoff'
        if first['status'] != 'stage_complete':
            flow['status'] = 'kinematic_retarget_incomplete' if formal else 'reference_failed'
            return flow
        publication = reference_handoff(first, reference_dir)
        if route=='native_dynamics':
            from .native_dynamics import run as run_native_dynamics

            kinematic_options = {}
            if formal:
                from .kinematic_retarget import prepare, SceneRevisionRequired
                try:
                    target = plan.get('kinematic_target_hand_template') or source_config.get(
                        'scene_completion',{}).get('robot_template')
                    kinematics = prepare(publication,kinematic_dir,target_hand_template=target)
                except SceneRevisionRequired as exc:
                    flow.update(status='prelude_incomplete',reconstruction_requests=exc.findings)
                    event('prelude','scene_revision_required',workspace=str(prelude_dir),
                          publication=str(publication),reconstruction_requests=exc.findings)
                    return flow
                kinematic_options['kinematic_delivery'] = kinematics
                flow['edges'].append(dict(source='prelude',destination=stage_owner,revision=0,
                    artifact=str(publication),sha256=digest(publication),payload='Accepted source and actual scene'))
                event(stage_owner,'stage_complete',workspace=str(kinematic_dir),artifact=kinematics)
            flow['edges'].append(dict(source=stage_owner,destination='native_dynamics',revision=0,
                artifact=(kinematics['path'] if formal else str(publication)),sha256=(kinematics['sha256'] if formal else digest(publication)),payload='Published source-bound kinematic reference'))
            flow['native_dynamics_result']=str(native_dir/'NATIVE_DYNAMICS_RESULT.json')
            event('native_dynamics','running',workspace=str(native_dir))
            baseline=plan.get('native_dynamics_baseline')
            second=run_native_dynamics(publication,native_dir,**kinematic_options,
                **({'baseline':plan_path.parent/baseline} if baseline else {}))
            execution=second['execution']
            reviewed=second.get('source_review') or {}
            complete=bool(execution.get('full_source_coverage') and execution.get('independently_replayed')
                          and not execution.get('failure'))
            event('native_dynamics','replayed' if complete else 'execution_incomplete',workspace=str(native_dir),
                  physical_valid=execution.get('physical_valid'),source_review_outcome=reviewed.get('outcome'))
            status = 'native_dynamics_complete' if complete else 'native_dynamics_incomplete'
            if 'operation_status' in second:
                flow.update(native_dynamics_result=second['result_path'], native_operation_status=second['operation_status'],
                            native_operation_cycle=str(native_dir/'NATIVE_DYNAMICS_RESULT.json'))
                if second['operation_status'] != 'verified':
                    status = 'native_dynamics_incomplete'
            elif os.environ.get('DEX_RUA_LIVE_RUNTIME')=='1':
                status = 'native_dynamics_incomplete'
            elif complete and (execution.get('physical_valid') is False or
                    reviewed.get('outcome') in ('violated', 'incomplete', 'undetermined')):
                status = 'native_dynamics_incomplete'
            flow.update(status=status, source_review_outcome=reviewed.get('outcome'),
                        task_success=True if second.get('operation_status')=='verified' else None)
            return flow
        from .retarget import retarget
        if not provided_reuse:
            event('reference_evaluation', 'recorded', candidates=artifacts(reference_dir))
        # A reference conflict is a versioned feedback edge, not an in-place edit.
        first_execution_revision = None
        for revision in range(revisions+1):
            direct = first.get('handoff_kind') in ('provided_reference','kinematic_reference')
            solution = publication
            flow['edges'].append(dict(source='reference', destination='retarget',
                revision=revision, artifact=str(solution), sha256=digest(solution),
                payload=('Published source-bound geometry/reference/initialization/clock; unexecuted robot compatibility proposal' if direct else
                         'Actual full controls/state/model/clock; read-only upstream')))
            event('retarget', 'running', revision=revision)
            try:
                second = retarget(solution, retarget_dir, robot_type=plan['robot_type'],
                    embodiment_type=plan['embodiment_type'], world_batch_size=plan['world_batch_size'],
                    program_wall_s=plan['program_wall_s'], experience=experience, development=development,
                    remaining_reference_revisions=revisions-revision, **options)
            except Exception as stage_error:
                if repair_options is None:
                    raise
                # A later program/transport fault must not erase an already
                # independently witnessed manipulation failure. Missing review,
                # undetermined evidence, prefixes and integrity failures never
                # become permission to spend another scientific attempt.
                try:
                    _failed_baseline(retarget_dir/'candidates/candidate_000')
                except (ValueError, OSError, KeyError, TypeError):
                    raise stage_error
                retained=dict(error_type=type(stage_error).__name__,error=str(stage_error),
                    workspace=str(retarget_dir),original_session_retained=True,
                    repair_admission='Complete replay and immutable violated source review, independently of this infrastructure error')
                flow.setdefault('retarget_stage_errors',[]).append(retained)
                event('retarget','infrastructure_or_execution_error',revision=revision,**retained)
                second=dict(status='infrastructure_or_execution_error_with_verified_source_failure')
            if second.get('v2_reference_conditioning_selected'):
                flow['algorithm'] = 'stock+v2_conditioning' if options['search_mode']=='stock' else 'programmed+v2_conditioning'
                flow['retarget_conditioning'] = dict(
                    receipt=second['v2_reference_conditioning_receipt'],
                    sha256=second['v2_reference_conditioning_sha256'],
                    robot_reference_changed=second.get('v2_robot_reference_changed'),
                    live_warmstart_requested=second.get('v2_live_warmstart_requested'),
                    no_op=((not second['v2_robot_reference_changed'] and not second['v2_live_warmstart_requested'])
                        if type(second.get('v2_robot_reference_changed')) is bool
                        and type(second.get('v2_live_warmstart_requested')) is bool else None))
            event('retarget', second['status'], revision=revision)
            # Archive/score every executed version before any upstream request.
            # A later successful revision must not overwrite first-attempt scores.
            current_artifacts = artifacts(retarget_dir)
            if current_artifacts:
                group = 'first_attempt' if first_execution_revision is None else 'reference_revision'
                if first_execution_revision is None:
                    first_execution_revision = revision
                    flow['first_attempt_status'] = second['status']
                    flow['first_execution_revision'] = revision
                event('independent_evaluation', 'recorded', candidates=current_artifacts,
                    group=group, revision=revision, source_consistent=second['status']=='stage_complete')
            flow['final_retarget_status'] = second['status']
            flow['retarget_execution_outcome'] = second['status']
            flow['source_review_outcome'] = second.get('source_review_outcome')
            if second['status'] != 'upstream_revision_requested':
                break
            request = retarget_dir/'REFERENCE_REVISION_REQUEST.json'
            request_value = json.loads(request.read_text())
            if request_value['parent_solution_sha256'] != digest(solution):
                raise ValueError('Correction request is bound to another upstream version')
            evidence = request_value.get('execution_evidence')
            if evidence:
                folder = retarget_dir/'candidates/candidate_000/execution'
                for key, name in (('execution_sha256','execution.npz'),('execution_report_sha256','EXECUTION.json'),
                                  ('model_sha256','model.mjb'),('protocol_sha256','protocol.json')):
                    if evidence[key] != digest(folder/name):
                        raise ValueError('Correction execution evidence changed')
            event('reference_revision_request', 'recorded', artifact=str(request), sha256=digest(request), revision=revision)
            if revision == revisions:
                flow['status'] = 'reference_revision_budget_exhausted'
                return flow
            original_plan = json.loads(source_plan.read_text())
            revised_plan = dict(original_plan)
            # Only the explicitly public correction request crosses upstream;
            # no downstream context/history or evaluator reference is forwarded.
            prior_plan = json.loads((revision_plan if revision else source_plan).read_text())
            revised_plan['previous_execution_evidence'] = prior_plan.get('previous_execution_evidence', []) + [request_value]
            revised_plan.pop('prior_revision', None)
            revised_plan.pop('prepared_input', None)
            revision_plan = output/'provenance'/f'reference_revision_{revision+1:02d}.json'
            write(revision_plan, revised_plan)
            fixed[str(revision_plan)] = digest(revision_plan)
            reference_dir = output/'stages/reference'/f'revision_{revision+1:02d}'
            retarget_dir = output/'stages/retarget'/f'revision_{revision+1:02d}'
            flow['edges'].append(dict(source='retarget', destination='reference',
                revision=revision+1, artifact=str(request), sha256=digest(request), payload='Public correction request'))
            event('reference', 'running', revision=revision+1)
            first = reference(revision_plan, reference_dir, experience=experience, development=development)
            event('reference', first['status'], revision=revision+1)
            if first['status'] != 'stage_complete':
                flow['status'] = 'reference_failed'
                return flow
            publication = reference_handoff(first, reference_dir)
            if first.get('handoff_kind') not in ('provided_reference','kinematic_reference'):
                event('reference_evaluation', 'recorded', candidates=artifacts(reference_dir), revision=revision+1)
        flow.setdefault('first_attempt_status', second['status'])
        if second['status']=='source_review_infrastructure_error':
            flow.update(status='infrastructure_or_execution_error',
                error=second.get('source_review_error'),offline_repair_status='blocked_by_review_infrastructure')
            flow['final_task_metrics_available']=False
            flow['estimated_reference_is_gt']=False
            return flow
        flow['status'] = ('main_path_complete' if second['status']=='stage_complete' else
            second['status'] if second['status'] in ('source_fidelity_violated',
                'physical_checks_failed','source_evidence_incomplete') else 'retarget_failed')
        flow['recovery_stop_reason']='not_needed' if second['status']=='stage_complete' else 'disabled_or_zero_budget'
        if repair_options is not None and second['status'] != 'stage_complete':
            try:
                _run_offline_repair(solution, retarget_dir/'candidates/candidate_000',
                    output/'stages/retarget/offline_repair', flow, plan, repair_options,
                    event, artifacts, development=development)
            except OfflineRepairUnavailable as unavailable:
                flow['offline_repair_status']=unavailable.disposition
                event('offline_repair','not_applicable',reason=str(unavailable),
                    workspace=str(output/'stages/retarget/offline_repair'))
            flow['final_task_metrics_available'] = False
            flow['estimated_reference_is_gt'] = False
            return flow
        failed_dir,failed_stage,failed_revision=retarget_dir,'retarget',revision
        for cycle in range(recoveries if second['status']!='stage_complete' else 0):
            failed = failed_dir/'candidates/candidate_000'
            witness = failed/'execution/EXECUTION.json'
            record = json.loads(witness.read_text()) if witness.exists() else {}
            if not (record.get('full_source_coverage') and record.get('independently_replayed') and not record.get('failure')):
                flow['recovery_stop_reason']='no_complete_actual_failure_to_recover'
                event('recovery', 'not_applicable', revision=cycle,
                    reason='No complete numerical failed attempt; infrastructure errors cannot be reset into success')
                break
            from .recovery import recovery
            from agent_retarget.retarget.upstream import bind_executed_parent
            recovery_dir = output/'stages/recovery'/f'revision_{cycle:02d}'
            # Rebind both rich and weak routes to this actual latest failed
            # trajectory. Reusing the original RUA1 seed here discards changes
            # made by RUA2 or a preceding recovery in the warm-start tail.
            recovery_parent = bind_executed_parent(solution, failed,
                output/'inputs/recovery_parent'/f'revision_{cycle:02d}')
            attempt=dict(cycle=cycle,failed_candidate=str(failed),parent=str(recovery_parent),status='running',
                counts_as_additional_source=False)
            flow['recovery_attempts'].append(attempt)
            flow['edges'].append(dict(source=failed_stage, destination='recovery',
                source_revision=failed_revision, destination_revision=cycle,
                artifact=str(recovery_parent), sha256=digest(recovery_parent),
                payload='Actual latest failed controls, state and solver; all prior attempts retained'))
            event('recovery', 'running',revision=cycle)
            recovered = recovery(recovery_parent, failed, recovery_dir, robot_type=plan['robot_type'],
                embodiment_type=plan['embodiment_type'], world_batch_size=plan['world_batch_size'],
                program_wall_s=plan['program_wall_s'], experience=experience, development=development, **options)
            attempt['status']=recovered['status']
            event('recovery', recovered['status'],revision=cycle)
            flow['recovery_status'] = recovered['status']
            if recovered['status'] != 'recovery_handoff_ready':
                flow['recovery_stop_reason']='recovery_did_not_produce_a_useful_handoff'
                break
            handoff=Path(recovered['handoff']).resolve()
            if not handoff.is_relative_to(recovery_dir):raise ValueError('Recovery returned an external handoff')
            continued_dir=output/'stages/retarget'/f'after_recovery_{cycle:02d}'
            attempt['handoff']=str(handoff)
            flow['edges'].append(dict(source='recovery',destination='retarget_continuation',
                revision=cycle,artifact=str(handoff),sha256=digest(handoff),
                payload='Actual control prefix, recovered integration state and optimized overlap; no builder history'))
            event('retarget_continuation','running',revision=cycle)
            continued=retarget(recovery_parent,continued_dir,robot_type=plan['robot_type'],
                embodiment_type=plan['embodiment_type'],world_batch_size=plan['world_batch_size'],
                program_wall_s=plan['program_wall_s'],experience=experience,development=development,
                recovered_handoff=handoff,**options)
            attempt['continuation_status']=continued['status']
            event('retarget_continuation',continued['status'],revision=cycle)
            event('independent_evaluation','recorded',candidates=artifacts(continued_dir),group='recovery',revision=cycle)
            flow['retarget_continuation_status']=continued['status']
            if continued['status']=='stage_complete':
                flow['status']='recovered_main_path_complete'
                flow['recovery_stop_reason']='complete_source_execution_and_review_passed'
                break
            failed_dir,failed_stage,failed_revision=continued_dir,'retarget_continuation',cycle
            flow['recovery_stop_reason']='declared_recovery_budget_exhausted'
        flow['final_task_metrics_available'] = False
        flow['estimated_reference_is_gt'] = False
        return flow
    except Exception as exc:
        flow.update(status='infrastructure_or_execution_error', error=f'{type(exc).__name__}: {exc}')
        # A later model/host fault cannot erase an already completed physical
        # rollout. Score and seal it without rerunning simulation or review;
        # keep the enclosing task erroneous and never infer task success.
        close_interrupted_stages(flow, artifacts, elapsed=old_wall+time.monotonic()-began)
        raise
    finally:
        flow['end_to_end_wall_s'] = old_wall+time.monotonic()-began
        from .cost import record as record_cost
        try:
            flow['cost']=record_cost(output,wall_s=flow['end_to_end_wall_s'])
        except Exception as error:
            # Cost faults must remain visible without disguising the actual
            # manipulation/infrastructure result as a different kind of error.
            flow['cost']=dict(wall_s=flow['end_to_end_wall_s'],request_accounting_complete=False,
                token_accounting_complete=False,error_type=type(error).__name__)
        write(flow_file, flow)
        flow['evidence_graph'] = write_graph(flow, output/'provenance/DATAFLOW.mmd')
        write(flow_file, flow)


def write_graph(flow, path):
    from .dataflow import task_view, render
    view = task_view(flow, path.parent.parent)
    render(view, path)
    return view


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--retry-before-first-decision',type=Path)
    p.add_argument('--retry-user-repair-request',type=Path)
    p.add_argument('--offline-repair-case',type=Path)
    p.add_argument('--user-repair-request',type=Path)
    p.add_argument('--prior-unanswered-stage',type=Path)
    p.add_argument('--repair-plan',type=Path)
    p.add_argument('--resume-reference',action='store_true')
    p.add_argument('--resume-prelude',action='store_true',help='Continue the retained compiled-scene review in the original episode')
    p.add_argument('--completed-native-stage',type=Path)
    p.add_argument('--completed-native-reference',type=Path)
    p.add_argument('--reference-runtime',type=Path)
    p.add_argument('--resume-source-package',type=Path)
    p.add_argument('--development',action='store_true',
        help='Explicit development run: allow frozen candidate library; not an independent final test')
    a = p.parse_args()
    if a.resume_prelude and (not a.plan or not a.output or a.resume_reference or a.reference_runtime
            or a.resume_source_package or a.retry_before_first_decision or a.offline_repair_case or a.completed_native_stage
            or a.completed_native_reference or a.repair_plan):
        p.error('Prelude resume takes the original --plan and --output')
    if a.retry_user_repair_request and not a.retry_before_first_decision:
        p.error('Retry user request requires same-case predecision retry')
    if (a.user_repair_request or a.prior_unanswered_stage) and not a.offline_repair_case:
        p.error('User request and prior unanswered stage require an explicit offline repair case')
    if a.completed_native_stage or a.completed_native_reference:
        if not (a.plan and a.output and a.completed_native_stage and a.completed_native_reference) or (
                a.development or a.resume_reference or a.retry_before_first_decision or a.offline_repair_case
                or a.repair_plan or a.reference_runtime or a.resume_source_package):
            p.error('Completed native publication needs the original task, reference, verified native stage and new output.')
        from .native_publication import publish
        result = publish(a.plan,a.completed_native_reference,a.completed_native_stage,a.output)
    elif a.retry_before_first_decision:
        if (a.development or a.plan or a.offline_repair_case or a.repair_plan or a.resume_reference
                or a.reference_runtime or a.resume_source_package
                or (a.output and a.output.resolve()!=a.retry_before_first_decision.resolve())):
            p.error('Predecision retry uses the same case; no new inputs, output or budgets allowed')
        result=retry_before_first_decision(a.retry_before_first_decision,user_repair_request=a.retry_user_repair_request)
    elif a.offline_repair_case:
        if not a.output:p.error('Offline repair requires --output')
        if a.plan or not a.repair_plan or a.resume_reference or a.reference_runtime or a.resume_source_package:
            p.error('Offline repair requires --repair-plan and excludes a new main plan or transport resume')
        result=offline_repair_case(a.offline_repair_case,a.repair_plan,a.output,development=a.development,user_repair_request=a.user_repair_request,prior_budget=a.prior_unanswered_stage)
    else:
        if not a.plan or not a.output or a.repair_plan:
            p.error('A main execution requires --plan; --repair-plan belongs to --offline-repair-case')
        result = pipeline(a.plan, a.output, resume_prelude=a.resume_prelude, resume_reference=a.resume_reference,
            reference_runtime=a.reference_runtime,resume_source_package=a.resume_source_package,
            development=a.development)
    print(json.dumps(dict(status=result['status'], task_success=result.get('task_success'))))
    if result['status'] not in ('native_dynamics_complete','main_path_complete', 'recovered_main_path_complete', 'repaired_main_path_complete'):
        raise SystemExit(1)
