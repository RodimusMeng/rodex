"""Run scene preparation, kinematic publication, native dynamics and independent replay."""
from pathlib import Path
import json
import time
import os
import subprocess
import sys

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
    raise ValueError('A completed kinematic publication with a bound source is required')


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


def close_interrupted_stages(flow, *, elapsed):
    """Report the actual interrupted stage and preserve existing artifacts."""
    latest = {}
    for row in flow['stages']:
        if row.get('stage') in ('prelude','kinematic_retarget','native_dynamics','reference'):
            latest[(row['stage'], row.get('workspace'))] = row
    for (stage, workspace), row in latest.items():
        if row['state'] == 'running':
            flow['stages'].append(dict(stage=stage, workspace=workspace, revision=row.get('revision',0),
                state='infrastructure_or_execution_error', elapsed_wall_s=elapsed, error=flow['error']))
    flow['task_success'] = None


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
    required={'name','reference_plan'}
    supported=required | {'experience','published_reference','library_attribution','execution_route',
                          'native_dynamics_baseline','kinematic_target_hand_template'}
    if not isinstance(plan,dict) or not required <= plan.keys() <= supported:
        raise ValueError('Expected a named three-stage task with a reference plan and native options')
    route=plan.get('execution_route')
    historical_layout = resume_reference and (output/'TASK.json').is_file()
    if resume_reference or resume_prelude:
        saved_flow=output/('DATAFLOW.json' if historical_layout else 'provenance/DATAFLOW.json')
        if saved_flow.is_file():
            recorded_route=json.loads(saved_flow.read_text()).get('execution_route')
            if recorded_route is not None and route is not None and recorded_route != route:
                raise ValueError('Requested execution route differs from the retained task')
            route=recorded_route if recorded_route is not None else route
        if route is None:
            raise ValueError('Retained task must explicitly bind the native execution route')
    if route is None:
        route='native_dynamics'
    if route!='native_dynamics':
        raise ValueError('Expected the native_dynamics route')
    if not isinstance(plan['name'], str) or not plan['name'].strip():
        raise ValueError('Every task needs a nonempty name')
    source_plan = Path(plan['reference_plan']).resolve()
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
    if experience:
        fixed[str(Path(experience).resolve())] = digest(experience)
    package = implementation_identity()
    reference_dir = output/'reference' if historical_layout else output/'stages/reference/revision_00'
    native_dir = output/'stages/native_dynamics/revision_00'
    task_file = output/'TASK.json' if historical_layout else output/'provenance/TASK.json'
    flow_file = output/'DATAFLOW.json' if historical_layout else output/'provenance/DATAFLOW.json'
    began = time.monotonic()
    if reference_engineering_state is not None and reference_engineering_cache is None:
        raise ValueError('Engineering state needs the validated original provider cache')
    if reference_engineering_cache is not None and not resume_reference:
        raise ValueError('Engineering recovery must continue an existing same-input pipeline')
    if resume_prelude:
        if resume_reference or reference_runtime or resume_source_package or reused:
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
        if native_dir.exists():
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
            execution_route=route)
        old_wall = 0.
        if attribution is not None:
            path=output/'provenance/LIBRARY_ATTRIBUTION.json'
            write(path,dict(source=str(Path(attribution['path']).resolve()),source_sha256=attribution['sha256'],value=value))
            flow['library_attribution']=dict(path=str(path),sha256=digest(path),
                meaning='Explicit stage-specific library bindings; no full-bundle or unchanged-condition equivalence inferred')

    def event(stage, state, **fields):
        if implementation_identity() != package or any(digest(p) != h for p,h in fixed.items()):
            raise RuntimeError('Task implementation or frozen plan changed during execution')
        if stage == 'reference': fields.setdefault('workspace', str(reference_dir))
        flow['stages'].append(dict(stage=stage, state=state, elapsed_wall_s=old_wall+time.monotonic()-began, **fields))
        write(flow_file, flow)

    try:
        source_config=json.loads(source_plan.read_text())
        formal = os.environ.get('DEX_RUA_LIVE_RUNTIME') == '1'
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
                inherited = [p for p in environment.get('PYTHONPATH','').split(os.pathsep) if p]
                source_tree = str(runtime/'src')
                environment['PYTHONPATH'] = os.pathsep.join([source_tree, *(p for p in inherited if p != source_tree)])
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
        if not formal or first['status'] != 'stage_complete':
            event(stage_owner, first['status'], workspace=str(owner_workspace),
                  physical_reference_complete=first['physical_reference_complete'],
                  mode=first.get('reference_mode', 'trajectory_construction'))
        flow['input_route'] = 'prelude_scene_to_kinematics' if formal else 'rua1_reference_handoff'
        if first['status'] != 'stage_complete':
            flow['status'] = 'kinematic_retarget_incomplete' if formal else 'reference_failed'
            return flow
        publication = reference_handoff(first, reference_dir)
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
    except Exception as exc:
        flow.update(status='infrastructure_or_execution_error', error=f'{type(exc).__name__}: {exc}')
        close_interrupted_stages(flow, elapsed=old_wall+time.monotonic()-began)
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
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume-reference',action='store_true')
    p.add_argument('--resume-prelude',action='store_true',help='Continue the retained compiled-scene review in the original episode')
    p.add_argument('--completed-native-stage',type=Path)
    p.add_argument('--completed-native-reference',type=Path)
    p.add_argument('--reference-runtime',type=Path)
    p.add_argument('--resume-source-package',type=Path)
    p.add_argument('--development',action='store_true',
        help='Explicit development run: allow frozen candidate library; not an independent final test')
    a = p.parse_args()
    if a.resume_prelude and (a.resume_reference or a.reference_runtime or a.resume_source_package
            or a.completed_native_stage or a.completed_native_reference):
        p.error('Prelude continuation requires the original task and workspace')
    if a.completed_native_stage or a.completed_native_reference:
        if not (a.completed_native_stage and a.completed_native_reference) or (
                a.development or a.resume_reference or a.reference_runtime or a.resume_source_package):
            p.error('Completed native publication needs the original task, reference, verified native stage and new output.')
        from .native_publication import publish
        result = publish(a.plan,a.completed_native_reference,a.completed_native_stage,a.output)
    else:
        result = pipeline(a.plan, a.output, resume_prelude=a.resume_prelude, resume_reference=a.resume_reference,
            reference_runtime=a.reference_runtime,resume_source_package=a.resume_source_package,
            development=a.development)
    print(json.dumps(dict(status=result['status'], task_success=result.get('task_success'))))
    if result['status'] != 'native_dynamics_complete':
        raise SystemExit(1)
