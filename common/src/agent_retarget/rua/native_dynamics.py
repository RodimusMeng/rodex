"""Run the native dynamics diagnostic from a published kinematic reference."""
from agent_retarget.case_phase_timing import timed
import argparse
import json
import os
from pathlib import Path

from agent_retarget.common import digest, dump, verified_digest


def same_source_operation(previous, current):
    """Accept the same signed source card when the host adds derived object goals."""
    if previous == current:
        return True
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return False
    if (not previous.get('task_card_sha256') or previous['task_card_sha256'] != current.get('task_card_sha256')
            or set(previous) != set(current)
            or any(previous[name] != current[name] for name in previous if name != 'phases')):
        return False
    old_phases, new_phases = previous.get('phases'), current.get('phases')
    if not isinstance(old_phases, list) or not isinstance(new_phases, list) or len(old_phases) != len(new_phases):
        return False
    for old, new in zip(old_phases,new_phases):
        if old == new:
            continue
        if (not isinstance(old,dict) or not isinstance(new,dict)
                or 'object_goal' in old or set(new)-set(old) != {'object_goal'}
                or any(new.get(name)!=value for name,value in old.items())):
            return False
    return True


@timed("dynamics")
def run(reference, output, *, review_source=True, baseline=None, resume=False, retained_adoption=None,
        kinematic_delivery=None, reviewed_delivery_selection=None, workbench_predecessors=(),
        runtime_epoch=None, verify_runtime_epoch=False, edit_prior_replay=False):
    from .harness_audit import grade_native_outcome
    from agent_retarget.retarget.upstream import PROVIDED, load
    from agent_retarget.retarget.reference_execution import execute, replay_binding_scope

    reference,output=Path(reference).resolve(),Path(output).resolve()
    signature=digest(reference)
    if json.loads(reference.read_text()).get('schema')!=PROVIDED:
        raise ValueError('Select a published kinematic reference')
    source,proposal=load(reference)
    operation=None
    if source.get('source_task_card'):
        from .prelude_semantic_handoff import SourceOperation
        operation=SourceOperation(source['source_task_card'],source['manifest'])
    live=os.environ.get('DEX_RUA_LIVE_RUNTIME')=='1'
    if review_source and operation is None:
        raise ValueError('Source-grounded dynamics requires the original source task card for the owning role.')
    if live:
        if not review_source or operation is None:
            raise ValueError('Live dynamics requires the native operation cycle and a verified source task card')
    source_sha = digest(source['manifest'])
    earlier = None
    if edit_prior_replay and baseline is None:
        raise ValueError('Bind the verified prior replay before choosing its controls.')
    if baseline is not None:
        baseline = Path(baseline).resolve()
        prior = json.loads((baseline/'NATIVE_DYNAMICS_INPUT.json').read_text())
        if (prior['source_manifest_sha256'] != source_sha or
                not same_source_operation(prior.get('source_operation'),operation.overview() if operation else None)):
            raise ValueError('A native rehearsal baseline must use the same frozen source operation')
        earlier = _replay_state(baseline)
        if edit_prior_replay:
            earlier['start_as_control_parent'] = True
    if retained_adoption is not None and (resume or not operation or not review_source):
        raise ValueError('Retained native adoption starts a distinct reviewed native owner.')
    if resume and (not operation or not review_source):
        raise ValueError('Resume the native operation session with its original reviewed source task card')
    recorded = output/'NATIVE_DYNAMICS_INPUT.json'
    if resume and not recorded.is_file():
        raise ValueError('Native continuation requires the original dynamics input record')
    if resume:
        recorded_input = json.loads(recorded.read_bytes())
        if kinematic_delivery is None:
            kinematic_delivery = recorded_input.get('kinematic_delivery')
        if reviewed_delivery_selection is None:
            reviewed_delivery_selection = recorded_input.get('reviewed_delivery_selection')
    if live and not resume and kinematic_delivery is None:
        from .kinematic_retarget import prepare
        kinematic_delivery = prepare(reference, output.parent/(output.name+'_kinematics'))
    if kinematic_delivery is not None:
        from .kinematic_retarget import read_prepared

        kinematic_root = Path(kinematic_delivery['path']).resolve().parent
        checks = (kinematic_root if kinematic_root.is_relative_to(output.resolve().parent.parent)
                  else output.parent/(output.name+'_scene_checks'))
        prepared, source = read_prepared(kinematic_delivery, reference, scene_workspace=checks, return_source=True)
    else:
        if live and source['source_kind']=='provided_human_reference':
            from .scene_review import verify_live_provided_scene

            verify_live_provided_scene(source)
        from .kinematic_mount import source_artifacts
        if source_artifacts(source,Path(source['prepared']).resolve()):
            raise ValueError('Dynamics requires the verified mounted kinematic delivery for an objects-only scene')
        if source.get('pending_kinematic_hand'):
            raise ValueError('A mixed source needs its grounded kinematic delivery before dynamics')
        prepared=Path(source['prepared'])
        if proposal is None:
            if resume:
                prepared=output/'target_hand'
            else:
                from agent_retarget.retarget.stage_source import load as load_source
                from agent_retarget.rgbd.estimated_sim_source import prepare_robot_proposal
                output.mkdir(parents=True,exist_ok=False)
                prepared=prepare_robot_proposal(load_source(source['bundle']),output/'target_hand')
        # Reject stale/cross-role target arrays before spending model rounds.
        tracked_bindings, _ = replay_binding_scope(prepared)
        if operation:
            import numpy as np
            with np.load(prepared/'reference.npz',allow_pickle=False) as archive:
                native_clock=archive['time_s']
            if (native_clock[0]>operation.clock[0]+1e-7 or native_clock[-1]<operation.clock[-1]-1e-7):
                raise ValueError('Native reference does not cover the reviewed original operation clock')
        if os.environ.get('DEX_RUA_LIVE_RUNTIME')=='1':
            import mujoco
            from agent_retarget.retarget.hand_model import verify_object_contact_paths

            model=mujoco.MjModel.from_binary_path(str(prepared/'model.mjb'))
            actor_scope=json.loads(Path(source['source_receipt']).read_text())['active_hands']
            verify_object_contact_paths(model,tracked_bindings,actor_scope)
    protocol=json.loads(Path(source['protocol']).read_text())['config']
    if digest(reference)!=signature or any(digest(name)!=value for name,value in source['input_sha256'].items()):
        raise ValueError('Published kinematic inputs changed before native dynamics')
    if kinematic_delivery is not None:
        source = dict(source, kinematic_delivery=kinematic_delivery)
    request=dict(reference_sha256=signature,source_manifest_sha256=source_sha,
                 first_native_reference_sha256=digest(prepared/'reference.npz'),
                 execution_route='native_diagnostic_and_independent_replay')
    if kinematic_delivery is not None:
        request['kinematic_delivery'] = kinematic_delivery
    if operation:
        request['source_operation']=operation.overview()
    if earlier:
        request['baseline_native_replay']=earlier
    if retained_adoption is not None:
        request['retained_adoption']=retained_adoption
    if reviewed_delivery_selection is not None:
        if not operation or not review_source:
            raise ValueError('Bind reviewed delivery selection to the native source operation.')
        from .native_delivery_selection import read_binding, scope
        read_binding(reviewed_delivery_selection, scope(operation, source['manifest'], prepared))
        request['reviewed_delivery_selection'] = reviewed_delivery_selection
        source = dict(source, reviewed_delivery_selection=reviewed_delivery_selection)
    if workbench_predecessors:
        from .workbench_learning import checked_predecessors
        request['workbench_predecessors'] = checked_predecessors(output, request, workbench_predecessors)
    elif resume and (histories := recorded_input.get('workbench_predecessors')):
        from .workbench_learning import checked_predecessors
        current = checked_predecessors(output, request, [Path(row['session']).parents[1] for row in histories])
        if current != histories:
            raise ValueError('The signed native workbench predecessor changed.')
        request['workbench_predecessors'] = histories
    paths={'inputs':Path(source['bundle']).resolve(), 'prepared':prepared.resolve()}
    if resume:
        if request!=json.loads(recorded.read_text()) or any(
                not (output/name).is_symlink() or (output/name).resolve()!=path for name,path in paths.items()):
            raise ValueError('Retained native dynamics inputs have changed')
        session_file=output/'operation_cycle/session/SESSION.json'
        admitted = ('running',) if runtime_epoch is not None else ('infrastructure_or_transport_error',)
        if runtime_epoch is not None:
            from .native_runtime_epoch import read_boundary
            boundary = read_boundary(runtime_epoch, session_file.parent)
            if boundary.get('empty_tls') or boundary.get('undispatched_stop'):
                admitted = (*admitted,'infrastructure_or_transport_error')
            if boundary.get('owner_repair'):
                admitted = (*admitted,'owner_blocked')
        if not session_file.is_file() or json.loads(session_file.read_text()).get('status') not in admitted:
            raise ValueError('Resume needs its original transport interruption or a bound round-boundary runtime epoch.')
    else:
        if proposal is not None or kinematic_delivery is not None:
            output.mkdir(parents=True,exist_ok=False)
        for name,path in paths.items():
            (output/name).symlink_to(path,target_is_directory=True)
        dump(recorded,request)
    if operation and review_source:
        from .native_operation_cycle import NativeOperationCycle

        cycle=NativeOperationCycle(source,operation,prepared,protocol,output/'operation_cycle',
                baseline=earlier,resume=resume,max_rounds=3 if retained_adoption is not None else 10)
        published = None

        def publish_result(session):
            nonlocal published
            trial = cycle.selected or next(reversed(cycle.trials.values()), None)
            status = ('verified' if cycle.selected else 'owner_blocked' if session['status']=='owner_blocked'
                      else 'needs_revision' if trial else 'preflight_incomplete')
            result = dict(operation_status=status, operation_session_status=session['status'],
                          operation_rounds=[cycle._feedback(row) for row in cycle.trials.values()],
                          operation_session=str(cycle.root/'session/SESSION.json'),
                          execution={}, source_review=None, result_path=None)
            if retained_adoption is not None:
                result['retained_adoption']=retained_adoption
            if trial:
                path = Path(trial['result']['path'])
                result.update(json.loads(path.read_text()), result_path=str(path))
            if status == 'owner_blocked':
                result['operation_status'] = status
                result['owner_dependency'] = session['value']['reason']
                result['task_success'] = False
                result['source_intent_verified'] = False
            dump(output/'NATIVE_DYNAMICS_RESULT.json', result)
            dump(output/'OUTCOME_GRADE.json', grade_native_outcome(result, kinematic_publication_verified=True))
            published = result
            return result

        cycle.workbench_histories=request.get('workbench_predecessors', ())
        cycle.runtime_epoch=runtime_epoch
        cycle.verify_runtime_epoch=verify_runtime_epoch
        cycle.publish_selected=publish_result
        if retained_adoption is not None:
            cycle.adopt_retained_source_reassessment(retained_adoption)
            session=cycle.run_retained_adoption()
        else:
            session=cycle.run()
        if verify_runtime_epoch:
            return session
        return published if published is not None else publish_result(session)
    execution=execute(prepared,protocol,output/'execution')
    result=dict(execution=execution,source_review=None)
    result_path=output/'NATIVE_DYNAMICS_RESULT.json'
    dump(result_path,result)
    dump(output/'OUTCOME_GRADE.json', grade_native_outcome(result, kinematic_publication_verified=True))
    return result


def verify_replay_pair(prepared, execution, *, hashes=None, reference_version=None):
    """Check that the retained controls actually ran on the model and reference being inspected."""
    prepared, execution = Path(prepared), Path(execution)
    hashes = {} if hashes is None else hashes

    def signature(path):
        key = str(path)
        if key not in hashes:
            hashes[key] = verified_digest(path)
        return hashes[key]

    receipt = json.loads((execution/'EXECUTION.json').read_text())
    if (not receipt.get('independently_replayed') or not receipt.get('full_source_coverage')
            or receipt.get('failure') or (receipt.get('replay') or {}).get('verified') is False):
        raise ValueError('A native comparison requires a full archived independent replay')
    archived = receipt.get('input_sha256', {})
    for name, legacy in (('model.mjb', 'model_sha256'), ('execution.npz', 'execution_sha256'),
                         ('protocol.json', 'protocol_sha256')):
        if signature(execution/name) != archived.get(name, receipt.get(legacy)):
            raise ValueError(f'Replay archive {name} differs from its execution receipt. Reopen the recorded execution directory.')
    if (not (prepared/'model.mjb').samefile(execution/'model.mjb')
            and signature(prepared/'model.mjb') != signature(execution/'model.mjb')):
        raise ValueError('The prepared model differs from the executed model. Use the prepared directory retained with this replay.')
    protocol = json.loads((execution/'protocol.json').read_text())
    version = signature(prepared/'reference.npz')
    # Older protocols did not record a reference hash. Retain their original model/control checks.
    recorded = protocol.get('reference_sha256')
    if (recorded is not None and recorded != version) or (reference_version is not None and reference_version != version):
        raise ValueError('The prepared reference differs from the replay binding. Reopen the same trial and keep later edits separate.')
    return version


def _replay_state(folder):
    prepared = folder/'prepared'
    execution = folder/'execution'
    return dict(prepared=str(prepared), execution=str(execution),
                reference_version=verify_replay_pair(prepared, execution))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--no-source-review',action='store_true')
    parser.add_argument('--baseline',type=Path,help='Optional previous native replay of this same source')
    parser.add_argument('--resume-transport',action='store_true',help='Resume the original sealed native cycle after a transport interruption')
    parser.add_argument('--reviewed-delivery-selection', type=Path,
                        help='Retained independently reviewed candidate selection for this exact source and scene')
    parser.add_argument('--workbench-predecessor', type=Path, action='append', default=[],
                        help='Retain the workbench of a same-case native predecessor that uses the same signed delivery.')
    args=parser.parse_args()
    selection = None
    if args.reviewed_delivery_selection is not None:
        from agent_retarget.common import verified_digest
        path = args.reviewed_delivery_selection.resolve(strict=True)
        selection = dict(path=str(path), sha256=verified_digest(path))
    run(args.reference,args.output,review_source=not args.no_source_review,baseline=args.baseline,
        resume=args.resume_transport,reviewed_delivery_selection=selection,
        workbench_predecessors=args.workbench_predecessor)
