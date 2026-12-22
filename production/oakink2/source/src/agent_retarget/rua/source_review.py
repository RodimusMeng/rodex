"""Independent qualitative source/execution review, separate from GT scoring.

The reviewer receives original observations and committed execution only. It
cannot edit trajectories, scenes, physics, or the observation-stage intervals.
This is a bounded visual check, never a replacement for numerical task metrics.
"""
from agent_retarget.case_phase_timing import timed
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from agent_retarget.rgbd.observation_tools import ObservationTools
from agent_retarget.rgbd.observations import load as load_manifest, depth_info
from agent_retarget.rgbd.rgbd_contract import relative_file
from agent_retarget.rgbd.visual_evidence import write
from .perception import digest
from agent_retarget.retarget.reference_media import render
from .observe import obj
from .program import Tool
from .session import run
from .review_protocol import bind as bind_review_protocol, source_outcome


class ContactTimeline:
    """Read the existing independent replay's endpoint records, without scoring.

    No interpolation, simulation or missing-value substitution. Full curves are
    paged; the overview scans every recorded endpoint, including quiet periods.
    Group names come from the existing contact provider, not a new support test.
    """
    groups = ('left_distal', 'left_other', 'right_distal', 'right_other', 'support', 'other')

    def __init__(self, clock, contacts, *, summaries=None):
        self.clock = np.asarray(clock, dtype=float)
        self.contacts = contacts
        if (self.clock.ndim != 1 or not len(self.clock) or not np.isfinite(self.clock).all()
                or np.any(np.diff(self.clock) < 0)):
            raise ValueError('Contact evidence needs the complete finite source clock')
        if contacts is not None and len(contacts) != len(self.clock):
            raise ValueError('Contact evidence and execution controls have different coverage')
        summary_fields = ('normal_force_n','contact_coverage','load_scope','contact_counts','wrenches_world_com')
        self.endpoint_summaries = [
            {oid: (dict({key: record[key] for key in summary_fields if key in record},
                        contact_coverage=record.get('contact_coverage','unverified_provider_summary')) if record else {})
             for oid, record in frame.items()}
            for frame in (summaries if summaries is not None else contacts or ())
        ]
        if contacts is not None and len(self.endpoint_summaries) != len(self.clock):
            raise ValueError('Contact summaries and execution controls have different coverage')
        self.objects = sorted({oid for row in self.endpoint_summaries for oid in row})

    @staticmethod
    def _force(row, group):
        value = row.get('normal_force_n', {}).get(group)
        return float(value) if type(value) in (int, float) and np.isfinite(value) else None

    def overview(self):
        objects = []
        for oid in self.objects:
            records = [row.get(oid, {}) for row in self.endpoint_summaries]
            forces = {g: [self._force(row, g) for row in records] for g in self.groups}
            summaries = {}
            for g, values in forces.items():
                known = [(i, v) for i, v in enumerate(values) if v is not None]
                peak = max(known, key=lambda x: x[1]) if known else None
                summaries[g] = dict(known_endpoints=len(known), missing_endpoints=len(values)-len(known),
                    positive_endpoints=sum(v > 0 for _, v in known),
                    negative_endpoints=sum(v < 0 for _, v in known),
                    maximum_normal_force_n=peak[1] if peak else None,
                    peak_control_frame=peak[0] if peak else None)
            # Exact recorded zero is descriptive, not an invented grasp threshold.
            empty = [all(forces[g][i] == 0 for g in self.groups[:4])
                     for i in range(len(records))]
            runs = []; start = None
            for i, value in enumerate(empty + [False]):
                if value and start is None: start = i
                if not value and start is not None:
                    runs.append((start, i-1)); start = None
            longest = max(runs, key=lambda x: self.clock[x[1]]-self.clock[x[0]]) if runs else None
            objects.append(dict(object_id=oid, force_groups=summaries,
                contact_coverage=sorted({r.get('contact_coverage', 'unverified_provider_summary') for r in records}),
                longest_recorded_zero_hand_force_window=(dict(first_control_frame=longest[0],
                    last_control_frame=longest[1],source_start_s=float(self.clock[longest[0]]),
                    source_end_s=float(self.clock[longest[1]])) if longest else None)))
        return dict(channel='available' if self.contacts is not None else 'unavailable',
            coverage='All archived control endpoints; full curves available through inspect_execution_contacts',
            control_frames=len(self.clock), source_start_s=float(self.clock[0]),
            source_end_s=float(self.clock[-1]), objects=objects,
            limitations=['Contacts are sampled at control endpoints, not every integration microstep.',
                'Recorded contact/zero force does not by itself establish grasp, lift, success or failure.',
                'Check contact_coverage for the compiled measurement scope. Legacy unbound summaries retain provider labels.',
                'Unavailable measurements remain absent; no GT or final metrics are read.'])

    def page(self, object_id, start_control_frame, count):
        if self.contacts is None: raise ValueError('No archived endpoint contact channel')
        if object_id not in self.objects: raise ValueError('Unknown recorded object')
        if (type(start_control_frame) is not int or not 0 <= start_control_frame < len(self.clock)
                or type(count) is not int or not 1 <= count <= 64):
            raise ValueError('Request 1–64 actual endpoints within the complete clock')
        stop = min(start_control_frame+count, len(self.clock)); rows = []
        for i in range(start_control_frame, stop):
            original = self.endpoint_summaries[i].get(object_id)
            rows.append(dict(control_frame=i, source_time_s=float(self.clock[i]),
                contact_coverage=original.get('contact_coverage', 'unverified_provider_summary') if original else 'missing',
                load_scope=original.get('load_scope') if original else None,
                contact_counts=original.get('contact_counts') if original else None,
                normal_force_n=original.get('normal_force_n') if original else None,
                wrenches_world_com=original.get('wrenches_world_com') if original else None))
        return dict(object_id=object_id, samples=rows, total_control_frames=len(self.clock),
            next_control_frame=stop if stop < len(self.clock) else None,
            actual_endpoint_measurements=True, task_success=None)


def initial_comparison_indices(intervals, clock, terminal, available, limit, hand_frames=(), observed_groups=()):
    """Attach one matched source observation per phase plus essential endpoints."""
    essential={0,len(clock)-1,*terminal}
    centers=[]
    for row in intervals:
        inside=[int(i) for i in np.flatnonzero((clock>=row['start_s']) & (clock<=row['end_s']))
                if i in available]
        if inside:
            centers.append(int(inside[len(inside)//2]))
    frames=[i for i in sorted(essential) if i in available]
    # One observed alternative is sufficient for a check. A shared frame can
    # therefore cover several entry/exit conditions within the same image budget.
    from collections import Counter
    remaining=[set(group)&available for group in observed_groups if not set(group).intersection(frames)]
    while len(frames)<limit:
        votes=Counter(i for group in remaining for i in group)
        if not votes:
            break
        best=min(votes,key=lambda i:(-votes[i],i))
        frames.append(best)
        remaining=[group for group in remaining if best not in group]
    selected=set(frames)
    frames.extend(i for i in dict.fromkeys([*hand_frames, *centers]) if i in available and i not in selected)
    return sorted(frames[:limit])


def observed_check_frames(source_check, clock, interval):
    fact=(source_check or {}).get('expected',{})
    if fact.get('authority')!='observed':
        return []
    anchors=sorted({i for i in fact.get('frames',()) if 0<=i<len(clock) and interval['start_s']<=clock[i]<=interval['end_s']})
    when=source_check.get('when')
    return anchors[:1] if when=='entry' else anchors[-1:] if when=='exit' else anchors


def check_phase_review(finding, expected, compared, clock, interval):
    """Report every failed source check in this phase while preserving each verdict condition."""
    items=finding.get('source_checks',[])
    rows={row['check_id']:row for row in items}
    issues=[]
    if rows.keys()!=expected.keys() or len(rows)!=len(items):
        issues.append(f'Each phase must review its exact source checks once: {list(expected)}')
    # A source that explicitly does not resolve a quantity cannot require
    # that quantity to be reproduced. Only a separately known, witnessed
    # object objective on that same entity can carry the phase judgement.
    known_object_effects = {
        check.get('entity_id') for key,check in expected.items()
        if check and key in rows and check.get('domain')=='object_goal'
        and check.get('expected',{}).get('authority') in ('observed','inferred')
        and rows[key].get('verdict')=='preserved'
    } - {None}
    for key in expected:
        if key not in rows:
            continue
        problem=_check_source_row(finding, expected[key] or {}, rows[key], compared, clock, interval,
                                  known_object_effects=known_object_effects)
        if problem:
            issues.append(problem)
    return '\n'.join(issues) or None


def _check_source_row(finding, source_check, row, compared, clock, interval, *, known_object_effects=()):
    key=row['check_id']
    frames=set(row['evidence_frames'])
    if missing := sorted(frames-compared):
        return f'{key} cites frames {missing} without an actually received source/replay comparison. Request inspect_comparison for these indices.'
    if not any(interval['start_s']<=clock[i]<=interval['end_s'] for i in frames):
        return f'{key} needs actually received comparison evidence inside its source phase.'
    if 'paired_reading' in row:
        witness = row.get('comparison_frame')
        if witness not in frames or not interval['start_s'] <= clock[witness] <= interval['end_s']:
            return f'{key}: bind the two readings to the same cited in-phase frame.'
        eligible=observed_check_frames(source_check,clock,interval)
        if eligible and row['verdict']=='preserved' and witness not in eligible:
            delivered=sorted(set(eligible)&compared)
            action=(f'Recheck the comparison already received at {delivered}.' if delivered else
                    f'Request inspect_comparison with an eligible frame and read the returned pair.')
            return f"{key}: cited F{witness}; observed {source_check.get('when')} relation requires one of {eligible}. {action}"
        from .paired_observation import comparison_outcome
        try:
            observed = comparison_outcome(row['paired_reading'])
        except ValueError as error:
            return f'{key}: {error}'
        if observed != 'preserved' and row['verdict'] == 'preserved':
            return f'{key}: the separately recorded source/replay relation is {observed}; it cannot be preserved.'
        if observed == 'violated' and row['verdict'] != 'violated':
            return f'{key}: report the observed contradiction and its source frame.'
    variation = row.get('transition_variation')
    if variation is not None:
        # Record a witnessed difference at one timestamp without confusing it
        # with a failed task transition. Only observed clearance transitions
        # with explicitly allowed variation can use this separate judgment.
        anchors = observed_check_frames(source_check, clock, interval)
        allowance = source_check.get('allowed_variation')
        if (source_check.get('domain') != 'clearance' or source_check.get('when') != 'during'
                or not isinstance(allowance, str) or allowance.strip().lower() in ('', 'none', 'no variation')
                or len(anchors) < 2 or 'paired_reading' not in row or row['verdict'] != 'violated'):
            return f'{key}: transition_variation is only for a factual difference within explicitly allowed observed clearance variation.'
        final = variation.get('comparison_frame')
        if final != anchors[-1] or final <= row['comparison_frame'] or final not in frames or final not in compared:
            return f'{key}: use the actually received later source transition anchor F{anchors[-1]}.'
        from .paired_observation import comparison_outcome
        try:
            preserved = comparison_outcome(variation['paired_reading']) == 'preserved'
        except (ValueError, KeyError) as error:
            return f'{key}: {error}'
        if (not preserved or variation['paired_reading']['source'] != 'yes'
                or not str(variation.get('effect_on_task', '')).strip()):
            return f'{key}: the later expected functional clearance must be witnessed in both panes; explain its task effect.'
    unresolved_source_quantity = (
        source_check.get('domain') != 'object_goal'
        and source_check.get('expected',{}).get('authority')=='unknown'
        and source_check.get('entity_id') in known_object_effects
        and row['verdict']=='undetermined'
        and row.get('paired_reading',{}).get('source')=='unknown'
    )
    if (source_check.get('domain') != 'hand_object'
            and finding['verdict']=='preserved' and row['verdict']!='preserved' and variation is None
            and not unresolved_source_quantity):
        return f'{key} is {row["verdict"]}; the phase cannot be marked preserved.'
    return None


def check_hand_state_review(finding, expected, compared):
    """A nearby frame can hide a regrasp or simultaneous support from the other hand."""
    rows = finding.get('hand_state_checks', [])
    pairs = {(row['frame'], row['hand']) for row in rows}
    if not pairs <= expected or len(pairs) != len(rows):
        return f'Use unique source frame/hand pairs for optional grip observations: {sorted(expected)}'
    for row in rows:
        frame = row['frame']
        if row['verdict'] != 'undetermined' and frame not in compared:
            return f'F{frame} {row["hand"]}: inspect the matched source/replay frame or record the unresolved observation.'
        if not all(row[field].strip() for field in ('pose_and_coordination','surface_and_object_effect')):
            return f'F{frame}: compare the wrist, palm, coordinated digits, local material facets and resulting object action.'
    return None


def received_comparison_frames(images, seen):
    """Credit a comparison registered and delivered by this reviewer, in any layout."""
    frames = set()
    for received in seen:
        handle = received.get('image_handle')
        registered = images.get(handle)
        if registered is None:
            continue
        record = registered['record']
        frame = record['frame_index']
        if type(frame) is not int or received != record:
            continue
        ordinary = handle == f'comparison_{frame:06d}'
        detail = (handle.startswith(f'comparison_detail_{frame:06d}_')
                  and record.get('kind') == 'rectified_RGB_and_calibrated_actual_detail')
        if (ordinary or detail) and record.get('image_sha256') and record.get('actual_control_index') is not None:
            frames.add(frame)
    return frames


def source_review_tools(operation, inspect_comparison, record_node_read, record_hand_read,
                        *, has_hand_checkpoints):
    if operation is None:
        return []
    callbacks = dict(inspect=inspect_comparison, on_read=record_node_read)
    if has_hand_checkpoints:
        from inspect import signature

        callbacks['on_hand_read'] = record_hand_read
        try:
            signature(operation.tools).bind(('dynamics',), **callbacks)
        except TypeError as error:
            raise ValueError('This task card has finger and palm checkpoints. Install the matching '
                             'SourceOperation.tools with on_hand_read before starting the reviewer. '
                             'Reuse the sealed replay and source card.') from error
    return operation.tools(('dynamics',), **callbacks)


def recheck_last_ready(output, session, contract, accept):
    """Revalidate the last paid answer against its *then-received* evidence, offline."""
    import jsonschema
    from .image_delivery import ImageDelivery
    from .session_continuation import round_folders

    rounds = session['rounds']
    if (session['status'] != 'budget_exhausted' or not rounds
            or any(row.get('accepted_by_host') for row in rounds)
            or [row['round'] for row in rounds] != list(range(len(rounds)))):
        raise ValueError('Recheck requires a sealed, exhausted, unaccepted review')
    last = rounds[-1]
    folders = list(round_folders(output/'session', range(len(rounds))))
    folder = folders[-1]
    execution = last['execution']
    value = execution.get('value') or {}
    if (execution.get('ok') is not True or value.get('state') != 'ready'
            or json.loads((folder/'program/RESULT.json').read_text()) != execution
            or digest(folder/'program/OUTPUT_CONTRACT.json') != execution['output_contract_sha256']
            or digest(folder/'program/CONTEXT.json') != execution['context_sha256']
            or digest(folder/'program/program.py') != execution['program_sha256']
            or not (folder/'model/RECEIVED_IMAGES.json').is_file()):
        raise ValueError('No verifiable completed final reviewer answer is available')
    jsonschema.validate(value, json.loads((folder/'program/OUTPUT_CONTRACT.json').read_text()))
    jsonschema.validate(value, contract)
    delivery = ImageDelivery(output/'session', lambda: [])
    receipts = {}
    for row, folder in zip(rounds, folders):
        model = folder/'model'
        delivery.restore_round(model)
        path = model/'RECEIVED_IMAGES.json'
        if path.is_file():
            receipts[str(path)] = digest(path)
    accepted, reason = accept(value, delivery.accepted_evidence())
    passed = accepted and all(row['verdict'] == 'preserved' for row in value['findings'])
    report = dict(schema='dex-source-review-recheck-v1', passed=passed,
                  status='stage_complete' if accepted else 'incomplete', host_feedback=reason,
                  review=value, original_review_sha256=digest(output/'SOURCE_REVIEW.json'),
                  session_sha256=digest(output/'session/SESSION.json'), reviewed_round=last['round'],
                  result_sha256=digest(folder/'program/RESULT.json'), receipt_sha256=receipts,
                  additional_model_calls=0, additional_physics_runs=0)
    report['outcome'] = source_outcome(report)
    return report


def review_workbench_inputs(execution_dir, signatures, contact_archive, source_nodes=None, pages=None):
    from .operation_node_window import page_inputs
    items={'task_card.json':source_nodes} if source_nodes else {}
    for name in ('model.mjb','execution.npz','CONTACTS.json'):
        path=execution_dir/name
        if name not in signatures or not path.is_file():
            continue
        item=dict(path=path,sha256=signatures[name])
        if name=='CONTACTS.json' and contact_archive is not None and contact_archive.indexed:
            item['contact_archive_members']={Path(p).name:dict(path=p,sha256=h)
                for p,h in contact_archive.bindings.items() if Path(p)!=path}
        items['actual_'+name]=item
    items.update(page_inputs(pages))
    return items


def review_node_tool(receipt, phases, frames, pages=None):
    from .operation_node_window import node_window, publish_node_page
    def inspect(phase_id,source_frame=None,object_id=None):
        trial = dict(execution_receipt=receipt)
        result = node_window(trial, phases, frames, phase_id, source_frame, object_id)
        return publish_node_page(pages, trial, result) if pages is not None else result
    fields=dict(type='object',required=['phase_id'],additionalProperties=False,
        properties=dict(phase_id=dict(enum=list(phases)),source_frame=dict(type='integer',minimum=0),
                        object_id=dict(type='string',minLength=1)))
    return Tool('read_operation_node_window',
        'Read the independent target-object evidence for a source phase or an exact RGB frame. Shared boundaries return both phases and the bracketing simulator samples. For source pixels, use inspect_comparison.',
        inspect,fields,dict(type='object'))


def resolve_review_bundle(candidate, source_bundle):
    """Bind the actual source once for both semantic review and isolated media.

    The normal native cycle already creates this link. A standalone review with
    an explicit source_bundle needs the identical receipt for archived-state
    rendering; never replace a conflicting existing source.
    """
    from agent_retarget.retarget.stage_source import receipt

    candidate = Path(candidate).resolve()
    link = candidate / 'inputs'
    if source_bundle is None:
        receipt(link)
        return link
    bundle = Path(source_bundle).resolve(strict=True)
    source_path, source_record = receipt(bundle)
    if not link.exists():
        if link.is_symlink():
            raise ValueError('Review candidate inputs link is broken; restore the exact source bundle')
        try:
            link.symlink_to(bundle, target_is_directory=True)
        except FileExistsError:
            pass
    linked_path, linked_record = receipt(link)
    if digest(linked_path) != digest(source_path) or linked_record != source_record:
        raise ValueError('Review candidate inputs differ from the explicit original source bundle')
    return bundle


@timed("dynamics.semantic_review")
def review(manifest, observation, candidate, output, *, before_model_call=None, resume_incomplete=True,
           inherited_model_calls=0, maximum_new_calls=None, source_bundle=None, source_task_card=None,
           native_replay=None, prior_native_replay=None, recheck_saved_response=False, reassessment=None):
    """Review once, or continue its exact bound postprocessing after a fault.

    A completed negative review is reused as negative. Transport continuation
    uses the existing session's request/history and remaining round budget.
    No path here executes controls or grants another numerical attempt.
    """
    manifest, observation, candidate, output = map(
        lambda p: Path(p).resolve(), (manifest, observation, candidate, output))
    from agent_retarget.retarget.stage_source import read_intent
    original=read_intent(manifest,observation,provided_source=resolve_review_bundle(candidate,source_bundle))
    operation=None
    if source_task_card:
        from .prelude_semantic_handoff import SourceOperation
        operation=SourceOperation(source_task_card,manifest)
    execution = json.loads((candidate/'execution/EXECUTION.json').read_text())
    if not execution['full_source_coverage'] or not execution['independently_replayed'] or execution.get('failure'):
        raise ValueError('Source review requires the actual complete independently replayed execution')
    replay_tools, replay_inputs = [], {}
    if native_replay:
        from .contact_iteration import PREPARED_NAMES, REPLAY_NAMES, calculation_tools
        from .native_dynamics import verify_replay_pair

        for state in (native_replay, prior_native_replay):
            if state is None:
                continue
            for folder, names in (('prepared', PREPARED_NAMES),
                                  ('execution', (*REPLAY_NAMES, 'protocol.json'))):
                replay_inputs.update({str(Path(state[folder])/name): digest(Path(state[folder])/name)
                                      for name in names})
            verify_replay_pair(state['prepared'], state['execution'], hashes=replay_inputs,
                               reference_version=state.get('reference_version'))
        replay_tools = calculation_tools(lambda: native_replay, output/'contact_evidence',
            baseline=(lambda: prior_native_replay) if prior_native_replay else None, replay_only=True)
    prior_decision = None
    if reassessment is not None:
        prior_path = Path(reassessment['path']).resolve()
        if (prior_path == output/'SOURCE_REVIEW.json' or digest(prior_path) != reassessment['sha256']
                or not isinstance(reassessment.get('reason'), str) or not reassessment['reason'].strip()):
            raise ValueError('Reassessment requires a distinct immutable original decision and its concrete review-contract issue')
        prior_decision = json.loads(prior_path.read_bytes())
        if prior_decision.get('outcome') == 'preserved' or prior_decision.get('status') not in (
                'stage_complete','budget_exhausted','no_actionable_progress','infrastructure_or_transport_error'):
            raise ValueError('Reassess a sealed nonpassing independent review with a concrete unresolved question')
        if (prior_decision.get('outcome')=='violated' and not reassessment.get('contract_issue')
                and not (output/'SOURCE_REVIEW.json').is_file()):
            raise ValueError('A witnessed object-action failure returns to the action owner; only a concrete review-contract defect permits reassessment')
        if reassessment.get('contract_issue'):
            issue=reassessment['contract_issue']
            if (not isinstance(issue,dict) or set(issue)!={'path','sha256'}
                    or digest(issue['path'])!=issue['sha256']):
                raise ValueError('Bind the actual review-contract failure receipt before requesting another reviewer.')
        for name in ('EXECUTION.json','model.mjb','execution.npz','protocol.json'):
            actual = candidate/'execution'/name
            if prior_decision['input_sha256'].get(str(actual.resolve())) != digest(actual):
                raise ValueError('Reassessment must use the same independent physical replay')
        if operation and prior_decision['input_sha256'].get(str(Path(operation.binding['path']).resolve())) != operation.binding['sha256']:
            raise ValueError('Reassessment must use the original source task card')
        if prior_decision['input_sha256'].get(str(manifest)) != digest(manifest):
            raise ValueError('Reassessment must use the original source observations')
    completed=output/'SOURCE_REVIEW.json'
    if recheck_saved_response and not completed.is_file():
        raise ValueError('An offline recheck requires an existing sealed original review')
    if completed.is_file():
        saved=json.loads(completed.read_text())
        if saved.get('independent_reassessment') != reassessment:
            raise ValueError('Completed independent review belongs to a different original review contract')
        required={str(p) for p in (manifest,observation,candidate/'execution/EXECUTION.json',
            candidate/'execution/model.mjb',candidate/'execution/execution.npz',candidate/'execution/protocol.json')}
        if operation:
            required.add(str(Path(operation.binding['path']).resolve()))
        required.update(replay_inputs)
        if (not required <= set(saved['input_sha256'])
                or any(digest(p)!=h for p,h in saved['input_sha256'].items())
                or digest(output/'session/SESSION.json')!=saved['session_sha256']):
            raise ValueError('Completed original-source review identity changed')
        if not recheck_saved_response or saved.get('status') != 'budget_exhausted':
            return saved  # Failed/undetermined reviews are immutable too.
    from .source_review_budget import CandidateBudget, candidate_identity, root_for, review_progress, ReviewStop
    budget=CandidateBudget(root_for(candidate),candidate_identity(manifest,candidate,source_task_card))
    if prior_decision is not None:
        budget.import_history(prior_path)
    # Import original legacy receipt before a new directory can spend its quota.
    canonical=candidate/'source_review'/'SOURCE_REVIEW.json'
    if canonical.is_file() and canonical.resolve()!=completed.resolve() and prior_decision is None:
        budget.import_history(canonical)
        raise ValueError('This actual candidate already has an independent review; supply its sealed reassessment and the specific unresolved question rather than start a duplicate reviewer.')
    if prior_decision is not None:
        remaining=budget.snapshot()['remaining']
        if remaining==0:
            raise ReviewStop('budget_exhausted','No additional review requests remain for the same actual candidate; keep the sealed prior conclusion.')
        if maximum_new_calls is None:
            maximum_new_calls=min(remaining,6-inherited_model_calls)
        else:
            maximum_new_calls=min(maximum_new_calls,remaining)
    existing=output.exists()
    if existing and not resume_incomplete:
        raise FileExistsError('Incomplete source review requires host-authorized continuation')
    output.mkdir(parents=True, exist_ok=existing)
    frozen = {str(p): digest(p) for p in (manifest, observation,
        candidate/'execution/EXECUTION.json', candidate/'execution/model.mjb',
        candidate/'execution/execution.npz', candidate/'execution/protocol.json')}
    frozen.update(original['evidence_input_sha256'])
    frozen.update(replay_inputs)
    if prior_decision is not None:
        frozen[str(prior_path)] = reassessment['sha256']
    if operation:
        frozen[str(Path(operation.binding['path']).resolve())]=operation.binding['sha256']
    sensors = load_manifest(manifest)
    for index, frame in enumerate(sensors['frames']):
        depth = depth_info(sensors, index)
        for filename in [frame['rgb']] + ([depth['file']] if depth else []):
            path = relative_file(manifest.parent, filename)
            frozen[str(path)] = digest(path)
    from ..retarget.contact_evidence import contact_channel
    contact_archive = contact_channel(candidate/'execution', execution)
    contact_bindings = contact_archive.bindings if contact_archive is not None else {}
    frozen.update(contact_bindings)
    pair_path = candidate/'execution/OPERATION_CONTACTS.json'
    pair_seal = None
    index_ref = execution.get('operation_phase_index')
    def contact_phase(phase_id):
        from ..retarget.operation_contact_index import read_phase
        return read_phase(pair_seal,phase_id,index_ref=index_ref,cache=output/'derived_contact_index')
    def penetration_overview():
        from ..retarget.operation_contacts import hand_penetration_witnesses
        from ..retarget.operation_contact_index import signed_json
        if index_ref:
            index,_=signed_json(index_ref['path'],index_ref['sha256'])
            if index['source_sha256']!=pair_seal['sha256']:
                raise ValueError('Review contact index belongs to a different replay')
            if 'hand_penetration_witnesses' in index:return index['hand_penetration_witnesses']
        report,_=signed_json(pair_seal['path'],pair_seal['sha256'])
        return hand_penetration_witnesses(report)
    if pair_path.is_file():
        signature = execution['input_sha256'][pair_path.name]
        frozen[str(pair_path)] = signature
        pair_seal = dict(path=str(pair_path),sha256=signature)
    binding=output/'REVIEW_INPUTS.json'
    if existing:
        if not binding.is_file() or json.loads(binding.read_text())!={'input_sha256':frozen}:
            raise ValueError('Cannot continue a source review without its unchanged original input binding')
    else:write(binding,dict(input_sha256=frozen))
    # This allocation is frozen once per review. Same-session continuations
    # retain it; dynamic request usage comes from SESSION.json, never a new quota.
    specification = bind_review_protocol(output, 'source_execution_fidelity', frozen,
        inherited_model_calls=inherited_model_calls, maximum_new_calls=maximum_new_calls,
        maximum_source_frames=len(sensors['frames']), maximum_queries=len(sensors['frames']))
    frozen[str(output/'REVIEW_PROTOCOL.json')]=digest(output/'REVIEW_PROTOCOL.json')
    frozen[str(binding)]=digest(binding)
    if recheck_saved_response:
        media = json.loads((output/'media/VIDEO_SOURCE.json').read_text())
    else:
        media=None
        if prior_decision is not None and not (output/'media').exists():
            previous_media=prior_path.parent/'media'
            signature=previous_media/'VIDEO_SOURCE.json';video=previous_media/'result.mp4'
            prior_hashes=prior_decision['input_sha256']
            if (signature.is_file() and video.is_file()
                    and prior_hashes.get(str(signature))==digest(signature)
                    and prior_hashes.get(str(video))==digest(video)):
                sealed=json.loads(signature.read_bytes())
                if sealed.get('video_sha256')==digest(video):
                    (output/'media').symlink_to(previous_media.resolve(),target_is_directory=True)
                    media=sealed
        if media is None:
            media = render(manifest, candidate, output/'media',**(dict(recover_incomplete=True) if existing else {}))
    frozen[str(output/'media/VIDEO_SOURCE.json')] = digest(output/'media/VIDEO_SOURCE.json')
    frozen[str(output/'media/result.mp4')] = media['video_sha256']
    observations = ObservationTools(manifest, output/'observations',
        prompt='Compare original demonstrated interactions with actual committed execution.',
        max_queries=specification['maximum_observation_queries'],
        max_frames=specification['maximum_source_frames'],resume=(output/'observations').exists())
    context = observations.context()
    if prior_decision is not None:
        context['independent_reassessment'] = dict(
            previous_review_sha256=reassessment['sha256'], reason=reassessment['reason'],
            previous_independent_findings=(prior_decision.get('review') or {}).get('findings', []),
            scope='Reevaluate the same recorded execution under its original source card. Make your own verdict using actual images and measured evidence.')

    intervals = original['value']['intervals']
    terminal = ()
    terminal_interval = None
    if operation:
        from .terminal_evidence import terminal_frames

        context['source_operation']=operation.overview()
        terminal = terminal_frames(context['source_operation']['phases'], context['frame_count'])
        intervals=[dict(phase_id=row['id'],start_s=row['time_s'][0],end_s=row['time_s'][1],
                        description=operation.phases[row['id']]['change']['statement'])
                   for row in context['source_operation']['phases']]
        if terminal:
            terminal_interval = next(i for i,row in enumerate(context['source_operation']['phases'])
                                     if row['frame_range'] == [terminal[0],terminal[-1]])
    context.update(source_interaction_specification=original['value'],source_intent_kind=original['intent_kind'],
        source_intervals=[dict(interval_id=i, **row) for i, row in enumerate(intervals)],
        required_terminal_comparisons=list(terminal),
        review_scope='Qualitative original-video/execution fidelity, not GT or final task scoring',
        mutable_objects=['Review findings only'],
        forbidden=['Trajectory/scene edits', 'Builder reasoning/history', 'GT', 'Final evaluator results'],
        evidence_limit=dict(maximum_queries=specification['maximum_observation_queries'],
            maximum_source_frames=specification['maximum_source_frames'],
            full_execution_video_retained=True, individual_video_frames_reviewed_on_request=True))
    if original['intent_kind']=='visual_observation_hypothesis':
        context['observation_hypothesis']=original['value']
    with np.load(candidate/'execution/execution.npz', allow_pickle=False) as z:
        source_clock = z['reference_source_time_s'].copy()
    contacts = contact_archive
    if contact_archive is not None:
        contact_archive.validate_clock(source_clock)
    summaries = contact_archive.summaries() if contact_archive is not None and contact_archive.indexed else None
    protocol = json.loads((candidate/'execution/protocol.json').read_text())
    if contacts and protocol.get('object_bindings'):
        import mujoco
        from ..contact_observation import normalized_contact_records
        model = mujoco.MjModel.from_binary_path(str(candidate/'execution/model.mjb'))
        bindings = protocol['object_bindings'] + protocol.get('passive_scene_bindings', [])
        contacts = normalized_contact_records(model, bindings, contacts, lazy=True)
        if summaries is not None:
            summaries = normalized_contact_records(model, bindings, summaries, lazy=True, summary_only=True)
    timeline = ContactTimeline(source_clock, contacts, summaries=summaries)
    context['complete_execution_contact_overview'] = timeline.overview()
    images = {}
    image_index=output/'COMPARISON_IMAGES.json'
    if image_index.is_file():
        for handle,row in json.loads(image_index.read_text()).items():
            path=Path(row['path']).resolve()
            if not path.is_relative_to(output) or digest(path)!=row['record']['image_sha256']:
                raise ValueError('Saved source comparison evidence changed')
            images[handle]=dict(path=path,record=row['record'])
            frozen[str(path)]=digest(path)
        frozen[str(image_index)]=digest(image_index)

    def check_inputs():
        if contact_archive is not None:
            contact_archive.verify()
        if any(digest(p) != signature for p, signature in frozen.items() if p not in contact_bindings):
            raise ValueError('Read-only source/review inputs changed')

    camera_frames=np.asarray(media.get('source_frame_indices',[]))
    original_clock=np.asarray([row['source_time_s'] for row in sensors['frames']])
    render_clock=np.asarray(media.get('render_times_s',[]))

    def comparison_images(indices):
        import imageio.v2 as imageio
        from PIL import Image
        from agent_retarget.retarget.source_camera_comparison import render_batch

        rows=[]
        new_frames=[index for index in indices if f'comparison_{index:06d}' not in images]
        matched=render_batch(manifest,candidate,output/'source_camera',new_frames)
        with imageio.get_reader(output/'media/result.mp4') as reader:
            for index in indices:
                t=float(original_clock[index])
                matches=np.flatnonzero(camera_frames==index)
                if not len(matches):
                    if camera_frames.size:
                        raise ValueError(f'The retained replay did not render source F{index}; request a neighboring observed frame')
                    video_index=int(np.clip(round(t*media['fps']),0,media['video_frames']-1))
                else:
                    video_index=int(matches[np.argmin(abs(render_clock[matches]-t))])
                shown_t=media['render_times_s'][video_index]
                control=media['execution_state_indices'][video_index]
                handle=f'comparison_{index:06d}'
                path=output/f'{handle}.jpg'
                if handle not in images:
                    display=Image.fromarray(reader.get_data(video_index))
                    registered=matched.get(index)
                    extra={}
                    kind='original_RGB_and_actual_archived_execution'
                    if registered:
                        registered=dict(registered)
                        with Image.open(registered.pop('path')) as match:
                            orbit=display.resize((match.width,round(display.height*match.width/display.width)))
                            display=Image.new('RGB',(match.width,orbit.height+match.height))
                            display.paste(match,(0,0))
                            display.paste(orbit,(0,match.height))
                        extra={'matched_source_view':registered}
                        kind='rectified_RGB_and_calibrated_actual_above_original_RGB_and_display_orbit'
                    display.save(path,quality=93)
                    images[handle]=dict(path=path,record=dict(image_handle=handle,
                        image_sha256=digest(path),frame_index=index,source_time_s=t,
                        displayed_source_time_s=shown_t,actual_control_index=control,
                        kind=kind,**extra))
                    frozen[str(path)]=digest(path)
                    write(image_index,{h:dict(path=str(r['path']),record=r['record']) for h,r in images.items()})
                    frozen[str(image_index)]=digest(image_index)
                rows.append(dict(images[handle]['record'],
                    actual_contacts=contacts[control] if contacts is not None and control>=0 else None))
        return rows

    def inspect_comparison(indices, reason):
        check_inputs()
        prior_frames={row['record']['frame_index'] for row in images.values()}
        if len(prior_frames|set(indices))>specification['maximum_source_frames']:
            raise ValueError('Choose the most informative comparisons within the existing source review frame budget')
        source=observations.inspect_frames(indices,reason)
        return dict(original_observations=source,comparisons=comparison_images(indices),
            contacts_are_actual_endpoint_measurements=True,contact_alone_does_not_certify_grasp=True)

    def inspect_comparison_detail(indices, normalized_box, reason):
        from agent_retarget.retarget.source_camera_comparison import render_batch

        check_inputs()
        if not reason.strip():
            raise ValueError('Name the small source feature or contact to resolve.')
        prior_frames = {row['record']['frame_index'] for row in images.values()}
        if len(prior_frames | set(indices)) > specification['maximum_source_frames']:
            raise ValueError('Use already compared source frames for the close view.')
        normalized = [round(float(x), 5) for x in normalized_box]
        key = sha256(json.dumps(normalized).encode()).hexdigest()[:12]
        handles = {i: f'comparison_detail_{i:06d}_{key}' for i in indices}
        new_frames = [i for i in indices if handles[i] not in images]
        detailed = render_batch(manifest, candidate, output/'source_detail'/key, new_frames, detail_box=normalized)
        if set(new_frames) != set(detailed):
            raise ValueError('A registered source camera is required for matched detail. Use inspect_comparison for the full archived view.')
        for i, data in detailed.items():
            extra = dict(data)
            path = Path(extra.pop('path'))
            stamp = float(original_clock[i])
            if 'source_time_s' in extra and abs(extra['source_time_s'] - stamp) > 1e-8:
                raise ValueError(f'Registered detail time does not match source F{i}')
            row = dict(extra, image_handle=handles[i], image_sha256=digest(path), frame_index=i,
                       source_time_s=stamp, kind='rectified_RGB_and_calibrated_actual_detail')
            images[handles[i]] = dict(path=path, record=row)
            frozen[str(path)] = row['image_sha256']
        if detailed:
            write(image_index,{h:dict(path=str(row['path']),record=row['record']) for h,row in images.items()})
            frozen[str(image_index)] = digest(image_index)
        return dict(comparisons=[images[handles[i]]['record'] for i in indices],
                    source_clock_preserved=True, same_rectified_box_in_both_views=True)

    def records():
        return observations.image_records()+[row['record'] for row in images.values()]

    def paths(handles):
        result = []
        for handle in handles:
            if handle in images:
                result.append(images[handle]['path'])
            else:
                result.extend(observations.broker_images([handle]))
        return result

    def inspect_execution_contacts(object_id, start_control_frame, count):
        check_inputs()
        return timeline.page(object_id, start_control_frame, count)

    def inspect_replay_contact_pairs(phase_id, start, count, load_partners_for=None):
        check_inputs()
        pair_report,io = contact_phase(phase_id)
        if phase_id not in pair_report['phases'] and phase_id != 'outside_planned_phases':
            raise ValueError('Choose a reviewed source event')
        if load_partners_for is not None:
            from agent_retarget.retarget.operation_contacts import load_partner_summary
            return dict(concurrent_loads=load_partner_summary(pair_report, phase_id, load_partners_for),
                        timing=pair_report['timing'],contact_io=io)
        pairs = [row for row in pair_report['pairs'] if row['phase_id'] == phase_id]
        return dict(pairs=pairs[start:start+count], total=len(pairs), timing=pair_report['timing'], contact_io=io,
            object_motion=[row for row in pair_report['object_motion'] if row['phase_id'] == phase_id])

    frame = dict(type='integer', minimum=0, maximum=context['frame_count']-1)
    checks_by_phase = {phase_id:{row['id']:row for row in phase.get('acceptance_checks',())}
                       for phase_id,phase in operation.phases.items()} if operation else {}
    hand_anchors = {phase_id:{(state['frame'],hand['hand']) for state in phase.get('key_hand_states', ())
                              for hand in state['hands']} for phase_id,phase in operation.phases.items()} if operation else {}
    witness_frames={}
    for interval in intervals:
        phase=interval.get('phase_id')
        for check_id,check in checks_by_phase.get(phase,{}).items():
            if anchors:=observed_check_frames(check,original_clock,interval):
                witness_frames.setdefault(phase,{})[check_id]=anchors
    # A paid session retains its original prompt. New reviews see the same anchor
    # eligibility the host will validate before they choose the first image batch.
    prior_context=output/'session/CONTEXT.json'
    if witness_frames and (not prior_context.is_file() or 'observed_comparison_frame_options' in json.loads(prior_context.read_bytes())):
        context['observed_comparison_frame_options']=witness_frames
    anatomy_reads = output/'SOURCE_HAND_NODE_READS.json'
    read_anchors = set()
    if anatomy_reads.is_file():
        receipt = json.loads(anatomy_reads.read_text())
        if not operation or receipt['source_card'] != operation.binding['sha256']:
            raise ValueError('Hand-detail reads belong to a different source card')
        read_anchors.update(tuple(key) for key in receipt['checkpoints'])

    def record_hand_read(phase_id, frame, sides):
        read_anchors.update((phase_id, frame, side) for side in sides)
        write(anatomy_reads, dict(source_card=operation.binding['sha256'], checkpoints=sorted(read_anchors)))

    def record_node_read(phase_id, card_hash):
        if phase_id in hand_anchors and card_hash == operation.binding['sha256'] and hand_anchors[phase_id]:
            read_anchors.update((phase_id, frame, hand) for frame, hand in hand_anchors[phase_id])
            write(anatomy_reads, dict(source_card=card_hash, checkpoints=sorted(read_anchors)))
    item_verdict=dict(enum=['preserved','violated','undetermined'])
    comparison_frames=dict(type='array',minItems=1,uniqueItems=True,items=frame)
    finding=dict(interval_id=dict(type='integer',minimum=0), verdict=item_verdict,
                 evidence_frames=comparison_frames, explanation=dict(type='string',minLength=1))
    if any(checks_by_phase.values()):
        from .paired_observation import comparison_schema
        from .session_continuation import round_folder
        fields = dict(check_id=dict(type='string',minLength=1), verdict=item_verdict,
                      evidence_frames=comparison_frames, explanation=dict(type='string',minLength=1))
        # Resuming a paid review retains the source-check contract issued in that session.
        session_dir = output/'session'
        first_round = (round_folder(session_dir, 0) if (session_dir/'CONTINUATION.json').is_file()
                       else session_dir/'round_000')
        contract_path = first_round/'program/OUTPUT_CONTRACT.json'
        old_fields = None
        if contract_path.is_file():
            old_finding = json.loads(contract_path.read_text())['properties']['findings']['items']
            old_fields = old_finding['properties']['source_checks']['items']['properties']
        if old_fields is None or 'paired_reading' in old_fields:
            fields['paired_reading'] = comparison_schema()
            fields['comparison_frame'] = frame
        check_schema = obj(fields)
        if old_fields is None or 'transition_variation' in old_fields:
            check_schema['properties']['transition_variation'] = obj(dict(
                comparison_frame=frame, paired_reading=comparison_schema(),
                effect_on_task=dict(type='string',minLength=1)))
        finding['source_checks'] = dict(type='array',items=check_schema)
    if any(hand_anchors.values()):
        context['hand_state_checkpoints'] = {key: [list(pair) for pair in sorted(pairs)]
                                             for key, pairs in hand_anchors.items() if pairs}
        text_field = dict(type='string', minLength=1)
        finding['hand_state_checks'] = dict(type='array', items=obj(dict(
            frame=frame, hand=dict(enum=['left','right']), verdict=item_verdict,
            pose_and_coordination=text_field, surface_and_object_effect=text_field)))
    contract=obj(dict(state=dict(enum=['reviewing','ready']),findings=dict(type='array',items=obj(finding)),
                      limitations=dict(type='array',items=dict(type='string'))))

    def accept(value, seen):
        check_inputs()
        if value['state'] != 'ready':
            return False, 'Inspect synchronized original observations and actual execution, then report each source interval.'
        findings = value['findings']
        if sorted(row['interval_id'] for row in findings) != list(range(len(intervals))):
            return False, 'Review each frozen source interval exactly once; do not omit failures.'
        compared = received_comparison_frames(images, seen)
        issues=[]
        if missing := sorted({0, context['frame_count']-1} - compared):
            issues.append(f'Call inspect_comparison for missing source endpoints {missing}.')
        if missing := sorted(set(terminal)-compared):
            issues.append(f'Compare the actual execution at final-phase frames {missing}.')
        for row in findings:
            if missing := sorted(set(row['evidence_frames'])-compared):
                issues.append(f'Interval {row["interval_id"]} cites frames {missing} without a received source/replay comparison. '
                               'Request inspect_comparison for those indices and wait for their images. '
                               'Detail views can complement the matched original and replay pair.')
            interval = intervals[row['interval_id']]
            if any(hand_anchors.values()):
                issue = check_hand_state_review(row, hand_anchors.get(interval.get('phase_id'), set()), compared)
                if issue:
                    issues.append(issue)
                for item in row['hand_state_checks']:
                    identity = (interval['phase_id'], item['frame'], item['hand'])
                    if item['verdict'] != 'undetermined' and identity not in read_anchors:
                        issues.append(f'Read the reviewed source anatomy for {identity} with read_source_hand_state or read_source_operation.')
            expected=checks_by_phase.get(interval.get('phase_id'),{})
            if any(checks_by_phase.values()):
                problem=check_phase_review(row,expected,compared,original_clock,interval)
                if problem:
                    issues.append(problem)
            if row['interval_id'] == terminal_interval:
                if not set(terminal) <= set(row['evidence_frames']):
                    issues.append(f'Cite all final-phase comparison frames {list(terminal)} in the final finding.')
            if not any(interval['start_s'] <= original_clock[i] <= interval['end_s']
                       for i in set(row['evidence_frames']) & compared):
                issues.append(f"Interval {row['interval_id']} needs a received comparison inside that interval.")
        if issues:
            return False,'\n'.join(issues)
        return True, 'Review completed; violated or undetermined findings do not authorize publication.'

    if not intervals:
        raise ValueError('Frozen source observation has no interaction intervals')
    session_path=output/'session/SESSION.json'
    prior=json.loads(session_path.read_text()) if session_path.is_file() else None
    preload=output/'INITIAL_COMPARISONS.json'
    if preload.is_file():
        context['initial_source_comparisons']=json.loads(preload.read_text())
        frozen[str(preload)]=digest(preload)
    elif not prior and camera_frames.size:
        from .image_delivery import MAX_ATTACHMENTS

        hand_frames = sorted({row['frame'] for phase in operation.phases.values()
                              for row in phase.get('key_hand_states', ())}) if operation else []
        frames=initial_comparison_indices(intervals,original_clock,terminal,set(camera_frames),
                     min(MAX_ATTACHMENTS,specification['maximum_source_frames']), hand_frames,
                     observed_groups=[group for checks in witness_frames.values() for group in checks.values()])
        if frames:
            rows=comparison_images(frames)
            summary=dict(frames=frames,initial_attached_comparisons=[row['image_handle'] for row in rows],
                         source_curve='Actual independent replay at matched source frames; inspect additional windows if needed')
            write(preload,summary)
            frozen[str(preload)]=digest(preload)
            context['initial_source_comparisons']=summary
    if pair_seal is not None and not prior:

        context['hand_penetration_review']=dict(
            definition='Signed gaps from actual solver contacts. Use source frames and local material thickness '
                       'to distinguish ordinary contact compliance from visible interpenetration. Explicitly examine '
                       'the worst hand-related pairs at acquisition and the final interaction before declaring preservation.',
            witnesses=penetration_overview())
    request_calls = prior.get('model_calls', 0) if prior else 0
    if type(request_calls) is not int or not 0 <= request_calls <= specification['maximum_new_model_calls']:
        raise ValueError('Saved reviewer calls exceed its frozen allocation')

    def charge_review_request():
        nonlocal request_calls
        if request_calls >= specification['maximum_new_model_calls']:
            raise ReviewStop('budget_exhausted','This independent review session has no remaining authorized model requests.')
        progress=review_progress(output/'session')
        budget.reserve(output/'session',request_calls,progress=progress,before=before_model_call)
        request_calls += 1

    if recheck_saved_response:
        if prior is None:
            raise ValueError('Original reviewer session is missing')
        report = recheck_last_ready(output, prior, contract, accept)
        write(output/'SOURCE_REVIEW_RECHECK.json', report)
        return report
    if prior and prior['status'] in ('stage_complete','budget_exhausted'):
        # The reviewer already answered. Seal that actual conclusion after a
        # host-only write fault, never redraw it to obtain a better verdict.
        if prior['status']=='stage_complete' and not any(r.get('accepted_by_host') for r in prior.get('rounds',[])):
            raise ValueError('Completed review has no retained host acceptance evidence')
        result=prior
    else:
        if prior and prior['status']!='infrastructure_or_transport_error':
            raise ValueError('A live or unclassified review cannot be silently restarted')
        operation_tools = source_review_tools(operation, inspect_comparison, record_node_read,
            record_hand_read, has_hand_checkpoints=any(hand_anchors.values()))
        if pair_seal is not None:
            pair_query = obj(dict(phase_id=dict(type='string'), start=dict(type='integer',minimum=0),
                                  count=dict(type='integer',minimum=1,maximum=32)))
            pair_query['properties']['load_partners_for'] = dict(type='string')
            replay_tools.append(Tool('inspect_replay_contact_pairs',
                'Read first/deepest contacts, force and incidental object motion by original phase. '
                'Set load_partners_for to a native object ID to read only that object’s simultaneous loads. '
                'Declared contact classes are hypotheses from the plan; use actual RGB to judge them.',
                inspect_replay_contact_pairs, pair_query, dict(type='object')))
        source_nodes=None
        if operation:
            # Only the source operation already visible to this reviewer is mounted for phase-local code.
            nodes_path=output/'REVIEW_WORKBENCH_NODES.json'
            nodes={'source_card_sha256':operation.binding['sha256'],'card':context['source_operation']}
            if nodes_path.exists() and json.loads(nodes_path.read_bytes())!=nodes:
                raise ValueError('Reviewer workbench nodes differ from the bound original operation')
            if not nodes_path.exists():write(nodes_path,nodes)
            source_nodes=dict(path=str(nodes_path),sha256=digest(nodes_path))
        if operation and contact_archive is not None:
            from .prelude_semantics import source_frames
            receipt_path=candidate/'execution/EXECUTION.json'
            phases={p['id']:p for p in operation.overview()['phases']}
            replay_tools.append(review_node_tool(dict(path=str(receipt_path),sha256=frozen[str(receipt_path)]),
                phases,source_frames(manifest),output/'node_pages'))
        result = run(stage='reference.source_review', context=context,
        case_inputs=lambda:review_workbench_inputs(candidate/'execution',execution['input_sha256'],contact_archive,source_nodes,output/'node_pages'),
        tools=[Tool('inspect_comparison', 'Read original RGB, any supplied attributed Depth, and synchronized actual committed execution, with actual contact observations. Missing Depth stays absent; reconstruction outputs are not original observations. Images become visible on the next model round. No estimated or agent-corrected reference is used as GT.',
            inspect_comparison, obj(dict(indices=dict(type='array', minItems=1, maxItems=8,
                uniqueItems=True, items=frame), reason=dict(type='string', minLength=1))), dict(type='object')),
            Tool('inspect_comparison_detail',
                'For small or congested features that are hard to resolve in the wide view, request the same pixel crop of the rectified RGB and the calibrated actual replay. Choose the box from a wide view using normalized left, top, right and bottom within one pane, with origin at its top left.',
                inspect_comparison_detail, obj(dict(indices=dict(type='array',minItems=1,maxItems=5,uniqueItems=True,items=frame),
                    normalized_box=dict(type='array',minItems=4,maxItems=4,items=dict(type='number',minimum=0,maximum=1)),
                    reason=dict(type='string',minLength=1))), dict(type='object')),
            Tool('inspect_execution_contacts',
                'Read exact archived contact counts, normal forces (N) and COM wrenches (world force then torque) for a contiguous control-endpoint window. Use overview peaks/zero-force windows and original interaction times to inspect pre/event/post evidence. Pages cover the complete source clock; missing is not zero. No new physics, interpolation, GT or task scoring.',
                inspect_execution_contacts, obj(dict(object_id=dict(type='string'),
                    start_control_frame=dict(type='integer',minimum=0,maximum=len(source_clock)-1),
                    count=dict(type='integer',minimum=1,maximum=64))), dict(type='object')),*operation_tools,*replay_tools],
        output_schema=contract,
        instructions=('Independently compare the original demonstration with actual execution. '
            'Begin with a full-timeline overview including endpoints. Judge source pose fidelity in the registered camera for the same frame and pixel grid. Check stationary scene landmarks for roll and registration drift. Use other views for occlusion and physical contact. Without a registered camera, record the unresolved projected pose. '
            'Inspect each named interaction interval and request additional windows only where useful. '
            'If a small feature is unresolved in the wide view, request a matched crop with inspect_comparison_detail before deciding from those pixels. '
            'For the final source phase, compare the required entry, midpoint and cutoff together. '
            'Check the object working direction, grip or release and actual support against the source task. '
            'Judge each interval by the target object and receiving object: achieved motion, function, actual support or release, and side effects. '
            'Judge human likeness holistically in context. Accept a plausible alternative finger, contact site or wrist angle. '
            'Use the original source node allowed_variation when judging a motion transition. An earlier or later visible hand withdrawal, '
            'a small speed or height difference, or a different finger appearance is advisory if the target operation, event order, '
            'actual clearance/support and final object relation are preserved. For a transition with multiple witnessed anchors, '
            'inspect the entry and exit together; preserve exact visible contradictions in the explanation and choose the functional '
            'state witness for the paired check. Do not treat a single intermediate visual timing difference as failure without '
            'an explained task-relevant consequence. For an observed multi-anchor clearance transition with explicitly allowed variation, '
            'you may report the early factual paired check as violated and optionally add transition_variation to that check: '
            'cite the actually received later source anchor, independently record whether expected functional clearance is achieved '
            'in both panes and explain the effect on the target object, event order and actual contact. If those agree and no active '
            'task-relevant failure exists, the phase can be preserved. Omit transition_variation for ordinary checks. '
            'A real collision, wrong object motion, premature loss of support or unfinished '
            'release still fails independently of hand similarity. '
            'An unobservable or different anatomical detail is a diagnostic. Report any genuinely missing handoff, actuation or object effect even if recorded under hand_object. '
            'Use the source anatomical relationships for interpreting a maintained grip. When useful, compare the '
            'actual hand orientation, finger surface roles, along-part grip region and visible object slip on '
            'original and current replay, even when another hand performs the more salient action. '
            'When a reviewed source operation is present, read the relevant node and compare its contact, '
            'support, orientation and effect with the measured replay on the same original clock. '
            'Check which object is handled, approach/acquisition, continued hand-object relationship, motion and release or support. '
            'Read the supplied complete contact overview, then inspect_execution_contacts across relevant pre/event/post windows and compare the synchronized images. Inspect the whole recorded timeline, not only isolated visible contacts. '
            'If inspect_replay_contact_pairs is available, examine named scene pairs in questionable phases to distinguish intended material/support contact, motion of neighbors, and an unintended digit or part. '
            'If native operation measurement tools are present, use them for specific load-transfer, contact, or tracking questions. If a baseline is bound, compare the same source window. Target tracking residuals describe the controller and do not establish fidelity to the demonstration. '
            'Use actual missing/zero-force periods, support contacts and changes as measured evidence to examine; their significance depends on the demonstrated phase. Do not turn the original provider support labels into a geometry certificate or endpoint observations into continuous-force claims. '
            'Do not treat a nearby hand, contact force, low estimated-reference residual or a caught falling object as task completion. '
            'The lower pane is actual execution; the upper pane is original observed RGB. Neither a corrected IK reference nor the builder explanation is available as truth. '
            'Preserved means the cited observations support the visible interaction being reproduced; violated means a visible contradiction; use undetermined when evidence is insufficient. '
            'State viewpoint, occlusion and bounded-frame-review limitations. This review is qualitative, not GT metrics or proof of unobserved details. '
            'For each source check read its node and ask one discriminating yes/no question about two named parts in the same frame. Record each pane separately, its visual cue or occluder, and the common basis. Distinguish camera occlusion, material front/back and world height. Verify load with measured partners. Record a differing answer on that specific check. For hand_object, explain its effect on the object before deciding the interval. A reasonable grip variation can coexist with a preserved interval. Where the interaction is hidden, obtain another view or report uncertainty. '
            'For hand_state_checkpoints read the original anatomical detail when needed. At the exact frame '
            'compare wrist and palm directions, independent and coordinated fingers, opposing material facets, '
            'object orientation, support change and functional outcome. Treat occluded facets or an unavailable '
            'matched image explicitly as uncertain. A pose alone cannot establish the actual load. '
            'Distinguish movement goal, human-like hand/object relationship, actual support and direction. '
            'Cite the actual comparison frames and name the measured evidence for each condition. '
            'Return reviewing after requesting genuinely new evidence. Identify unresolved relations, which evidence changed the decision, '
            'and the next question that can be resolved; reuse already received observations. Do not spend a review round solely rewriting '
            'the same conclusion or pursuing surface scores. Completed reviews retain every failed or undetermined interval.'),
        output=output/'session', accept=accept, image_records=records, image_paths=paths,
        max_rounds=specification['maximum_new_model_calls'],
        program_wall_s=specification['program_wall_s'], before_model_call=charge_review_request,
        **(dict(resume=True) if prior else {}))
    passed = bool(result['status'] == 'stage_complete' and result['value']['findings']
        and all(row['verdict'] == 'preserved' for row in result['value']['findings']))
    check_inputs()
    if anatomy_reads.is_file():
        frozen[str(anatomy_reads)] = digest(anatomy_reads)
    report = dict(schema='dex-source-execution-review-v1', passed=passed,
        method='Independent bounded qualitative original-observation/execution review',
        gt_metrics=False, task_success=None, full_execution_retained=True,
        input_sha256=frozen, session_sha256=digest(output/'session/SESSION.json'),
        review=result.get('value'), status=result['status'])
    if prior_decision is not None:
        report['independent_reassessment'] = reassessment
    report['outcome'] = source_outcome(report)
    report['candidate_review_budget']=budget.snapshot()
    write(output/'SOURCE_REVIEW.json', report)
    budget.complete_session(output/'SOURCE_REVIEW.json')
    return report
