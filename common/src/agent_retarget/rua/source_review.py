"""Source/execution evidence helpers and historical sealed-review readback."""
from pathlib import Path
import json

import numpy as np

from .perception import digest
from .program import Tool
from .review_protocol import source_outcome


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


def review(manifest, observation, candidate, output, *, before_model_call=None, resume_incomplete=True,
           inherited_model_calls=0, maximum_new_calls=None, source_bundle=None, source_task_card=None,
           native_replay=None, prior_native_replay=None, recheck_saved_response=False, reassessment=None):
    """Read one previously sealed independent review and verify its exact source and replay."""
    manifest, observation, candidate, output = map(
        lambda p: Path(p).resolve(), (manifest, observation, candidate, output))
    completed=output/'SOURCE_REVIEW.json'
    if not completed.is_file():
        raise ValueError('No retained source review receipt exists. The native owner reviews its actual replay.')
    if recheck_saved_response:
        raise ValueError('Historical source review readback preserves its sealed decision')
    from agent_retarget.retarget.stage_source import read_intent, receipt
    bundle = candidate/'inputs'
    if source_bundle is None:
        receipt(bundle)
    elif bundle.exists():
        source_path, source_record = receipt(source_bundle)
        linked_path, linked_record = receipt(bundle)
        if digest(linked_path) != digest(source_path) or linked_record != source_record:
            raise ValueError('Review candidate inputs differ from the explicit original source bundle')
    else:
        bundle = Path(source_bundle).resolve(strict=True)
        receipt(bundle)
    read_intent(manifest,observation,provided_source=bundle)
    operation=None
    if source_task_card:
        from .prelude_semantic_handoff import SourceOperation
        operation=SourceOperation(source_task_card,manifest)
    execution = json.loads((candidate/'execution/EXECUTION.json').read_text())
    if not execution['full_source_coverage'] or not execution['independently_replayed'] or execution.get('failure'):
        raise ValueError('Source review requires the actual complete independently replayed execution')
    replay_inputs = {}
    if native_replay:
        from .contact_iteration import PREPARED_NAMES, REPLAY_NAMES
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
        if reassessment.get('contract_issue'):
            issue=reassessment['contract_issue']
            if (not isinstance(issue,dict) or set(issue)!={'path','sha256'}
                    or digest(issue['path'])!=issue['sha256']):
                raise ValueError('Bind the actual review-contract failure receipt before verifying the retained reassessment.')
        for name in ('EXECUTION.json','model.mjb','execution.npz','protocol.json'):
            actual = candidate/'execution'/name
            if prior_decision['input_sha256'].get(str(actual.resolve())) != digest(actual):
                raise ValueError('Reassessment must use the same independent physical replay')
        if operation and prior_decision['input_sha256'].get(str(Path(operation.binding['path']).resolve())) != operation.binding['sha256']:
            raise ValueError('Reassessment must use the original source task card')
        if prior_decision['input_sha256'].get(str(manifest)) != digest(manifest):
            raise ValueError('Reassessment must use the original source observations')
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
    return saved  # Failed/undetermined reviews are immutable too.
