"""Source-grounded operation task sheets, shared by observation and repair.

The host supplies the source identity, successful image receipts and current
reference. The agent supplies revisable interpretations, never acceptance.
There are no object names, grasp presets, teacher targets or physical constants.
"""
from copy import deepcopy
from functools import wraps
from pathlib import Path
import hashlib
from inspect import signature
import json
import math

SCHEMA = 'dex-operation-task-v1'
DOMAINS = ('intent', 'grasp', 'approach', 'function', 'orientation', 'support', 'sequence')
STATUSES = {'observed', 'inferred', 'unknown', 'not_applicable'}
RECHECK_FINDINGS = ('supported', 'contradicted', 'uncertain', 'not_applicable')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Describe ' + field + '; use an explicit unknown, not an empty claim')


def object_rows(rows, label):
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f'{label} must be a list of records')
    return rows


def ids(value, label):
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f'{label} must be a list of nonempty string IDs')
    return value


def template(source):
    """A task list to fill AFTER looking at the full permitted original clip.

    Detailed contact/wrench hypotheses follow coarse reconstruction. Initial
    observations do not fabricate them, nor force every action to be a lift.
    """
    return dict(schema=SCHEMA, source=deepcopy(source), summary='', participants=[],
                events=[], obligations=[], uncertainties=[], coarse_guidance=None,
                coverage={k: 'unreviewed' for k in DOMAINS}, extensions={},
                writing_guide=dict(
                    intent='Purpose, observed initial/final state and desired effect; separate intent from result.',
                    grasp='Source-visible broad grip, palm relationship, participating segments/parts and their roles. Whole wrap, precision, hook, supported interaction or another source-derived form; no default.',
                    approach='Source start relative to object, approach direction/corridor, palm orientation, pre-shape, closure timing; relate to the initial coarse trajectory and explicit frame/clock mapping.',
                    function='Required effect of each relevant functional part; capability/DOF, operating actor, reserve mobility, independent support while it operates, measurable actual completion.',
                    orientation='Directed feature/working face relationship before/during/after; bind a part frame. Include source-supported in-hand adjustment instead of freezing orientation.',
                    support='Who carries each phase; likely interfaces, gravity/inertia/friction/actuation information needed after coarse reconstruction; hidden contact remains hypothesis.',
                    sequence='Important events, order, readiness conditions, observation questions, expected outcomes, responsible repair layer. Optional regrasp or release only when relevant.'))


def validate_card(card, source, received):
    if card.get('schema') != SCHEMA or card.get('source') != source:
        raise ValueError('Task sheet must bind the host-provided permitted source exactly')
    text(card.get('summary'), 'whole-episode purpose and effect')
    if not isinstance(card.get('participants'), list) or not card['participants']:
        raise ValueError('Inventory relevant hands, objects, parts and supports')
    participant_rows = object_rows(card['participants'], 'Participants')
    participants = ids([p.get('id') for p in participant_rows], 'Participant IDs')
    if len(set(participants)) != len(participant_rows):
        raise ValueError('Use unique explicit participant identities')
    events = card.get('events')
    if not isinstance(events, list) or not events:
        raise ValueError('Split the observed task into source-timed important events')
    events = object_rows(events,'Events')
    event_ids = ids([e.get('id') for e in events],'Event IDs')
    event_id_set = set(event_ids)
    if len(event_id_set) != len(event_ids):
        raise ValueError('Use unique event identities')
    for e in events:
        text(e.get('name'), 'event name')
        span = e.get('interval_s', [])
        if (not isinstance(span,list) or len(span) != 2
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in span)
                or not 0 <= span[0] < span[1] <= source['duration_s'] + 1e-8):
            raise ValueError('Events use the complete original source clock')
        if not set(ids(e.get('predecessors', []),'Event predecessors')) <= event_id_set - {e['id']}:
            raise ValueError('Event predecessors must be other declared events')
    visiting, visited = set(), set()
    def visit(eid):
        if eid in visiting:
            raise ValueError('Event order contains a cycle')
        if eid in visited:
            return
        visiting.add(eid)
        for previous in next(e for e in events if e['id'] == eid).get('predecessors', []):
            visit(previous)
        visiting.remove(eid)
        visited.add(eid)
    for eid in event_ids:
        visit(eid)
    coverage = card.get('coverage', {})
    if (not isinstance(coverage,dict) or set(coverage) != set(DOMAINS)
            or any(not isinstance(v,str) or v not in STATUSES for v in coverage.values())):
        raise ValueError('Review every task-list domain; explicitly explain unknown or inapplicable items')
    obligations = object_rows(card.get('obligations', []),'Obligations')
    obligation_ids = ids([item.get('id') for item in obligations],'Obligation IDs')
    if not obligations or len(set(obligation_ids)) != len(obligations):
        raise ValueError('Declare unique observable task obligations')
    for item in obligations:
        if (item.get('domain') not in DOMAINS or not isinstance(item.get('status'),str)
                or item['status'] not in STATUSES):
            raise ValueError('Each obligation needs a domain and evidence authority')
        text(item.get('description'), 'source relationship / required effect')
        if not item.get('event_ids') or not set(ids(item['event_ids'],'Obligation event IDs')) <= event_id_set:
            raise ValueError('Each obligation names the events it applies to')
        evidence = ids(item.get('evidence_ids', []),'Evidence IDs')
        if any(h not in received for h in evidence):
            raise ValueError('Cite actually received permitted source images, not generated or pending pictures')
        if item['status'] in {'observed', 'inferred'} and not evidence:
            raise ValueError('Source-grounded claims require source image receipts')
        if item['status'] in {'unknown', 'not_applicable'}:
            text(item.get('reason'), 'why this item is unknown or does not apply')
        check = item.get('verification', {})
        if not isinstance(check,dict):
            raise ValueError('Verification needs method, expected and owner fields')
        for field in ('method', 'expected', 'owner'):
            text(check.get(field), 'verification.' + field)
    if any(not any(x['domain'] == domain for x in obligations) for domain in DOMAINS):
        raise ValueError('All task-list domains need an explicit obligation or justified non-applicability')
    frames = {i for row in received.values() for i in row.get('frame_indices', [])}
    if source.get('frame_count') and not {0, source['frame_count'] - 1} <= frames:
        raise ValueError('Observe the original clip endpoints and overview before declaring the whole task')
    return deepcopy(card)


class TaskBook:
    """Host-owned append-only semantic history and one current repair intention."""
    def __init__(self, output, source, current_provider=None, reviewed_operation=None):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.source = deepcopy(source)
        self.current_provider = current_provider or (lambda: {})
        self.reviewed_operation = reviewed_operation
        self.received = {}
        self.aliases = {}
        self.current_path = self.output / 'CURRENT.json'
        self.receipts_path = self.output / 'SOURCE_RECEIVED.json'
        self.source_reads_path = self.output / 'SOURCE_OPERATION_READS.json'
        if self.receipts_path.exists():
            record = json.loads(self.receipts_path.read_text())
            if record['source'] != self.source:
                raise ValueError('Restored task sheet belongs to another source')
            self.received = record['received']
            self.aliases = record.get('aliases', {})
        self.permit = None

    def source_reads(self):
        card_sha = self.reviewed_operation.binding['sha256']
        if self.source_reads_path.is_file():
            saved = json.loads(self.source_reads_path.read_text())
            if saved['task_card_sha256'] == card_sha:
                return saved
        return dict(task_card_sha256=card_sha, overview=False, phase_ids=[])

    def record_source_read(self, phase_id, card_sha):
        """A successful source tool call is reusable within this role and card."""
        receipt = self.source_reads()
        if card_sha != receipt['task_card_sha256']:
            raise ValueError('Read the currently bound Prelude task card')
        if phase_id is None:
            if receipt['overview']:
                return
            receipt['overview'] = True
        else:
            if phase_id not in self.reviewed_operation.phases:
                raise ValueError('Read a phase on the original Prelude timeline')
            if phase_id in receipt['phase_ids']:
                return
            receipt['phase_ids'].append(phase_id)
        write(self.source_reads_path, receipt)

    def require_source_reads(self, phases):
        if self.reviewed_operation is None:
            return None
        receipt = self.source_reads()
        missing = [phase for phase in phases if phase not in receipt['phase_ids']]
        if not receipt['overview'] or missing:
            calls = [] if receipt['overview'] else ['read_source_operation()']
            if len(missing) == 1:
                calls.append('read_source_operation(phase_id=' + repr(missing[0]) + ')')
            elif missing:
                calls.append('read_source_operation(phase_ids=' + repr(missing) + ')')
            raise ValueError('Read the object objective and affected original phases using ' + ', '.join(calls)
                             + '. Check relevant part orientation, natural approach, grasp and support.')
        return dict(task_card_sha256=receipt['task_card_sha256'], overview=True, phase_ids=list(phases))

    def mark_source_received(self, seen, source_records):
        """Called only AFTER a successful model response by its existing host.

        Membership and SHA equality to this source broker prevent a native/GT
        picture, pending attachment or another camera from being relabelled RGB.
        """
        broker = {r['image_handle']: r for r in source_records}
        for row in seen:
            handle = row.get('image_handle')
            original = broker.get(handle)
            if original is None or original.get('image_sha256') != row.get('image_sha256'):
                continue
            if original.get('contains_future_gt') is True:
                continue
            camera = original.get('camera_id')
            if camera and self.source.get('camera_ids') and camera not in self.source['camera_ids']:
                continue
            stable = 'source:' + original['image_sha256']
            self.aliases[handle] = stable
            self.received[stable] = dict(image_sha256=original['image_sha256'],
                frame_indices=original.get('frame_indices', [original['frame_index']] if 'frame_index' in original else []),
                source_time_s=original.get('source_time_s'), camera_id=camera,
                authority='successful permitted source-broker image receipt')
        write(self.receipts_path, dict(source=self.source, received=self.received, aliases=self.aliases))

    def record(self, card):
        card = deepcopy(card)
        for item in object_rows(card.get('obligations', []),'Obligations'):
            evidence = ids(item.get('evidence_ids', []),'Evidence IDs')
            item['evidence_ids'] = [self.aliases.get(h, h) for h in evidence]
        card = validate_card(card, self.source, self.received)
        previous = json.loads(self.current_path.read_text()) if self.current_path.exists() else None
        revision = 1 if previous is None else previous['revision'] + 1
        record = dict(revision=revision, task_sha256=digest(card), card=card,
                      previous_sha256=previous['task_sha256'] if previous else None,
                      acceptance=False, received_source_ids=sorted(self.received))
        write(self.output / ('revision_%04d.json' % revision), record)
        write(self.current_path, record)
        self.permit = None
        return dict(revision=revision, task_sha256=record['task_sha256'],
                    events=[e['id'] for e in card['events']],
                    pending=[o['id'] for o in card['obligations'] if o['status'] == 'unknown'],
                    accepted=False)

    def bind_reviewed_operation(self):
        from .source_operation_book import project_reviewed_operation

        if self.current_path.exists():
            saved = self.inspect()
            return dict(revision=saved['revision'], task_sha256=saved['task_sha256'],
                        reused=True, accepted=False)
        card = project_reviewed_operation(self.reviewed_operation, self.source, self.received)
        return self.record(card)

    def inspect(self):
        if not self.current_path.exists():
            return dict(status='task_sheet_required', template=template(self.source),
                        received_source_ids=sorted(self.received), current_source_handles=self.aliases, accepted=False)
        record = json.loads(self.current_path.read_text())
        if record['task_sha256'] != digest(record['card']):
            raise ValueError('Task sheet content changed outside its revision history')
        current=self.current_provider()
        return record | dict(current_reference=current, current_source_handles=self.aliases, accepted=False,
            revision_plan_binding=dict(task_sha256=record['task_sha256'],
                reference_version=current.get('reference_version'),
                event_ids=[item['id'] for item in record['card']['events']],
                obligation_ids_by_event={item['id']:[ob['id'] for ob in record['card']['obligations']
                    if item['id'] in ob['event_ids']] for item in record['card']['events']}))

    def receipt(self):
        if not self.current_path.exists():
            return None
        sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        return dict(current=str(self.current_path.resolve()), sha256=sha(self.current_path),
                    receipts=str(self.receipts_path.resolve()), receipts_sha256=sha(self.receipts_path))

    def adopt(self, binding):
        """Preserve the upstream source task and its successful image receipts."""
        for field, digest_field in [('current', 'sha256'), ('receipts', 'receipts_sha256')]:
            if hashlib.sha256(Path(binding[field]).read_bytes()).hexdigest() != binding[digest_field]:
                raise ValueError('Upstream source task/receipts changed')
        record = json.loads(Path(binding['current']).read_text())
        receipts = json.loads(Path(binding['receipts']).read_text())
        if receipts['source'] != self.source or digest(record['card']) != record['task_sha256']:
            raise ValueError('Upstream operation task belongs to another source')
        self.received.update(receipts['received'])
        # Old handle aliases do not cross broker namespaces; card uses stable hashes.
        write(self.receipts_path, dict(source=self.source, received=self.received, aliases=self.aliases))
        validate_card(record['card'], self.source, self.received)
        if self.current_path.exists():
            return
        record['adopted_from'] = deepcopy(binding)
        write(self.output / ('adopted_' + record['task_sha256'][:16] + '.json'), record)
        write(self.current_path, record)

    def plan_revision(self, plan):
        record = self.inspect()
        if 'card' not in record:
            raise ValueError('Call inspect_operation_task and record_operation_task from actual source observations first')
        state = self.current_provider()
        reference_version = state.get('reference_version')
        if not reference_version:
            raise ValueError('Prepare the current coarse/native reference before planning a repair')
        if plan.get('reference_version') != reference_version:
            raise ValueError('Repair plan needs the current coarse/native reference version ' + reference_version +
                             '. Use inspect_operation_task().revision_plan_binding, then remeasure any stale evidence.')
        if plan.get('task_sha256') != record['task_sha256']:
            raise ValueError('Repair plan must use the current semantic task sheet')
        allowed={e['id'] for e in record['card']['events']}
        names=ids(plan.get('event_ids',[]),'Repair plan event IDs')
        aliases=state.get('checkpoint_source_events',{})
        canonical=list(dict.fromkeys(event for name in names for event in (aliases.get(name) or [name])))
        if not canonical or not set(canonical)<=allowed:
            raise ValueError('Use the current source event IDs shown by inspect_operation_task: '+', '.join(sorted(allowed)))
        source_reads = self.require_source_reads(canonical)
        plan=dict(plan,event_ids=canonical)
        if isinstance(checks := plan.get('side_effect_checks'), list):
            if not checks:
                raise ValueError('List at least one side-effect check')
            for check in checks:
                text(check, 'each side-effect check')
            plan['side_effect_checks'] = '\n'.join(checks)
        obligations = {o['id'] for o in record['card']['obligations']}
        if not plan.get('obligation_ids') or not set(plan['obligation_ids']) <= obligations:
            raise ValueError('Repair must address named task obligations')
        for field in ('tool', 'earliest_failure', 'evidence_basis', 'coordinated_change', 'predicted_effect', 'side_effect_checks'):
            text(plan.get(field), field)
        if not isinstance(plan.get('calculations'), list) or not plan['calculations']:
            raise ValueError('Link actual geometry/motion/load/actuation calculations or a justified pending measurement; prose alone is insufficient')
        workbench_evidence = []
        for calculation in plan['calculations']:
            if isinstance(calculation, dict) and 'workbench_evidence' in calculation:
                from .native_workbench_edits import workbench_finding

                if not getattr(self, 'workbench_session', None) or not self.reviewed_operation or not state.get('prepared'):
                    raise ValueError('A workbench finding needs the current native preview and bound Prelude task card.')
                workbench_evidence.append(workbench_finding(
                    self.workbench_session, calculation['workbench_evidence'], state['prepared'],
                    self.reviewed_operation.binding['sha256'], set(canonical), parent_execution=state.get('execution')))
            if not isinstance(calculation, dict) or 'contact_evidence_id' not in calculation:
                continue
            from .contact_iteration import read_evidence
            evidence = read_evidence(self.output/'contact_evidence', calculation['contact_evidence_id'])
            event=evidence.get('event_id')
            if (not (set(aliases.get(event) or [event]) & set(plan['event_ids'])) or
                    evidence.get('reference_version') != state['reference_version']):
                raise ValueError('Calculation evidence must describe a planned event on the current reference')
        if plan.get('prediction_checks') is not None:
            from .contact_iteration import compare_measurements
            compare_measurements({}, {}, plan['prediction_checks'])
        if not isinstance(plan.get('recheck'), list) or not plan['recheck']:
            raise ValueError('Plan current-version kinematic, image and actual-effect rechecks')
        if plan.get('trajectory_change') is not None:
            if not state.get('prepared'):raise ValueError('Native trajectory change requires its actual prepared parent')
            from .trajectory_lineage import from_prepared
            line=from_prepared(state['prepared'])
            change=plan.get('trajectory_change')
            if not change:raise ValueError('Read inspect_original_motion_guidance and bind trajectory_change to FIRST coarse plus current parent; broad reconstruction remains possible with evidence')
            line.validate_plan(Path(state['prepared'])/'reference.npz',change)
        self.permit = deepcopy(plan)
        receipt = dict(plan=deepcopy(plan), plan_sha256=digest(plan), accepted=False)
        self.permit_workbench_evidence = workbench_evidence
        if workbench_evidence:
            receipt['workbench_evidence'] = workbench_evidence
        if source_reads is not None:
            receipt['source_operation_reads'] = source_reads
        write(self.output / ('repair_' + receipt['plan_sha256'][:16] + '.json'), receipt)
        return receipt

    def before_mutation(self, tool, checkpoint_ids=()):
        record = self.inspect()
        if self.permit is None:
            raise ValueError('Call plan_operation_revision with plan.tool=' + repr(tool) + ' before this edit.')
        if self.permit['tool'] != tool:
            raise ValueError('The latest plan names ' + repr(self.permit['tool']) +
                             '. Call plan_operation_revision with plan.tool=' + repr(tool) + '.')
        if (self.permit['task_sha256'] != record.get('task_sha256')
                or self.permit['reference_version'] != record['current_reference'].get('reference_version')):
            raise ValueError('The task or reference changed after planning. Read inspect_operation_task and '
                             'use its current revision_plan_binding to replan ' + repr(tool) + '.')
        from agent_retarget.common import digest as file_digest

        if any(not Path(row['path']).is_file() or file_digest(row['path']) != row['sha256']
               for finding in getattr(self, 'permit_workbench_evidence', ()) for row in finding['seals']):
            raise ValueError('A cited workbench result changed. Reopen its sealed receipt and plan this change again.')
        if self.reviewed_operation is not None and checkpoint_ids:
            aliases = record['current_reference'].get('checkpoint_source_events', {})
            phases = {phase for checkpoint in checkpoint_ids
                      for phase in (aliases.get(checkpoint) or [checkpoint])}
            missing = sorted(phases - set(self.permit['event_ids']))
            if missing:
                raise ValueError('This edit targets checkpoints tied to ' + ', '.join(missing) +
                                 '. Use read_source_operation on those original phases and include them '
                                 'in plan_operation_revision for ' + repr(tool) + '.')
        return deepcopy(self.permit)

    def record_recheck(self, results):
        record, state = self.inspect(), self.current_provider()
        if (not state.get('reference_version') or results.get('task_sha256') != record.get('task_sha256')
                or results.get('reference_version') != state['reference_version']):
            raise ValueError('Recheck must name the current task and changed reference')
        rows = results.get('obligations', [])
        valid = {o['id']: o['event_ids'] for o in record['card']['obligations']}
        for row in rows:
            if row.get('id') not in valid:
                raise ValueError('Use the exact obligations[].id returned by inspect_operation_task')
            if row.get('finding') not in RECHECK_FINDINGS:
                raise ValueError('Set obligations[].finding to ' + ', '.join(RECHECK_FINDINGS)
                                 + '. Put the actual explanatory text and receipt references in obligations[].evidence.')
            text(row.get('evidence'), 'actual recheck evidence / measurement receipt')
        value = deepcopy(results) | dict(accepted=False, authority='agent findings; native acceptance remains separate')
        if rows:
            phases = list(dict.fromkeys(phase for row in rows for phase in valid[row['id']]))
            if proof := self.require_source_reads(phases):
                value['source_operation_reads'] = proof
        sha = digest(value)
        path = self.output / ('recheck_' + sha[:16] + '.json')
        # Replaying an identical call must not supersede a later finding.
        if not path.is_file():
            write(path, value)

        findings = {}
        receipts = sorted(self.output.glob('recheck_*.json'),
                          key=lambda item: (item.stat().st_mtime_ns, item.name))
        for receipt in receipts:
            try:
                saved = json.loads(receipt.read_text())
                if (saved['task_sha256'] != record['task_sha256']
                        or saved['reference_version'] != state['reference_version']
                        or receipt.stem != 'recheck_' + digest(saved)[:16]):
                    continue
                findings.update((row['id'], row['finding']) for row in saved['obligations'])
            except (ValueError, KeyError, TypeError, OSError):
                continue
        resolved = {item for item in valid if findings.get(item) in {'supported', 'not_applicable'}}
        return dict(recheck_sha256=sha, remaining=sorted(valid.keys() - resolved),
                    resolved_count=len(resolved), accepted=False)


def tools(book, mutation_names=()):
    from .program import Tool, ToolFeedbackError
    def public(function):
        @wraps(function)
        def invoke(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                raise ToolFeedbackError(str(exc)) from exc
        return invoke
    obj = lambda field: dict(type='object', properties={field: dict(type='object')}, required=[field], additionalProperties=False)
    plan_text=('task_sha256','reference_version','tool','earliest_failure','evidence_basis',
               'coordinated_change','predicted_effect','side_effect_checks')
    plan_schema=dict(type='object',required=['plan'],additionalProperties=False,properties=dict(plan=dict(
        type='object',properties={
            **{key:dict(type='string',minLength=1) for key in plan_text},
            'side_effect_checks':dict(oneOf=[dict(type='string',minLength=1),
                dict(type='array',minItems=1,items=dict(type='string',minLength=1))]),
            **{key:dict(type='array',minItems=1,items=dict(type='string')) for key in ('event_ids','obligation_ids')},
            **{key:dict(type='array',minItems=1) for key in ('calculations','recheck')}},
        required=[*plan_text,'event_ids','obligation_ids','calculations','recheck'])))
    if mutation_names:
        plan_schema['properties']['plan']['properties']['tool']['enum'] = sorted(mutation_names)
    result_schema=obj('results')
    result_schema['properties']['results'].update(required=['task_sha256','reference_version','obligations'],properties=dict(
        task_sha256=dict(type='string'),reference_version=dict(type='string'),obligations=dict(type='array',items=dict(
            type='object',required=['id','finding','evidence'],properties=dict(
                id=dict(type='string'),finding=dict(enum=list(RECHECK_FINDINGS)),evidence=dict(type='string',minLength=1))))))
    def original_window(start_s,stop_s,qpos_indices):
        from .trajectory_lineage import window
        prepared=book.current_provider().get('prepared')
        if not prepared:raise ToolFeedbackError('Prepare the first coarse native reference before querying its native columns')
        return window(prepared,start_s,stop_s,qpos_indices)
    def hand_model(hand,actors):
        import mujoco
        from agent_retarget.common import digest as file_digest
        from agent_retarget.retarget.hand_model import inventory
        state=book.current_provider()
        prepared=state.get('prepared')
        if not prepared:raise ToolFeedbackError('Prepare the coarse native model first')
        path=Path(prepared)/'model.mjb'
        model=mujoco.MjModel.from_binary_path(str(path))
        info=inventory(model,hand)
        info.update(model_sha256=file_digest(path),reference_version=state['reference_version'])
        available=info['actors']
        if set(actors)-available.keys()-{'palm'}:
            raise ToolFeedbackError('Choose thumb, index, middle, ring, pinky or palm from the native model.')
        selected={actor:available[actor] for actor in actors if actor!='palm'}
        if 'palm' in actors:
            from agent_retarget.retarget.hand_model import select_surface

            selected['palm']=dict(joints=[],surfaces=[select_surface(model,hand,'palm',geometry_id=g)
                                                     for g in info['palm_surfaces']])
        info['actors']=selected
        return info
    result = [
        Tool('inspect_native_hand_model','Resolve anatomical links, collision surfaces, finger and wrist joint limits with units, qpos/dof and compiled control and effort limits. Geometry IDs are local to the returned model hash.',hand_model,dict(type='object',properties=dict(hand=dict(enum=['left','right']),actors=dict(type='array',minItems=1,items=dict(type='string'))),required=['hand','actors'],additionalProperties=False),dict(type='object')),
        Tool('inspect_original_motion_guidance','Read a bounded window of the immutable FIRST estimated native coarse guide. Resolve native columns from hand inventory; compare with current and actual, not only the latest parent.',original_window,dict(type='object',properties=dict(start_s=dict(type='number'),stop_s=dict(type='number'),qpos_indices=dict(type='array',items=dict(type='integer'))),required=['start_s','stop_s','qpos_indices'],additionalProperties=False),dict(type='object')),
        Tool('inspect_operation_task', 'Read the source-semantic task sheet or its complete authoring template. Preserve source intent, coarse initial guidance and natural approach before numerical repair; unknowns remain explicit.', book.inspect, dict(type='object', properties={}, additionalProperties=False), dict(type='object')),
        Tool('record_operation_task', 'Record a revisable complete task sheet grounded in actually received original RGB-D: grasp/roles, natural entry, functional part effects and directed features, support transitions and important events. No GT or fixed grasp default.', public(book.record), obj('card'), dict(type='object')),
        Tool('plan_operation_revision', 'For reviewed Prelude input, first read the objective and affected phases. Use revision_plan_binding for the current reference and source IDs. Describe the failure, change, prediction and side effects. Link applicable contact_evidence_id or workbench_evidence in calculations. Permits one named mutation tool.', public(book.plan_revision), plan_schema, dict(type='object')),
        Tool('record_operation_recheck', 'Record current-version per-obligation evidence after a change, including source-like approach, whole-hand relations, functional part motion/orientation, support and actual outcomes. Retain earlier revisions.', public(book.record_recheck), result_schema, dict(type='object'))]
    if book.reviewed_operation:
        result.append(Tool('bind_reviewed_operation', 'Bind the already reviewed Prelude operation after receiving this role’s source overview and endpoints. Retain its object goals, phases and unknowns. Reuse these records and revise only new observations.',
                           public(book.bind_reviewed_operation), dict(type='object', properties={}, additionalProperties=False),
                           dict(type='object')))
    return result


def guard_mutations(existing, book, names):
    """Wrap existing host tools; no new numerical worker or controller."""
    from .program import Tool, ToolFeedbackError
    result = []
    for tool in existing:
        if tool.name not in names:
            result.append(tool)
            continue
        def make_wrapper(original):
            # Tool.invoke validates inspect.signature before calling. Preserve
            # the original named parameters, not a variadic closure signature.
            tool_signature = signature(original.function)
            @wraps(original.function)
            def wrapped(*args, **kwargs):
                try:
                    parameters = tool_signature.bind(*args, **kwargs).arguments
                    event_ids = parameters.get('event_ids') or ()
                    if event_id := parameters.get('event_id'):
                        event_ids = (*event_ids, event_id)
                    book.before_mutation(original.name, event_ids)
                except ValueError as exc:
                    raise ToolFeedbackError(str(exc)) from exc
                value = original.function(*args, **kwargs)
                book.permit = None
                return value
            return wrapped
        result.append(Tool(tool.name, tool.description + ' First bind plan_operation_revision to the current source task sheet.', make_wrapper(tool), tool.arguments, tool.returns))
    return result


def source_analysis_tools(module_path):
    """Bind the small pure analyses in the normal host, not only a custom run."""
    import importlib.util
    from .program import Tool, ToolFeedbackError
    import numpy as np
    path = Path(module_path)
    spec = importlib.util.spec_from_file_location('dex_source_operation_analysis', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    operations = dict(audit_source_guided_approach=module.audit_approach,
                      measure_directed_function=module.measure_directed_function,
                      evaluate_event_measurements=module.evaluate_event_measurements)
    def serial(value):
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, np.generic): return value.item()
        if isinstance(value, dict): return {k: serial(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)): return [serial(v) for v in value]
        return value
    def compute(operation, arguments):
        try:
            value = operations[operation](**arguments)
        except (KeyError, TypeError, ValueError) as exc:
            raise ToolFeedbackError('Source-operation analysis: ' + str(exc)) from exc
        return dict(value=serial(value), accepted=False)
    return [Tool('compute_source_operation',
        'Measure source/coarse-to-native approach, directed part-relative function, or current event outcomes. Use explicit common frames/clocks and attributed current arrays. Missing measurements remain uncertain; this tool does not mutate or accept.',
        compute, dict(type='object', properties=dict(operation=dict(enum=list(operations)),
        arguments=dict(type='object')), required=['operation','arguments'], additionalProperties=False), dict(type='object'))]


def make_session_hooks(manifest, context, output, source_records, *, current_provider=None,
                       mutation_tools=(), upstream=None, require_sheet=True, reviewed_operation=None,
                       prepare_current=None, source_adapter=None):
    """Normal source/reference entry uses this; frozen legacy runs stay frozen."""
    path = Path(manifest)
    raw = json.loads(path.read_text())
    cameras = sorted({str(row['camera_id']) for row in raw.get('frames', []) if row.get('camera_id')})
    if not cameras and raw.get('camera_id'):
        cameras = [str(raw['camera_id'])]
    source = dict(manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  frame_count=int(context['frame_count']), duration_s=float(context['source_duration_s']),
                  camera_ids=cameras, authority='permitted original stream and attributed same-stream depth')
    book = TaskBook(output, source, current_provider, reviewed_operation)
    if upstream and not book.current_path.exists():
        book.adopt(upstream)
    library_code = Path(__file__).resolve().parents[3] / 'library/reference/physical_contact_cycle_v45/code/source_guided_revision.py'
    analyses = source_analysis_tools(library_code) if library_code.is_file() else []
    contact_observations = None
    if current_provider is not None:
        from .contact_iteration import calculation_tools
        from .contact_observations import ContactObservations
        windows = ({phase['id']:phase['time_s'] for phase in reviewed_operation.overview()['phases']}
                   if reviewed_operation else None)
        analyses.extend(calculation_tools(book.current_provider, book.output/'contact_evidence',
                                          prepare_current=prepare_current, event_windows=windows))
        contact_observations = ContactObservations(book.current_provider, book.output/'contact_images',
            source_adapter=source_adapter, source_phase_intervals=windows)
        analyses.extend(contact_observations.tools())
    return dict(book=book, source_records=source_records, analysis_tools=analyses,
                mutation_tools=set(mutation_tools), require_sheet=require_sheet,
                contact_observations=contact_observations)
