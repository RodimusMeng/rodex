"""Stage executable controls for observation in the existing native operation cycle."""
import json
import re
from pathlib import Path

import numpy as np

from agent_retarget.common import dump, verified_digest
from .native_operation_edits import stage_revision
from .native_workbench_edits import load_control_edits
from .operation_task import digest as identity

REQUIRED_FILES = ('reference.npz', 'model.mjb', 'BINDINGS.json', 'INITIALIZATION.npz',
                  'INITIALIZATION.json', 'protocol.json')
OPTIONAL_FILES = ('RECONSTRUCTED_BACKGROUND.json', 'BACKGROUND_BINDINGS.json', 'ASSETS.json')


def inputs(prepared):
    return {name: dict(path=str(prepared/name), sha256=verified_digest(prepared/name))
            for name in (*REQUIRED_FILES, *OPTIONAL_FILES)
            if name in REQUIRED_FILES or (prepared/name).is_file()}


def stage(cycle, preflight_id=None, *, phase_ids=None, edits=None, case_edit_artifact=None, _base=False):
    """Use the mounted IK, current draft, or a retained branch without changing the selected parent."""
    from .native_workbench_edits import artifact_preflight, artifact_phases
    preflight_id, exact_base = artifact_preflight(cycle,case_edit_artifact,preflight_id)
    # On an unstarted operation, the exact signed IK reference is the
    # only control parent. It is the same choice as omitting preflight_id.
    # Do not reinterpret a reference hash after another plan is retained.
    if (preflight_id is not None and case_edit_artifact is None and not cycle.plans
            and cycle.pending is None and cycle.parent.resolve() == cycle.original
            and preflight_id == cycle.state_inputs['first_reference']['sha256']):
        preflight_id, exact_base = None, True
    record = cycle.plans.get(preflight_id) if preflight_id is not None else (None if edits or case_edit_artifact or exact_base or _base else cycle.pending)
    if preflight_id is not None and record is None and re.fullmatch(r'[a-f0-9]{8,64}', preflight_id):
        matches = [plan for key, plan in cycle.plans.items() if key.startswith(preflight_id)]
        if len(matches) == 1:
            record = matches[0]
        elif matches:
            raise ValueError('This preflight prefix matches multiple candidates. Use the complete preflight_id.')
        elif len(preflight_id) == 64:
            folder = cycle.root/'draft_diagnostics'/preflight_id
            receipt_path = folder/'DRAFT_INPUT.json'
            if receipt_path.is_file():
                receipt = json.loads(receipt_path.read_bytes())
                if (receipt['source_card'] == cycle.operation.binding
                        and verified_digest(folder/'EXECUTION.json') == receipt['report']):
                    matches = [plan for plan in cycle.plans.values()
                               if plan['trial_inputs']['reference.npz'] == receipt['reference']]
                    if len(matches) == 1:
                        record = matches[0]
    if preflight_id is not None and record is None:
        hint = (' Omit preflight_id to begin from the mounted signed IK.' if not cycle.plans else '')
        raise ValueError('Use the preflight_id returned by stage, draft diagnosis or a control-window probe. '
                         'An unmatched workbench job, execution or replay ID does not choose the parent.' + hint)
    if record:
        cycle._check_trial_input_identity(record)
        if not edits and case_edit_artifact is None:
            return record
    parent = Path(record['candidate']['prepared']) if record else cycle.parent
    files = inputs(parent)
    parent_state = dict(prepared=str(parent), reference_version=files['reference.npz']['sha256'])
    if parent.resolve() == cycle.original:
        if (files['reference.npz'] != cycle.state_inputs['first_reference']
                or files['model.mjb'] != cycle.initial_alignment['model']
                or files['INITIALIZATION.npz'] != cycle.initial_alignment['initialization']):
            raise ValueError('The mounted IK, model or reset changed since this operation began.')
    if verified_digest(cycle.operation.binding['path']) != cycle.operation.binding['sha256']:
        raise ValueError('The source task card changed after the role was opened.')
    if phase_ids is None:
        phase_ids=artifact_phases(cycle.root/'session',case_edit_artifact)
    phases = list(cycle.source_phases) if phase_ids is None else list(phase_ids)
    if not phases or len(set(phases)) != len(phases) or set(phases) - cycle.source_phases.keys():
        raise ValueError('Choose distinct phase IDs from this episode.')
    edits = list(edits or ())
    provenance = None
    if case_edit_artifact is not None:
        if edits:
            raise ValueError('Choose inline control edits or one workbench edit packet.')
        edits, provenance = load_control_edits(cycle.root/'session', case_edit_artifact, parent,
                                               cycle.operation.binding['sha256'], phases)
    key = identity(['native-exploration-v1', cycle.operation.binding, cycle.protocol,
                    {n: f['sha256'] for n, f in files.items()}, phases, edits, provenance])
    if key in cycle.plans:
        saved = cycle.plans[key]
        cycle._check_trial_input_identity(saved)
        return saved
    folder = cycle.root/'preflight'/key
    folder.mkdir(parents=True, exist_ok=True)
    unchanged = []
    prepared, changes = stage_revision(parent, folder/'prepared', edits, [],
                                       exploratory=True, skipped=unchanged)
    if changes:
        files = inputs(prepared)
    plan = dict(phases=[], edits=edits, contact_relations=[], reason='Measure this executable control on the source clock.')
    if provenance is not None:
        plan['case_edit_artifact'] = provenance
    intent = dict(plan=plan, parent=parent_state, source_card=cycle.operation.binding,
                  nodes={}, source_rgb={}, cited_calculations={}, explored_phases=phases)
    intent_file, measures = folder/'INTENT.json', folder/'MEASUREMENTS.json'
    dump(intent_file, intent)
    dump(measures, dict(schema='native-preflight-witness-pages-v1', phases={}))
    state = dict(prepared=str(prepared), reference_version=files['reference.npz']['sha256'])
    result = dict(id=key, exploration=True, candidate=state, parent=parent_state, trial_inputs=files,
                  summary={}, physical_conflicts=[], changes=changes, unchanged_channels=unchanged,
                  intent=dict(path=str(intent_file), sha256=verified_digest(intent_file)),
                  measurements=dict(path=str(measures), sha256=verified_digest(measures)))
    dump(folder/'PREFLIGHT.json', result)
    cycle.plans[key] = result
    return result

def prefix_evidence(record, protocol, through_s):
    from .control_window import protected_control_prefix
    from agent_retarget.retarget.reference_execution import control_schedule, replay_binding_scope
    from agent_retarget.scene_init.pipeline import restore

    def schedule(state):
        folder = Path(state['prepared'])
        model, data = restore(folder)
        with np.load(folder/'reference.npz', allow_pickle=False) as raw:
            tracked, _ = replay_binding_scope(folder, raw)
            clock, commands, _, _, _ = control_schedule(model, data, raw, tracked, protocol)
        return clock, commands

    current = schedule(record['candidate'])
    parent = record['parent']
    original = schedule(parent) if parent['reference_version'] != record['candidate']['reference_version'] else None
    return protected_control_prefix(*current, through_s, original)


def execute_or_restore(root, prepared, bundle, protocol, phases, relations, limits, trial_input, draft, prior_trials=(), *, source_card=None):
    """Recover a transport/process interruption and reuse sealed physics with the same measuring configuration."""
    import fcntl
    import json
    from tempfile import mkdtemp
    from agent_retarget.retarget.reference_execution import execute

    settings = dict(protocol=protocol, phases=phases, relations=relations, motion_limits=limits,
                    inputs={n:s['sha256'] for n,s in inputs(prepared).items()})
    trial_input['physics_request'] = identity(settings)
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.execution.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        request = root/'TRIAL_INPUT.json'
        if request.exists():
            recorded = json.loads(request.read_bytes())
            if (recorded['preflight'] != trial_input['preflight']
                    or recorded.get('physics_request',trial_input['physics_request']) != trial_input['physics_request']):
                raise ValueError('The retained physical request belongs to different inputs.')
        else:
            dump(request, trial_input)
        for name, target in (('prepared', prepared), ('inputs', bundle)):
            link = root/name
            if not link.exists() and not link.is_symlink():
                link.symlink_to(target.resolve(), target_is_directory=True)
            if link.resolve(strict=True) != target.resolve(strict=True):
                raise ValueError('Retained execution input changed: '+name)
        execution = root/'execution'
        report_file = execution/'EXECUTION.json'
        if not report_file.exists() and not execution.exists():
            for trial in prior_trials:
                if not trial.get('completed_replay'):
                    continue
                old = Path(trial['path'])
                if trial['reference_version'] != settings['inputs']['reference.npz']:
                    continue
                if verified_digest(old/'TRIAL_INPUT.json') != trial['trial_input']['sha256']:
                    raise ValueError('Retained physical request changed.')
                if json.loads((old/'TRIAL_INPUT.json').read_bytes()).get('physics_request') == trial_input['physics_request']:
                    if verified_digest(old/'execution'/'EXECUTION.json') != trial['execution_receipt']['sha256']:
                        raise ValueError('Retained physical report changed.')
                    execution.symlink_to((old/'execution').resolve(), target_is_directory=True)
                    break
        if report_file.is_file():
            report = json.loads(report_file.read_bytes())
            for name, sha in report['input_sha256'].items():
                if verified_digest(execution/name) != sha:
                    raise ValueError('Retained execution artifact changed: '+name)
            return report
        if execution.exists():
            archived = Path(mkdtemp(prefix='interrupted-', dir=root))
            execution.rename(archived/'execution')
        primary = None
        if (draft/'DRAFT_INPUT.json').is_file():
            seal = json.loads((draft/'DRAFT_INPUT.json').read_bytes())
            path = draft/'EXECUTION.json'
            if (seal['report'] != verified_digest(path)
                    or seal['reference']['sha256'] != settings['inputs']['reference.npz']
                    or (source_card is not None and seal['source_card'] != source_card)):
                raise ValueError('Retained primary physics differs from the selected controls.')
            if json.loads(path.read_bytes())['status'] == 'diagnostic_executed':
                primary = dict(path=str(path), sha256=seal['report'])
        return execute(prepared, protocol, execution, operation_contacts=dict(phases=phases, relations=relations,
                       motion_limits=limits), primary_diagnostic=primary)


def physical_findings(report):
    limits = report.get('physical_thresholds') or {}
    replay = report.get('replay') or {}
    draft = report.get('primary_diagnostic')
    first = None
    if draft and verified_digest(draft['path']) == draft['sha256']:
        first = json.loads(Path(draft['path']).read_bytes()).get('first_physical_limit')
    findings = []
    for field in ('maximum_penetration_m', 'maximum_joint_limit_violation'):
        limit = limits.get(field)
        peak = replay.get(field)
        if limit is not None and peak is not None and peak > limit:
            match = first if first and first['field'] == field else {}
            findings.append(dict(field=field, peak=peak, limit=limit,
                                 **(dict(first_measured=match, first_measured_receipt=draft) if match else {})))
    return findings


def source_measurements(root, trial, node, interval, scope):
    """Read numerical observations for the object/side the owner selected at sign-off."""
    from .contact_iteration import execution_window_reader
    from .object_first_policy import ACTION_FIELDS
    oid, side = scope['object_id'], scope['side']
    targets = {t['entity_id'] for t in node['object_goal']['targets']}
    targets.update(node['phase'].get('entity_ids', ()))
    if oid not in targets or side not in ('left', 'right'):
        raise ValueError('Choose an object named in this source phase; use bound workbench evidence for a resolved physical instance.')
    state = dict(prepared=str(root/'prepared'), execution=str(root/'execution'), reference_version=trial['reference_version'])
    reading = execution_window_reader(state)(oid, side, interval, component_joint=scope.get('component_joint'))
    return {field: dict(field=field, actual=value, finding='measured', scope=scope, time_s=interval)
            for field, value in reading['measurements'].items() if field in ACTION_FIELDS and type(value) in (float, int)}

