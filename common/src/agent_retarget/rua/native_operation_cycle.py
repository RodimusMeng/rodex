"""One native operation loop, from witnessed source phases to reviewed replay."""
from agent_retarget.case_phase_timing import timed
from pathlib import Path
import gzip
import json
import math
import re

import numpy as np

from agent_retarget.common import digest, dump
from agent_retarget.retarget.object_surface_metrics import METRIC_NAMES, window_scores
from agent_retarget.retarget.operation_progress import OperationProgress
from .contact_iteration import (_object, _plain, _prepared, calculation_tools, execution_window_reader,
                                inspect_load, inspect_nearby_geometry, inspect_path, read_evidence)
from .contact_observations import ContactObservations
from .native_operation_plan_schema import plan_schema, control_edit_schema
from .native_operation_edits import (control_limit_measurement, prepare_control_inputs,
    prepare_motion_reference, source_motion_measurement, stage_revision)
from .operation_geometry import inspect_material
from .operation_task import digest as identity
from .program import Tool, ToolFeedbackError
from . import object_first_policy as action_policy
from . import object_revision


REPLAY_FIELDS = (
    'peak_palm_tracking_error_m', 'peak_palm_orientation_tracking_error_rad',
    'peak_object_position_error_m', 'terminal_object_position_error_m',
    'peak_object_orientation_error_rad', 'terminal_object_orientation_error_rad', 'peak_in_hand_position_error_m',
    'peak_in_hand_orientation_error_rad', 'peak_actual_in_hand_displacement_m',
    'object_origin_height_change_m', 'commands_at_limit_samples', 'mean_acting_hand_upward_N',
    'mean_environment_upward_N', 'samples_without_acting_contact', 'mean_planned_hands_upward_N',
    'longest_acting_load_gap_s', 'min_acting_hand_upward_N',
    'longest_planned_hand_solver_gap_s', 'planned_hand_loaded_solver_fraction',
    'object_reference_contact_normal_impulse_Ns', 'object_reference_contact_peak_force_N',
    'functional_joint_signed_travel', 'functional_joint_excursion', 'avoid_contact_pairs',
    'peak_avoid_normal_force_N', 'peak_incidental_object_translation_m',
    'peak_incidental_object_rotation_rad', 'peak_intended_contact_tangent_speed_m_s',
    *(f'object_surface_{window}_{metric}' for window in ('mean', 'terminal') for metric in METRIC_NAMES))



def binding(path):
    return dict(path=str(path), sha256=digest(path))


def verify_operation_scene(prepared):
    """Catch a stale scene or first-reference binding before a paid operation round."""
    from .native_instance_identity import compiled_scene_membership
    from .trajectory_lineage import from_prepared

    compiled_scene_membership(prepared)
    if (prepared/'TRAJECTORY_LINEAGE.json').is_file():
        from_prepared(prepared)


def objective_score(report, object_id, interval, parent=None):
    scores = window_scores(report, object_id, interval)
    if scores is None:
        return dict(object_id=object_id, status='unavailable',
                    reason='No paired surface, tracked object pose or execution samples were available in this source window')
    scores['status'] = 'measured'
    if parent and all(scores[key] == parent.get(key) for key in
                      ('mesh_sha256', 'target_sha256', 'distance_scale_m', 'source_interval_s', 'reference_kind')):
        scores['parent_delta'] = {
            window: {key: scores[window][key] - parent[window][key] for key in METRIC_NAMES}
            for window in ('mean', 'terminal')}
    return scores


def episode_alignment(prepared):
    from agent_retarget.retarget.reference_execution import initial_object_alignment, replay_binding_scope
    from agent_retarget.scene_init.bindings import target_poses
    from agent_retarget.scene_init.pipeline import restore
    from agent_retarget.retarget.kinematic import contact_capable_geometries

    model, data = restore(prepared)
    with np.load(prepared/'reference.npz', allow_pickle=False) as archive:
        raw = {key: archive[key] for key in ('object_ids', 'object_poses', 'qpos') if key in archive}
    tracked, _ = replay_binding_scope(prepared, raw)
    return dict(model=binding(prepared/'model.mjb'), initialization=binding(prepared/'INITIALIZATION.npz'),
                reference=binding(prepared/'reference.npz'),
                has_canonical_object_poses='object_poses' in raw,
                pose_alignment=initial_object_alignment(data, tracked, target_poses(model, raw, tracked)[0]),
                enabled_collision_geometry_count=len(contact_capable_geometries(model)))


def _write_measurement_pages(page_root, prefix, rows):
    """Write exact detail with content binding, one independently readable page at a time."""
    page_root.mkdir(exist_ok=True)
    page_size = 2048
    pages = []
    for start in range(0,len(rows),page_size):
        page = page_root/f'{prefix}_{start:07d}.json.gz'
        partial = page.with_suffix('.pending')
        with gzip.open(partial,'wt',encoding='utf-8',compresslevel=1) as handle:
            json.dump(_plain(rows[start:start+page_size]),handle,ensure_ascii=False,separators=(',',':'))
        partial.replace(page)
        pages.append(binding(page))
    return dict(count=len(rows),pages=pages,page_size=page_size)


def _paged_measurements(root, values, retained_phases=None):
    """Freeze every numeric witness with section metadata and separate exact pages."""
    phase_index = dict(retained_phases or {})
    for phase_number,(phase,value) in enumerate(values.items()):
        remaining = {**value,'path':dict(value['path']),'load':dict(value['load'])}
        lists = {'material':value['material']}
        for name in ('nearby_geometry','contacts','same_hand_cross_digit_contacts'):
            if remaining['path'].get(name) is not None:
                lists[name] = remaining['path'].pop(name)
        for name in ('materials','current_contact_geometry','coordinate_frames'):
            rows = remaining['load'].get(name)
            if isinstance(rows,list):
                lists['load_'+name] = remaining['load'].pop(name)
        remaining.pop('material')
        sections = {section:_write_measurement_pages(root/'measurement_pages',f'{phase_number:02d}_{section}',rows)
                    for section,rows in lists.items()}
        phase_index[phase] = dict(summary=_plain(remaining),sections=sections)
    dump(root/'MEASUREMENTS.json',dict(schema='native-preflight-witness-pages-v1',phases=phase_index))


def _read_measurement_page(index, start, count):
    n = index['count']
    if type(start) is not int or type(count) is not int or not 0 <= start <= n or not 1 <= count <= 64:
        raise ValueError('Page up to 64 retained witnesses')
    size = index['page_size']
    end = min(n, start+count)
    rows = []
    for block in range(start//size, (end+size-1)//size):
        item = index['pages'][block]
        if digest(item['path']) != item['sha256']:
            raise ValueError('Preflight measurement page changed')
        with gzip.open(item['path'], 'rt', encoding='utf-8') as handle:
            page = json.load(handle)
        offset = block*size
        rows.extend(page[max(0,start-offset):min(size,end-offset)])
    return dict(rows=rows, total=n)


def _compact_load(load):
    summary = dict(load)
    for name in ('materials', 'current_contact_geometry', 'coordinate_frames'):
        rows = summary.get(name)
        if isinstance(rows, list):
            summary[name] = rows[:18]
            summary[name+'_count'] = len(rows)
            if len(rows) > 18:
                summary[name+'_query'] = 'Use inspect_operation_preflight section load_'+name
    return summary


def _claim(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Explain ' + field)
    return value


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _verdicts(checks, measurements):
    result = []
    for check in checks:
        field = _claim(check['field'], 'the measurable field')
        if field not in REPLAY_FIELDS:
            raise ValueError('Choose an available native operation measurement: '+', '.join(REPLAY_FIELDS))
        _claim(check['basis'], 'why this outcome corresponds to the source phase')
        lo, hi = check.get('min'), check.get('max')
        if ((lo is None and hi is None) or any(x is not None and not _number(x) for x in (lo, hi))
                or (lo is not None and hi is not None and lo > hi)):
            raise ValueError('Specify a meaningful finite minimum or maximum in the metric units')
        value = measurements.get(field)
        finding = 'uncertain'
        if _number(value):
            finding = ('supported' if (lo is None or value >= lo) and (hi is None or value <= hi)
                       else 'contradicted')
        result.append(dict(check, actual=value, finding=finding))
    return result


def earlier_physical_regression(prior, candidate, phases):
    """Keep the parent when the same measured condition regresses ahead of its failure."""
    if prior is None or not prior.get('completed_replay'):
        return None
    failure = prior.get('earliest_failure') or {}
    if action_policy.failure_is_score(failure):
        status=action_policy.action_phase_status(prior,phases)
        failure=dict(phase_id=next((p for p,v in status.items() if v!='measured_supported'),None))
    if failure.get('phase_id') not in phases:
        return None
    before = phases[failure['phase_id']][0]
    attributes = ('field','min','max','basis','hand','source_entity','instance_id','expect')
    for phase, (start, _) in sorted(phases.items(), key=lambda item: item[1][0]):
        scope = prior.get('phase_measurement_scope', {}).get(phase)
        if start >= before or scope is None or scope != candidate['phase_measurement_scope'].get(phase):
            continue
        old = action_policy.direct_checks(prior['phase_results'].get(phase, ()))
        supported = [tuple(check.get(key) for key in attributes)
                     for check in old if check['finding'] == 'supported']
        for check in action_policy.direct_checks(candidate['phase_results'].get(phase, ())):
            if check['finding'] == 'contradicted' and tuple(check.get(k) for k in attributes) in supported:
                return dict(phase_id=phase, field=check['field'], parent_preflight_id=prior['preflight_id'],
                            parent_reference_version=prior['reference_version'], measured_check=check,
                            next='Start from the retained parent or explicitly select this trial to investigate the tradeoff.')
    return None


def validate_object_response_decision(decision, phase_times):
    """Keep a claimed physical repair on the reviewed source clock."""
    required={'failure_window_s','diagnosis','control_hypothesis','expected_object_response','verification_window_s'}
    where='plan.phases[].object_response_decision'
    optional={'reference_object_id','functional_joint','local_checks','load_scenario','analysis_object_id'}
    if not isinstance(decision,dict):
        raise ValueError(where+' must be an object')
    missing=required-set(decision)
    unknown=set(decision)-required-optional
    if missing or unknown:
        errors=[]
        if missing: errors.append('missing '+', '.join(sorted(missing)))
        if unknown: errors.append('unexpected '+', '.join(sorted(unknown)))
        if unknown & {'physical_measurement','load_evidence_id','load_evidence_ids','load_reasoning'}:
            errors.append('Put measured data references in plan.phases[].workbench_evidence[].physical_measurement.path '
                          '(JSON path array inside the signed job output). Use finding/informs for its interpretation. '
                          'Keep the original decision and evidence on their measured phase.')
        raise ValueError(where+': '+' | '.join(errors))
    start,stop=phase_times
    for field in ('failure_window_s','verification_window_s'):
        times=decision[field]
        if (not isinstance(times,list) or len(times)!=2
                or any(type(v) not in (int,float) or not math.isfinite(v) for v in times)
                or not start<=times[0]<=times[1]<=stop):
            raise ValueError(f'{where}.{field} must be inside the named original phase [{start}, {stop}] s. Check a dependent phase in its own plan.')
    for field in ('diagnosis','control_hypothesis','expected_object_response'):
        _claim(decision[field],field.replace('_',' '))


def link_object_response_decisions(intent, checks, measurements, scores, dependent_scores):
    """Bind the agent's actual experiment to the observed outcome, without making hand style a gate."""
    plan=intent['plan']; results={}
    for spec in plan['phases']:
        if not (decision:=spec.get('object_response_decision')):
            continue
        phase=spec['phase_id']; lo,hi=intent['nodes'][phase]['time_s']
        controls=[]
        for edit in plan.get('edits',[]):
            times=[r[0] for r in edit.get('delta_waypoints',[])]
            if not times or min(times)>hi or max(times)<lo:
                continue
            controls.append(dict(channel=edit['channel'],name=edit['name'],
                                 edit_window_s=[min(times),max(times)]))
        results[phase]=dict(object_id=spec['object_id'],analysis_object_id=object_revision.analysis_object(spec),
            parent=intent['parent']['reference_version'],
            diagnosis=decision,calculation_ids=spec.get('calculation_ids',[]),
            workbench_evidence=intent.get('workbench_evidence',{}).get(phase,[]),
            changed_controls=controls,workbench_control_artifact=plan.get('case_edit_artifact'),
            measured_checks=checks.get(phase,[]),physical_measurements=measurements.get(phase,{}),
            successor_action_checks=checks.get((intent['nodes'][phase].get('object_goal',{}).get('next_dependency') or {}).get('phase_id'),[]),
            object_metrics=scores.get(phase,{}),next_dependency_metrics=dependent_scores.get(phase,{}),
            result_basis='Actual full independent replay; measured checks refer to the named source phase, not an inferred force prediction.')
    return results


def measure_object_decision_after(root, version, intent, decisions, evidence_output, source_phases):
    """Measure the agent's requested actual verification window through the regular bound tool."""
    from .contact_iteration import calculation_tools
    after_state=dict(prepared=str(root/'prepared'),execution=str(root/'execution'),reference_version=version)
    provider=lambda:after_state
    windows={key:source_phases[key]['time_s'] for key in decisions}
    tools={tool.name:tool for tool in calculation_tools(provider,evidence_output,
            execution_provider=provider,event_windows=windows)}
    for phase, decision in decisions.items():
        spec=next(p for p in intent['plan']['phases'] if p['phase_id']==phase)
        stated=spec['object_response_decision']
        query=dict(event_id=phase,object_id=decision['analysis_object_id'],window_s=stated['verification_window_s'],
                   reference_object_id=stated.get('reference_object_id'),functional_joint=stated.get('functional_joint'))
        try:
            before=[read_evidence(evidence_output,i) for i in spec.get('calculation_ids',[])]
            previous=next((e for e in before if e.get('report_kind')=='object_operation_response'
                           and e.get('object_id')==query['object_id']),None)
            if previous:
                for field in ('reference_object_id','functional_joint'):
                    if query[field] is None:
                        query[field]=(previous.get('reference_object_id') if field=='reference_object_id'
                                      else (previous['physical_properties'].get('functional_joint') or {}).get('name'))
            after=tools['inspect_object_operation_response'].invoke([],dict(query=query))
            decision['verification_response']=dict(evidence_id=after['evidence_id'],reference_version=version,
                         interval_s=after['interval_s'],actual=after['actual_response'],
                         functional_joint=after['physical_properties']['functional_joint'],status='measured')
        except (OSError,ValueError,KeyError,TypeError,ToolFeedbackError) as error:
            decision['verification_response']=dict(status='unavailable',reason=str(error))
    return decisions


def trial_question_outcome(plan, checked, failure):
    """Return the experiment's decision point without asking for another model summary."""
    if not plan['phases']:
        return dict(phase_id=None, question=plan['reason'], finding='measured' if not failure else 'counterevidence',
                    first_failure=failure, next='Compare the physical response with the source before choosing or editing the draft.')
    focus = plan.get('focus')
    if focus is None:
        spec = min(plan['phases'], key=lambda row: row['critical_time_s'])
        candidates=action_policy.direct_checks(spec['checks']) or spec['checks']
        focus = dict(phase_id=spec['phase_id'], field=candidates[0]['field'])
    else:
        spec = next(row for row in plan['phases'] if row['phase_id'] == focus['phase_id'])
    field = focus['field']
    expected = next(row for row in spec['checks'] if row['field'] == field)
    actual = next((row for row in checked.get(spec['phase_id'], ()) if row['field'] == field), {})
    finding = actual.get('finding', 'uncertain')
    if finding == 'uncertain':
        next_step = 'Find why this measurement was unavailable before repeating the experiment.'
    elif failure and failure.get('phase_id') not in (None, spec['phase_id']):
        next_step = 'Inspect the first failed phase before committing to this candidate.'
    elif finding == 'contradicted':
        next_step = 'Use the actual witness to test a different cause or change the mechanism of the edit.'
    elif failure:
        next_step = 'Preserve the supported result and investigate the remaining failure.'
    else:
        next_step = 'Use the original acceptance checks to decide whether the trial is deliverable.'
    return dict(**focus, question=plan['reason'], prediction=spec['prediction'],
                expected={key: expected[key] for key in ('min', 'max') if key in expected},
                actual=actual.get('actual'), finding=finding, next=next_step)


def source_check_plan(phase_id, required, supplied):
    """Normalize source-bound measurement and expected-result descriptions."""
    usage = ('Use source_checks as a mapping from each ID to a measurement and expected-result string, '
             'or a list of rows with id, measurement and expected.')
    if isinstance(supplied, list):
        rows = {row['id']: row for row in supplied
                if isinstance(row, dict) and isinstance(row.get('id'), str)}
        if len(rows) != len(supplied):
            raise ValueError(f'{phase_id}: give each source check one unique ID. {usage}')
    elif isinstance(supplied, dict):
        rows = supplied
    else:
        raise ValueError(f'{phase_id}: source checks have the wrong type. {usage}')
    if set(rows) != required:
        missing, extra = sorted(required-rows.keys()), sorted(rows.keys()-required)
        raise ValueError(f'{phase_id}: source_checks missing {missing}, unknown {extra}. {usage}')
    result = {}
    for identity, detail in rows.items():
        if isinstance(detail, str) and detail.strip():
            result[identity] = detail
        elif (isinstance(detail,dict) and all(isinstance(detail.get(key),str) and detail[key].strip()
                                             for key in ('measurement','expected'))):
            result[identity] = f"Measure {detail['measurement']} Expected {detail['expected']}"
        else:
            raise ValueError(f'{phase_id}/{identity}: provide the measurement and expected result. {usage}')
    return result


def bind_grasp_checks(node, supplied, geometry, source_frames=(), *, source_entities=()):
    """Validate the identities in optional anatomy diagnostics against the compiled model."""
    entities = set(source_entities)
    entities.update(g['entity_id'] for g in node['phase'].get('grasp_relationships', ()))
    rows = {(item['hand'],item['entity_id']):item for item in supplied}
    if len(rows) != len(supplied):
        raise ValueError('Each diagnostic hand/entity pair must be unique.')
    if any(hand not in ('left','right') or entity not in entities for hand,entity in rows):
        raise ValueError('Use a source entity and a current robot hand for this diagnostic.')
    for (hand,entity),item in rows.items():
        names=item['hand_geometries']
        invalid = [name for name in names if geometry.get(name, {}).get('hand') != hand]
        if not names or invalid:
            from difflib import get_close_matches
            owned = {key: row for key, row in geometry.items() if row.get('hand') == hand}
            suggestions = {}
            for name in invalid:
                direct = [key for key, row in owned.items() if row.get('body') == name]
                suggestions[name] = direct or get_close_matches(name, sorted(owned), n=4)
            raise ValueError(f'{hand} hand on {entity}: use exact current compiled hand geometry names. '
                             f'Candidate surfaces for each mismatched name: {suggestions}. '
                             f'Unknown or mismatched geometry names: {invalid}. '
                             'Read inspect_operation_trial_model for the permitted native collision surfaces.')
        _claim(item.get('check'), f'grasp_checks[{hand}/{entity}].check: what the visible grip and material surfaces show in the original RGB')


def reviewed_native_control_intervals(phases, source_phases, frames, parent_clock):
    """Cover an existing compiled-clock remainder after a reviewed final source frame.

    Source-phase measurements remain on their original RGB clock. Only command
    applicability can extend through the already existing final native samples.
    No duration, original frame, passive object trajectory or solver step changes.
    """
    intervals = [list(window) for window in phases.values()]
    if len(frames) < 2 or not intervals:
        return intervals, None
    clock = np.asarray(parent_clock, dtype=float)
    source_end = float(frames[-1]['time_s'])
    last_period = source_end - float(frames[-2]['time_s'])
    tail = float(clock[-1]) - source_end
    if not (0 < tail <= last_period + 1e-9 and last_period > 0):
        return intervals, None
    for index, (phase_id, window) in enumerate(phases.items()):
        declared = source_phases[phase_id]
        if (declared['frame_range'][-1] == len(frames) - 1
                and abs(float(window[-1]) - source_end) <= 1e-9
                and abs(float(declared['time_s'][-1]) - source_end) <= 1e-9):
            intervals[index][-1] = float(clock[-1])
            return intervals, dict(phase_id=phase_id, final_source_frame=len(frames) - 1,
                source_end_s=source_end, last_source_frame_period_s=last_period,
                original_native_end_s=float(clock[-1]), existing_tail_s=tail)
    return intervals, None


class NativeOperationCycle:
    def __init__(self, source, operation, prepared, protocol, output, *, max_rounds=10, baseline=None,
                 resume=False, returned_evidence=None):
        from agent_retarget.rgbd.observation_tools import ObservationTools
        from agent_retarget.retarget.contracts import validate_protocol
        from .prelude_semantics import source_frames

        if 'physical_thresholds' not in protocol or 'maximum_joint_limit_violation' not in protocol['physical_thresholds']:
            raise ValueError('Use the published execution protocol config, which contains physical thresholds and clocks')
        validate_protocol(protocol)
        self.source, self.operation, self.protocol = source, operation, protocol
        self.root = Path(output).resolve()
        self.original = self.parent = Path(prepared).resolve()
        self.reviewed_delivery_selection = source.get('reviewed_delivery_selection')
        if self.reviewed_delivery_selection is not None:
            from .native_delivery_selection import read_binding, scope
            self.reviewed_delivery = read_binding(self.reviewed_delivery_selection,
                scope(operation, source['manifest'], self.original))
        verify_operation_scene(self.original)
        self.returned_inputs = {}
        inherited_assignments = {}
        if returned_evidence is None:
            returned_evidence = source.get('native_return_evidence')
        if returned_evidence is not None:
            from .case_workbench import NAME
            if (not isinstance(baseline,dict)
                    or returned_evidence['source_card_sha256'] != operation.binding['sha256']
                    or returned_evidence['model_sha256'] != digest(self.original/'model.mjb')
                    or returned_evidence['reference_sha256'] != digest(self.original/'reference.npz')
                    or returned_evidence['execution_sha256'] != digest(Path(baseline['execution'])/'execution.npz')):
                raise ValueError('Bind the upstream return to the current source card, prepared model, control reference and replay')
            for name,entry in returned_evidence['files'].items():
                handle='returned_'+name
                path = Path(entry['path'])
                if not NAME.fullmatch(handle) or not path.is_file() or digest(path)!=entry['sha256']:
                    raise ValueError(f'Upstream return {name} is missing or differs from its inspected artifact')
                self.returned_inputs[handle]=dict(path=path,sha256=entry['sha256'])
            if returned_evidence.get('phase_assignments'):
                from .native_instance_identity import phase_binding_path, tracking_binding
                track = tracking_binding(source.get('bundle'))
                for phase_id,entry in returned_evidence['phase_assignments'].items():
                    if phase_id not in operation.phases:
                        raise ValueError(f'Upstream source phase {phase_id} is absent from the bound task card')
                    path = Path(entry['path'])
                    expected = phase_binding_path(self.root/'instance_assignments',operation.binding['sha256'],
                                                  returned_evidence['model_sha256'],phase_id,track)
                    if path.name!=expected.name or not path.is_file() or digest(path)!=entry['sha256']:
                        raise ValueError(f'Reopen the identity assignment matched to the source, model, tracking and phase {phase_id}')
                    inherited_assignments[expected] = path
        self.prior_control_parent = None
        if isinstance(baseline, dict):
            from .native_dynamics import verify_replay_pair
            verify_replay_pair(baseline['prepared'], baseline['execution'],
                               reference_version=baseline.get('reference_version'))
            if baseline.get('start_as_control_parent'):
                prior_control = Path(baseline['prepared']).resolve()
                fixed = ('model.mjb', 'INITIALIZATION.npz', 'BINDINGS.json')
                if any(digest(prior_control/name) != digest(self.original/name) for name in fixed):
                    raise ValueError('Prior controls must use the signed model, reset and bindings.')
                # Reference-dependent protocol hashes differ after a control edit.
                def controls_config(folder):
                    config = json.loads((folder/'protocol.json').read_bytes())
                    config.pop('reference_sha256', None)
                    return config
                if controls_config(prior_control) != controls_config(self.original):
                    raise ValueError('Prior controls must use the original execution settings.')
                import numpy as np
                with np.load(prior_control/'reference.npz', allow_pickle=False) as prior, \
                     np.load(self.original/'reference.npz', allow_pickle=False) as original:
                    if not np.array_equal(prior['time_s'], original['time_s']):
                        raise ValueError('Prior controls must use the original kinematic clock.')
                self.prior_control_parent = self.parent = prior_control
        self.root.mkdir(exist_ok=resume)
        for destination,source_record in inherited_assignments.items():
            if not destination.exists():
                from agent_retarget.common import atomic_text
                destination.parent.mkdir(exist_ok=True)
                atomic_text(destination,source_record.read_text())
        self.pending = None
        self.trials = {}
        self.plans = {}
        self.received = {}
        self.selected = None
        self.first_action_success = None
        self.successful_baseline = None
        self.baseline = baseline
        self.resume = resume
        self.max_rounds = max_rounds
        self.source_phases = {p['id']: p for p in operation.overview()['phases']}
        self.raw = source_frames(Path(source['manifest']))
        from .session import continuous_refinement
        self.rgb = ObservationTools(source['manifest'], self.root/'original_rgb',
            prompt='Verify natural approach, hand-object roles, support, part orientation and intended effect against the source.',
            max_queries=max_rounds, max_frames=8*max_rounds, resume=resume,
            extend_for_new_queries=continuous_refinement('reference.native_operation'))
        self.read_nodes = set()
        self.read_summary = False
        from agent_retarget.retarget.stage_source import load as load_source
        def contact_source():
            bundle = Path(source['bundle']) if source.get('bundle') else None
            if bundle and (bundle.name in ('SOURCE.json','BUNDLE.json') or
                           any((bundle/n).is_file() for n in ('SOURCE.json','BUNDLE.json'))):
                return load_source(bundle)
            return None
        self.native_images = ContactObservations(self.state, self.root/'native_images',
            source_adapter=contact_source, phase_plan=self._contact_phase_plan,
            source_phase_intervals={name: row['time_s'] for name,row in self.source_phases.items()},
            probe_source=self._contact_probe_source, execution_source=self._contact_execution_source,
            source_evidence=self._contact_source_evidence)
        self.initial_alignment = episode_alignment(self.original)
        self.initial_operation = self.current()
        checkpoint=self.root/'CYCLE_STATE.json'
        if not resume or not checkpoint.exists() or 'compiled_object_context' in json.loads(checkpoint.read_bytes())['initial_operation']:
            self.initial_operation['compiled_object_context']=object_revision.node_context(self.original)
        self.state_inputs = self._state_inputs()
        if resume:
            self._restore_state()
            current_prepared = Path(self.state()['prepared']).resolve()
            if current_prepared != self.original:
                verify_operation_scene(current_prepared)
        else:
            self._save_state()

    def _contact_phase_plan(self, phase_id, state, hashes):
        pending = self.pending
        if not pending or pending['candidate'] != state:
            return None
        for name in ('model.mjb', 'reference.npz', 'BINDINGS.json'):
            bound = pending['trial_inputs'][name]
            if hashes.get(bound['path']) != bound['sha256']:
                raise ValueError('Contact observation inputs differ from the sealed preflight')
        bound = pending['intent']
        if digest(bound['path']) != bound['sha256']:
            raise ValueError('Contact observation phase intent has changed')
        plan = json.loads(Path(bound['path']).read_bytes())['plan']
        phase = next((p for p in plan['phases'] if p['phase_id'] == phase_id), None)
        if phase:
            return phase, [r for r in plan.get('contact_relations', []) if r['phase_id'] == phase_id]
        return None

    def _contact_probe_source(self, phase_id, _state, probe_id):
        from .operation_control_probe_view import contact_visual_state
        if not isinstance(probe_id, str) or len(probe_id) != 64 or any(c not in '0123456789abcdef' for c in probe_id):
            raise ValueError('Use the complete probe_id returned by real control.')
        candidates = [plan for plan in self.plans.values()
                      if (Path(plan['intent']['path']).parent/'control_windows'/probe_id/'completed.json').is_file()]
        if len(candidates) != 1:
            raise ValueError('Use a uniquely sealed real-control probe from this case.')
        preflight, = candidates
        self._check_trial_input_identity(preflight)
        return preflight['candidate'], contact_visual_state(preflight, phase_id, probe_id)

    def _contact_execution_source(self, source, *, expected_pose_sha256=None):
        from .native_dynamics import verify_replay_pair

        key, kind = source['preflight_id'], source['kind']
        plan = self.plans.get(key)
        if not plan:
            raise ValueError('Use the preflight_id returned by a draft diagnostic or independent replay in this case.')
        self._check_trial_input_identity(plan)
        state = plan['candidate']
        version = state['reference_version']
        if kind == 'independent_replay':
            trial = self.trials.get(key)
            if not trial or not trial['completed_replay'] or trial['reference_version'] != version:
                raise ValueError('Use a preflight_id with a completed independent replay, or select kind=draft.')
            execution = Path(trial['path'])/'execution'
            verify_replay_pair(state['prepared'], execution, reference_version=version)
            receipt = binding(execution/'EXECUTION.json')
            if receipt != trial['execution_receipt']:
                raise ValueError('The independent replay receipt changed.')
        elif kind == 'draft':
            execution = self.draft_diagnostic_folder(plan, retained=True)
            ink = execution/'DRAFT_INPUT.json'
            if expected_pose_sha256:
                execution = self._retained_contact_draft(plan, execution, expected_pose_sha256)
                ink = execution/'DRAFT_INPUT.json'
            if not ink.is_file():
                raise ValueError('Use the preflight_id of a stored full draft.')
            seal = json.loads(ink.read_bytes())
            receipt = binding(execution/'EXECUTION.json')
            if (seal['source_card'] != self.operation.binding
                    or seal['reference']['sha256'] != version or seal['report'] != receipt['sha256']):
                raise ValueError('The draft source, control version or execution receipt changed.')
        else:
            raise ValueError('Select kind=draft or kind=independent_replay.')
        report = json.loads(Path(receipt['path']).read_bytes())
        inputs = report['input_sha256']
        archive = binding(execution/'execution.npz')
        if (bool(report['independently_replayed']) != (kind == 'independent_replay')
                or inputs['model.mjb'] != plan['trial_inputs']['model.mjb']['sha256']
                or inputs['execution.npz'] != archive['sha256']):
            raise ValueError('The stored execution is from another candidate or model.')
        if expected_pose_sha256 and archive['sha256'] != expected_pose_sha256:
            raise ValueError('The stored execution differs from the one that rendered these images.')
        return state, dict(**archive, model_sha256=inputs['model.mjb'], samples=report['control_frames'],
                           basis='executed_draft_control' if kind == 'draft' else 'independent_native_replay',
                           clock='reference_source_time_s', receipt=receipt,
                           source_card_sha256=self.operation.binding['sha256'])

    def _retained_contact_draft(self, plan, current, expected_pose_sha256):
        # Received images identify their exact integration even after further runtime changes.
        home = self.root/'draft_diagnostics'
        for folder in dict.fromkeys((current, *sorted(home.glob('[0-9a-f]' * 64)))):
            try:
                seal = json.loads((folder/'DRAFT_INPUT.json').read_bytes())
                if (seal['reference'] != plan['trial_inputs']['reference.npz']
                        or seal['source_card'] != self.operation.binding):
                    continue
                report_path = folder/'EXECUTION.json'
                report = json.loads(report_path.read_bytes())
                inputs = report['input_sha256']
                if (not report['independently_replayed']
                        and inputs['execution.npz'] == expected_pose_sha256
                        and inputs['model.mjb'] == plan['trial_inputs']['model.mjb']['sha256']
                        and seal['report'] == digest(report_path)
                        and digest(folder/'execution.npz') == expected_pose_sha256):
                    return folder
            except (OSError, ValueError, KeyError):
                continue
        raise ValueError('No retained draft binds these received images. Request a view of the current execution.')

    def _state_inputs(self):
        return dict(first_reference=binding(self.original/'reference.npz'),
                    first_model=binding(self.original/'model.mjb'),
                    source_task_card=self.operation.binding,
                    protocol_sha256=identity(self.protocol), max_rounds=self.max_rounds,
                    baseline=self.baseline)

    def _save_state(self):
        received = self.root/'RECEIVED.json'
        dump(self.root/'CYCLE_STATE.json', dict(
            inputs=self.state_inputs, initial_operation=self.initial_operation,
            parent=binding(self.parent/'reference.npz'),
            pending=self.pending['id'] if self.pending else None,
            selected=self.selected['preflight_id'] if self.selected else None,
            first_action_success=self.first_action_success['preflight_id'] if self.first_action_success else None,
            successful_baseline=self.successful_baseline['preflight_id'] if self.successful_baseline else None,
            objective_mode=self.objective_mode(),
            read_nodes=sorted(self.read_nodes), read_summary=self.read_summary,
            preflights={sid:binding(self.root/'preflight'/sid/'PREFLIGHT.json') for sid in self.plans},
            trials={sid:binding(self.root/'replays'/sid/'OPERATION_ROUND.json') for sid in self.trials},
            received=binding(received) if received.is_file() else None))

    def _restore_state(self):
        def read(bound, expected):
            if bound!=binding(expected):
                raise ValueError('Retained native operation receipt changed')
            return json.loads(expected.read_text())

        checkpoint = self.root/'CYCLE_STATE.json'
        if not checkpoint.is_file():
            raise ValueError('Native continuation requires its original host cycle checkpoint')
        state = json.loads(checkpoint.read_text())
        if state['inputs']!=self.state_inputs:
            raise ValueError('Native continuation inputs differ from its original stage')
        initial_operation = state['initial_operation'].copy()
        # Trials created before staged conflicts were reported began with an empty preflight.
        if 'staged_conflicts' not in initial_operation and initial_operation.get('staged_preflight') is None:
            initial_operation['staged_conflicts'] = []
        if 'compiled_start' not in initial_operation:
            initial_operation['compiled_start'] = self.initial_alignment
        for field in ('objective_mode','first_action_success','successful_baseline','focus_options'):
            if field not in initial_operation: initial_operation[field]=self.initial_operation[field]
        # The original launch packet is part of the immutable prompt. A clarified
        # body-scope caption may change; every numerical property and the model
        # identity must still match before adopting the original caption.
        saved_context=initial_operation.get('compiled_object_context')
        current_context=self.initial_operation.get('compiled_object_context')
        if saved_context and current_context:
            restored_objects=dict(current_context['objects'])
            for oid,item in current_context['objects'].items():
                old=saved_context['objects'].get(oid,{})
                if {k:v for k,v in item.items() if k!='source'}=={k:v for k,v in old.items() if k!='source'} and 'source' in old:
                    restored_objects[oid]=dict(item,source=old['source'])
            self.initial_operation['compiled_object_context']=dict(current_context,objects=restored_objects)
        old_nav = initial_operation.get('task_navigation', {})
        new_nav = self.initial_operation.get('task_navigation', {})
        if ('unplanned_source_phases' not in old_nav and old_nav.get('first_replay_missing_phase_coverage') ==
                new_nav.get('unplanned_source_phases')):
            for key in ('unplanned_source_phases', 'first_replay_missing_phase_coverage', 'scope'):
                old_nav[key] = new_nav[key]
        if initial_operation != self.initial_operation:
            raise ValueError('Retained initial native state changed')
        for table, name, leaf in ((self.plans, 'preflights', 'PREFLIGHT.json'),
                                  (self.trials, 'trials', 'OPERATION_ROUND.json')):
            folder = 'preflight' if name=='preflights' else 'replays'
            for sid, bound in state[name].items():
                if len(sid)!=64 or any(ch not in '0123456789abcdef' for ch in sid):
                    raise ValueError('Retained native operation ID is invalid')
                table[sid]=read(bound,self.root/folder/sid/leaf)
        for trial in self.trials.values():
            for name in ('result','trial_input'):
                receipt=trial[name]
                if digest(receipt['path'])!=receipt['sha256']:
                    raise ValueError('Retained native trial no longer matches its recorded inputs and result')
            self._restore_source_reassessment(trial)
            self._restore_owner_source(trial)
            self._restore_objective_decision(trial)
        parents={self.original, *((self.root/'replays'/sid/'prepared').resolve() for sid in self.trials)}
        parents.update(Path(record['candidate']['prepared']).resolve() for record in self.plans.values())
        if self.prior_control_parent is not None:
            parents.add(self.prior_control_parent)
        parent=Path(state['parent']['path']).resolve()
        if parent.parent not in parents or state['parent']!=binding(parent):
            raise ValueError('Retained native parent no longer matches its checkpoint')
        self.parent=parent.parent
        self.pending=self.plans[state['pending']] if state['pending'] else None
        accepted = [row for row in self.trials.values() if row['ready']]
        if len(accepted) > 1:
            raise ValueError('The retained cycle has more than one selected replay')
        self.selected = accepted[0] if accepted else None
        if state.get('selected') and self.selected is None:
            choice = self.trials[state['selected']]
            if not self._owner_publishable(choice):
                raise ValueError('Retained owner selection is no longer publishable')
            choice['ready'] = True
            choice.pop('parent_retained', None)
            self.selected = choice
        qualified = [row for row in self.trials.values() if action_policy.action_success(row)]
        first_id = state.get('first_action_success')
        self.first_action_success = self.trials[first_id] if first_id else (qualified[0] if qualified else None)
        if self.first_action_success is not None and not action_policy.action_success(self.first_action_success):
            raise ValueError('Retained first independent action success changed')
        self.successful_baseline=self.trials.get(state.get('successful_baseline')) if state.get('successful_baseline') else self.first_action_success
        if self.successful_baseline and not action_policy.action_success(self.successful_baseline):
            raise ValueError('Retained successful optimization baseline lost physical or semantic acceptance')
        if state.get('objective_mode') and state['objective_mode']!=self.objective_mode():
            raise ValueError('Retained objective mode differs from independent acceptance history')
        if state['selected'] and (self.selected is None or self.selected['preflight_id'] != state['selected']):
            raise ValueError('The selected replay does not match the cycle checkpoint')
        if self.selected and (not self.selected['ready']
                              or digest(self.selected['result']['path'])!=self.selected['result']['sha256']):
            raise ValueError('Retained selected replay no longer matches its acceptance evidence')
        self.received=read(state['received'],self.root/'RECEIVED.json') if state['received'] else {}
        self.read_nodes=set(state['read_nodes'])
        if not self.read_nodes<=self.source_phases.keys():
            raise ValueError('Retained source nodes do not belong to the native operation')
        self.read_summary=state['read_summary']

    def state(self):
        candidate = Path(self.pending['candidate']['prepared']) if self.pending else self.parent
        return dict(prepared=str(candidate), reference_version=digest(candidate/'reference.npz'))

    def _paired_execution(self, reference_version):
        from .native_dynamics import verify_replay_pair

        for trial in reversed(self.trials.values()):
            if trial['reference_version'] == reference_version and trial['completed_replay']:
                root = Path(trial['path'])
                verify_replay_pair(root/'prepared', root/'execution', reference_version=reference_version)
                return root/'execution', trial
        if isinstance(self.baseline, dict):
            prepared = Path(self.baseline['prepared'])
            version = self.baseline.get('reference_version') or digest(prepared/'reference.npz')
            if version == reference_version:
                execution = Path(self.baseline['execution'])
                verify_replay_pair(prepared, execution, reference_version=reference_version)
                return execution, None
        return None, None

    def record_received(self, seen, receipt_path):
        receipt = json.loads(receipt_path.read_text())
        if receipt.get('successful_model_response') is not True:
            raise ValueError('Only a completed broker request can attest received pixels')
        official = {row['image_handle']: row for row in self.records()}
        attachments = {handle for handle in receipt['image_handles']}
        for row in seen:
            handle = row['image_handle']
            if handle in attachments and official.get(handle, {}).get('image_sha256') == row['image_sha256']:
                self.received.setdefault(handle, dict(record=official[handle], request=binding(receipt_path)))
        self.native_images.received(seen)
        dump(self.root/'RECEIVED.json', self.received)
        self._save_state()

    def records(self):
        staged = set()
        if self.pending:
            intent = json.loads(Path(self.pending['intent']['path']).read_text())
            staged = {row['record']['image_handle'] for images in intent['source_rgb'].values() for row in images}
        raw = [row for row in self.rgb.image_records()
               if row['image_handle'] not in self.received or row['image_handle'] in staged]
        aligned=[row['record'] for handle,row in self.source_camera_records().items() if handle not in self.received]
        return raw + self.native_images.records() + aligned

    def _contact_source_evidence(self, phase_id, comparison):
        relation = comparison['relation']
        _claim(relation, 'the original hand-object action and what the current views establish')
        handles = list(dict.fromkeys(comparison['handles']))
        if not handles:
            examples = self.received_source_examples(phase_id)
            raise ValueError(f'Cite original evidence already delivered for {phase_id}: {examples}. '
                             'If the needed frame is absent, request it with inspect_source_operation_frames.')
        phase = self.source_phases[phase_id]
        catalogue = self.source_camera_records()
        raw_by_frame = {row['frame_index']:row['image_handle'] for row in self.rgb.image_records()
                        if row['image_handle'] in self.received}
        evidence = []
        for handle in handles:
            paired = catalogue.get(handle)
            if paired is None:
                if handle in self.native_images.images:
                    native = self.native_images.images[handle]
                    registered = native.get('source_camera_pair') or {}
                    frame = registered.get('frame')
                    if frame is None:
                        lo, hi = phase['frame_range']
                        frame = min(range(lo, hi+1), key=lambda index: abs(
                            self.raw[index]['time_s'] - native['source_time_s']))
                        if abs(self.raw[frame]['time_s'] - native['source_time_s']) > 1e-7:
                            self.rgb.inspect_frames([frame], 'Open the nearest original RGB to this simulation view.')
                            raise ValueError(f'Original frame {frame} queued. Compare its clock before citing it.')
                    if frame not in raw_by_frame:
                        self.rgb.inspect_frames([frame], 'Open the source RGB for this registered simulation view.')
                        raise ValueError(f'Original frame {frame} queued. Assess the delivered source image when it arrives.')
                    original = self._received(raw_by_frame[frame], phase)
                    evidence.append(dict(original, submitted_image_handle=handle))
                else:
                    evidence.append(self._received(handle, phase))
                continue
            record = paired['record']
            frame = record['original_frame']
            if (not phase['frame_range'][0] <= frame <= phase['frame_range'][1]
                    or not (record.get('source_image_sha256') or record.get('original_rgb_sha256'))
                    or abs(self.raw[frame]['time_s'] - record['source_time_s']) > 1e-7):
                raise ValueError(f'{handle}: source frame and clock do not match {phase_id}.')
            if frame in raw_by_frame:
                # This field cites source RGB only. Resolve to an actual received original,
                # without granting any evidence status to the paired simulation panel.
                original = self._received(raw_by_frame[frame], phase)
                evidence.append(dict(original, submitted_image_handle=handle))
                continue
            received = self.received.get(handle)
            if (received is None or received['record'] != record
                    or digest(received['request']['path']) != received['request']['sha256']
                    or digest(paired['path']) != record['image_sha256']):
                raise ValueError(f'Frame {frame} has no received original or paired source panel for {phase_id}. '
                                 f'Call request_stage_images(handles={[handle]}) to recall these existing '
                                 f'pixels, or inspect_source_operation_frames with indices={[frame]}.')
            evidence.append(dict(received, source_panel_only=True, original_rgb=binding(self.raw[frame]['path'])))
        return dict(relation=relation, original_rgb=evidence, source_task_card=self.operation.binding)

    def source_camera_records(self):
        index=self.root/'source_camera'/'IMAGES.json'
        return json.loads(index.read_text()) if index.is_file() else {}

    def _reuse_registered_camera_images(self,catalogue=None):
        from .image_delivery import registered_observation_key,verify_received_images
        catalogue=self.source_camera_records() if catalogue is None else catalogue
        known={}
        for h,proof in self.received.items():
            row=proof['record'];key=registered_observation_key(row)
            if key is not None and 'observed_equivalent' not in proof:
                known.setdefault(key,(h,proof))
        validated={}
        added=[]
        for h,item in catalogue.items():
            row=item['record']
            if h in self.received or (key:=registered_observation_key(row)) is None or key not in known:
                continue
            old,proof=known[key];request=proof['request']
            if request['path'] not in validated:
                if digest(request['path'])!=request['sha256']:raise ValueError('Observed image receipt changed.')
                validated[request['path']]={r['image_handle']:r for r in verify_received_images(Path(request['path']))}
            if validated[request['path']].get(old)!=proof['record']:
                raise ValueError('Original observed image identity changed.')
            if digest(item['path'])!=row['image_sha256']:raise ValueError('Registered current image bytes changed.')
            self.received[h]=dict(record=row,request=request,observed_equivalent=dict(handle=old,record=proof['record']))
            added.append(h)
        if added:
            dump(self.root/'RECEIVED.json',self.received)
            self._save_state()
        return added

    def _owner_camera_proof(self,handle,catalogue):
        from .image_delivery import registered_observation_key,verify_received_images
        proof=self.received.get(handle)
        if proof is None or digest(proof['request']['path'])!=proof['request']['sha256']:
            return None
        row=proof['record']
        if equiv:=proof.get('observed_equivalent'):
            original=equiv['record']
            if (handle not in catalogue or catalogue[handle]['record']!=row
                    or registered_observation_key(original)!=registered_observation_key(row)
                    or registered_observation_key(row) is None):
                raise ValueError('Current observation is not the equivalent registered actual view.')
            seen={r['image_handle']:r for r in verify_received_images(Path(proof['request']['path']))}
            if seen.get(equiv['handle'])!=original:
                raise ValueError('Equivalent image was not delivered in the original successful request.')
        return proof

    def _owner_available_frames(self,refs,catalogue,phase_id):
        lo,hi=self.source_phases[phase_id]['frame_range']
        available={}
        for handle,proof in self.received.items():
            row=proof['record'];frame=row.get('original_frame',row.get('frame_index'))
            if type(frame) is not int or not lo<=frame<=hi:continue
            if handle in catalogue:
                if (row.get('kind')!='registered_source_camera_actual' or row.get('actual_archive_sha256')!=refs['execution.npz']
                        or row.get('actual_model_sha256')!=refs['model.mjb']):continue
                rank=0
            elif 'frame_index' in row:rank=1
            else:continue
            if frame not in available or rank<available[frame][0]:available[frame]=(rank,handle)
        return {f:h for f,(_,h) in available.items()}

    def inspect_source_camera(self, phase_id, frame_indices=None, window=None, detail_box=None, preflight_id=None):
        from agent_retarget.retarget.source_camera_comparison import render_batch
        limits = self.source_phases[phase_id]['frame_range'] if phase_id is not None else (0, len(self.raw)-1)
        if frame_indices is None:
            lo, hi = limits if window is None else window
            if type(lo) != int or type(hi) != int or not limits[0] <= lo <= hi <= limits[1]:
                raise ValueError(f'Choose an ordered source-frame window within {phase_id}: {limits}')
            clock = np.array([self.raw[i]['time_s'] for i in range(lo, hi + 1)])
            # Include entry, interior and exit on the original (possibly irregular) clock.
            targets = np.linspace(clock[0], clock[-1], min(5, len(clock)))
            frame_indices = []
            for j, target in enumerate(targets):
                start = frame_indices[-1] - lo + 1 if frame_indices else 0
                stop = len(clock) - (len(targets) - j - 1)
                distance = abs(clock[start:stop] - target)
                # At a true half-frame use the later frame, independent of float roundoff.
                nearest = np.flatnonzero(np.isclose(distance, distance.min(), atol=1e-12, rtol=0))[-1]
                frame_indices.append(lo + start + int(nearest))
        elif window is not None:
            raise ValueError('Choose explicit frames or a source-frame window')
        if not frame_indices or any(type(i) != int or i<limits[0] or i>limits[1] for i in frame_indices):
            raise ValueError(f'Choose original frames within {phase_id}: {limits}')
        if detail_box is not None:
            if (len(detail_box) != 4 or any(not _number(x) or not 0 <= x <= 1 for x in detail_box)
                    or detail_box[0] >= detail_box[2] or detail_box[1] >= detail_box[3]):
                raise ValueError('Use a normalized rectified RGB crop [left, top, right, bottom]')
            detail_box = [float(x) for x in detail_box]
        if preflight_id is None and self.pending and (self.draft_diagnostic_folder(self.pending, retained=True)/'DRAFT_INPUT.json').is_file():
            preflight_id = self.pending['id']
        trial = self.trials.get(preflight_id)
        staged = self.plans.get(preflight_id) if not trial or not trial['completed_replay'] else None
        draft = None
        if staged is not None:
            execution = None
            scope = 'staged_preflight_fk'
            candidate = Path(staged['candidate']['prepared'])
            current_version = staged['candidate']['reference_version']
            self._check_trial_input_identity(staged)
            draft_folder = self.draft_diagnostic_folder(staged, retained=True)
            if (draft_folder/'DRAFT_INPUT.json').is_file():
                seal = json.loads((draft_folder/'DRAFT_INPUT.json').read_bytes())
                report_path = draft_folder/'EXECUTION.json'
                if (seal['report'] != digest(report_path) or seal['reference']['sha256'] != current_version
                        or seal['source_card'] != self.operation.binding):
                    raise ValueError('Draft camera input differs from the retained control.')
                report = json.loads(report_path.read_bytes())
                if report['control_frames']:
                    draft = draft_folder/'execution.npz'
                    if digest(draft) != report['input_sha256']['execution.npz']:
                        raise ValueError('Draft camera states changed after the numerical measurement.')
                    scope = 'single_pass_control_diagnostic'
        elif preflight_id is None:
            current_version = self.state()['reference_version']
            execution, _ = self._paired_execution(current_version)
            scope = 'current_reference'
            if execution is None and self.pending:
                current_version = digest(self.parent/'reference.npz')
                execution, _ = self._paired_execution(current_version)
                scope = 'selected_parent'
        else:
            from .native_dynamics import verify_replay_pair
            trial = self.trials.get(preflight_id)
            if trial is None:
                raise ValueError('Unknown preflight ID. Read current_operation_trial or use a retained trial ID.')
            trial_root = Path(trial['path'])
            execution = trial_root/'execution'
            current_version = verify_replay_pair(trial_root/'prepared', execution,
                                                 reference_version=trial['reference_version'])
            scope = 'identified_trial'
        if execution is None and staged is None:
            raise ValueError('This reference and its selected parent have no paired independent replay. '
                             'Use native preflight and original RGB, or select a replayed parent.')
        if staged is not None:
            archive_path = draft if draft is not None else candidate/'reference.npz'
            model_path = candidate/'model.mjb'
        else:
            candidate = execution.parent
            archive_path = execution/'execution.npz'
            model_path = execution/'model.mjb'
        signature = digest(archive_path)
        model_signature = digest(model_path)
        identifier=signature[:16]+'_'+model_signature[:16]
        if draft is not None:
            identifier = 'draft_'+identifier
        folder=self.root/'source_camera'/identifier
        if detail_box is not None:
            crop_id = identity(detail_box)[:16]
            folder = folder/'details'/crop_id
            identifier += ':crop:' + crop_id
        manifest=Path(self.source['manifest'])
        catalogue=self.source_camera_records()
        def key(i):
            return f'source_camera:{identifier}:{i}'
        indices=list(dict.fromkeys(frame_indices))
        missing=[i for i in indices if key(i) not in catalogue]
        for i in indices:
            if key(i) in catalogue:
                saved = catalogue[key(i)]
                if digest(saved['path']) != saved['record']['image_sha256']:
                    raise ValueError(f'Registered comparison bytes changed for F{i}. Restore the sealed image.')
        adapter = self.native_images.source_adapter()
        calibrated = self.native_images.has_source_camera(adapter)
        if missing and calibrated and (staged is not None or str(adapter.dataset).casefold() == 'oakink2'):
            from .operation_camera_panels import render
            with np.load(archive_path, allow_pickle=False) as data:
                fk = staged is not None and draft is None
                key_time = 'time_s' if fk else 'reference_source_time_s'
                rendered = render(adapter, model_path, data[key_time], data['qpos'], folder, missing,
                                  fk=fk, crop=detail_box, draft=draft is not None)
        elif staged is not None:
            rendered = {}
        else:
            rendered = render_batch(manifest, candidate, folder, missing,
                                    **({'detail_box':detail_box} if detail_box is not None else {}))
        if set(rendered)!=set(missing):
            return dict(available=False,reason='This source has no supported registered moving-camera rectification. Projected pose agreement is unresolved. Inspect camera registration and use native views for supplemental observations.')
        times=json.loads(manifest.read_text())['frames']
        for i,item in rendered.items():
            path=item.pop('path')
            catalogue[key(i)]=dict(path=path,record=dict(image_handle=key(i),kind=('registered_source_camera_draft' if draft is not None else
                    'registered_source_camera_preflight' if staged is not None else 'registered_source_camera_actual'),
                original_frame=i, source_time_s=times[i]['source_time_s'], image_sha256=digest(path),
                **({'reference_version':current_version,'draft_archive_sha256':signature,'draft_model_sha256':model_signature}
                   if draft is not None else {'preflight_reference_sha256':signature,'reference_version':current_version,'preflight_model_sha256':model_signature}
                   if staged is not None else {'actual_model_sha256':model_signature, 'actual_archive_sha256':signature}),
                **item))
        dump(self.root/'source_camera'/'IMAGES.json',catalogue)
        self._reuse_registered_camera_images(catalogue)
        examples = {row['frame']: row['image_handle'] for row in
                    (self.received_source_examples(phase_id, limit=None) if phase_id is not None else ())}
        result = dict(available=True,phase_id=phase_id,
            views=[dict(catalogue[key(i)]['record'], source_rgb_handle=examples.get(i),
                        comparison_received=key(i) in self.received,
                        standalone_source_rgb_received=i in examples) for i in indices],
            replay_reference_version=current_version, replay_scope=scope)
        if preflight_id is not None:
            result['preflight_id'] = preflight_id
        if trial is not None and trial['completed_replay']:
            result['source_review'] = dict(
                citations_tool='read_operation_trial_review',
                citations_arguments=dict(preflight_id=preflight_id, phase_id=phase_id, evidence=True),
                decision_tool='record_operation_source_assessment',
                use='Cite the received comparison handle in the phase. This panel already contains the source RGB and replay. '
                    'Use request_stage_images for an existing handle that is still pending.')
        if scope in ('current_reference', 'selected_parent') and detail_box is None and (folder/'REGISTERED_PROJECTIONS.json').is_file():
            result['workbench_projection_input'] = ('registered_source_projections.json' if scope == 'current_reference'
                                                    else 'parent_registered_source_projections.json')
            from agent_retarget.retarget.source_hand_observations import bind_registered_hand_observations
            try:
                witness = bind_registered_hand_observations(candidate, manifest, folder/'REGISTERED_PROJECTIONS.json', indices)
            except (OSError, KeyError, ValueError, TypeError, IndexError) as error:
                result['source_hand_witness'] = dict(available=False, reason=str(error))
            else:
                if witness is not None:
                    prefix = '' if scope == 'current_reference' else 'parent_'
                    result['source_hand_witness'] = dict(available=True, input=prefix+'registered_hand_observations.json',
                        original_frames=indices, kind='estimated visible-image hand keypoints; verify against RGB')
        return result

    def paths(self, handles):
        aligned=self.source_camera_records()
        return [Path(aligned[handle]['path']) if handle in aligned else self.native_images.path(handle) if handle.startswith('operation_contact:')
                else self.rgb.broker_images([handle])[0] for handle in handles]

    def received_source_examples(self, phase_id, *, limit=5):
        """A compact index of this role's original RGB receipts; use revalidates each handle."""
        lo,hi = self.source_phases[phase_id]['frame_range']
        frames = {}
        for handle, proof in self.received.items():
            row = proof['record']
            frame = row.get('frame_index')
            if type(frame) is int and lo <= frame <= hi and row.get('kind') not in (
                    'native_contact_observation','registered_source_camera_actual'):
                frames[frame] = handle
        ordered = sorted(frames)
        if limit is not None and len(ordered) > limit:
            ordered = [ordered[i] for i in np.linspace(0,len(ordered)-1,limit,dtype=int)]
        return [dict(frame=i, image_handle=frames[i]) for i in ordered]

    def _received(self, handle, phase, *, native=False, expected_state=None):
        submitted_handle = handle
        if native and handle.startswith('operation_contact:') and (expected_state is None or expected_state == self.state()):
            handle = self.native_images.current_equivalent_handle(handle, event_id=phase['id']) or handle
        proof = self.received.get(handle)
        if proof is None and native and (matched := self.native_images.equivalent_previous(handle)):
            previous_handle, row = matched
            original = self.received.get(previous_handle)
            if original is not None and original['record']['image_sha256'] == row['image_sha256']:
                proof = dict(original, record=dict(original['record'], image_handle=handle,
                    reference_version=row['reference_version']), retained_original_handle=previous_handle,
                    equivalent_render_inputs_sha256=row['render_equivalence_sha256'])
        if proof is None or digest(proof['request']['path']) != proof['request']['sha256']:
            raise ValueError(f'Image {handle} was not actually received in this role or its receipt is invalid. Check stage_image_catalogue, '
                             'then request the existing image or take a replacement for this phase.')
        record = proof['record']
        if digest(self.paths([handle])[0]) != record['image_sha256']:
            raise ValueError('Received image bytes no longer match')
        if not phase['time_s'][0] <= record['source_time_s'] <= phase['time_s'][1]:
            raise ValueError('Evidence must lie inside the named original phase')
        if native:
            state = expected_state or self.state()
            current = state['reference_version']
            if record.get('kind') == 'registered_source_camera_draft':
                registered = self.source_camera_records().get(handle, {}).get('record')
                frame = record['original_frame']
                if (registered != record or record.get('reference_version') != current
                        or record.get('draft_model_sha256') != digest(Path(state['prepared'])/'model.mjb')
                        or record.get('state_basis') != 'single_pass_control_diagnostic'
                        or not phase['frame_range'][0] <= frame <= phase['frame_range'][1]):
                    raise ValueError('Draft camera evidence does not match this control and phase.')
                return proof
            if record.get('kind') == 'registered_source_camera_preflight':
                frame = record['original_frame']
                verified = self.source_camera_records().get(handle, {}).get('record')
                if (record != verified or record.get('state_basis') != 'prepared_reference_FK'
                        or record.get('preflight_reference_sha256') != current
                        or record.get('preflight_model_sha256') != digest(Path(state['prepared'])/'model.mjb')
                        or not phase['frame_range'][0] <= frame <= phase['frame_range'][1]
                        or abs(self.raw[frame]['time_s'] - record['source_time_s']) > 1e-7):
                    raise ValueError(f'{handle}: staged source-camera proof does not match the current model, control or phase.')
                return proof
            if (record.get('kind') != 'native_contact_observation'
                    or record['reference_version'] != current
                    or record['event_id'] != phase['id']):
                old = record.get('reference_version', 'source')
                raise ValueError(f'Image {handle} is from version {old[:12]} or another phase. '
                    f'Use request_operation_contact_images for phase {phase["id"]} at staged version {current[:12]}. '
                    'Previously received original RGB for the same phase can be reused.')
            if submitted_handle != handle:
                return dict(proof, submitted_image_handle=submitted_handle)
            return proof
        if 'frame_index' not in record or record.get('kind') == 'native_contact_observation':
            frame = record.get('original_frame')
            exact = [row['image_handle'] for row in self.rgb.image_records()
                     if row['frame_index'] == frame and row['image_handle'] in self.received]
            hint = (f'Reuse received original handle {exact[-1]} for frame {frame}.'
                    if exact else
                    f'Call inspect_source_operation_frames for phase {phase["id"]}'
                    + (f' with indices=[{frame}]' if isinstance(frame, int) else
                       f' at the planned time {record["source_time_s"]:.4f}s')
                    + ' and supply the received observation.frames[].image_handle.')
            raise ValueError(f'{handle} is a {record.get("kind", "derived")} view. '
                             f'The rgb_handles field requires source RGB. {hint}')
        raw = self.raw[record['frame_index']]['path']
        return dict(proof, original_rgb=binding(raw))

    def extend_preflight(self, preflight_id, additional_phases, additional_relations=None):
        """Expand witnessed coverage while retaining the staged controls and original phase evidence."""
        additional_relations = additional_relations or []
        extension_id = identity([preflight_id, additional_phases, additional_relations])
        record = self.pending
        if record and record.get('coverage_extension') == extension_id:
            return self._preflight_feedback(record)
        if not record or record['id'] != preflight_id:
            raise ValueError('Extend the currently staged preflight ID returned by current_operation_trial.')
        sealed = self._check_trial_inputs(record, check_measurement_pages=False)
        if sealed['source_card'] != self.operation.binding or record['parent'] != dict(
                prepared=str(self.parent), reference_version=digest(self.parent/'reference.npz')):
            raise ValueError('The preflight belongs to a different task card or control parent.')
        if any(digest(self.parent/name) != pin['sha256'] for name,pin in record['trial_inputs'].items()
               if name not in ('reference.npz','protocol.json')):
            raise ValueError('The model, initialization or scene dependencies of the retained controls changed.')
        original_protocol = json.loads((self.parent/'protocol.json').read_bytes())
        candidate_protocol = json.loads(Path(record['trial_inputs']['protocol.json']['path']).read_bytes())
        if Path(record['candidate']['prepared']) != self.parent:
            original_protocol['reference_sha256'] = record['candidate']['reference_version']
        if original_protocol != candidate_protocol:
            raise ValueError('The retained candidate protocol differs from the current parent settings.')
        old = sealed['plan']
        original_ids = [row['phase_id'] for row in old['phases']]
        new_ids = [row['phase_id'] for row in additional_phases]
        if not new_ids or len(set(new_ids)) != len(new_ids) or set(new_ids).intersection(original_ids):
            raise ValueError(f'Add distinct source phases. Already retained: {original_ids}')
        if any(row['phase_id'] not in new_ids for row in additional_relations):
            raise ValueError('Add contact relations only for newly covered source phases.')
        combined = {row['phase_id']:row for row in old['phases'] + additional_phases}
        unknown = set(combined) - self.source_phases.keys()
        if unknown:
            raise ValueError(f'Unknown source phases {sorted(unknown)}. Read the original operation nodes.')
        plan = dict(old, phases=[combined[key] for key in self.source_phases if key in combined],
                    contact_relations=old.get('contact_relations', []) + additional_relations)
        if 'case_edit_artifact' in old:
            plan.pop('edits', None)
            plan['case_edit_artifact'] = {k:old['case_edit_artifact'][k] for k in ('job','path','sha256')}
        return self._prepare(plan, retained=record, original_intent=sealed, extension_id=extension_id)

    @timed("dynamics.stage_control_probe")
    def stage_control_probe(self, preflight_id, phase_id, probe_id):
        """Materialize verified controls once on the exact candidate that was probed."""
        from .operation_control_probe_view import sealed_probe

        record = self.plans.get(preflight_id)
        # Printed trial/candidate IDs can outlive the parent they were copied from.
        # Only recover a missing ID when an exact sealed probe has one owner here.
        if record is None and isinstance(probe_id,str) and re.fullmatch(r'[a-f0-9]{64}',probe_id):
            owners = [row for row in self.plans.values()
                      if (Path(row['intent']['path']).parent/'control_windows'/probe_id/'completed.json').is_file()]
            if len(owners) == 1:
                record = owners[0]
                preflight_id = record['id']
        adoption_id = identity(['measured_control_stage', preflight_id, phase_id, probe_id])
        if self.pending and self.pending.get('coverage_extension') == adoption_id:
            return self._preflight_feedback(self.pending)
        if record is None:
            raise ValueError('Choose the retained parent on which this probe was measured.')
        intent = self._check_trial_inputs(record, check_measurement_pages=False)
        data, seal = sealed_probe(record, phase_id, probe_id)
        if not data['control_edits'] or not data['changed_channels']:
            raise ValueError('The probe did not change a control.')
        if data.get('visual_state', {}).get('model_sha256') != record['trial_inputs']['model.mjb']['sha256']:
            raise ValueError('The probe must bind the exact compiled scene.')
        checks = data['local_response_checks']
        if not checks or any(not row['supported'] for row in checks) or self.pending is not record:
            from .native_exploration import stage
            observed = list(data['phase_observations'])
            staged = stage(self, preflight_id, phase_ids=observed, edits=data['control_edits'])
            self.pending = staged
            self._save_state()
            return dict(self._preflight_feedback(staged), observed_probe=seal, local_response_checks=checks,
                        task_accepted=False)
        specs = {spec['phase_id']: spec for spec in intent['plan']['phases']}
        spec = specs[phase_id]
        expected = (spec.get('object_response_decision') or {}).get('local_checks', [])
        targets = {spec['object_id'], object_revision.analysis_object(spec)}
        if data['target'] not in targets or not expected or any(
                row['check'] not in expected for row in checks):
            raise ValueError('Use the current preflight object target and exact source checks.')
        begin = min(row['sample_window_s'][0] for row in data['changed_channels'])
        end = max(row['sample_window_s'][1] for row in data['changed_channels'])
        if end > data['observations'][-1]['time_s'] + 1e-9:
            raise ValueError('Observe the complete edited interval including the blend-out before staging.')
        intervals = {pid: list(self.source_phases[pid]['time_s']) for pid in specs}
        affected = [pid for pid, interval in intervals.items() if any(
            object_revision.affects_motion(edit, interval) for edit in data['control_edits'])]
        if not affected or phase_id not in affected:
            raise ValueError('The probe must change controls on the requested source phase.')
        for pid in affected:
            node = intent['nodes'][pid]
            goals = {check['id'] for check in node['phase'].get('acceptance_checks', [])
                     if check['domain'] == 'object_goal' and check['expected'].get('authority') != 'unknown'}
            witnessed = [row['check'] for row in checks if row['check']['phase_id'] == pid
                         and row['check']['measure'] in ('point_projection_m','radial_distance_m',
                                                        'axis_alignment_cos','joint_position')]
            if not witnessed or (goals and not goals.intersection(ch.get('source_check_id') for ch in witnessed)):
                raise ValueError(f'{pid}: measure the planned source object effect before staging this change.')
        observed_phases = {pid: intervals[pid] for pid in data['phase_observations'] if pid in intervals}
        spans = list(observed_phases.values())
        if next(reversed(self.source_phases)) in observed_phases and any(
                edit['delta_waypoints'][-1][0] > max(row[1] for row in spans) for edit in data['control_edits']):
            with np.load(Path(record['candidate']['prepared'])/'reference.npz', allow_pickle=False) as raw:
                spans, _ = reviewed_native_control_intervals(observed_phases, self.source_phases, self.raw, raw['time_s'])
        adopted = dict(probe_id=probe_id, preflight_id=preflight_id, phase_id=phase_id, probe=seal,
                       target=data['target'], conditions=record['trial_inputs'],
                       edits=data['control_edits'], edit_intervals=spans, affected_phases=affected,
                       first_changed_sample_s=begin, window_s=data['window_s'],
                       state_sha256=data['end_state_sha256'], local_checks=checks)
        plan = intent['plan']
        if plan.get('case_edit_artifact'):
            plan = dict(plan)
            plan.pop('edits', None)
            plan['case_edit_artifact'] = {k: plan['case_edit_artifact'][k] for k in ('job', 'path', 'sha256')}
        return self._prepare(plan, retained=record, original_intent=intent,
                             extension_id=adoption_id, adopted=adopted)

    def draft_diagnostic_folder(self, record, *, retained=False):
        files = {name: seal['sha256'] for name, seal in record['trial_inputs'].items()}
        material = ['draft-response-v2', files, self.protocol, self.operation.binding]
        home = self.root/'draft_diagnostics'
        current = home / identity([*material, self._measurement_runtime()])
        if retained and not (current/'DRAFT_INPUT.json').is_file():
            policy = self.root/'session/SESSION_POLICY.json'
            if policy.is_file():
                import mujoco
                package = json.loads(policy.read_bytes())['package_source_sha256']
                epoch = self.root/'session/RUNTIME_EPOCH.json'
                packages = [package]
                # A retained receipt is data. Bind the exact original measurement's inputs.
                sealed_runtime = record.get('measurement_runtime')
                if isinstance(sealed_runtime, str) and len(sealed_runtime) == 64:
                    measured = home / identity([*material, sealed_runtime])
                    if (measured/'DRAFT_INPUT.json').is_file():
                        return measured
                if epoch.is_file():
                    packages.append(json.loads(epoch.read_bytes()).get('previous_package_source_sha256'))
                for old_epoch in (self.root/'session').glob('RUNTIME_EPOCH_*.json'):
                    packages.append(json.loads(old_epoch.read_bytes()).get('previous_package_source_sha256'))
                for candidate_package in dict.fromkeys(p for p in packages if p):
                    previous_runtime = identity([candidate_package, mujoco.__version__, np.__version__])
                    previous = home / identity([*material, previous_runtime])
                    if (previous/'DRAFT_INPUT.json').is_file():
                        return previous
        return current

    def _draft_prefix(self, record, *, probe=False):
        from ..retarget.draft_prefix import DraftPrefix
        files = record['trial_inputs']
        scope = dict(runtime=self._measurement_runtime(),source=self.operation.binding['sha256'],
                     config=identity(self.protocol),model=files['model.mjb']['sha256'],
                     reset=files['INITIALIZATION.npz']['sha256'],bindings=files['BINDINGS.json']['sha256'])
        # Resolve at most the explicit parent, pending draft and last in-memory receipt.
        # Never change the owner's parent based on which integration can be reused.
        base = Path(record['parent']['prepared']).parent.name
        folders = []
        for candidate in (record if probe else None, self.plans.get(base), self.pending,
                          getattr(self,'_last_measured_draft',None)):
            if not candidate:
                continue
            path = self.draft_diagnostic_folder(candidate,retained=True)
            if path not in folders and (path/'DRAFT_INPUT.json').is_file():
                folders.append(path)
        return DraftPrefix(scope, folders)

    def _probe_span(self, pid, span):
        """Map a measured source interval to existing probe arguments without choosing a parent."""
        if not span or len(span) != 2 or pid not in self.source_phases:
            return
        lo, hi = span
        l, h = self.source_phases[pid]['time_s']
        if not (lo < hi and hi >= l and lo <= h):
            return
        if l <= lo and hi <= h:
            return dict(phase_id=pid)
        phases = list(self.source_phases)
        active = phases.index(pid)
        def covers(i, t):
            left, right = self.source_phases[phases[i]]['time_s']
            return left <= t <= right
        first = next((i for i in range(active, -1, -1) if covers(i, lo)), None)
        last = next((i for i in range(active, len(phases)) if covers(i, hi)), None)
        if first is not None and last is not None and first < last:
            return dict(phase_id=phases[first], through_phase_id=phases[last])

    @timed("dynamics.full_draft_diagnostic")
    def run_draft_diagnostic(self, preflight_id=None, edits=None, phase_ids=None, case_edit_artifact=None, preserve_through_s=None, observe=None):
        """Run the complete staged control once as diagnosis, without invoking a review."""
        import fcntl
        from tempfile import TemporaryDirectory
        from ..common import verified_digest
        from ..retarget.reference_execution import execute

        from .native_exploration import prefix_evidence, stage
        from time import monotonic

        began = monotonic()
        record = stage(self, preflight_id, phase_ids=phase_ids, edits=edits, case_edit_artifact=case_edit_artifact)
        prefix = prefix_evidence(record, self.protocol, preserve_through_s) if preserve_through_s is not None else None
        seed = self._draft_prefix(record)
        if self.pending is not record:
            self.pending = record
            self._save_state()
        version = record['candidate']['reference_version']
        folder = self.draft_diagnostic_folder(record, retained=True)
        analysis = folder.parent
        analysis.mkdir(exist_ok=True)
        with folder.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            reused = folder.exists()
            if not reused:
                with TemporaryDirectory(dir=analysis, prefix='.diagnostic-') as path:
                    temp = Path(path)/'execution'
                    execute(record['candidate']['prepared'], self.protocol, temp,
                            operation_contacts=dict(phases={pid: row['time_s'] for pid, row in self.source_phases.items()},
                                                    draft_prefix=seed),
                            diagnostic=True)
                    self._check_trial_input_identity(record)
                    dump(temp/'DRAFT_INPUT.json', dict(reference=record['trial_inputs']['reference.npz'],
                         source_card=self.operation.binding, report=binding(temp/'EXECUTION.json')['sha256']))
                    temp.rename(folder)
            report_path = folder/'EXECUTION.json'
            evidence = json.loads((folder/'DRAFT_INPUT.json').read_bytes())
            if (evidence['report'] != verified_digest(report_path)
                    or evidence['source_card'] != self.operation.binding
                    or evidence['reference']['sha256'] != version):
                raise ValueError('Retained diagnostic input or report changed.')
            report = json.loads(report_path.read_bytes())
            if any(verified_digest(folder/name) != sha for name, sha in report['input_sha256'].items()):
                raise ValueError('Retained full draft evidence changed.')
        self._last_measured_draft = record
        draft = self._draft_feedback(record, report, summarize_gt=not bool(observe))
        if observe:
            from ..retarget.draft_response import observe_window
            pid = observe['phase_id']
            if pid not in self.source_phases:
                raise ValueError('Choose a source phase in this operation.')
            # Windowed inspection is a view of the complete measured clip. An
            # adjoining endpoint is not a reason to discard a finished draft.
            interval = self.source_phases[pid]['time_s']
            lo,hi = observe.get('window_s') or interval
            crosses = lo < interval[0] or hi > interval[1]
            if crosses and not (0 <= lo <= hi <= report['source_duration_s'] and
                                hi >= interval[0] and lo <= interval[1]):
                draft['observation'] = dict(samples=0, phase_id=pid, requested_window_s=[lo,hi],
                    phase_window_s=interval, status='outside_source_or_phase')
            else:
                bounds = [0., report['source_duration_s']] if crosses else interval
                draft['observation'] = observe_window(folder/'DRAFT_RESPONSE.npz', bounds, **observe)
                if crosses:
                    draft['observation'].update(scope='full_draft_window',phase_window_s=interval)
            draft['phase_ids'] = list(draft['phase_motion'])
            phases = draft['phase_motion'].get(pid, {})
            draft['object_summary'] = next((t for t in phases.get('targets', []) if t['object_id']==observe['object_id']), None)
            del draft['phase_motion']
            observation = draft['observation']
            if observe.get('window_s') and observation['samples'] and not report.get('failure'):
                try:
                    aligned=self._window_errors(record,folder,report,observation,draft.get('parent_terminal'))
                except (OSError,KeyError,IndexError,TypeError,ValueError,RuntimeError):
                    aligned=None
                if aligned:
                    observation['mean_gt_mm_deg']=aligned
            pair = self._probe_span(pid, observation.get('window_s')) if observation.get('samples') else None
            if pair and not report.get('failure'):
                draft['short_control_option'] = dict(
                    tool='probe_operation_control_window',
                    arguments=dict(preflight_id=record['id'], **pair,
                        object_id=observe['object_id'], window_s=observation['window_s'],
                        **({'relative_to':observe['relative_to']} if observe.get('relative_to') else {})),
                    use='For the next local control hypothesis in this window, use these arguments '
                        'and add your own edits. The chosen draft is the control parent. '
                        'The probe reuses an identical integration prefix when available. '
                        'Keep full diagnosis and independent replay for whole-task effects.')
        draft.update(reused=reused, new_solver_microsteps=0 if reused else report.get('new_primary_solver_microsteps',report['microsteps']),
                     wall_s=monotonic()-began)
        if prefix is not None:
            draft['protected_control_prefix'] = prefix
        if report.get('failure'):
            failure_window = report.get('failure_source_window_s')
            draft['recovery'] = dict(
                last_valid_source_time_s=failure_window[0] if failure_window else None,
                read_existing=dict(tool='run_operation_draft_diagnostic', preflight_id=record['id']),
                retry_from_parent=dict(tool='probe_operation_control_window',
                    preflight_id=preflight_id or record['id']),
                next='Read the same draft for samples before the failure. Try revised controls on a bounded source window from the parent. The failed integration remains diagnostic evidence.')
        from .history import draft_workbench_call
        if command := draft_workbench_call(draft):
            draft['recorded_python'] = command
        return draft

    _draft_artifacts = ('model.mjb', 'execution.npz', 'protocol.json', 'EXECUTION.json', 'DRAFT_RESPONSE.npz')

    def resolve_case_input(self, handle):
        from re import fullmatch

        if handle.startswith('preflight_'):
            match=fullmatch(r'preflight_([0-9a-f]{64})_(reference[.]npz|model[.]mjb|INITIALIZATION[.]npz|BINDINGS[.]json)',handle)
            if match is None:return None
            pid=match[1];record=self.plans.get(pid)
            if record is None:
                # A full draft ID in an evidence receipt identifies the source
                # preflight through its own immutable input and execution seal.
                folder=self.root/'draft_diagnostics'/pid;receipt=folder/'DRAFT_INPUT.json'
                if not receipt.is_file():return None
                q=json.loads(receipt.read_bytes())
                if (q['source_card']!=self.operation.binding or
                        q['report']!=digest(folder/'EXECUTION.json')):return None
                records=[v for v in self.plans.values() if v['trial_inputs']['reference.npz']==q['reference']]
                if len(records)!=1:return None
                record=records[0];pid=record['id']

            self._check_trial_input_identity(record)
            value=record['trial_inputs'].get(match[2])
            return dict(value,preflight_id=pid,reference_version=record['candidate']['reference_version']) if value else None
        if handle.startswith('probe_'):
            from .operation_control_probe_view import resolve_probe_input
            return resolve_probe_input(self.plans,handle,self._check_trial_input_identity)
        match = fullmatch(r'draft_([0-9a-f]{64})_(.+)', handle)
        if match is None or match[2] not in self._draft_artifacts:
            return None
        folder = self.root/'draft_diagnostics'/match[1]
        seal_file = folder/'DRAFT_INPUT.json'
        if not seal_file.is_file():
            return None
        seal = json.loads(seal_file.read_bytes())
        report_path = folder/'EXECUTION.json'
        report = json.loads(report_path.read_bytes())
        if (seal['source_card'] != self.operation.binding
                or seal['report'] != digest(report_path)
                or report['independently_replayed']):
            raise ToolFeedbackError('The selected draft evidence has changed or belongs to another source.')
        name = match[2]
        expected = seal['report'] if name == report_path.name else report['input_sha256'].get(name)
        return dict(path=folder/name, sha256=expected) if expected else None

    def _draft_terminal_readback(self, record, folder, report, gt_trace=None):
        from .terminal_gt_backtrace import phase_specs
        from .operation_episode_evidence import read_draft_terminal_trace
        receipt=binding(folder/'EXECUTION.json')
        seal=json.loads((folder/'DRAFT_INPUT.json').read_bytes())
        if (seal['source_card'] != self.operation.binding or seal['report'] != receipt['sha256']
                or seal['reference']['sha256'] != record['candidate']['reference_version']
                or report.get('independently_replayed')):
            raise ValueError('The retained diagnostic evidence is not this candidate and source.')
        key=identity([receipt,self.operation.binding,record['candidate']['reference_version'],gt_trace or {}])
        cache=getattr(self,'_draft_terminal_gt_cache',{})
        if key not in cache:
            cache[key]=read_draft_terminal_trace(record,folder,report,phase_specs(self.operation),gt_trace)
            if len(cache)>3:cache.pop(next(iter(cache)))
        self._draft_terminal_gt_cache=cache
        return cache[key]

    def _window_errors(self, record, folder, report, observation, parent):
        """Use the exact observed interval and registered GT. Missing evidence is not zero."""
        import mujoco
        from .probe_trace import object_gt
        from ..common import verified_digest
        oid=observation.get('object_id')
        interval=observation.get('window_s')
        if not oid or not interval or not observation.get('samples'):
            return
        other=observation.get('relative_to')
        ids=[oid,other] if other and other!=oid else [oid]
        pairs=[(oid,other)] if len(ids)==2 else []
        model=mujoco.MjModel.from_binary_path(str(self.original/'model.mjb'))
        def sample(home,data):
            archive=home/'execution.npz'
            if verified_digest(archive)!=data['input_sha256']['execution.npz']:
                return
            return object_gt(model,archive,self.original/'BINDINGS.json',object_ids=ids,
                    relative_pairs=pairs,window=interval,original_reference=self.original/'reference.npz',
                    terminal_hold=True)
        after=sample(folder,report)
        if not after:return
        def summary(series):
            def err(item):
                return [round(float(item['position_error_m'].mean())*1000,3),
                        round(float(item['rotation_error_deg'].mean()),3)]
            out={k:err(series['objects'][k]) for k in ids}
            if pairs:out['relative']=err(series['relative_pairs'][pairs[0]])
            return out
        result=dict(window_s=after['sampled_window_s'],current=summary(after))
        if parent:
            # _linked_terminal checked common model, source, reset and parent.
            prior=self.plans.get(parent['preflight_id'])
            if not prior or prior['candidate']!=record['parent']:return result
            path=self.draft_diagnostic_folder(prior,retained=True)
            if path.name!=parent['draft_id']:return result
            proof=json.loads((path/'DRAFT_INPUT.json').read_bytes())
            if (proof['reference']!=prior['trial_inputs']['reference.npz'] or proof['source_card']!=self.operation.binding
                    or verified_digest(path/'EXECUTION.json')!=proof['report']):return result
            before=sample(path,json.loads((path/'EXECUTION.json').read_bytes()))
            if before and np.array_equal(before['time_s'],after['time_s']):
                result.update(parent=summary(before),parent_id=prior['id'])
        return result


    def _linked_terminal(self, record, folder, report):
        # Use the execution's sealed ordered tracked bindings, never entity list order.
        def end_errors(path, data):
            end = (data.get('provided_object_position_error_m') or {}).get('final')
            if not end or data.get('failure') or not data.get('full_source_coverage', True):
                return
            protocol = path/'protocol.json'
            if digest(protocol) != data['input_sha256'].get('protocol.json'):
                return
            ids = [b['object_id'] for b in json.loads(protocol.read_bytes())['object_bindings']]
            if len(ids) == len(set(ids)) == len(end):
                return dict(zip(ids,end))

        out = {}
        try:
            now = end_errors(folder,report)
            if not now:
                return out
            out['terminal_position_error_m'] = now
            parent = record.get('parent') or {}
            former = self.plans.get(Path(parent['prepared']).parent.name)
            if not former or former['candidate'] != parent or former['id'] == record['id']:
                return out
            if any(former['trial_inputs'][k]['sha256'] != record['trial_inputs'][k]['sha256']
                   for k in ('model.mjb','INITIALIZATION.npz','BINDINGS.json')):
                return out
            prior = self.draft_diagnostic_folder(former, retained=True)
            if not (prior/'DRAFT_INPUT.json').is_file():
                return out
            seal = json.loads((prior/'DRAFT_INPUT.json').read_bytes())
            if (seal['source_card'] != self.operation.binding or seal['reference'] != former['trial_inputs']['reference.npz']
                or seal['report'] != digest(prior/'EXECUTION.json')):
                return out
            last = json.loads((prior/'EXECUTION.json').read_bytes())
            if last.get('source_duration_s') != report.get('source_duration_s'):
                return out
            before = end_errors(prior,last)
            if before and now.keys() == before.keys():
                out['parent_terminal'] = dict(preflight_id=former['id'],draft_id=prior.name,position_error_m=before)
        except (OSError,ValueError,KeyError,TypeError):
            pass  # Optional readback never assigns a different parent or invents missing evidence.
        return out

    def _draft_feedback(self, record, report, *, summarize_gt=True):
        folder = self.draft_diagnostic_folder(record, retained=True)
        draft = dict(preflight_id=record['id'], status=report['status'], full_source_coverage=report['full_source_coverage'],
                     control_frames=report['control_frames'], reference_version=record['candidate']['reference_version'],
                     independent_full_replay=False, task_accepted=False, changes=record['changes'],
                     unchanged_channels=record.get('unchanged_channels', []),
                     observation_source=dict(kind='draft', preflight_id=record['id']),
                     evidence=binding(folder/'EXECUTION.json'), first_physical_limit=report.get('first_physical_limit'),
                     failure=report.get('failure'), failure_source_window_s=report.get('failure_source_window_s'),
                     reference_kind=report['reference_kind'], response_sampling=report.get('response_sampling'),
                     workbench=['draft_execution.npz', 'draft_response.npz', 'draft_EXECUTION.json'],
                     workbench_inputs={name: dict(handle=f'draft_{folder.name}_{name}',
                         mount_path=f'/inputs/draft_{folder.name}_{name}', sha256=sha)
                         for name in self._draft_artifacts
                         if (sha := (digest(folder/name) if name == 'EXECUTION.json'
                                     else report['input_sha256'].get(name)))},
                     phase_motion={})
        if 'DRAFT_RESPONSE.npz' in draft['workbench_inputs']:
            # The installed release does not establish the capabilities of
            # retained data. Read only the NPZ directory and a single scalar.
            with np.load(folder/'DRAFT_RESPONSE.npz', allow_pickle=False) as data:
                if 'hand_rows' in data.files and 'hand_start' in data.files:
                    draft['hand_loads_from'] = int(data['hand_start'])
        if 'BINDINGS.json' in record['trial_inputs']:
            handle = f"preflight_{record['id']}_BINDINGS.json"
            draft['workbench_inputs']['BINDINGS.json'] = dict(
                handle=handle, mount_path='/inputs/'+handle, sha256=record['trial_inputs']['BINDINGS.json']['sha256'])
        for phase, rows in report['draft_phase_motion'].items():
            goal = self.operation.node(phase, ('dynamics',))['object_goal']
            target_ids = {target['entity_id'] for target in goal['targets']}
            focused = [row for row in rows if row['object_id'] in target_ids]
            other = max((row for row in rows if row['object_id'] not in target_ids),
                        key=lambda row: row['peak_translation_m'], default=None)
            draft['phase_motion'][phase] = dict(targets=focused, largest_other_translation=other,
                unresolved_source_targets=sorted(target_ids - {row['object_id'] for row in focused}))
        if report.get('provided_object_position_error_m'):
            draft['object_position_error_m'] = report['provided_object_position_error_m']
            draft.update(self._linked_terminal(record, folder, report))
        if summarize_gt:
            from .terminal_gt_backtrace import draft_brief
            try:
                trace=self._draft_terminal_readback(record,folder,report)
            except (OSError,ValueError,KeyError,IndexError,TypeError) as exc:
                trace=dict(status='terminal_gt_readback_unavailable',reason=str(exc),new_simulation_steps=0)
            draft['terminal_gt']=draft_brief(trace,record['id'])
        return draft

    def _measurement_runtime(self):
        if not hasattr(self, '_measurement_version'):
            from .session import implementation_identity
            import mujoco
            self._measurement_version = identity([implementation_identity(), mujoco.__version__, np.__version__])
        return self._measurement_version

    def prepare(self, plan):
        return self._prepare(plan)

    def _prepare(self, plan, *, retained=None, original_intent=None, extension_id=None, adopted=None):
        from .contact_iteration import _prepared
        from ..retarget.operation_contacts import contact_contract

        def source_read_calls(phase_ids):
            calls = [] if self.read_summary else ['read_source_operation()']
            missing = list(dict.fromkeys(phase for phase in phase_ids if phase not in self.read_nodes))
            if len(missing) == 1:
                calls.append('read_source_operation(phase_id=' + repr(missing[0]) + ')')
            elif missing:
                calls.append('read_source_operation(phase_ids=' + repr(missing) + ')')
            return calls

        if not self.read_summary:
            phase_rows = plan.get('phases')
            affected = [row['phase_id'] for row in phase_rows
                        if isinstance(row, dict) and isinstance(row.get('phase_id'), str)] if isinstance(phase_rows, list) else []
            raise ValueError('Read the object objective and affected original phases using '
                             + ', '.join(source_read_calls(affected)) + '. Already read phase nodes need not be repeated.')
        parent_version = digest(self.parent/'reference.npz')
        if plan['parent_version'] != parent_version:
            raise ValueError(f'Parent {plan["parent_version"][:12]} is stale. Call current_operation_trial '
                             f'for parent {parent_version[:12]}; reuse matching original RGB and remeasure version-bound calculations.')
        parent = dict(prepared=str(self.parent), reference_version=plan['parent_version'])
        rows = plan.get('phases')
        required = {'phase_id', 'object_id', 'side', 'critical_time_s', 'source_relation',
                    'rgb_handles', 'prediction', 'checks'}
        if not isinstance(rows,list) or not rows:
            raise ValueError('prepare_operation_trial needs a nonempty phases list of current review specifications.')
        for i, row in enumerate(rows):
            absent = sorted(required - row.keys()) if isinstance(row,dict) else sorted(required)
            if absent:
                raise ValueError(f'phases[{i}] needs a current review specification with {", ".join(absent)}. '
                                 'Read the source node and use received RGB handles and current checks. '
                                 'The compact phase_ids list belongs to the workbench control-edit artifact.')
        if (response := plan.get('responds_to')) is not None:
            if not (isinstance(response, dict) and set(response) == {'trial_id', 'decision'}):
                raise ValueError('Use responds_to={trial_id, decision} to identify a retained failed trial and the changed action')
            trial = self.trials.get(response['trial_id'])
            if trial is None or not trial['earliest_failure']:
                raise ValueError('Choose the exact retained trial whose evidence refuted the earlier plan')
            _claim(response['decision'], 'what the specific counterevidence ruled out and how this decision changes')
        specs = [dict(phase) for phase in rows]
        plan = dict(plan, phases=specs)
        # Report every missing object-action measurement in one inexpensive pass, before image or load work.
        seen_phases=set()
        action_problems=[]
        for spec in specs:
            phase_id=spec['phase_id']
            if phase_id not in self.read_nodes:
                calls = source_read_calls([candidate['phase_id'] for candidate in specs])
                raise ValueError('Read the affected original phases using ' + ', '.join(calls)
                                 + '. Already read phase nodes need not be repeated.')
            if phase_id in seen_phases:
                raise ValueError('Include each distinct affected phase_id in the plan only once.')
            seen_phases.add(phase_id)
            node=self.operation.node(phase_id,('kinematics','dynamics'))
            action_problems.extend(action_policy.plan_issues(spec,node,self.objective_mode()))
        if action_problems:
            raise ValueError('Object action checks are missing; surface scores are recorded separately until an independent action pass. '+json.dumps(action_problems,ensure_ascii=False))
        if (self.objective_mode()=='complete_object_action' and isinstance(plan.get('focus'),dict)
                and action_policy.surface_field(plan['focus'].get('field'))):
            raise ValueError('The first independent action has not passed. Choose the earliest failed object effect, load or functional motion as focus; aggregate scores are still recorded.')
        phases, witnessed, calculations, workbench_evidence = {}, {}, {}, {}
        workbench_problems = []
        physical_evidence = {}
        compiled_analysis_ids = None
        for spec in specs:
            phase_id = spec['phase_id']
            if phase_id not in self.read_nodes or phase_id in phases:
                raise ValueError('Read each distinct affected Prelude node with read_source_operation before planning')
            phase = self.source_phases[phase_id]
            source_node = self.operation.node(phase_id,('kinematics','dynamics'))
            original = source_node['phase']
            checks={row['id'] for row in original.get('acceptance_checks',())}
            if checks:
                spec['source_checks'] = source_check_plan(phase_id,checks,spec.get('source_checks',{}))
            phases[phase_id] = phase['time_s']
            _claim(spec['source_relation'], 'which visible hand-object and approach or support relation to preserve')
            _claim(spec['prediction'], 'expected effect, mechanism, side effects and what could disprove the change')
            decision = spec.get('object_response_decision')
            analysis_id = object_revision.analysis_object(spec)
            if decision:
                validate_object_response_decision(decision,phase['time_s'])
                if analysis_id != spec['object_id']:
                    if compiled_analysis_ids is None:
                        from ..retarget.source_bundle import inspection_scene_context
                        bindings, _ = inspection_scene_context(self.parent)
                        compiled_analysis_ids = {row['object_id'] for row in bindings if 'body_id' in row}
                    object_revision.validate_analysis_object(analysis_id, source_node, compiled_analysis_ids)
            _verdicts(spec['checks'], {})
            if not spec['checks']:
                raise ValueError('Supply at least one physically meaningful check for each affected phase')
            if any(check['field'].startswith('object_reference_contact_') for check in spec['checks']):
                ref=spec.get('reference_object_id') or (spec.get('object_response_decision') or {}).get('reference_object_id')
                from agent_retarget.retarget.source_bundle import inspection_scene_context
                scene_bindings,_=inspection_scene_context(self.parent)
                if not ref or ref==spec['object_id'] or ref not in {item['object_id'] for item in scene_bindings}:
                    choices=sorted({item['object_id'] for item in scene_bindings}-{spec['object_id']})
                    raise ValueError(f'{phase_id}: reference_object_id must name the compiled counterpart. Other bound objects: {choices}. For a fixed world surface use the measured support or workbench evidence instead of inventing an object ID.')
            if any(check['field'].startswith('peak_incidental_object_') for check in spec['checks']):
                from agent_retarget.retarget.source_bundle import inspection_scene_context

                physical, _ = inspection_scene_context(self.parent)
                known = {row['object_id'] for row in physical}
                other = spec.get('other_active_objects')
                if (len(known)>1 and other is None) or (other is not None and
                        (not isinstance(other,list) or any(not isinstance(item,str) for item in other)
                         or not set(other)<=known-{spec['object_id']} or len(other)!=len(set(other)))):
                    raise ValueError(f'{phase_id}: the incidental-object check needs other_active_objects containing '
                                     f'the exact additional physical IDs intended to move in the source phase, or []. '
                                     f'Current physical IDs: {sorted(known)}. Keep stationary neighbors in the check.')
            if not spec['rgb_handles']:
                raise ValueError('Identify original RGB for the phase, then wait for delivery')
            witnessed[phase_id] = [self._received(handle, phase) for handle in spec['rgb_handles']]
            calculations[phase_id] = []
            physical_evidence[phase_id]=[]
            for evidence_id in spec.get('calculation_ids', []):
                measured = read_evidence(self.root/'calculations', evidence_id)
                if measured['reference_version'] != parent_version or measured['event_id'] != phase_id:
                    raise ValueError('Use actual calculations from the current parent and named phase')
                if measured['evidence_kind'] == 'actual_independent_replay':
                    execution, _ = self._paired_execution(parent_version)
                    if execution is None:
                        raise ValueError('Measure the exact independent parent replay before citing its load or tracking.')
                    from ..retarget.contact_evidence import ReplayContacts
                    replay_receipt = json.loads((execution/'EXECUTION.json').read_text())
                    contacts = ReplayContacts(execution/'CONTACTS.json', replay_receipt['input_sha256'].get('CONTACTS.json'))
                    required = {str(execution/name): digest(execution/name)
                                for name in ('execution.npz', 'EXECUTION.json')}
                    required.update(contacts.bindings)
                    if any(measured['input_sha256'].get(path) != sha for path, sha in required.items()):
                        raise ValueError('Measure the exact independent parent replay before citing its load or tracking.')
                elif not measured['evidence_kind'].startswith(('sampled_kinematic', 'target_')):
                    raise ValueError('Use a compiled-scene, native preflight or actual parent execution measurement.')
                times = measured.get('interval_s', [measured.get('source_time_s')]*2)
                if measured.get('report_kind')=='object_operation_response' and decision:
                    f0,f1=decision['failure_window_s']
                    if (measured['object_id'] != analysis_id or times[1]<f0 or times[0]>f1):
                        raise ValueError('Cite target-object response evidence covering the stated failure window; use the matching node and current parent.')
                if any(t is None or not phase['time_s'][0] <= t <= phase['time_s'][1] for t in times):
                    raise ValueError('Bind calculations sampled inside the affected source phase')
                physical_evidence[phase_id].append(measured)
                calculations[phase_id].append(binding(self.root/'calculations'/f'{evidence_id}.json'))
            if findings := spec.get('workbench_evidence'):
                from .native_workbench_edits import workbench_finding

                if not isinstance(findings, list) or any(not isinstance(row, dict) for row in findings):
                    raise ValueError('Give workbench_evidence as a list of findings from completed commands.')
                actual, _ = (self._paired_execution(parent_version)
                             if any(row.get('basis') == 'parent_replay' for row in findings) else (None, None))
                accepted_findings = []
                for index, row in enumerate(findings):
                    try:
                        accepted_findings.append(workbench_finding(
                            self.root/'session', row, self.parent, self.operation.binding['sha256'],
                            {phase_id}, parent_execution=actual))
                        if row.get('physical_measurement') and decision:
                            entry=accepted_findings[-1]
                            entry['physical_measurement']=row['physical_measurement']
                            entry['measured_object']=object_revision.measured_finding(entry,spec)
                    except ValueError as error:
                        workbench_problems.append(f'phase {phase_id} workbench_evidence[{index}]: {error}')
                workbench_evidence[phase_id] = accepted_findings
        if workbench_problems:
            raise ValueError('Fix the following version/phase-bound workbench findings before preflight:\n'
                             + '\n'.join(workbench_problems))
        if not phases:
            raise ValueError('Plan at least one source phase before a native trial')
        _claim(plan['reason'], 'the earliest issue this trial can answer')
        if (focus := plan.get('focus')) is not None:
            if self.objective_mode()=='complete_object_action' and action_policy.surface_field(focus.get('field')):
                raise ValueError('The first independent action has not passed. Choose the earliest failed object effect, load or functional motion as focus; aggregate scores are still recorded.')
            if (not isinstance(focus, dict) or set(focus) != {'phase_id', 'field'}
                    or sum(spec['phase_id'] == focus['phase_id'] and check['field'] == focus['field']
                           for spec in specs for check in spec['checks']) != 1):
                raise ValueError('Set focus to a phase_id and one unambiguous field already listed in its checks.')
        model, _, _, _ = _prepared(parent)
        from .native_operation_edits import verify_acting_hands

        if 'case_edit_artifact' in plan:
            from .native_workbench_edits import load_control_edits

            if plan.get('edits'):
                raise ValueError('Choose the workbench result or inline edits as the source of this trial.')
            control_scope = (original_intent.get('case_edit_phase_ids',
                [r['phase_id'] for r in original_intent['plan']['phases']]) if retained else list(phases))
            changes, provenance = load_control_edits(self.root/'session', plan['case_edit_artifact'], self.parent,
                                                     self.operation.binding['sha256'], control_scope)
            plan = dict(plan, edits=changes, case_edit_artifact=provenance)
        # The first imported IK control can fail even when its delta is exactly zero.
        parent_replayed = any(trial['reference_version'] == parent_version and trial['completed_replay']
                              for trial in self.trials.values())
        if isinstance(self.baseline, dict):
            version = self.baseline.get('reference_version') or digest(Path(self.baseline['prepared'])/'reference.npz')
            parent_replayed |= version == parent_version
        initial_phases = []
        if not parent_replayed and plan.get('revision_scope') != 'geometry_diagnostic':
            for pid in phases:
                node = self.operation.node(pid, ('dynamics',))
                kind = (node['phase'].get('replication') or {}).get('kind')
                if kind not in ('setup','approach'):
                    initial_phases.append(pid)
            if not initial_phases:
                initial_phases = list(phases)
        issues=[]
        for spec in specs:
            pid=spec['phase_id']
            lo,hi=phases[pid]
            changed=[edit for edit in plan.get('edits',[]) if object_revision.affects_motion(edit,(lo,hi))]
            if (not changed and pid not in initial_phases) or plan.get('revision_scope')=='geometry_diagnostic':
                continue
            findings=[x for x in workbench_evidence.get(pid,[]) if x.get('measured_object')]
            issues.extend(object_revision.check_plan(spec, changed, physical_evidence[pid], findings,
                                                     parent_replayed=parent_replayed, initial_control=pid in initial_phases))
            decision=spec.get('object_response_decision')
            if decision:
                source_goal=self.operation.node(pid,('dynamics',))['object_goal']
                following=object_revision.next_dependency(source_goal,self.source_phases,pid)
                try:
                    local_checks = decision.get('local_checks')
                    object_revision.validate_checks(local_checks,pid,{k:v['time_s'] for k,v in self.source_phases.items()},following)
                    source_nodes = {phase: self.operation.node(phase, ('dynamics',))
                                    for phase in (pid, following) if phase is not None}
                    object_revision.validate_source_checks(local_checks, source_nodes)
                except (ValueError,KeyError,TypeError) as error:
                    issues.append(f'{pid}: {error}')
        if issues:
            raise ValueError('Cover each changed object action before staging controls. '+json.dumps(issues,ensure_ascii=False))
        verify_acting_hands(model, self.source.get('bundle'), specs, plan.get('edits', []))
        relations = plan.get('contact_relations', [])
        contact_contract(model, relations, phases)
        nodes = {phase: self.operation.node(phase, ('kinematics', 'dynamics')) for phase in phases}
        resolved_grasps = {}
        has_grasps = any(spec.get('grasp_checks') for spec in specs) or any(
            node['phase'].get('grasp_relationships') or node['phase'].get('key_hand_states')
            for node in nodes.values())
        resolved_targets, resolved_responses = {}, {}
        has_motion_assignments = (self.root/'instance_assignments').is_dir() and any(
            check['field'].startswith('peak_incidental_object_') for spec in specs for check in spec['checks'])
        if has_grasps or has_motion_assignments or any(spec.get('measurement_entity_id')
                                                       or 'expected_response_objects' in spec for spec in specs):
            from ..retarget.operation_contacts import geometry_roles
            from .native_instance_identity import (contact_instances, measurement_target, retained_assignments,
                                                    response_motion_scope, tracking_binding)
            bindings = json.loads((self.parent/'BINDINGS.json').read_text())
            geom_names = {row['geom']: row for row in geometry_roles(model, bindings).values()}
            actual_ids = {row['object_id'] for row in bindings
                          if 'body_id' in row}
            model_sha = digest(self.parent/'model.mjb')
            tracking_sha = (tracking_binding(self.source.get('bundle'))
                            if (self.root/'instance_assignments').is_dir() else None)
            source_received = {row['frame_index'] for row in self.rgb.image_records()
                               if self.received.get(row['image_handle'],{}).get('record',{}).get('image_sha256')
                               == row['image_sha256']}
            for spec in specs:
                phase=spec['phase_id']
                source_entities = self.operation.phases[phase]['entity_ids']
                bind_grasp_checks(nodes[phase],spec.get('grasp_checks',[]),geom_names,
                                  {row['record']['frame_index'] for row in witnessed[phase]},
                                  source_entities=source_entities)
                from .terminal_evidence import validate_terminal_load
                for grasp in spec.get('grasp_checks', ()):
                    validate_terminal_load(grasp, nodes[phase]['phase'], len(self.raw)-1,
                                           {row['record']['frame_index'] for row in witnessed[phase]},
                                           final_phases=[k for k,v in self.source_phases.items()
                                                         if v['frame_range'][1] == len(self.raw)-1])
                rows = retained_assignments(self.root/'instance_assignments', self.operation.binding['sha256'],
                                            model_sha, phase, tracking_sha)
                responses = response_motion_scope(spec,rows,source_received)
                if responses:
                    resolved_responses[phase] = responses
                acting_grasps = {}
                for grasp in spec.get('grasp_checks',[]):
                    targets = contact_instances(grasp['entity_id'], grasp['hand'], actual_ids, rows, source_received)
                    parts = grasp.get('terminal_load', {}).get('object_geometries', [])
                    owners = {geom_names.get(name, {}).get('object_id') for name in parts}
                    if parts and owners != targets:
                        raise ValueError(f'Terminal object_geometries must belong to the resolved instances {sorted(targets)}. '
                                         'Inspect compiled material regions before planning.')
                    if grasp['hand'] == spec['side']:
                        acting_grasps[grasp['entity_id']] = targets
                    if 'instance_ids' in grasp and set(grasp['instance_ids']) != targets:
                        raise ValueError(f'{phase} grasp on {grasp["entity_id"]} uses compiled instances {sorted(targets)}. '
                                         'Reopen the phase assignments before planning.')
                    basis = [row for row in rows if row['instance_id'] in targets]
                    if basis or targets != {grasp['entity_id']}:
                        resolved_grasps.setdefault(phase,[]).append(dict(hand=grasp['hand'],entity_id=grasp['entity_id'],
                            instance_ids=sorted(targets), assignments=basis))
                target = measurement_target(spec, actual_ids, source_entities, acting_grasps, rows, source_received)
                if target:
                    resolved_targets[phase] = target
        if resolved_targets:
            sid = identity([plan,resolved_grasps,resolved_targets])
        else:
            sid = identity([plan,resolved_grasps]) if resolved_grasps else identity(plan)
        if resolved_responses:
            sid = identity([sid,resolved_responses])
        sid=identity(['object_revision_contract_v2',initial_phases,self._measurement_runtime(),sid])
        if retained:
            sid = identity([sid, extension_id])
        if sid in self.plans:
            self.pending = self.plans[sid]
            self._save_state()
            return self._preflight_feedback(self.pending)
        root = self.root/'preflight'/sid
        root.mkdir(parents=True, exist_ok=True)
        progress = OperationProgress(root/'PROGRESS.json', 'native_preflight')
        progress.transition('stage_candidate', preflight_id=sid)
        intent = dict(object_revision_contract=2,initial_control_phases=initial_phases,plan=plan, source_card=self.operation.binding, overview=self.operation.overview(),
                      nodes=nodes, source_rgb=witnessed,
                      parent=parent, first_native_input=binding(self.original/'reference.npz'),
                      cited_calculations=calculations)
        if retained:
            intent['coverage_source'] = dict(preflight_id=retained['id'], intent=retained['intent'],
                                             candidate=retained['candidate'])
            if 'case_edit_artifact' in plan:
                intent['case_edit_phase_ids'] = control_scope
        if retained:
            lineage = original_intent.get('adopted_control_windows', [])
            if adopted:
                lineage = [*lineage, adopted]
            if lineage:
                intent['adopted_control_windows'] = lineage
        if workbench_evidence:
            intent['workbench_evidence'] = workbench_evidence
        if resolved_grasps:
            intent['resolved_grasp_instances'] = resolved_grasps
        if resolved_targets:
            intent['resolved_measurement_targets'] = resolved_targets
        if resolved_responses:
            intent['resolved_passive_responses'] = resolved_responses
        intent_path = root/'INTENT.json'
        if intent_path.is_file() and json.loads(intent_path.read_text()) != intent:
            raise ValueError('Retained preflight intent or its source receipts differ')
        dump(intent_path, intent)
        edits = plan.get('edits', [])
        stage = root/'STAGED.json'
        candidate_root = root/'prepared'
        if stage.is_file():
            staged = json.loads(stage.read_text())
            if (staged['intent'] != binding(intent_path) or
                    digest(staged['reference']['path']) != staged['reference']['sha256']):
                raise ValueError('Staged reference no longer matches the sealed intent')
            candidate, changes = Path(staged['reference']['path']).parent, staged['changes']
        elif retained:
            candidate = Path(retained['candidate']['prepared'])
            changes = retained['changes']
            if adopted:
                candidate, overlay = stage_revision(candidate, candidate_root, adopted['edits'], adopted['edit_intervals'])
                changes = [*changes, *overlay]
            dump(stage, dict(intent=binding(intent_path), reference=binding(candidate/'reference.npz'), changes=changes))
        else:
            intervals = list(phases.values())
            terminal = None
            if (edits and next(reversed(self.source_phases)) in phases
                    and any(edit['delta_waypoints'][-1][0] > max(v[-1] for v in intervals) for edit in edits)):
                with np.load(self.parent/'reference.npz', allow_pickle=False) as archive:
                    intervals, terminal = reviewed_native_control_intervals(
                        phases, self.source_phases, self.raw, archive['time_s'])
            candidate, changes = stage_revision(self.parent, candidate_root, edits, intervals)
            receipt = dict(intent=binding(intent_path), reference=binding(candidate/'reference.npz'), changes=changes)
            if terminal is not None:
                receipt['terminal_control_clock'] = terminal
            dump(stage, receipt)
        state = dict(prepared=str(candidate), reference_version=digest(candidate/'reference.npz'))
        values, summaries = {}, {}
        progress.transition('measure_preflight', total_phases=len(specs), completed_phases=0)
        inputs = _prepared(state)
        retained_pages = {}
        blocks = []
        if retained and retained.get('measurement_runtime') == self._measurement_runtime():
            prior_index = json.loads(Path(retained['measurements']['path']).read_text())
            if prior_index.get('schema') == 'native-preflight-witness-pages-v1':
                evidence_fields = ('nodes', 'source_rgb', 'cited_calculations', 'workbench_evidence',
                                   'resolved_measurement_targets','resolved_grasp_instances','resolved_passive_responses')
                retained_pages = {phase:page for phase,page in prior_index['phases'].items()
                                  if (not adopted or self.source_phases[phase]['time_s'][-1] <
                                      adopted['first_changed_sample_s'])
                                  and all(original_intent.get(field, {}).get(phase) == intent.get(field, {}).get(phase)
                                          for field in evidence_fields)}
                summaries.update({phase:retained['summary'][phase] for phase in retained_pages})
                blocks.extend(row for row in retained['physical_conflicts'] if row['phase_id'] in retained_pages)
        parent_inputs = None
        for phase_index, spec in enumerate(specs):
            phase = spec['phase_id']
            progress.heartbeat(phase_id=phase, completed_phases=phase_index)
            if phase in retained_pages:
                continue
            interval = phases[phase]
            sides = list(dict.fromkeys([spec['side'], *spec.get('other_sides', [])]))
            pairs = [row['geoms'] for row in relations if row['phase_id'] == phase]
            time = spec['critical_time_s']
            if not interval[0] <= time <= interval[1]:
                raise ValueError('Select a critical calculation time inside its source phase')
            if parent_inputs is None:
                parent_inputs = _prepared(dict(prepared=str(self.parent)))
                motion_reference = prepare_motion_reference(self.parent, inputs[0], inputs[1], parent_inputs)
                control_inputs = prepare_control_inputs(candidate, inputs)
            path = inspect_path(state, sides, spec['object_id'], window_s=interval,
                                clearance_pairs=pairs,
                                comparison_state=dict(prepared=str(self.parent)), _inputs=inputs, _parent_inputs=parent_inputs)
            load_args = dict(spec.get('load', {}))
            load_args.setdefault('sides', sides)
            load_args.setdefault('use_current_hand_contacts', True)
            load_args['phase_relations'] = [row for row in relations if row['phase_id'] == phase]
            load = inspect_load(state, spec['object_id'], time, _inputs=inputs, **load_args)
            materials = [inspect_material(state, spec['object_id'], time, _inputs=inputs, **query)
                         for query in spec.get('material_checks', [])]
            motion = source_motion_measurement(self.parent, candidate, sides, interval, spec['object_id'],
                                               _inputs=inputs, _motion_reference=motion_reference)
            control = control_limit_measurement(candidate, interval, _control_inputs=control_inputs)
            values[phase] = dict(path=path, load=load, material=materials, source_motion=motion, control=control)
            tolerance = self.protocol['physical_thresholds']['maximum_joint_limit_violation']
            violations = {name: row for name, row in path['joint_margins'].items() if row['margin'] < -tolerance}
            if violations:
                blocks.append(dict(phase_id=phase, cause='joint_limit', witnesses=violations))
            edited_drives = {change['name'] for change in changes if change['channel'] == 'command'}
            invalid_command = [row for row in control['outside_control_range'] if row['actuator'] in edited_drives]
            if invalid_command:
                blocks.append(dict(phase_id=phase, cause='edited_drive_outside_control_range', witnesses=invalid_command))
            # Positive/unknown clearance is left to the agent. Known conflict
            # with a pair it explicitly selected to avoid has a concrete repair.
            avoid = {tuple(sorted(row['geoms'])) for row in relations
                     if row['phase_id'] == phase and row['relation'] == 'avoid'}
            conflicts = [row for row in path['clearance_checks'] if tuple(sorted(row['geoms'])) in avoid
                         and row['minimum_witness'] and row['minimum_witness']['signed_distance_m'] < -1e-7]
            if conflicts:
                blocks.append(dict(phase_id=phase, cause='declared_avoid_pair', witnesses=conflicts))
            summaries[phase] = dict(load=_plain(_compact_load(load)), native_path=dict(joint_margins=path['joint_margins'],
                enabled_contact_pairs=path['contacts'][:16], named_clearance=path['clearance_checks'],
                nearby_geometry=dict(status='not_requested', count=None,
                    next='Use inspect_operation_nearby_geometry for a concrete object/hand hypothesis and source window.'),
                earliest_enabled_contact=(min((witness['first'] for witness in path['contacts']),
                                              key=lambda row:row['time_s'],default=None)),
                enabled_contact_pair_count=len(path['contacts']),
                same_hand_cross_digit_contacts=path['same_hand_cross_digit_contacts'][:6],
                same_hand_cross_digit_contact_count=len(path['same_hand_cross_digit_contacts'])),
                material=materials, source_motion=motion, control=control)
        progress.transition('seal_preflight', phase_id=None, completed_phases=len(specs))
        _paged_measurements(root, values, retained_pages)
        for value in values.values():
            for measured in (value['path'], value['load'], *value['material']):
                if any(digest(path) != sha for path, sha in measured['input_sha256'].items()):
                    raise ValueError('Native model or reference changed during preflight')
        files = {name: binding(candidate/name) for name in
                 ('reference.npz', 'model.mjb', 'BINDINGS.json', 'INITIALIZATION.npz', 'INITIALIZATION.json', 'protocol.json')}
        if (candidate/'RECONSTRUCTED_BACKGROUND.json').is_file():
            files['RECONSTRUCTED_BACKGROUND.json'] = binding(candidate/'RECONSTRUCTED_BACKGROUND.json')
            if (candidate/'BACKGROUND_BINDINGS.json').is_file():
                files['BACKGROUND_BINDINGS.json'] = binding(candidate/'BACKGROUND_BINDINGS.json')
            files['ASSETS.json'] = binding(candidate/'ASSETS.json')
        summaries = {phase:summaries[phase] for phase in phases}
        record = dict(id=sid, candidate=state, parent=parent, trial_inputs=files,
                      summary=summaries, physical_conflicts=blocks, changes=changes,
                      responds_to=plan.get('responds_to'),
                      intent=binding(root/'INTENT.json'), measurements=binding(root/'MEASUREMENTS.json'))
        record['measurement_runtime'] = self._measurement_runtime()
        if retained:
            record.update(coverage_extension=extension_id, reused_witness_phases=list(retained_pages))
        if intent.get('adopted_control_windows'):
            record['adopted_control_probes'] = [row['probe_id'] for row in intent['adopted_control_windows']]
        dump(root/'PREFLIGHT.json', record)
        self.plans[sid] = record
        self.pending = record
        self._save_state()
        progress.finish('completed')
        return self._preflight_feedback(record)

    def _preflight_feedback(self, record):
        missing = sorted(set(self.source_phases) - set(record['summary']))
        next_step = 'Choose a local probe or full control execution. Inspect measured conflicts and source comparisons as needed.'
        command_only = bool(record['changes']) and all(row['channel'] == 'command' for row in record['changes'])
        return dict(unplanned_source_phases=missing, full_replay_missing_phases=[], preflight_id=record['id'], candidate_reference_version=record['candidate']['reference_version'],
                    measurements=record['summary'], changes=record['changes'],
                    **({'adopted_control_probes': record['adopted_control_probes'],
                        'reused_witness_phases': record.get('reused_witness_phases', [])}
                       if record.get('adopted_control_probes') else {}),
                    registered_camera_tool=dict(name='inspect_registered_source_view',
                        arguments=[dict(preflight_id=record['id'], phase_id=name)
                                   for name in record['summary']]),
                    physical_conflicts=record['physical_conflicts'],
                    target_probe_tool=dict(name='probe_operation_control_window', preflight_id=record['id'],
                        purpose='Measure a focused object response and its actual load when it can change the control decision.'),
                    hand_load_evidence={phase: summary['load'].get('contact_evidence', {})
                                        for phase, summary in record['summary'].items()},
                    **({'responds_to':record['responds_to']} if record.get('responds_to') else {}),
                    preview_state='retained_reference_qpos_with_revised_controls' if command_only else 'candidate_reference_qpos',
                    next=next_step)

    def objective_mode(self):
        return 'optimize_success' if self.first_action_success else 'complete_object_action'

    def current(self):
        from .operation_control_probe_view import recent
        from .operation_control_probe_view import witness_handle

        covered = set(self.pending.get('summary', ())) if self.pending else set()
        recent_checks=recent(self.root,self.pending,limit=6)
        current_rows=[]
        failed=set()
        for row in recent_checks:
            problems=[x['check'].get('source_check_id') for x in row['local_checks'] if not x['supported']]
            failed.update(x['check']['phase_id'] for x in row['local_checks'] if not x['supported'])
            current_rows.append(dict(phase_id=row['phase_id'],object_id=row['object_id'],
                probe_id=row['probe_id'],failed_checks=problems,
                local_checks=len(row['local_checks']),workbench_handle=witness_handle(row['probe_id']),
                **({'refinement': {k: v for k, v in row['refinement'].items() if k not in ('checks','best_misses')}}
                   if row.get('refinement') else {})))
        missing=[name for name in self.source_phases if name not in covered]
        clock=[{k:p[k] for k in ('id','time_s','frame_range') if k in p} for p in self.source_phases.values()]
        next_failure=next((phase for phase in self.source_phases if phase in failed),None)
        navigation=dict(source_clock=clock,staged=list(phase for phase in self.source_phases if phase in covered),
            earliest_recent_measured_failure=next_failure,recent_checked_windows=current_rows,
            first_replay_missing_phase_coverage=[], unplanned_source_phases=missing,
            scope='Choose a short window or full replay. Source coverage is assessed by the owner at delivery.')
        completed = next((trial for trial in reversed(self.trials.values()) if trial.get('completed_replay')), None)
        if completed is not None:
            navigation['whole_replay_review'] = dict(
                candidate=completed['preflight_id'], execution=completed['execution_receipt'],
                tool='inspect_operation_episode', exact_call=dict(preflight_id=completed['preflight_id']),
                paired_frames_call=dict(preflight_id=completed['preflight_id'],with_source_views=True),
                next='Use the same candidate for the full chronological comparison and examine hands-to-receiver '
                     'load changes across the source node boundaries before selecting a delivery.')
        if next_failure is not None:
            witness = next(row for row in recent_checks if any(
                check['check']['phase_id']==next_failure and not check['supported'] for check in row['local_checks']))
            navigation['measured_failure_methods'] = self.failure_methods(witness, next_failure)
        return dict(objective_mode=self.objective_mode(), task_navigation=navigation,
            **({'reviewed_delivery_selection': self.reviewed_delivery}
               if getattr(self, 'reviewed_delivery_selection', None) is not None else {}),
            first_action_success=self.first_action_success['preflight_id'] if self.first_action_success else None,
            successful_baseline=self.successful_baseline['preflight_id'] if self.successful_baseline else None,
            focus_options=[f for f in REPLAY_FIELDS if self.objective_mode()=='optimize_success' or not action_policy.surface_field(f)],
            **({'recent_controls': [dict(preflight_id=p['id'], reference_version=p['candidate']['reference_version'],
                parent_version=p['parent']['reference_version']) for p in list(self.plans.values())[-6:]]} if self.plans else {}),
            parent_version=digest(self.parent/'reference.npz'),
            first_native_input_version=digest(self.original/'reference.npz'),
            compiled_start=self.initial_alignment,
            staged_preflight=self.pending['id'] if self.pending else None,
            staged_conflicts=[dict(phase_id=row['phase_id'],cause=row['cause'])
                              for row in self.pending['physical_conflicts']] if self.pending else [],
            completed_trials=[self._feedback(row) for row in self.trials.values()])

    @staticmethod
    def failure_methods(witness, phase_id):
        # Direct access to the exact stored archive and reusable computation;
        # field-level reads remain available for narrow questions.
        from .operation_control_probe_view import probe_actions
        object_id=witness['object_id']
        methods=probe_actions(witness,bool(witness.get('changed_channels')))
        result=dict(phase_id=phase_id,observed_object_id=object_id,measured_window=witness.get('window_s'))
        if 'batch_support' in methods:
            result['batch_support']=methods['batch_support']
        else:
            result['stored_probe']=methods['read_tested_edits']
        if 'keep_exact_controls' in methods:
            result['keep_exact_controls']=methods['keep_exact_controls']
        return result

    def inspect_model(self, sides, part=None):
        from .contact_iteration import _prepared
        from ..retarget.hand_model import inventory
        from ..retarget.kinematic import contact_capable_geometries
        from ..retarget.operation_contacts import geometry_roles
        from ..retarget.source_bundle import inspection_scene_context
        from .contact_iteration import compiled_object_brief

        state = self.state()
        model, _, _, _ = _prepared(state, reference_fields=())
        hands = {side: inventory(model, side) for side in sides}
        if part is not None:
            result = {}
            for side, hand in hands.items():
                if part == 'palm':
                    result[side] = dict(family=hand['family'], palm_body=model.body(hand['palm_body']).name,
                        palm_site=model.site(hand['palm_site']).name if hand['palm_site'] >= 0 else None,
                        collision_geometries=[dict(id=g, name=model.geom(g).name,
                            body=model.body(int(model.geom_bodyid[g])).name) for g in hand['palm_surfaces']])
                    continue
                joints = hand['wrist_coordinates'] if part == 'wrist' else hand['actors'][part]['joints']
                result[side] = dict(family=hand['family'], joints=[
                    dict(joint_position_edit=dict(channel='position', name=j['name']), qpos_address=j['qpos_adr'],
                         joint_unit=j['position_unit'], axis_local=j['axis_local'], joint_range=j['position_range'],
                         actuator_commands=[dict(channel='command', name=a['name'], gear=a['gear'][0],
                             control_range=a['ctrlrange'] if a['control_limited'] else None)
                             for a in j['actuators']]) for j in joints])
            return dict(reference_version=state['reference_version'], part=part, hands=result)
        scene_bindings, scene = inspection_scene_context(state['prepared'])
        roles = geometry_roles(model, scene_bindings)
        enabled=contact_capable_geometries(model)
        return dict(reference_version=state['reference_version'], hands=hands,
                    collision_geometries=[row for gid, row in roles.items()
                                          if gid in enabled],
                    object_ids=scene['tracked_reference_objects'],
                    compiled_start=self.initial_alignment,
                    compiled_objects=compiled_object_brief(model,scene_bindings),
                    passive_scene_entities=scene['estimated_environment_objects'],
                    replay_measurements=list(f for f in REPLAY_FIELDS if self.objective_mode()=='optimize_success' or not action_policy.surface_field(f)))

    def select_parent(self, trial_id):
        if self.selected:
            raise ValueError('This operation already has an independently supported replay')
        retained = self.plans.get(trial_id)
        if retained is None and trial_id is not None and trial_id not in self.trials:
            # Full-draft receipts use an evidence ID. Recover the exact retained
            # control preflight through the same source-bound input resolver.
            reference = self.resolve_case_input(f'preflight_{trial_id}_reference.npz')
            if reference is not None:
                evidence = self.resolve_case_input(f'draft_{trial_id}_EXECUTION.json')
                retained = self.plans[reference['preflight_id']]
                if evidence is None:
                    raise ValueError('No retained diagnostic evidence binds this control preflight.')
                report = json.loads(Path(evidence['path']).read_bytes())
                if report['input_sha256']['model.mjb'] != retained['trial_inputs']['model.mjb']['sha256']:
                    raise ValueError('The retained draft was executed with a different compiled model.')
        if trial_id in self.trials:
            trial = self.trials[trial_id]
            if digest(trial['result']['path']) != trial['result']['sha256']:
                raise ValueError('Retained trial result changed')
            self.parent = (Path(trial['path'])/'prepared').resolve()
        elif retained is not None:
            self._check_trial_inputs(retained, check_measurement_pages=False)
            self.parent = Path(retained['candidate']['prepared']).resolve()
        elif trial_id is not None:
            raise ValueError('Choose a retained preflight_id, exact draft evidence ID, or physical trial_id from this operation.')
        self.pending = retained if trial_id not in self.trials else None
        self._save_state()
        return self.current()

    def inspect_native_motion(self, phase_id, qpos_indices, start, count):
        from .contact_iteration import _prepared

        state = self.state()
        _, ref, _, _ = _prepared(state)
        lo, hi = self.source_phases[phase_id]['time_s']
        indices = np.flatnonzero((ref['time_s'] >= lo) & (ref['time_s'] <= hi))
        if (not 0 <= start <= len(indices) or not 1 <= count <= 120 or not 1 <= len(qpos_indices) <= 64
                or any(not 0 <= i < ref['qpos'].shape[1] for i in qpos_indices)):
            raise ValueError('Page up to 120 samples of published native coordinates from the named source phase')
        selected = indices[start:start+count]
        result = dict(reference_version=state['reference_version'], time_s=ref['time_s'][selected].tolist(),
                      qpos_indices=qpos_indices, current=ref['qpos'][np.ix_(selected, qpos_indices)].tolist(),
                      total_samples=len(indices))
        with np.load(self.parent/'reference.npz', allow_pickle=False) as parent:
            result['parent'] = parent['qpos'][np.ix_(selected, qpos_indices)].tolist()
        from .trajectory_lineage import read_original_native_coordinates
        if (self.original/'TRAJECTORY_LINEAGE.json').is_file():
            result.update(read_original_native_coordinates(self.original,ref['time_s'],selected,qpos_indices))
        return result

    def read_preflight(self, preflight_id, phase_id, section, start, count):
        if section == 'visual_evidence':
            if not self.pending or self.pending['id'] != preflight_id:
                raise ValueError('Use visual_evidence with the current staged preflight.')
            if phase_id not in self.pending['summary']:
                raise ValueError('Select one of the source phases covered by the staged control.')
            if type(start) is not int or type(count) is not int or start < 0 or not 1 <= count <= 64:
                raise ValueError('Page 1–64 visual objectives at a nonnegative offset.')
            interval = self.source_phases[phase_id]['time_s']
            batches = list(self.native_images.batches(phase_id, interval=interval))
            rows = []
            for batch in batches[start:start+count]:
                rows.append({k:batch[k] for k in ('objective_id','batch_ready_for_reasoning','missing_by_scale_group',
                           'missing_opposite_views','pending_delivery','pending_assessment','pending_source_comparison',
                           'effective_handles')})
            return dict(phase_id=phase_id, reference_version=self.pending['candidate']['reference_version'],
                        total=len(batches),rows=rows,delivery_tool='request_stage_images',
                        assessment_tool='assess_operation_contact_images')
        if section == 'physical_conflicts':
            if start < 0 or not 1 <= count <= 50:
                raise ValueError('Read 1–50 conflict records at a nonnegative offset')
            conflicts = [row for row in self.plans[preflight_id]['physical_conflicts'] if row['phase_id'] == phase_id]
            return dict(phase_id=phase_id, section=section, total=len(conflicts), rows=conflicts[start:start+count])
        seal = self.plans[preflight_id]['measurements']
        if digest(seal['path']) != seal['sha256']:
            raise ValueError('Preflight measurements changed')
        measured = json.loads(Path(seal['path']).read_text())
        if measured.get('schema') == 'native-preflight-witness-pages-v1':
            sections = measured['phases'][phase_id]['sections']
            if section == 'nearby_geometry' and section not in sections:
                return dict(status='not_requested',total=None,
                            next='Call inspect_operation_nearby_geometry on a source-bound phase and exact instance.')
            if section not in sections:
                raise ValueError('Select a measured section from '+', '.join(sections))
            return _read_measurement_page(sections[section],start,count)
        row = measured[phase_id]
        sections = ('nearby_geometry', 'contacts', 'same_hand_cross_digit_contacts', 'material')
        if section not in sections:
            raise ValueError(f'Select one of {sections} or physical_conflicts')
        if section == 'same_hand_cross_digit_contacts' and section not in row['path']:
            return dict(available=False, reason='This retained preflight predates the parent/candidate digit comparison')
        data = row['material'] if section == 'material' else row['path'][section]
        if not 0 <= start <= len(data) or not 1 <= count <= 64:
            raise ValueError('Page up to 64 retained witnesses')
        return dict(rows=data[start:start+count], total=len(data))

    def inspect_optional_nearby(self, preflight_id, phase_id, object_id, sides, window_s,
                                hypothesis, scope, start, count):
        if not isinstance(hypothesis,str) or not hypothesis.strip():
            raise ValueError('Name the hand/object relation or potential collision this calculation will distinguish')
        pending = self.plans[preflight_id]
        intent_pin = pending['intent']
        if digest(intent_pin['path']) != intent_pin['sha256']:
            raise ValueError('The selected native intent changed')
        intent = json.loads(Path(intent_pin['path']).read_text())
        phase = self.source_phases.get(phase_id)
        if phase is None:
            raise ValueError('Select a source phase from this operation')
        specs = {row['phase_id']:row for row in intent['plan']['phases']}
        active = specs.get(phase_id)
        # A retained diagnostic can cover the source clock without submitting
        # a revision plan. The signed object goal then supplies the same scope.
        objects = ({active['object_id'], *active.get('other_active_objects', [])}
                   if active is not None else set((phase.get('object_goal') or {}).get('entities', ())))
        if object_id not in objects:
            raise ValueError('Select an exact active object from the retained source phase')
        a,b = phase['time_s']
        lower,upper = window_s
        if not a <= lower <= upper <= b:
            raise ValueError('Select inspection bounds on the retained source phase clock')
        self._check_trial_input_identity(pending)
        state = pending['candidate']
        measured_input = dict(candidate=state, phase_id=phase_id, sides=sides,
                              object_id=object_id,window_s=window_s,scope=scope)
        query = identity(measured_input)
        root = Path(intent_pin['path']).parent/'nearby_requests'/query
        stored = root/'RESULT.json'
        if not stored.is_file():
            value = inspect_nearby_geometry(state,sides,object_id,window_s,scope)
            if any(digest(name) != signature for name,signature in value['input_sha256'].items()):
                raise ValueError('The candidate changed during its optional geometry observation')
            root.mkdir(parents=True,exist_ok=True)
            details = _write_measurement_pages(root,'geometry',value.pop('rows'))
            dump(stored,dict(query=measured_input,evidence=value,detail=details))
        saved = json.loads(stored.read_text())
        if saved['query'] != measured_input or any(digest(name) != signature for name,signature
                                                  in saved['evidence']['input_sha256'].items()):
            raise ValueError('Retained optional geometry observation changed')
        return dict(preflight_id=preflight_id,phase_id=phase_id,hypothesis=hypothesis,
                    **saved['evidence'],evidence=binding(stored),
                    **_read_measurement_page(saved['detail'],start,count))

    @staticmethod
    def _check_trial_input_identity(pending):
        from agent_retarget.common import verified_digest
        for file in pending['trial_inputs'].values():
            if verified_digest(file['path']) != file['sha256']:
                raise ValueError('Selected compiled model or reference no longer matches the sealed candidate')

    def _check_trial_inputs(self, pending, *, check_measurement_pages=True):
        proofs = [pending['intent'], pending['measurements'], *pending['trial_inputs'].values()]
        measurement_path = Path(pending['measurements']['path'])
        # Legacy monolithic reports remain a valid evidence format.
        if check_measurement_pages and (pending.get('measurement_runtime')
                                        or (measurement_path.parent/'measurement_pages').is_dir()):
            index = json.loads(measurement_path.read_text())
            if index.get('schema') == 'native-preflight-witness-pages-v1':
                proofs.extend(item for phase in index['phases'].values()
                              for section in phase['sections'].values() for item in section['pages'])
            elif (measurement_path.parent/'measurement_pages').is_dir():
                raise ValueError('Invalid preflight measurement page metadata')
        intent = json.loads(Path(pending['intent']['path']).read_text())
        proofs.append(intent['source_card'])
        for values in intent['source_rgb'].values():
            for evidence in values:
                proofs.extend([evidence['request'], evidence['original_rgb']])
                handle = evidence['record']['image_handle']
                if digest(self.paths([handle])[0]) != evidence['record']['image_sha256']:
                    raise ValueError('The actual received source display changed')
        for values in intent['cited_calculations'].values():
            proofs.extend(values)
            for calculation in values:
                read_evidence(self.root/'calculations', Path(calculation['path']).stem)
        for values in intent.get('workbench_evidence', {}).values():
            for finding in values:
                proofs.extend(finding['seals'])
        if any(digest(row['path']) != row['sha256'] for row in proofs):
            raise ValueError('Trial inputs or evidence changed after preflight')
        return intent

    def replay_by_purpose(self, preflight_id, purpose, observe=None,
                          recommendation=None, visual_checks=None, through_phase_id=None):
        """Choose the existing amount of physics by the original Agent's intent."""
        if purpose == 'explore_window':
            if not observe or 'window_s' not in observe:
                raise ValueError('For explore_window supply observe phase_id, object_id and window_s.')
            trial = self.trials.get(preflight_id)
            if trial and trial.get('completed_replay'):
                from .operation_episode_evidence import read_support_transfer
                value = read_support_transfer(trial, observe['object_id'], observe['window_s'], ['left','right'],
                                              [observe['relative_to']] if observe.get('relative_to') else [])
            else:
                value = self.probe_control_window(preflight_id=preflight_id, phase_id=observe['phase_id'],
                    object_id=observe['object_id'], window_s=observe['window_s'], through_phase_id=through_phase_id,
                    relative_to=observe.get('relative_to'))
            return dict(value, replay_purpose=purpose, delivery_replay=False)
        if purpose == 'explore_full':
            value = self.run_draft_diagnostic(preflight_id=preflight_id, observe=observe)
            return dict(value, replay_purpose=purpose, delivery_replay=False)
        if purpose != 'delivery' or not (recommendation or '').strip():
            raise ValueError('For delivery name the retained candidate and briefly state its observed physical effect and what the whole replay should establish.')
        # The host does not score the recommendation, impose a window check,
        # require pictures, or create another review role.
        value = self.execute(preflight_id, visual_checks=visual_checks,
                             owner_recommendation=recommendation)
        return dict(value, replay_purpose=purpose, owner_recommendation=recommendation)

    @timed("dynamics.execute_candidate")
    def execute(self, preflight_id, visual_checks=None, owner_recommendation=None):
        import os

        from .native_dynamics import _replay_state
        from ..retarget.operation_contacts import cross_digit_contact_witnesses, motion_check_limits, motion_check_witness

        if preflight_id in self.trials:
            return self._feedback(self.trials[preflight_id], include_terminal=True)
        record = self.plans.get(preflight_id)
        if record is None:
            raise ValueError('Choose a retained preflight ID from this case.')
        intent = self._check_trial_inputs(record, check_measurement_pages=False)
        specs = intent['plan']['phases']
        expected = {spec['phase_id'] for spec in specs}
        visual_checks = list(visual_checks or ())
        received_views = {}
        for row in visual_checks:
            pid = row['phase_id']
            if pid not in self.source_phases or pid in received_views or not row['native_handles']:
                raise ValueError('Cite one set of received views for each submitted source phase.')
            phase = self.source_phases[pid]
            views = [self._received(h, phase, native=True, expected_state=record['candidate']) for h in row['native_handles']]
            for view in views:
                evidence = view['record']
                if (evidence.get('reference_version', evidence.get('preflight_reference_sha256')) != record['candidate']['reference_version']
                        or evidence.get('probe_id') and not evidence.get('matches_staged_controls')):
                    raise ValueError('Use the actual image receipts matching these staged controls.')
            received_views[pid] = views
        prepared = Path(record['candidate']['prepared'])
        version = record['candidate']['reference_version']
        root = self.root/'replays'/preflight_id
        local_receipts = {item['phase_id']: item['probe'] for item in intent.get('adopted_control_windows', [])}
        phases = {pid: phase['time_s'] for pid, phase in self.source_phases.items()}
        trial_input = dict(preflight=binding(Path(record['intent']['path']).with_name('PREFLIGHT.json')),
                           visual_checks=visual_checks, received_native_views=received_views)
        if owner_recommendation is not None:
            trial_input['owner_recommendation'] = owner_recommendation
        if local_receipts:
            trial_input['object_control_windows'] = local_receipts
        from .native_exploration import execute_or_restore
        report = execute_or_restore(root, prepared, Path(self.source['bundle']), self.protocol, phases,
                                    intent['plan'].get('contact_relations', []), motion_check_limits(specs),
                                    trial_input, self.draft_diagnostic_folder(record,retained=True), self.trials.values(),
                                    source_card=self.operation.binding)
        result_file = root/'NATIVE_DYNAMICS_RESULT.json'
        run = json.loads(result_file.read_text()) if result_file.is_file() else dict(execution=report, source_review=None)
        if run['execution'] != report:
            raise ValueError('Execution report differs from retained native result')
        dump(result_file, run)
        parent_path = self.parent.resolve()
        previous = next((trial for trial in reversed(self.trials.values())
                         if (Path(trial['path'])/'prepared').resolve() == parent_path), None)
        checked, measured, phase_samples, phase_tracking, phase_scopes = {}, {}, {}, {}, {}
        score_ref = report.get('object_surface_metrics')
        surface_report = None
        if score_ref:
            scores_path = root/'execution'/score_ref['file']
            if digest(scores_path) != score_ref['sha256']:
                raise ValueError('Object surface metrics do not match this physical replay')
            surface_report = json.loads(scores_path.read_text())
        score_windows, dependency_scores = {}, {}
        contacts_path = root/'execution'/'OPERATION_CONTACTS.json'
        pairs = json.loads(contacts_path.read_text()) if contacts_path.is_file() else None
        complete = report['full_source_coverage'] and report['independently_replayed'] and not report.get('failure')
        if complete:
            replay = _replay_state(root)
            if pairs is None:
                raise ValueError('Completed replay is missing its contact measurements.')
            measure_window = None
            for spec in specs:
                phase = spec['phase_id']
                try:
                    if measure_window is None:
                        measure_window = execution_window_reader(replay)
                    reading = measure_window(spec['object_id'], spec['side'], phases[phase],
                                                component_joint=spec.get('component_joint'))
                    measured[phase] = reading['measurements']
                    contributors = [reading]
                    for side in dict.fromkeys(spec.get('other_sides', [])):
                        if side != spec['side']:
                            contributors.append(measure_window(spec['object_id'], side, phases[phase]))
                    forces = [r['measurements'].get('mean_acting_hand_upward_N') for r in contributors]
                    if all(force is not None for force in forces):
                        measured[phase]['mean_planned_hands_upward_N'] = sum(forces)
                    # Exact microstep material runs, independent of endpoint sampling and finger identity.
                    material=next((r['runs'] for r in pairs.get('hand_material_runs',()) if r['phase_id']==phase
                                   and r['object_id']==spec['object_id']),None)
                    if material:
                        hands={spec['side'],*spec.get('other_sides',[])}
                        total=sum(r['steps'] for r in material)
                        loaded=gap=longest=0
                        for r in material:
                            if any(p[0] in hands for p in r['pairs']):
                                loaded+=r['steps'];gap=0
                            else:
                                gap+=r['steps'];longest=max(longest,gap)
                        if total:
                            measured[phase]['planned_hand_loaded_solver_fraction']=loaded/total
                            first,last=material[0]['first_source_time_s'],material[-1]['last_source_time_s']
                            if total>1:
                                measured[phase]['longest_planned_hand_solver_gap_s']=longest*(last-first)/(total-1)
                    reading['other_hand_measurements'] = [entry['measurements'] for entry in contributors[1:]]
                    phase_samples[phase] = reading['rows']
                    phase_tracking[phase] = [entry['palm_tracking_peak'] for entry in contributors]
                    dump(root/f'{identity(phase)[:16]}_EXECUTION_MEASURES.json', _plain(reading))
                except ValueError as error:
                    measured[phase] = dict(unavailable=str(error))
                active = [row for row in pairs['pairs'] if row['phase_id'] == phase]
                measured[phase]['same_hand_cross_digit_contacts'] = cross_digit_contact_witnesses(pairs, phase, limit=4)
                if spec.get('grasp_checks'):
                    from .native_instance_identity import measured_grasp_instances
                    resolved = {(row['hand'],row['entity_id']):row['instance_ids']
                                for row in intent.get('resolved_grasp_instances',{}).get(phase,())}
                    grasps = [record for grasp in spec['grasp_checks']
                              for record in measured_grasp_instances(grasp,
                                  resolved.get((grasp['hand'],grasp['entity_id']),[grasp['entity_id']]),active)]
                    measured[phase]['source_grasp_contacts'] = grasps
                unwanted = ('avoid', 'outside_intended_region')
                responses = intent.get('resolved_passive_responses',{}).get(phase,[])
                responding_ids = {row['instance_id'] for row in responses}
                excluded = {spec['object_id'], *spec.get('other_active_objects', []), *responding_ids}
                phase_scopes[phase] = dict(
                    object_id=spec['object_id'], side=spec['side'],
                    other_sides=sorted(set(spec.get('other_sides', []))),
                    component_joint=spec.get('component_joint'),
                    other_active_objects=sorted(set(spec.get('other_active_objects', []))),
                    passive_responses=sorted(responding_ids),
                    contact_relations=[r for r in intent['plan'].get('contact_relations', [])
                                       if r['phase_id'] == phase])
                phase_motion = [row for row in pairs['object_motion'] if row['phase_id'] == phase]
                neighbors = [row for row in phase_motion if row['object_id'] not in excluded]
                if responses:
                    measured[phase]['source_expected_responses'] = dict(assignments=responses,
                        actual=[row for row in phase_motion if row['object_id'] in responding_ids],
                        scope='Observed responsive objects retain independent source review and their full measured '
                              'motion. Compare them with the named source event and responsive peers.')
                measured[phase].update(avoid_contact_pairs=sum(row['relation'] in unwanted for row in active),
                    peak_avoid_normal_force_N=max((row['peak_force']['normal_force_N'] for row in active
                                                  if row['relation'] in unwanted), default=0.),
                    peak_incidental_object_translation_m=max((row['peak_translation_m'] for row in neighbors), default=0.),
                    peak_incidental_object_rotation_rad=max((row['peak_rotation_rad'] for row in neighbors), default=0.))
                measured[phase]['incidental_object_scope'] = dict(
                    active=[spec['object_id'],*spec.get('other_active_objects',[])],
                    expected_passive_responses=sorted(responding_ids),
                    observed=sorted(neighbors,key=lambda row:row['peak_translation_m'],reverse=True))
                reference_object=spec.get('reference_object_id') or (spec.get('object_response_decision') or {}).get('reference_object_id')
                if reference_object:
                    related=[r for r in active if {g.get('object_id') for g in r['geometries']} >= {spec['object_id'],reference_object}]
                    measured[phase]['object_reference_contact_normal_impulse_Ns']=sum(r['normal_impulse_Ns'] for r in related)
                    measured[phase]['object_reference_contact_peak_force_N']=max((r['peak_force']['normal_force_N'] for r in related),default=0.)
                intended = [row['peak_tangent_speed']['relative_tangent_speed_m_s'] for row in active
                            if row['relation'] == 'intended']
                if intended:
                    measured[phase]['peak_intended_contact_tangent_speed_m_s'] = max(intended)
                scored_instances = sorted({spec['object_id'], *spec.get('other_active_objects', []), *responding_ids})
                previous_scores = (previous or {}).get('object_surface_scores', {}).get(phase, {})
                score_windows[phase] = {
                    oid: objective_score(surface_report, oid, phases[phase], previous_scores.get(oid))
                    for oid in scored_instances}
                primary_scores = score_windows[phase][spec['object_id']]
                if primary_scores['status'] == 'measured':
                    for window in ('mean', 'terminal'):
                        measured[phase].update({f'object_surface_{window}_{key}': primary_scores[window][key]
                                                for key in METRIC_NAMES})
                # Inspect entry to the next node involving the same semantic entity, even if it was not edited.
                following = None
                if surface_report:
                    current_node = self.operation.phases[phase]
                    entities = set(current_node['entity_ids'])
                    target = spec.get('measurement_entity_id') or spec['object_id']
                    if target in entities:
                        entities = {target}
                    following = min((candidate for candidate in self.operation.phases.values()
                                     if candidate['start'] > current_node['start'] and
                                     candidate['start'] >= current_node['end'] and
                                     set(candidate['entity_ids']) & entities),
                                    key=lambda candidate: candidate['start'], default=None)
                if following:
                    next_phase = following['id']
                    start = self.source_phases[next_phase]['time_s'][0]
                    entry_end = min(following['start'] + 2, following['end'])
                    entry = [start, self.raw[entry_end]['time_s']]
                    prior_entry = (previous or {}).get('next_dependency_surface_scores', {}).get(phase, {})
                    dependency_scores[phase] = dict(phase_id=next_phase, window_s=entry, scores={
                        oid: objective_score(surface_report, oid, entry, prior_entry.get('scores', {}).get(oid))
                        for oid in scored_instances})
                checked[phase] = _verdicts(spec['checks'], measured[phase])
                for check in checked[phase]:
                    check.update(motion_check_witness(check, neighbors))
            self._check_terminal_loads(intent, specs, pairs, checked, measured)
        failures = self._failure_windows(phases, checked, run, phase_samples, pairs,
                                         require_source=run['source_review'] is not None)
        done = bool(complete and report['physical_valid'] and run['source_review']
            and run['source_review']['outcome'] == 'preserved' and not failures)
        objective_review_pending = bool(
            done and os.environ.get('DEX_RUA_LIVE_RUNTIME') == '1'
            and any(item['status'] == 'measured' for scores in score_windows.values() for item in scores.values()))
        row = dict(preflight_id=preflight_id, reference_version=version, path=str(root),
            result=binding(result_file), trial_input=binding(root/'TRIAL_INPUT.json'),
            contact_report=dict(path=str(contacts_path), sha256=report['input_sha256']['OPERATION_CONTACTS.json']) if complete else None,
            operation_phase_index=report.get('operation_phase_index') if complete else None,
            execution_receipt=binding(root/'execution/EXECUTION.json') if complete else None,
            phase_measurement_files=[binding(path) for path in sorted(root.glob('*_EXECUTION_MEASURES.json'))],
            source_review=binding(root/'source_review/SOURCE_REVIEW.json') if run['source_review'] else None,
            completed_replay=bool(complete), physical_valid=bool(report['physical_valid']),
            phase_results=checked, measurements=measured, phase_tracking=phase_tracking,
            phase_measurement_scope=phase_scopes,
            object_surface_metrics=score_ref, object_surface_scores=score_windows,
            next_dependency_surface_scores=dependency_scores,
            earliest_failure=failures[0] if failures else None,
            contact_overview=[dict(phase_id=p['phase_id'], geometries=p['geometries'], relation=p['relation'],
                                   source_time_s=p['first']['source_time_s'], normal_impulse_Ns=p['normal_impulse_Ns'])
                              for p in sorted(pairs['pairs'], key=lambda p: -p['normal_impulse_Ns'])
                              if p['relation'] in ('avoid', 'unclassified', 'outside_intended_region')][:12]
                              if complete else [],
            review_outcome=(run['source_review'] or {}).get('outcome'),
            action_completed=done, objective_review_pending=objective_review_pending, ready=done and not objective_review_pending)
        if complete and run['source_review'] is None:
            row['owner_source_assessment'] = dict(pending_phases=list(self.source_phases),
                physical_blocker=row['earliest_failure'],
                next='Inspect this replay in the same role and record phase findings with record_operation_source_assessment.')
        row['preflight_observations'] = dict(physical_conflicts=record['physical_conflicts'],
            reviewed_phases=list(received_views), planned_phases=sorted(expected))
        row['experiment'] = trial_question_outcome(intent['plan'], checked, row['earliest_failure'])
        decisions = link_object_response_decisions(intent, checked, measured,
                                   row['object_surface_scores'], row['next_dependency_surface_scores'])
        if decisions:
            for phase,recorded_decision in decisions.items():
                recorded_decision['short_window']=local_receipts.get(phase)
            row['object_response_decisions'] = decisions
            if complete:
                measure_object_decision_after(root, version, intent, decisions,
                                              self.root/'calculations', self.source_phases)
            if row['experiment']['phase_id'] in decisions:
                row['experiment']['object_response_decision'] = decisions[row['experiment']['phase_id']]
        if uses := intent.get('workbench_evidence', {}).get(row['experiment']['phase_id']):
            row['experiment']['workbench_evidence'] = [
                {key: evidence[key] for key in ('job', 'basis', 'finding', 'informs')} for evidence in uses]
        reviewed = ((run.get('source_review') or {}).get('review') or {}).get('findings', [])
        phase_ids = list(self.source_phases)
        row['visual_rechecks'] = {phase_ids[f['interval_id']]: f['verdict'] for f in reviewed
                                  if f['verdict'] != 'preserved'}
        row['action_phase_status']=action_policy.action_phase_status(row,phases)
        from .native_parent_regression import compare as compare_parent_surfaces, compare_failed_object_goal
        mode=self.objective_mode()
        successful=self.successful_baseline
        scorer=successful if mode=='optimize_success' else None
        parent_surface=None
        if scorer and done and (parent_ref:=scorer.get('object_surface_metrics')):
            parent_metrics=Path(scorer['path'])/'execution'/parent_ref['file']
            if digest(parent_metrics)!=parent_ref['sha256']:
                raise ValueError('Retained successful baseline surface measurements changed')
            parent_surface=json.loads(parent_metrics.read_text())
        protection=compare_parent_surfaces(parent_surface,surface_report if complete and report['physical_valid'] else None,phases)
        comparison_parent=previous
        if previous and action_policy.failure_is_score(previous.get('earliest_failure')):
            status=action_policy.action_phase_status(previous,phases)
            comparison_parent=dict(previous,earliest_failure=dict(
                phase_id=next((p for p,v in status.items() if v!='measured_supported'),None)))
        goal_comparison=compare_failed_object_goal(comparison_parent,row,phases) if not done else None
        physical_regression=earlier_physical_regression(previous,row,phases) if not done else None
        decision=action_policy.parent_action_decision(previous,row,phases,mode,protection,
            physical_regression,goal_comparison,successful)
        row['parent_promotion_review']=dict(protection,object_action=decision,
            failed_object_goals=goal_comparison)
        if complete and row.get('owner_source_assessment') and successful:
            row['baseline_comparison'] = self._compare_owner_candidate(row, include_surfaces=False)
        if decision['retain_reason']:
            if row.get('owner_source_assessment') and row['earliest_failure'] is None and successful:
                decision['retain_reason'] = 'Keep the verified baseline while this replay awaits the owner source decision'
            retained=successful if mode=='optimize_success' and successful else previous
            if retained:
                row['parent_retained']=dict(reason=decision['retain_reason'],parent_preflight_id=retained['preflight_id'],
                    parent_reference_version=retained['reference_version'],object_action=decision,
                    next='Keep this exploratory trial. Resume from the verified object-action parent or explicitly investigate this branch.')
                if mode=='optimize_success':
                    self.parent=Path(retained['path'])/'prepared'
            row['ready']=False
            row['objective_review_pending']=False
        if done:
            if not self.first_action_success:
                self.first_action_success=row
                self.successful_baseline=row
            elif not decision['retain_reason']:
                self.successful_baseline=row
        dump(root/'OPERATION_ROUND.json', row)
        self.trials[preflight_id] = row
        if complete and row.get('owner_source_assessment'):
            self._reuse_owner_source_prefix(previous, row)
            self._restore_owner_source(row)
        if not row.get('parent_retained'):
            self.parent = prepared
        self.pending = None
        if row['ready']:
            self.selected = row
        self._save_state()
        return self._feedback(row, include_terminal=True)

    def _check_terminal_loads(self, intent, specs, contacts, checked, measured):
        from .terminal_evidence import judge_terminal_load, observed_end_holds

        by_phase = {spec['phase_id']: spec for spec in specs}
        indexed = {(row['phase_id'], row['object_id']): row['runs']
                   for row in contacts.get('hand_material_runs', ())}
        for phase, overview in self.source_phases.items():
            if overview['frame_range'][1] != len(self.raw)-1:
                continue
            node = self.operation.node(phase, ('dynamics',))['phase']
            observed = observed_end_holds(node)
            grasps = {(g['hand'], g['entity_id']): g
                      for g in by_phase.get(phase, {}).get('grasp_checks', [])}
            resolved = {(g['hand'], g['entity_id']): g['instance_ids']
                        for g in intent.get('resolved_grasp_instances', {}).get(phase, ())}
            explicit = {key for key, grasp in grasps.items() if grasp.get('terminal_load')}
            for hand, entity in sorted(observed | explicit):
                key = (hand, entity)
                grasp = grasps.get(key, {})
                rule = grasp.get('terminal_load') or dict(expect='loaded', basis_kind='source_observation',
                    basis='Maintained grip witnessed at cutoff. Test for a loaded named hand surface.')
                for instance in resolved.get(key, [entity]):
                    verdict = judge_terminal_load(indexed.get((phase, instance)), hand=hand,
                        hand_geometries=grasp.get('hand_geometries', ()), rule=rule,
                        end_time=overview['time_s'][1], instance_id=instance)
                    diagnostics = measured.setdefault(phase, {}).setdefault('terminal_contact_diagnostics', [])
                    diagnostics.append(dict(verdict, source_entity=entity))
                    if rule['basis_kind'] == 'physical_objective':
                        functional = judge_terminal_load(indexed.get((phase, instance)), hand=hand,
                            hand_geometries=(), rule=rule, end_time=overview['time_s'][1],
                            instance_id=instance, object_contact=True)
                        checked.setdefault(phase, []).append(dict(functional, source_entity=entity))

    def _failure_windows(self, phases, checks, run, phase_samples, contacts, *, require_source=True):
        report = run['execution']
        rows = []
        for phase, values in checks.items():
            for row in action_policy.direct_checks(values):
                if row['finding'] == 'supported':
                    continue
                sample_field = row['field'][len('peak_'):] if row['field'].startswith('peak_') else None
                witness = next((sample for sample in phase_samples.get(phase, [])
                    if 'max' in row and sample_field in sample and sample[sample_field] > row['max']), None)
                finding = dict(phase_id=phase, source_time_s=None, source_window_s=list(phases[phase]),
                               time_basis='source_phase_interval', kind=row['finding'], measurement=row)
                if crossing := row.get('first_exceedance'):
                    finding.update(source_time_s=crossing['source_time_s'], time_basis=crossing['source'],
                                   sample_value=crossing['value'], object_id=crossing['object_id'])
                elif witness:
                    finding.update(source_time_s=witness['time_s'], time_basis='independent_control_endpoint',
                                   sample_value=witness[sample_field])
                rows.append(finding)
        if contacts:
            rows.extend(dict(phase_id=pair['phase_id'], source_time_s=pair.get('first_loaded_source_time_s'),
                             source_window_s=phases.get(pair['phase_id']), time_basis=(
                                 'independent_solver_sample' if pair.get('first_loaded_source_time_s') is not None
                                 else 'source_phase_interval'), kind='unintended_pair', evidence=pair)
                        for pair in contacts['pairs'] if (pair['relation'] == 'avoid' or
                            (pair['relation'] == 'outside_intended_region' and
                             not any(g.get('hand') for g in pair['geometries'])))
                        and pair['peak_force']['normal_force_N'] > 0)
        if review := run['source_review']:
            for finding in (review.get('review') or {}).get('findings', []):
                if finding['verdict'] != 'preserved':
                    phase = list(self.source_phases.values())[finding['interval_id']]
                    rows.append(dict(phase_id=phase['id'], source_window_s=list(phase['time_s']),
                                     source_time_s=None, time_basis='reviewed_source_phase',
                                     kind='source_review', evidence=finding))
        if not report['physical_valid']:
            from .native_exploration import physical_findings
            for finding in physical_findings(report):
                span = finding.get('first_measured', {}).get('source_window_s')
                rows.append(dict(kind='physical_measurement', source_window_s=span,
                                 source_time_s=span[1] if span else None, measurement=finding))
        if (not report['physical_valid'] or
                (require_source and (not run['source_review'] or run['source_review']['outcome'] != 'preserved'))):
            rows.append(dict(source_time_s=None, kind='replay_or_source_review', failure=report.get('failure'),
                             physical_valid=report['physical_valid'],
                             review_outcome=(run['source_review'] or {}).get('outcome')))
        def order(row):
            window = row.get('source_window_s')
            time = row['source_time_s']
            return (window[0] if window else time if time is not None else float('inf'),
                    time if time is not None else float('inf'))
        return sorted(rows, key=order)

    def _owner_terminal_gt_feedback(self, row):
        from .operation_episode_evidence import read_pose_alignment
        from .terminal_gt_backtrace import phase_specs, brief
        key = identity([row['execution_receipt'], self.operation.binding, 'owner-gt-spec-v1'])
        cache = getattr(self, '_owner_gt_pose_cache', {})
        if key not in cache:
            report_path = Path(row['path'])/'execution/EXECUTION.json'
            if binding(report_path) != row['execution_receipt']:
                raise ValueError('Actual replay receipt changed.')
            report = json.loads(report_path.read_bytes())
            pose = read_pose_alignment(row, report, phase_specs(self.operation))
            trace = brief(pose.get('terminal_gt_backtrace', dict(status=pose.get('kind'))), row['preflight_id'])
            cache[key] = dict(status=trace.get('status'), terminal_gt_backtrace=trace,
                actual_final_state=pose.get('actual_final_state', {}), new_simulation_steps=0)
            if len(cache)>3:
                cache.pop(next(iter(cache)))
            self._owner_gt_pose_cache = cache
        return cache[key]

    def _feedback(self, row, *, include_terminal=False):
        feedback = {key: row[key] for key in ('preflight_id', 'reference_version', 'completed_replay',
            'physical_valid', 'phase_results', 'measurements', 'earliest_failure', 'contact_overview',
            'review_outcome', 'ready')}
        if row['completed_replay']:
            feedback['observation_source'] = dict(kind='independent_replay', preflight_id=row['preflight_id'])
        for key in ('visual_rechecks', 'owner_source_assessment', 'independent_review_deferred', 'parent_retained', 'experiment',
                    'object_surface_scores', 'next_dependency_surface_scores', 'objective_review_pending', 'objective_decision',
                    'source_reassessment', 'action_completed','action_phase_status','object_response_decisions','baseline_comparison'):
            if row.get(key):
                feedback[key] = row[key]
        if self.objective_mode()=='complete_object_action':
            feedback=action_policy.strip_metric_feedback(feedback)
            if action_policy.surface_field((row.get('experiment') or {}).get('field')):
                feedback.pop('experiment',None)
            if action_policy.failure_is_score(row.get('earliest_failure')):
                status=action_policy.action_phase_status(row,{k:v['time_s'] for k,v in self.source_phases.items()})
                failed=next((p for p,v in status.items() if v!='measured_supported'),None)
                feedback['earliest_failure']=dict(phase_id=failed,kind='object_action_unresolved',
                    next='Read the source node and actual object motion/load; historical score mismatch alone is not an action failure.')
            if feedback.get('parent_retained',{}).get('reason')=='Whole-episode object surface regression':
                feedback.pop('parent_retained')
        feedback['objective_mode']=self.objective_mode()
        if include_terminal and row.get('completed_replay'):
            review = self._owner_gt_review(row)
            feedback['owner_gt_review'] = review
        return feedback

    def _reassessed_trial(self, row, review_path):
        """Reapply the original physical checks to a distinct independent semantic decision."""
        from .native_dynamics import verify_replay_pair

        root = Path(row['path'])
        old = row['source_review']
        review_path = Path(review_path).resolve()
        if not (row['completed_replay'] and row['physical_valid'] and old and
                row.get('review_outcome') in ('violated', 'undetermined','incomplete')):
            raise ValueError('Reassessment needs a completed physical replay and a retained nonpassing independent source review.')
        old_path = Path(old['path'])
        if digest(old_path) != old['sha256'] or review_path == old_path.resolve():
            raise ValueError('Keep the original source review sealed and use a distinct review result.')
        prior = json.loads(old_path.read_bytes())
        review = json.loads(review_path.read_bytes())
        if prior.get('status') != 'stage_complete':
            from .source_review_budget import verify_completed_reassessment
            verify_completed_reassessment(old_path,review_path,Path(self.source['manifest']),root,self.operation.binding)
        if review.get('status') != 'stage_complete' or review.get('outcome') != 'preserved' or review.get('passed') is not True:
            raise ValueError('The new independent reviewer has not accepted the original execution.')
        inputs = review['input_sha256']
        if inputs.get(str(old_path.resolve())) != old['sha256']:
            raise ValueError('The new independent review does not bind its original negative decision.')
        for name in ('EXECUTION.json', 'model.mjb', 'execution.npz', 'protocol.json'):
            path = (root/'execution'/name).resolve()
            if inputs.get(str(path)) != digest(path) or prior['input_sha256'].get(str(path)) != digest(path):
                raise ValueError(f'Reassessment changed actual replay {name}.')
        card = self.operation.binding
        if inputs.get(str(Path(card['path']).resolve())) != card['sha256']:
            raise ValueError('Reassessment changed the reviewed source task card.')
        manifest = Path(self.source['manifest']).resolve()
        if inputs.get(str(manifest)) != digest(manifest):
            raise ValueError('Reassessment changed the reviewed source observations.')
        for filename, signature in inputs.items():
            from .perception import digest as verified_digest
            if verified_digest(filename) != signature:
                raise ValueError('Independent reassessment input changed: '+str(Path(filename).name))
        session = review_path.parent/'session/SESSION.json'
        if digest(session) != review['session_sha256']:
            raise ValueError('Independent reassessment role session differs from its review.')
        state = json.loads(session.read_bytes())
        if (state.get('stage') != 'reference.source_review' or state.get('status') != 'stage_complete'
                or not state.get('rounds') or state['rounds'][-1].get('accepted_by_host') is not True
                or state.get('value') != review['review']):
            raise ValueError('The independent reassessment was not accepted by its original role host.')
        from .session_continuation import round_folder
        from agent_retarget import decision_call
        last = state['rounds'][-1]
        folder = round_folder(session.parent, last['round'])
        model, program = folder/'model', folder/'program'
        decision = decision_call.audit_provenance(model, json.loads((model/'call.json').read_bytes()))
        program_result = json.loads((program/'RESULT.json').read_bytes())
        if (program_result != last['execution'] or decision['program'] != last['program']
                or digest(program/'program.py') != program_result['program_sha256']):
            raise ValueError('The independent review is not the recorded paid model/program result.')
        promotion=row.get('parent_promotion_review') or {}
        if promotion.get('regressions') and promotion.get('object_action',{}).get('surface_is_promotion_gate'):
            raise ValueError('Reassessment cannot override a recorded regression against an already independently successful candidate.')
        original_result = Path(row['result']['path'])
        if digest(original_result) != row['result']['sha256']:
            raise ValueError('The original trial result changed before reassessment.')
        result = json.loads(original_result.read_bytes())
        execution = result['execution']
        if (not execution.get('physical_valid') or not execution.get('independently_replayed')
                or not execution.get('full_source_coverage') or execution.get('failure')):
            raise ValueError('Reassessment cannot override the independent physics gate.')
        verify_replay_pair(root/'prepared', root/'execution', reference_version=row['reference_version'])
        contacts = row['contact_report']
        if digest(contacts['path']) != contacts['sha256']:
            raise ValueError('The original physical contact report changed.')
        contacts = json.loads(Path(contacts['path']).read_bytes())
        run = dict(execution=execution, source_review=review)
        phases = {name: item['time_s'] for name, item in self.source_phases.items()}
        failures = self._failure_windows(phases, row['phase_results'], run, {}, contacts)
        if failures:
            raise ValueError('The original physical/semantic gates still have a failure: '+str(failures[0]['kind']))
        # Preserve the original result; the later decision has its own immutable result file.
        return run

    def _reassessment_receipt_directory(self,row):
        trial=Path(row['path']).resolve()
        if trial.is_relative_to(self.root.resolve()):
            return trial
        # An explicitly imported retained trial remains immutable. Decisions
        # are written under the new owner, never through its original symlink.
        return self.root/'adopted_trial_decisions'/row['preflight_id']

    def _verify_retained_adoption(self, authorization):
        """Verify the original producer and full independent acceptance without mutation."""
        from agent_retarget import decision_call
        from .image_delivery import verify_received_images
        from .session_continuation import round_folder
        auth=Path(authorization['path']).resolve(strict=True)
        if digest(auth)!=authorization['sha256']:
            raise ValueError('Retained native adoption authorization changed.')
        proof=json.loads(auth.read_bytes())
        if (proof.get('schema')!='native-retained-reassessment-adoption-v1' or self.trials or self.plans or self.pending
                or proof.get('source_task_card')!=self.operation.binding or proof.get('manifest_sha256')!=digest(self.source['manifest'])
                or proof.get('original_reference_sha256')!=digest(self.original/'reference.npz')
                or proof.get('original_model_sha256')!=digest(self.original/'model.mjb')):
            raise ValueError('Retained native adoption belongs to another stage or source.')
        refs=proof['bindings']
        for key,entry in refs.items():
            if digest(entry['path'])!=entry['sha256']:
                raise ValueError('Retained native adoption evidence changed: '+key)
        trial_path=Path(refs['trial']['path']).resolve();trial=json.loads(trial_path.read_bytes())
        preflight=Path(refs['preflight']['path']).resolve();plan=json.loads(preflight.read_bytes());sid=trial['preflight_id']
        if (len(sid)!=64 or trial_path.name!='OPERATION_ROUND.json' or preflight.name!='PREFLIGHT.json'
                or trial['path']!=str(trial_path.parent) or preflight.parent.name!=sid or trial_path.parent.name!=sid
                or plan['id']!=sid):
            raise ValueError('Original trial and preflight identity differ.')
        snapshot=json.loads(Path(refs['cycle_snapshot']['path']).read_bytes())
        if (snapshot['trials'].get(sid)!=refs['trial'] or snapshot['preflights'].get(sid)!=refs['preflight']
                or snapshot['inputs']['first_reference']!=binding(self.original/'reference.npz')
                or snapshot['inputs']['first_model']!=binding(self.original/'model.mjb')
                or snapshot['inputs']['source_task_card']!=self.operation.binding
                or snapshot['inputs']['protocol_sha256']!=identity(self.protocol)):
            raise ValueError('Original native host checkpoint does not own the retained trial.')
        native=json.loads(Path(refs['native_session_snapshot']['path']).read_bytes())
        n=proof['producer_round'];program=Path(refs['producer_program']['path']).resolve();model=Path(refs['producer_call']['path']).resolve().parent
        if (native.get('stage')!='reference.native_operation' or not 0<=n<len(native['rounds'])
                or native['rounds'][n]['round']!=n or program.parent.parent!=round_folder(model.parent.parent,n)):
            raise ValueError('Original native producing role round differs.')
        producer=native['rounds'][n];actual=json.loads(program.read_bytes())
        decision=decision_call.audit_provenance(model,json.loads((model/'call.json').read_bytes()))
        verify_received_images(model/'RECEIVED_IMAGES.json')
        if actual!=producer['execution'] or decision['program']!=producer['program'] or digest(program.parent/'program.py')!=actual['program_sha256']:
            raise ValueError('Original native producing program is not its paid result.')
        for filename,key in (('OUTPUT_CONTRACT.json','output_contract_sha256'),('CONTEXT.json','context_sha256')):
            if digest(program.parent/filename)!=actual[key]:
                raise ValueError('Original native producing program input changed.')
        tool_calls=[t for t in actual.get('tool_calls',[]) if t['name']=='run_operation_trial'
                    and t.get('kwargs',{}).get('preflight_id')==sid and t.get('feedback',{}).get('ok')]
        if len(tool_calls)!=1:
            raise ValueError('Original native producer has no unique actual execution receipt.')
        value=tool_calls[0]['feedback']['value']
        if (not value.get('completed_replay') or not value.get('physical_valid')
                or value.get('reference_version')!=trial['reference_version'] or value.get('phase_results')!=trial['phase_results']):
            raise ValueError('Original native execution result differs from its paid tool response.')
        review=Path(refs['independent_review']['path']).resolve()
        # Validate entire physical and independent semantic chain before any
        # new owner identity or pointer is created.
        self._reassessed_trial(trial,review)
        return proof,trial,plan,trial_path,preflight,review

    def adopt_retained_source_reassessment(self, authorization):
        """Begin a new, explicitly scoped native owner from one proven replay."""
        proof,trial,plan,trial_path,preflight,review=self._verify_retained_adoption(authorization)
        refs=proof['bindings'];sid=trial['preflight_id']
        (self.root/'preflight').mkdir(exist_ok=True)
        (self.root/'replays').mkdir(exist_ok=True)
        (self.root/'preflight'/sid).symlink_to(preflight.parent,target_is_directory=True)
        (self.root/'replays'/sid).symlink_to(trial_path.parent,target_is_directory=True)
        self.trials[sid]=trial;self.plans[sid]=plan;self.parent=(trial_path.parent/'prepared').resolve()
        self.retained_adoption=authorization
        dump(self.root/'RETAINED_ADOPTION.json',dict(authorization=authorization,trial=refs['trial'],
             independent_review=refs['independent_review'],original_native_program=refs['producer_program'],
             source_task_card=self.operation.binding,additional_physics_runs=0))
        return self.bind_source_reassessment(sid,review)

    def run_retained_adoption(self):
        """Let a real native owner choose measured objectives on the accepted retained replay."""
        from .session import run
        if not getattr(self,'retained_adoption',None) or not self.first_action_success:
            raise ValueError('Bind the authorized retained physically and semantically accepted trial first.')
        def dispatch(**kw):
            kw['context']=dict(kw['context'],current_operation=self.current(),
                retained_adoption=self.retained_adoption)
            # This new owner adjudicates a frozen completed action and its
            # measured scores. A later repair is a separate explicit task.
            excluded={'prepare_operation_trial','extend_operation_preflight','run_operation_trial',
                'probe_operation_control_window','stage_operation_control_probe',
                'run_operation_draft_diagnostic','record_operation_source_assessment'}
            kw['tools']=[t for t in kw['tools'] if t.name not in excluded]
            kw['instructions']+=(' You are the explicit retained-candidate native owner. '
                'The current trial has an independently accepted source review and actual physical replay. '
                'Read the retained candidate and assess every measured object objective; cite actual phase/object scores and source effect. '
                'Use record_operation_source_assessment to choose a truly achieved action with full source/GT evidence. '
                'If a genuine object-effect counterexample requires repair, record the precise failure and do not select. '
                'No new physical trial is authorized in this adoption role.')
            return run(**kw)
        return self.run(session_runner=dispatch)

    def _restore_source_reassessment(self, row):
        root = Path(row['path'])
        receipt = self._reassessment_receipt_directory(row)/'SOURCE_REASSESSMENT.json'
        if not receipt.is_file():
            return
        data = json.loads(receipt.read_bytes())
        if data['original_trial'] != binding(root/'OPERATION_ROUND.json'):
            raise ValueError('The reassessment belongs to another original trial.')
        review = Path(data['independent_review']['path'])
        if digest(review) != data['independent_review']['sha256']:
            raise ValueError('Independent reassessment changed.')
        run = self._reassessed_trial(row, review)
        result_path = self._reassessment_receipt_directory(row)/'NATIVE_DYNAMICS_REASSESSED_RESULT.json'
        if data['result'] != binding(result_path) or json.loads(result_path.read_bytes()) != run:
            raise ValueError('The reassessed result does not match its original execution and new review.')
        row.update(result=data['result'], source_review=data['independent_review'], earliest_failure=None,
                   review_outcome='preserved', visual_rechecks={}, source_reassessment=binding(receipt))
        row['action_completed'] = True
        row['objective_review_pending'] = any(item['status'] == 'measured' for scores in row['object_surface_scores'].values()
                                             for item in scores.values())
        row['ready'] = not row['objective_review_pending']

    def bind_source_reassessment(self, preflight_id, review_path):
        """Attach one separately accepted source review to the original, unchanged trial."""
        row = self.trials[preflight_id]
        root = Path(row['path'])
        receipt = self._reassessment_receipt_directory(row)/'SOURCE_REASSESSMENT.json'
        if receipt.is_file():
            existing = json.loads(receipt.read_bytes())
            if Path(existing['independent_review']['path']).resolve() != Path(review_path).resolve():
                raise ValueError('This exact trial already has its sealed independent reassessment.')
            return self._feedback(row)
        run = self._reassessed_trial(row, review_path)
        receipt.parent.mkdir(parents=True,exist_ok=True)
        result = receipt.parent/'NATIVE_DYNAMICS_REASSESSED_RESULT.json'
        dump(result, run)
        dump(receipt, dict(original_trial=binding(root/'OPERATION_ROUND.json'),
                            independent_review=binding(Path(review_path).resolve()), result=binding(result),
                            additional_physics_runs=0))
        self._restore_source_reassessment(row)
        if action_policy.action_success(row) and not self.first_action_success:
            self.first_action_success=row
            self.successful_baseline=row
        if row['ready']:
            self.selected = row
        self._save_state()
        return self._feedback(row)

    def _restore_objective_decision(self, row):
        root = Path(row['path'])
        path = self._reassessment_receipt_directory(row)/'OBJECTIVE_DECISION.json'
        if not path.is_file():
            return
        decision = json.loads(path.read_text())
        if (not row['objective_review_pending'] or decision['trial'] != binding(root/'OPERATION_ROUND.json')
                or decision.get('source_reassessment') != row.get('source_reassessment')
                or decision['metrics'] != row['object_surface_metrics']
                or digest(root/'execution'/decision['metrics']['file']) != decision['metrics']['sha256']):
            raise ValueError('Reopen the object objective decision for this exact sealed replay')
        row['objective_decision'] = binding(path)
        row['objective_review_pending'] = False
        row['ready'] = decision['disposition'] == 'select'

    def record_objective_decision(self, preflight_id, decisions, disposition):
        """Record the score-based selection or localized refinement of a verified trial."""
        row = self.trials[preflight_id]
        if not row.get('objective_review_pending') or self.pending:
            raise ValueError('Review a measured trial awaiting a decision, after clearing any pending preflight')
        if (Path(row['path'])/'prepared').resolve() != self.parent:
            raise ValueError('Select this exact retained trial as the current parent before making its objective decision')
        score_ref = row['object_surface_metrics']
        if digest(Path(row['path'])/'execution'/score_ref['file']) != score_ref['sha256']:
            raise ValueError('Reopen the sealed object surface metrics for the current replay')
        scored = {(phase, oid) for phase, items in row['object_surface_scores'].items()
                  for oid, item in items.items() if item['status'] == 'measured'}
        names = [(item['phase_id'], item['object_id']) for item in decisions]
        if disposition not in ('select', 'refine') or not names or len(set(names)) != len(names) or set(names) - scored:
            raise ValueError('Choose the measured phase/instance pairs and disposition select or refine')
        if disposition == 'select' and set(names) != scored:
            raise ValueError(f'Adjudicate all measured object objectives; missing: {sorted(scored - set(names))}')
        for item in decisions:
            _claim(item['basis'], 'how the scores and source goal agree or what exact window/freedom to refine')
        root = Path(row['path'])
        decision_path=self._reassessment_receipt_directory(row)/'OBJECTIVE_DECISION.json'
        decision_path.parent.mkdir(parents=True,exist_ok=True)
        dump(decision_path, dict(disposition=disposition, decisions=decisions,
            metrics=score_ref, trial=binding(root/'OPERATION_ROUND.json'),
            **({'source_reassessment': row['source_reassessment']} if row.get('source_reassessment') else {})))
        self._restore_objective_decision(row)
        if row['ready']:
            self.selected = row
        self._save_state()
        return self._feedback(row)

    def inspect_operation_episode(self, preflight_id=None, transfer=None, with_source_views=False, gt_trace=None):
        """Summarize the whole source and the object progression of one physical version."""
        overview = self.operation.overview()
        if preflight_id is None and not self.trials and self.pending:
            preflight_id = self.pending['id']
        trial = (next((a for a in reversed(self.trials.values()) if a.get('completed_replay')), None)
                 or next(reversed(self.trials.values()), None)) if preflight_id is None else self.trials.get(preflight_id)
        if preflight_id is not None and trial is None and preflight_id not in self.plans:
            raise ValueError('Choose a retained preflight or actual trial.')
        if gt_trace and gt_trace.get('only') and not transfer and not with_source_views:
            from .terminal_gt_backtrace import phase_specs
            if trial and trial.get('completed_replay'):
                if not any(k!='only' for k in gt_trace):
                    return self._owner_terminal_gt_feedback(trial)
                from .operation_episode_evidence import _bound_json,read_pose_alignment
                key=identity([trial['execution_receipt'],self.operation.binding,gt_trace])
                cache=getattr(self,'_episode_terminal_only_cache',{})
                if key not in cache:
                    report=_bound_json(Path(trial['path'])/'execution/EXECUTION.json',trial['execution_receipt']['sha256'])
                    if not (report.get('independently_replayed') and report.get('full_source_coverage')):
                        return dict(status='independent_replay_unavailable',preflight_id=trial['preflight_id'],new_simulation_steps=0)
                    pose=read_pose_alignment(trial,report,phase_specs(self.operation),gt_trace)
                    trace=pose.get('terminal_gt_backtrace',dict(status=pose.get('kind')))
                    cache[key]=dict(status=trace.get('status'),preflight_id=trial['preflight_id'],execution=trial['execution_receipt'],
                        terminal_gt_backtrace=trace,actual_final_state=pose.get('actual_final_state',{}),new_simulation_steps=0)
                    if len(cache)>3:cache.pop(next(iter(cache)))
                self._episode_terminal_only_cache=cache
                return cache[key]
            if preflight_id in self.plans:
                record=self.plans[preflight_id]
                folder=self.draft_diagnostic_folder(record,retained=True)
                if (folder/'DRAFT_INPUT.json').is_file():
                    report=json.loads((folder/'EXECUTION.json').read_bytes())
                    trace=self._draft_terminal_readback(record,folder,report,gt_trace)
                    return dict(status=trace.get('status'),preflight_id=preflight_id,evidence_kind='retained_diagnostic_draft',
                        independent_full_replay=False,execution=binding(folder/'EXECUTION.json'),terminal_gt_backtrace=trace,
                        new_simulation_steps=0)
            return dict(status='measured_draft_or_independent_replay_unavailable',new_simulation_steps=0)
        phases = []
        evidence = None
        from .terminal_gt_backtrace import phase_specs
        specs=phase_specs(self.operation)
        goals={p['id']:p['object_goal'] for p in specs}
        if trial and trial.get('completed_replay'):
            from .operation_episode_evidence import read_episode
            evidence = read_episode(trial, specs, gt_trace)
        for item in overview['phases']:
            pid = item['id']
            summary = dict(id=pid, time_s=item['time_s'], frame_range=item['frame_range'],
                           goal=goals.get(pid,item['object_goal']), label=item['label'])
            if trial:
                measures = trial['measurements'].get(pid, {})
                summary['actual'] = {key: value for key, value in measures.items()
                    if key in action_policy.ACTION_FIELDS or key in (
                        'peak_incidental_object_translation_m','peak_incidental_object_rotation_rad')}
                summary['checks'] = action_policy.direct_checks(trial['phase_results'].get(pid, []))
                if evidence:
                    summary['actual'].update(evidence['phases'].get(pid, {}))
                elif not summary['actual']:
                    summary['actual'] = dict(status='independent_replay_unavailable')
            phases.append(summary)
        result = dict(activity=overview['activity'], ordered_phases=phases,
            source_task_card_sha256=self.operation.binding['sha256'], source_kind=self.source.get('source_kind'),
            source_motion='Read inspect_original_motion_guidance and the compiled reference on the whole original clock.',
            kinematics='Use the mounted hand solution and source object goals; stage joint position or drive revisions.',
            source_images='Inspect original and actual frames with inspect_registered_source_view.',
            contact_evidence='Read node pages, geometry pairs and named loads from the whole actual replay.',
            successful_baseline=self.successful_baseline['preflight_id'] if self.successful_baseline else None,
            current_parent_version=digest(self.parent/'reference.npz'))
        if trial:
            result.update(preflight_id=trial['preflight_id'], reference_version=trial['reference_version'],
                          first_failure=trial['earliest_failure'], owner_source_assessment=trial.get('owner_source_assessment'),
                          parent_retained=trial.get('parent_retained'),
                          baseline_comparison=trial.get('baseline_comparison'), ready=trial['ready'])
            if evidence:
                result['episode_evidence'] = {key: value for key, value in evidence.items() if key != 'phases'}
                result['whole_replay_review'] = dict(
                    source_phases=[row['id'] for row in phases],
                    adjoining_source_times_s=[row['time_s'][0] for row in phases[1:]],
                    same_replay=trial['preflight_id'],
                    paired_frames_call=dict(preflight_id=trial['preflight_id'],with_source_views=True),
                    next='Review the entire source and independent replay in order. Check a continuous '
                         'transfer window around changes in carrier, functional contact or approach to the receiver.')
                transition = None
                if transfer:
                    from .operation_episode_evidence import read_support_transfer, SupportTransferRequestError
                    try:
                        transition = read_support_transfer(trial, **transfer)
                    except SupportTransferRequestError as error:
                        result['support_transfer'] = dict(status='request_needs_revision', reason=str(error), **error.feedback)
                    else:
                        series = transition.pop('series', [])
                        if series:
                            path = self.root/'episode_evidence'/(identity([trial['preflight_id'], transfer])+'.json')
                            dump(path, dict(transition, execution=trial['execution_receipt'], series=series))
                            transition['series_receipt']=binding(path)
                        result['support_transfer'] = transition
                if with_source_views:
                    from .operation_episode_evidence import source_view_delivery

                    anchors = {phases[0]['frame_range'][0], phases[-1]['frame_range'][1]}
                    anchors.update((first+last)//2 for first,last in (p['frame_range'] for p in phases))
                    indices = set(anchors)
                    indices.update(p['frame_range'][0] for p in phases[1:])
                    if transition:
                        for row in transition.get('witnesses', ()):
                            index=min(range(len(self.raw)),key=lambda i:abs(self.raw[i]['time_s']-row['time_s']))
                            indices.add(index)
                    result['source_views'] = self.inspect_source_camera(
                        None, frame_indices=sorted(indices), preflight_id=trial['preflight_id'])
                    if result['source_views'].get('available'):
                        result['source_views']['delivery'] = source_view_delivery(
                            result['source_views']['views'], anchors)
                    result['source_views']['next'] = (
                        'Inspect the received source comparisons chronologically. Use delivery.next_request for '
                        'the remaining key frames if they are not in the next model request. Reuse the same replay '
                        'and add adjacent views where needed to resolve changes in support or object motion.')
        elif preflight_id:
            record = self.plans[preflight_id]
            result.update(preflight_id=preflight_id, reference_version=record['candidate']['reference_version'])
            folder = self.draft_diagnostic_folder(record,retained=True)
            if (folder/'DRAFT_INPUT.json').is_file():
                from agent_retarget.common import verified_digest
                path = folder/'EXECUTION.json'
                if json.loads((folder/'DRAFT_INPUT.json').read_bytes())['report'] != verified_digest(path):
                    raise ValueError('The retained diagnostic report changed.')
                result['draft'] = self._draft_feedback(record, json.loads(path.read_bytes()), summarize_gt=not bool(gt_trace))
                if gt_trace:
                    result['terminal_gt_backtrace']=self._draft_terminal_readback(record,folder,json.loads(path.read_bytes()),gt_trace)
        return result

    def _reuse_owner_source_prefix(self, parent, trial):
        if not parent or not parent.get('owner_source_assessment'):
            return
        from .native_dynamics import verify_replay_pair

        saved = self._owner_phase_receipts(parent)
        if not saved:
            return
        old, new = (Path(row['path']) for row in (parent, trial))
        if any(digest(old/'prepared'/name) != digest(new/'prepared'/name)
               for name in ('model.mjb', 'INITIALIZATION.npz', 'protocol.json', 'BINDINGS.json')):
            return
        protocols = []
        archive_bindings = []
        for root, row in ((old, parent), (new, trial)):
            execution = root/'execution'
            if binding(execution/'EXECUTION.json') != row['execution_receipt']:
                raise ValueError('The receipt changed while comparing source evidence.')
            verify_replay_pair(root/'prepared', execution, reference_version=row['reference_version'])
            protocols.append(json.loads((execution/'protocol.json').read_text()))
            archive_bindings.append(json.loads((execution/'EXECUTION.json').read_text())['input_sha256']['execution.npz'])
        if any(protocols[0].get(key) != protocols[1].get(key) for key in (
                'config', 'object_bindings', 'passive_scene_bindings', 'source_scope', 'initialization')):
            return
        names = ('ctrl', 'ticks', 'qpos', 'qvel', 'time_s', 'reference_source_time_s')
        with np.load(old/'execution'/'execution.npz', allow_pickle=False) as lhs, \
             np.load(new/'execution'/'execution.npz', allow_pickle=False) as rhs:
            clock = lhs['reference_source_time_s']
            same = np.ones(len(clock), dtype=bool)
            for key in names:
                if key not in lhs or key not in rhs:
                    return
                a, b = lhs[key], rhs[key]
                if a.shape != b.shape or a.shape[0] != len(clock):
                    return
                same &= (a == b).reshape(len(clock), -1).all(axis=1)
            changed = np.flatnonzero(~same)
            # Exclude a phase intersecting the first changed command hold, even if its
            # source endpoint precedes the first different archived control sample.
            from_time = float(clock[changed[0]-1]) if changed.size and changed[0] else (
                0. if changed.size else float(clock[-1]))
        for pid, (path, row) in saved.items():
            if (row['verdict'] != 'preserved' or self.source_phases[pid]['time_s'][1] >= from_time
                    or trial.get('phase_measurement_scope', {}).get(pid) != parent.get('phase_measurement_scope', {}).get(pid)
                    or action_policy.direct_checks(trial['phase_results'].get(pid, [])) !=
                       action_policy.direct_checks(parent['phase_results'].get(pid, []))):
                continue
            phase_path = new/'owner_source'/(identity(pid)+'.json')
            if phase_path.exists():
                continue
            proof = dict(phase_assessment=binding(path), parent_execution=parent['execution_receipt'],
                         execution_archives=archive_bindings, unchanged_through_s=from_time)
            dump(phase_path, dict(row, execution=trial['execution_receipt'], identical_prefix=proof))

    def _owner_phase_receipts(self, trial):
        root = Path(trial['path'])
        state = {}
        for pid in self.source_phases:
            p = root/'owner_source'/(identity(pid)+'.json')
            if p.is_file():
                value = json.loads(p.read_text())
                execution = trial['execution_receipt']
                if (value['phase_id'] != pid or value['execution'] != execution
                        or value['source_task_card'] != self.operation.binding):
                    raise ValueError('Owner phase evidence belongs to a different replay or source.')
                if proof := value.get('identical_prefix'):
                    for key in ('phase_assessment', 'parent_execution'):
                        pin = proof[key]
                        if digest(pin['path']) != pin['sha256']:
                            raise ValueError('Reused source phase evidence changed.')
                state[pid] = (p, value)
        return state

    def _restore_owner_source(self, trial):
        root = Path(trial['path'])
        decision = root/'OWNER_SOURCE_DECISION.json'
        waiting = trial.get('owner_source_assessment')
        if waiting is None:
            return
        rows = self._owner_phase_receipts(trial)
        waiting['pending_phases'] = [pid for pid in self.source_phases if pid not in rows]
        waiting['failed_phases'] = [pid for pid, (_, row) in rows.items() if row['verdict'] != 'preserved']
        unchecked = {pid: row['unchecked_checks'] for pid, (_, row) in rows.items() if row.get('unchecked_checks')}
        if unchecked:
            waiting['unchecked_checks'] = unchecked
        else:
            waiting.pop('unchecked_checks', None)
        waiting['reused_prefix_phases'] = [pid for pid, (_, row) in rows.items() if row.get('identical_prefix')]
        trial['earliest_failure'] = waiting['physical_blocker']
        if not decision.is_file():
            if waiting['failed_phases'] and trial['earliest_failure'] is None:
                pid = waiting['failed_phases'][0]
                trial['earliest_failure'] = dict(kind='owner_source_assessment', phase_id=pid,
                    source_window_s=self.source_phases[pid]['time_s'], evidence=binding(rows[pid][0]))
            return
        state = json.loads(decision.read_text())
        if (state['trial'] != binding(root/'OPERATION_ROUND.json')
                or state['execution'] != trial['execution_receipt']
                or state['source_task_card'] != self.operation.binding
                or state['phase_assessments'] != {pid: binding(path) for pid, (path, _) in rows.items()}
                or state['outcome'] != 'preserved'
                or waiting['pending_phases'] or waiting['failed_phases'] or waiting['physical_blocker']
                or digest(state['result']['path']) != state['result']['sha256']):
            raise ValueError('The owner decision no longer matches its reviewed actual replay and phase receipts.')
        trial.update(source_review=binding(decision), review_outcome='preserved', result=state['result'],
                     action_completed=True, ready=state['disposition'] == 'select' and not state.get('parent_retained'),
                     objective_review_pending=False, earliest_failure=None)
        if state.get('baseline_comparison'):
            trial['baseline_comparison'] = state['baseline_comparison']
        if state.get('parent_retained'):
            trial['parent_retained'] = state['parent_retained']
        else:
            trial.pop('parent_retained', None)
        waiting['status'] = 'preserved'
        trial['action_phase_status'] = {pid: 'measured_supported' for pid in rows}

    @staticmethod
    def _owner_publishable(trial):
        return bool(action_policy.action_success(trial) and trial.get('owner_source_assessment'))

    def _compare_owner_candidate(self, trial, *, include_surfaces=True):
        """Choose a working baseline after this role has proved the whole action."""
        from .native_parent_regression import compare, compare_verified_object_goals

        previous = self.successful_baseline
        if previous is None or previous is trial:
            return None
        phases = {pid: phase['time_s'] for pid, phase in self.source_phases.items()}
        sealed = compare_verified_object_goals(previous, trial, phases)
        lost = [row for row in (sealed or {}).get('comparisons', ())
                if row['change'] == 'worse' and row['previous_violation'] == 0]
        def surface(row):
            if not (ref := row.get('object_surface_metrics')):
                return None
            path = Path(row['path'])/'execution'/ref['file']
            if digest(path) != ref['sha256']:
                raise ValueError('Object surface measurement no longer matches the replay receipt.')
            return json.loads(path.read_text())

        protection = compare(surface(previous), surface(trial), phases) if include_surfaces else {}
        accepted = dict(trial, review_outcome='preserved', action_completed=True,
                        action_phase_status={pid: 'measured_supported' for pid in phases})
        decision = action_policy.parent_action_decision(previous, accepted, phases, 'optimize_success',
                                                       protection, successful_baseline=previous)
        reason = 'Previously verified object goal or support regressed' if lost else decision['retain_reason']
        if not reason:
            return None
        return dict(reason=reason, parent_preflight_id=previous['preflight_id'],
                    parent_reference_version=previous['reference_version'], object_regressions=lost,
                    surface_comparison=protection, object_action=decision,
                    next='Start from the retained baseline or inspect this alternative’s exact differing measurements.')

    def _owner_source_measurements(self, trial, phase, node, scope):
        observed = {row['field']: row for row in action_policy.direct_checks(trial['phase_results'].get(phase, []))}
        if scope:
            from .native_exploration import source_measurements
            for field, value in source_measurements(Path(trial['path']), trial, node,
                    self.source_phases[phase]['time_s'], scope).items():
                observed.setdefault(field, value)
        return {field: row for field, row in observed.items() if row.get('actual') is not None}

    def _owner_check_anchors(self, check, phase):
        from .source_review import observed_check_frames
        lo, hi = self.source_phases[phase]['time_s']
        return observed_check_frames(check, self.operation.clock, dict(start_s=lo, end_s=hi))

    def _trial_source_evidence(self, trial, phase_id, scope):
        """Expose existing citation arguments for one actual replay without judging the phase."""
        from .native_dynamics import verify_replay_pair
        if not trial.get('completed_replay') or not trial.get('owner_source_assessment'):
            raise ValueError('Choose a completed independent replay in the current native role.')
        root = Path(trial['path'])
        execution = root/'execution'
        verify_replay_pair(root/'prepared', execution, reference_version=trial['reference_version'])
        report_path = execution/'EXECUTION.json'
        if binding(report_path) != trial['execution_receipt']:
            raise ValueError('The execution receipt changed. Use the same verified replay for assessment.')
        from .native_exploration import physical_findings
        report = json.loads(report_path.read_bytes())
        refs = report['input_sha256']
        node = self.operation.node(phase_id, ('dynamics',))
        observed = self._owner_source_measurements(trial, phase_id, node, scope)
        lo, hi = self.source_phases[phase_id]['frame_range']
        catalogue = self.source_camera_records()
        self._reuse_registered_camera_images(catalogue)
        available = {}
        for handle, receipt in self.received.items():
            record = receipt['record']
            frame = record.get('original_frame', record.get('frame_index'))
            if type(frame) is not int or not lo <= frame <= hi:
                continue
            if handle in catalogue:
                if (record.get('kind') != 'registered_source_camera_actual'
                        or record.get('actual_archive_sha256') != refs['execution.npz']
                        or record.get('actual_model_sha256') != refs['model.mjb']):
                    continue
                kind = 'registered_actual'
            elif 'frame_index' in record:
                kind = 'original_rgb'
            else:
                continue
            by_kind = available.setdefault(frame, {})
            by_kind.setdefault(kind, handle)
        checks = []
        for check in node['phase'].get('acceptance_checks', []):
            domain = check['domain']
            anchors = self._owner_check_anchors(check, phase_id)
            fields = action_policy.SUPPORT if domain == 'support' else action_policy.OBJECT_MOTION | action_policy.CONTACT
            measured = [field for field, row in observed.items()
                        if field in fields and row['finding'] in ('supported','measured')]
            from .scene_source_clock import rgb_times
            frames=[frame for frame in sorted(available) if not anchors or frame in anchors]
            citation_options=[dict(check_id=check['id'], frame=frame, source_time_s=float(stamp),
                                   **available[frame])
                              for frame,stamp in zip(frames,rgb_times(self.operation.clock,frames))]
            checks.append(dict(check_id=check['id'], domain=domain,
                required_preserved_frames=anchors,
                eligible_received=citation_options,
                missing_preserved_frames=[frame for frame in anchors if frame not in available],
                action_measurements=measured,
                assessment_check=dict(check_id=check['id'],
                    frame=citation_options[0]['frame'] if len(citation_options)==1 else '<choose observed anchor frame>',
                    measurements=measured,
                    verdict='<preserved / violated / undetermined>',
                    basis='<your actual source and replay judgment>'),
                action_measurements_required=domain in ('object_goal','support')))
        if phase_id not in self.read_nodes:
            self.read_nodes.add(phase_id)
            self._save_state()
        return dict(available=True, scope='owner_source_citations', preflight_id=trial['preflight_id'],
                    phase_id=phase_id, reference_version=trial['reference_version'],
                    source_node={key:node['phase'][key] for key in ('id','label','start','end','change',
                                 'contacts','support_before','support_during','support_after','checkpoint')},
                    source_task_card=self.operation.binding,
                    execution=trial['execution_receipt'], measurement_scope=scope,
                    assessment_arguments={'preflight_id': trial['preflight_id'], 'disposition':'continue',
                        'assessments':[dict(phase_id=phase_id, verdict='<your phase judgment>',
                            basis='<your actual source and replay judgment>',
                            **({'measurement_scope':scope} if scope is not None else {}),
                            checks=[row['assessment_check'] for row in checks])]},
                    assessment_slot={'preflight_id':trial['preflight_id'],
                                     'assessment':{'phase_id':phase_id,**({'measurement_scope':scope} if scope is not None else {})},
                                     'use':'Use the assessment_arguments shape with actual judgments. Choose observed anchor frames and measured fields. Original/actual image handles are resolved from the chosen frame.'},
                    physical_findings=physical_findings(report),
                    measurements={field: dict(actual=row['actual'], finding=row['finding'])
                                  for field,row in observed.items()},
                    checks=checks, owner_gt_review=self._owner_gt_review(trial, phase_id),
                    next='Use the observed source frame for each check; matching current visual handles are resolved automatically. Request new views only when you need new evidence. Supply your own basis and verdict. Cite a sealed workbench result when the named numerical fields cannot describe the observed effect.')

    def _owner_gt_review(self, trial, phase_id=None):
        # Bind to the existing cached complete replay. No new integration.
        if not self.operation.packet.get('source',{}).get('object_motion_gt'):
            return dict(status='no_reliable_object_gt',use='Judge original video, hand-object relations, named support and functional topology on the same actual replay.')
        from .terminal_gt_backtrace import owner_gt_review_rows
        value=self._owner_terminal_gt_feedback(trial)
        trace=value.get('terminal_gt_backtrace') or {}
        status=trace.get('status',value.get('status'))
        rows=owner_gt_review_rows(trace,phase_id,include_terminal=phase_id==next(reversed(self.source_phases)))
        return dict(status=status,execution=trial['execution_receipt'],source_task_card=self.operation.binding,
            checks=rows,expected_check_ids=[x['check_id'] for x in rows],
            purpose='Original owner signs only when full source GT in each relevant object/action/relationship, full quiet holds and final state is reproduced, as well as humanlike semantically correct hand action and actual support. Material error requires continue and earliest-window repair. No averaging, paper metric or host numeric cutoff.')

    def _owner_gt_certificate(self, trial, review):
        if not self.operation.packet.get('source',{}).get('object_motion_gt'):return None
        from .terminal_gt_backtrace import validate_owner_gt_judgments
        value=self._owner_gt_review(trial)
        if value['status']!='measured_full_terminal' or not value['checks']:
            raise ValueError('Reliable source GT exists but this exact replay has no complete source-clock GT evidence. Resolve the readback before source signoff; do not replace it with a semantic-only verdict.')
        path=Path(trial['path'])/'OWNER_GT_SIGNOFF.json'
        if review is None and path.is_file():
            retained=json.loads(path.read_bytes())
            if retained.get('execution')==trial['execution_receipt'] and retained.get('source_task_card')==self.operation.binding:
                review=retained.get('review')
        review=validate_owner_gt_judgments(value['checks'],review)
        return dict(schema='owner-source-gt-judgment-v1',execution=trial['execution_receipt'],
                    source_task_card=self.operation.binding,review=review,measured_check_ids=value['expected_check_ids'])

    def record_owner_source(self, preflight_id, assessments, disposition, gt_review=None):
        """Close the dynamics action in its owning role, using the actual replay."""
        from .native_dynamics import verify_replay_pair

        trial = self.trials.get(preflight_id)
        if trial is None or not trial.get('owner_source_assessment') or not trial['completed_replay']:
            raise ValueError('Choose the owning role’s completed actual replay.')
        root = Path(trial['path'])
        decision_path = root/'OWNER_SOURCE_DECISION.json'
        gt_certificate = None
        if decision_path.is_file():
            self._restore_owner_source(trial)
            old = json.loads(decision_path.read_text())
            if assessments or (disposition not in (old['disposition'], 'select')):
                raise ValueError('Keep the sealed source decisions and inspect a new candidate for new evidence.')
            if disposition == 'select' and self._owner_publishable(trial):
                gt_certificate = self._owner_gt_certificate(trial, gt_review)
                if gt_certificate:
                    dump(root/'OWNER_GT_SIGNOFF.json', gt_certificate)
                if self.selected and self.selected is not trial:
                    raise ValueError('The completed delivery is immutable. Open a successor to choose another replay.')
                verify_replay_pair(root/'prepared', root/'execution', reference_version=trial['reference_version'])
                if binding(root/'execution'/'EXECUTION.json') != trial['execution_receipt']:
                    raise ValueError('The successful replay changed after source sign-off.')
                self.parent = (root/'prepared').resolve()
                self.pending = None
                self.successful_baseline = trial
                self.selected = trial
                trial['ready'] = True
                trial.pop('parent_retained', None)
                self._save_state()
            return self._feedback(trial)
        execution = root/'execution'
        verify_replay_pair(root/'prepared', execution, reference_version=trial['reference_version'])
        if binding(execution/'EXECUTION.json') != trial['execution_receipt']:
            raise ValueError('The execution report changed before the owner’s source assessment.')
        report = json.loads((execution/'EXECUTION.json').read_text())
        refs = report['input_sha256']
        manifest = binding(Path(self.source['manifest']))
        catalogue = self.source_camera_records()
        self._reuse_registered_camera_images(catalogue)
        names = [item['phase_id'] for item in assessments]
        pending_frames=[]
        # Complete only the evidence transfer, not the semantic assessment. A
        # check's original source frame is a sufficient citation when observed.
        for item in assessments:
            pid=item['phase_id']
            if pid not in self.source_phases:continue
            lo,hi=self.source_phases[pid]['frame_range']
            frames={r['frame'] for r in item['checks']}
            for row in item['checks']:
                frame=row['frame']
                if type(frame) is not int or not lo<=frame<=hi:
                    raise ValueError(f"{pid}/{row['check_id']}: source frame {frame!r} outside [{lo}, {hi}]. "
                                     "Choose a received source frame from the matching checks[].eligible_received[].frame "
                                     "in read_operation_trial_review(..., evidence=True). checks[] has no top-level frame.")
            available=self._owner_available_frames(refs,catalogue,pid)
            missing=sorted(frames-set(available))
            if missing:
                result=self.inspect_source_camera(pid,frame_indices=missing[:15],preflight_id=preflight_id)
                catalogue=self.source_camera_records()
                available=self._owner_available_frames(refs,catalogue,pid)
                remaining=sorted(set(missing)-set(available))
                if remaining:
                    pending_frames.append(dict(phase_id=pid,source_frames=remaining,available=result.get('available'),views=result.get('views',[])))
        if pending_frames:
            return dict(status='awaiting_owner_visual_evidence',ready=False,preflight_id=preflight_id,pending=pending_frames,
                next='New visual evidence is scheduled through the normal image delivery. Judge the named frames after they have been received; no need to copy image handles. The assessment is not signed yet.')
        if len(set(names)) != len(names):
            raise ValueError('Submit each changed source phase once.')
        pending = self._owner_phase_receipts(trial)
        updates, partial = {}, {}
        for item in assessments:
            pid = item['phase_id']
            if pid not in self.read_nodes:
                raise ValueError(f'Read the source node and same-replay citation options together with '
                                 f'read_operation_trial_review(preflight_id={preflight_id!r}, phase_id={pid!r}, evidence=True).')
            node = self.operation.node(pid, ('dynamics',))
            phase = self.source_phases[pid]
            expected = {check['id']: check for check in node['phase'].get('acceptance_checks', [])}
            supplied = {check['check_id'] for check in item['checks']}
            missing_checks, unknown = sorted(set(expected)-supplied), sorted(supplied-set(expected))
            if unknown or (missing_checks and disposition != 'continue'):
                raise ValueError(f'{pid}: missing checks {missing_checks}; unknown checks {unknown}. '
                                 f'Use read_operation_trial_review(preflight_id={preflight_id!r}, phase_id={pid!r}, evidence=True)'
                                 '["assessment_arguments"]["assessments"][0] with your own phase/check judgments.')
            verdicts = {}
            for row in item['checks']:
                key = row['check_id']
                if verdicts.setdefault(key, row['verdict']) != row['verdict']:
                    raise ValueError(f'{pid}/{key}: choose one verdict across the submitted views and state the evidence supporting it.')
            evidence, frames = [], set()
            lo, hi = phase['frame_range']
            available=self._owner_available_frames(refs,catalogue,pid)
            handles=[]
            for h in item.get('images',[]):
                r=catalogue.get(h,{}).get('record',{})
                # If the owner used the previous replay's equally observed
                # registered view, bind the equivalent current view; never
                # transfer an assessment between distinct observations.
                if r.get('kind')=='registered_source_camera_actual' and r.get('actual_archive_sha256')!=refs['execution.npz']:
                    from .image_delivery import registered_observation_key
                    current=available.get(r.get('original_frame'))
                    cand=catalogue.get(current,{}).get('record',{})
                    if registered_observation_key(r) is not None and registered_observation_key(r)==registered_observation_key(cand):
                        h=current
                handles.append(h)
            handles.extend(available[r['frame']] for r in item['checks'] if r['frame'] in available)
            for handle in dict.fromkeys(handles):
                received = self._owner_camera_proof(handle,catalogue)
                if received is None:
                    raise ValueError(f'{pid}: use images delivered in this owner’s session.')
                record = received['record']
                if digest(self.paths([handle])[0]) != record['image_sha256']:
                    raise ValueError(f'{pid}: received visual evidence changed.')
                frame = record.get('original_frame', record.get('frame_index'))
                if type(frame) is not int or not lo <= frame <= hi:
                    raise ValueError(f'{pid}: select original or actual-comparison frames inside this phase.')
                if handle in catalogue and (
                        record.get('kind') != 'registered_source_camera_actual'
                        or record.get('actual_archive_sha256') != refs['execution.npz']
                        or record.get('actual_model_sha256') != refs['model.mjb']):
                    raise ValueError(f'{pid}: this image is from preview or from a different replay.')
                if handle not in catalogue and 'frame_index' not in record:
                    raise ValueError(f'{pid}: cite original RGB or real registered pairs.')
                frames.add(frame)
                evidence.append(dict(received, original_image=binding(self.raw[frame]['path']),
                                     image=binding(self.paths([handle])[0])))
            if not evidence:
                raise ValueError(f'{pid}: cite relevant original RGB or matched replay views that you received.')
            scope = item.get('measurement_scope')
            observed = self._owner_source_measurements(trial, pid, node, scope)
            cite = f'Read read_operation_trial_review(preflight_id={preflight_id!r}, phase_id={pid!r}, evidence=True) with this measurement_scope.'
            checked = {}
            validated_checks = []
            for row in item['checks']:
                key = row['check_id']
                check = expected[key]
                if row['frame'] not in frames:
                    raise ValueError(f"{pid}/{key}: frame {row['frame']} was not cited in images. Received submitted frames: {sorted(frames)}. {cite}")
                if missing := [field for field in row['measurements'] if field not in observed]:
                    raise ValueError(f'{pid}/{key}: {missing} are unavailable in this exact replay and scope. '
                                     'Keep the phase measurement_scope from assessment_arguments. Cite field names only, '
                                     'put prose and numbers in basis. For a visual violation measurements=[] is valid. '
                                     f'Available numerical fields: {sorted(observed)}. {cite}')
                known = check['expected'].get('authority') in ('observed', 'inferred')
                if known and row['verdict'] == 'preserved':
                    anchors = self._owner_check_anchors(check, pid)
                    if anchors and row['frame'] not in anchors:
                        raise ValueError(f'{pid}/{key}: use an original evidence anchor {anchors}. {cite}')
                    domain = check['domain']
                    fields = action_policy.SUPPORT if domain == 'support' else action_policy.OBJECT_MOTION | action_policy.CONTACT
                    supported = any(field in fields and observed[field]['finding'] in ('supported', 'measured')
                                    for field in row['measurements'])
                    if domain in ('object_goal', 'support') and not supported and not row.get('workbench_evidence'):
                        raise ValueError(f'{pid}/{key}: cite a measured target action or load from this replay. {cite}')
                matched = checked.setdefault(key, dict(fields=[]))
                for field in row['measurements']:
                    if observed[field] not in matched['fields']:
                        matched['fields'].append(observed[field])
                if custom := row.get('workbench_evidence'):
                    from .native_workbench_edits import workbench_finding

                    if any(entry['basis'] != 'parent_replay' for entry in custom):
                        raise ValueError(f'{pid}/{key}: cite workbench results from this actual replay.')
                    matched.setdefault('workbench', []).extend(
                        workbench_finding(self.root/'session', entry, root/'prepared',
                            self.operation.binding['sha256'], {pid}, parent_execution=execution) for entry in custom)
                # The original owning Agent decides the phase and each source check.
                # The host verifies cited evidence, not whether an explicitly unknown,
                # unrepresented, or functionally adapted check invalidates the phase.
                # Never overwrite an authored verdict or infer a new one here.
                if row.get('functional_effect'):
                    _claim(row['functional_effect'], 'which measured object effect and essential contact roles the Agent evaluated')
                _claim(row['basis'], 'the object response or source contact observed on this execution')
                if row not in validated_checks:
                    validated_checks.append(row)
            _claim(item['basis'], 'the realized object action, received source evidence and hand interaction')
            saved = dict(item, images=[r['record']['image_handle'] for r in evidence], checks=validated_checks, evidence=evidence,
                         matched_measurements=checked, execution=trial['execution_receipt'],
                         source_task_card=self.operation.binding, source=manifest)
            if missing_checks:
                # Keep the validated observation in the tool history. A partial
                # observation cannot replace a completed phase checkpoint.
                partial[pid] = dict(assessment=saved, missing_checks=missing_checks)
            else:
                updates[pid] = saved
        # Validate the complete packet before updating any phase checkpoint.
        if disposition != 'continue':
            final = dict((pid, saved) for pid, (_, saved) in pending.items())
            final.update(updates)
            if (set(final) != set(self.source_phases) or any(row['verdict'] != 'preserved' or row.get('unchecked_checks') for row in final.values())
                    or not trial['physical_valid'] or trial['owner_source_assessment']['physical_blocker'] is not None):
                raise ValueError('Select only after all source phases and actual physical checks on this replay pass.')
        if disposition != 'continue':
            gt_certificate = self._owner_gt_certificate(trial, gt_review)
        for pid, value in updates.items():
            dump(root/'owner_source'/(identity(pid)+'.json'), value)
        if disposition == 'continue':
            self._restore_owner_source(trial)
            self._save_state()
            feedback = self._feedback(trial)
            if partial:
                feedback['partial_source_observations'] = partial
                feedback['next'] = ('Partial observations are in this tool receipt. To assess the complete phase, '
                                    'use read_operation_trial_review with evidence=True and submit all check IDs.')
            return feedback
        phase_receipts = self._owner_phase_receipts(trial)
        from ..common import verified_digest
        for _, value in phase_receipts.values():
            links = [value['source'], *(image[key] for image in value['evidence']
                      for key in ('original_image', 'image', 'request'))]
            links.extend(seal for measurement in value['matched_measurements'].values()
                         for evidence in measurement.get('workbench', []) for seal in evidence['seals'])
            if any(verified_digest(link['path']) != link['sha256'] for link in links):
                raise ValueError('Retained source observations or workbench evidence changed.')
        review = dict(schema='native-owner-source-assessment-v1', reviewer_role='reference.native_operation',
                      status='stage_complete', outcome='preserved', passed=True,
                      review=dict(findings=[dict(interval_id=i, verdict='preserved',
                          evidence_frames=sorted({e['record'].get('original_frame',e['record'].get('frame_index'))
                                                  for e in phase_receipts[pid][1]['evidence']}),
                          explanation=phase_receipts[pid][1]['basis'],
                          source_checks=phase_receipts[pid][1]['checks'])
                          for i, pid in enumerate(self.source_phases)]))
        unresolved = [
            dict(phase_id=pid, check_id=check['check_id'], verdict=check['verdict'],
                 basis=check['basis'])
            for pid, (_, value) in phase_receipts.items() for check in value['checks']
            if check['verdict'] != 'preserved']
        if unresolved:
            # A report of the owner's exact recorded scope/uncertainty, not a host gate.
            review['non_preserved_source_checks'] = unresolved
        verified_result = root/'OWNER_VERIFIED_RESULT.json'
        if gt_certificate:
            dump(root/'OWNER_GT_SIGNOFF.json', gt_certificate)
        dump(verified_result, dict(execution=report, source_review=review, task_success=True, source_intent_verified=True,
            **({'owner_gt_review':binding(root/'OWNER_GT_SIGNOFF.json')} if gt_certificate else {})))
        comparison = self._compare_owner_candidate(trial)
        retained = comparison if disposition == 'refine' else None
        dump(decision_path, dict(review, disposition=disposition,
             trial=binding(root/'OPERATION_ROUND.json'), execution=trial['execution_receipt'],
             result=binding(verified_result), source_task_card=self.operation.binding,
             parent_retained=retained, baseline_comparison=comparison,
             phase_assessments={pid:binding(path) for pid, (path, _) in phase_receipts.items()}))
        self._restore_owner_source(trial)
        if retained:
            self.parent = (Path(self.successful_baseline['path'])/'prepared').resolve()
            self._save_state()
            return self._feedback(trial)
        self.parent = (root/'prepared').resolve()
        self.successful_baseline = trial
        if not self.first_action_success:
            self.first_action_success = trial
        if trial['ready']:
            self.pending = None
            self.selected = trial
        self._save_state()
        return self._feedback(trial)

    def read_trial_review(self, preflight_id, phase_id, evidence=False, measurement_scope=None):
        if phase_id not in self.source_phases:
            return dict(available=False, phase_id=phase_id, phase_ids=list(self.source_phases),
                        reason='Choose an original source phase ID.')
        trial = self.trials.get(preflight_id)
        if trial is None:
            matching = [item for item in self.trials.values()
                        if item.get('completed_replay') and item['reference_version'] == preflight_id]
            if len(matching) == 1:
                trial = matching[0]
                preflight_id = trial['preflight_id']
            else:
                available = matching or [item for item in self.trials.values() if item.get('completed_replay')][-5:]
                ready = [dict(preflight_id=item['preflight_id'], reference_version=item['reference_version'])
                         for item in available]
                is_draft = preflight_id in self.plans
                reason = ('This staged candidate has no independent replay yet.' if is_draft else
                          'This ID does not select a unique independent replay in the current role.')
                return dict(available=False, phase_id=phase_id, requested_id=preflight_id,
                            reason=reason, available_replays=ready)
        if evidence or measurement_scope is not None:
            return self._trial_source_evidence(trial, phase_id, measurement_scope)
        phase = self.source_phases[phase_id]
        diagnostic = Path(trial['path'])/'DIAGNOSTIC_SOURCE_REVIEW.json'
        seal = trial.get('source_review')
        if seal is None and diagnostic.is_file():
            seal = json.loads(diagnostic.read_text())
        if not seal:
            phase_receipt = self._owner_phase_receipts(trial).get(phase_id) if trial.get('owner_source_assessment') else None
            if phase_receipt:
                return dict(available=True, preflight_id=preflight_id, phase_id=phase_id,
                            reference_version=trial['reference_version'], finding=phase_receipt[1],
                            evidence=binding(phase_receipt[0]), scope='owner_phase_checkpoint')
            reason = 'No source disposition yet. Inspect the actual replay and record your phase assessment.'
            return dict(available=False, preflight_id=preflight_id, reason=reason)
        path = Path(seal['path'])
        if binding(path) != seal:
            raise ValueError('Reopen the sealed source review for this exact trial')
        review = json.loads(path.read_text())
        interval = list(self.source_phases).index(phase_id)
        findings = [f for f in (review.get('review') or {}).get('findings', []) if f['interval_id'] == interval]
        return dict(available=bool(findings), preflight_id=preflight_id, phase_id=phase_id,
                    reference_version=trial['reference_version'], review_sha256=seal['sha256'],
                    review_outcome=review['outcome'], source_frame_range=phase['frame_range'], findings=findings,
                    scope='acceptance' if trial.get('source_review') else 'diagnostic')

    @timed("dynamics.rehearsal")
    def rehearse_control_window(self, phase_id, object_id, window_s, preflight_id=None,
                                edits=None, through_phase_id=None, case_edit_artifact=None,
                                preserve_through_s=None, geometry_pairs=()):
        return self.probe_control_window(preflight_id, phase_id, object_id, window_s, edits,
                   through_phase_id, case_edit_artifact, preserve_through_s,
                   _rehearsal_pairs=list(geometry_pairs))

    @timed("dynamics.control_window")
    def probe_control_window(self, preflight_id=None, phase_id=None, object_id=None, window_s=None, edits=None, through_phase_id=None, case_edit_artifact=None, preserve_through_s=None, *, relative_to=None, _rehearsal_pairs=None):
        import fcntl
        import mujoco
        from . import control_window, native_operation_edits
        from ..retarget import reference_execution, execution
        from .. import evaluation
        from .perception import digest as file_digest
        from .native_exploration import stage
        from .native_workbench_edits import artifact_preflight
        parent_id, base = artifact_preflight(self,case_edit_artifact,preflight_id)
        pending = stage(self, parent_id, _base=base)
        if preflight_id is None and _rehearsal_pairs is None:
            self.pending = pending
            self._save_state()
        preflight_id = pending['id']
        comparison_pair=None
        if relative_to is not None:
            with np.load(self.original/'reference.npz',allow_pickle=False) as source:
                tracked=set(map(str,source['object_ids'])) if 'object_ids' in source else set()
            if relative_to==object_id or not {object_id,relative_to}<=tracked:
                raise ValueError('Choose two distinct source-tracked objects for the relative pose comparison.')
            comparison_pair=(object_id,relative_to)
        lo,hi=self.source_phases[phase_id]['time_s']
        windows = {phase_id: [lo, hi]}
        end = hi
        tolerance = None
        if through_phase_id is not None:
            ordered = list(self.source_phases)
            if through_phase_id not in self.source_phases or ordered.index(through_phase_id) <= ordered.index(phase_id):
                raise ValueError('Choose a later original source phase for the end of this observation.')
            following = self.source_phases[through_phase_id]['time_s']
            if window_s[1] < following[0]:
                # The phase label selects an exact source boundary. A decimal
                # endpoint rounded to the same native sample still reaches it.
                with np.load(Path(pending['candidate']['prepared'])/'reference.npz', allow_pickle=False) as archive:
                    tolerance = float(np.min(np.diff(archive['time_s'])))/2+1e-9
                if following[0] - window_s[1] <= tolerance:
                    window_s = [window_s[0], following[0]]
                else:
                    raise ValueError(
                        f'{through_phase_id} begins at {following[0]:g} s, after the requested end {window_s[1]:g} s. '
                        f'Extend window_s through that phase to at most {following[1]:g} s, or probe {phase_id} alone.')
            for pid in ordered[ordered.index(phase_id)+1:ordered.index(through_phase_id)+1]:
                windows[pid]=list(self.source_phases[pid]['time_s'])
            end = following[1]
        artifact_receipt = None
        if case_edit_artifact is not None:
            if edits is not None:
                raise ValueError('Supply inline edits or a workbench command artifact.')
            from .native_workbench_edits import load_control_edits
            loaded, artifact_receipt = load_control_edits(self.root/'session', case_edit_artifact,
                Path(pending['candidate']['prepared']), self.operation.binding['sha256'], list(windows),
                probe_start_span=(lo,hi) if through_phase_id is not None else None,
                probe_spans=windows if through_phase_id is not None else None)
            edited = [row for row in loaded if row['delta_waypoints'][0][0] <= window_s[1]]
            if not edited:
                raise ValueError('The artifact has no control edits before the end of this observation window.')
        else:
            edited = list(edits or ())
        terminal = None
        if (next(reversed(self.source_phases)) in windows and
                (window_s[1] > end or any(edit['delta_waypoints'][-1][0] > end for edit in edited))):
            with np.load(Path(pending['candidate']['prepared'])/'reference.npz', allow_pickle=False) as archive:
                _, terminal = reviewed_native_control_intervals(windows, self.source_phases, self.raw, archive['time_s'])
            if terminal is not None:
                end = terminal['original_native_end_s']
        # A source-video node boundary need not land on a native control
        # tick. Accept decimal rounding within half a native sample, keeping
        # the measurement inside the source node. Wider requests remain errors.
        if window_s[0]<lo or window_s[0]>hi or window_s[1]>end:
            if tolerance is None:
                with np.load(Path(pending['candidate']['prepared'])/'reference.npz', allow_pickle=False) as archive:
                    tolerance=float(np.min(np.diff(archive['time_s'])))/2+1e-9
            a,b=map(float,window_s)
            if 0<lo-a<=tolerance:a=lo
            if 0<a-hi<=tolerance:a=hi
            if 0<b-end<=tolerance:b=end
            window_s=[a,b]
        if not lo <= window_s[0] <= hi or not window_s[0] <= window_s[1] <= end:
            raise ValueError(f'Begin inside {phase_id} [{lo}, {hi}] and end within the requested source phases {windows}.')
        self_inputs = dict(observation_phases=windows, through_phase=through_phase_id)
        seal=pending['intent']
        if file_digest(seal['path'])!=seal['sha256']:
            raise ValueError('Bound control-window intent changed')
        intent=json.loads(Path(seal['path']).read_bytes())
        source_specs=intent['plan']['phases']
        spec = next((row for row in source_specs if row['phase_id'] == phase_id), {})
        same_target = spec.get('object_id') == object_id
        checks = (spec.get('object_response_decision') or {}).get('local_checks', [])
        self_inputs['response_checks'] = [
            ch for ch in checks
            if ch['window_s'][0] >= window_s[0] and ch['window_s'][1] <= window_s[1]
            and (same_target or ch.get('measure') == 'joint_position')
        ]
        self_inputs['only_target_joints'] = not same_target
        joint_phases={check['phase_id'] for check in self_inputs['response_checks']
                      if check['measure']=='joint_position'}
        joint_scope={}
        for joint_phase in sorted(joint_phases):
            node=intent['nodes'].get(joint_phase)
            if node is None:
                node=self.operation.node(joint_phase,('dynamics',))
            joint_scope[joint_phase]=[target['entity_id'] for target in node['object_goal']['targets']]
        self_inputs['source_joint_scope']=joint_scope
        # Source goals, including the actual functional counterpart, are
        # available even on exploratory plans without authored phases.
        load_objects=set()
        for pid in windows:
            node=self.operation.node(pid,())
            for item in node.get('object_goal',{}).get('targets',()):
                if set(item.get('roles',()))&{'manipulated','tool','target','receiver'}:
                    if item.get('entity_id'):load_objects.add(item['entity_id'])
        self_inputs['measurement_objects']=sorted(load_objects-{object_id})
        if edited:
            if file_digest(pending['intent']['path']) != pending['intent']['sha256']:
                raise ValueError('Control edit requires the sealed source intent')
            plan = intent['plan']
            specs = [spec for spec in plan['phases'] if spec['phase_id'] in windows]
            if any(edit['delta_waypoints'][0][0] > window_s[1] for edit in edited):
                raise ValueError('Observe a window containing or following the proposed edit')
            edit_windows = {pid: list(span) for pid, span in windows.items()}
            if terminal is not None and terminal['phase_id'] in edit_windows:
                edit_windows[terminal['phase_id']][-1] = terminal['original_native_end_s']
            self_inputs.update(edits=edited, edit_intervals=list(edit_windows.values()),
                               source_bundle=self.source.get('bundle'), source_specs=specs)
        if _rehearsal_pairs is not None:
            result = control_window.probe(pending['candidate']['prepared'], self.protocol, window_s, object_id,
                         self.root/'control_prefixes', preserve_through_s=preserve_through_s,
                         rehearsal_pairs=_rehearsal_pairs, **self_inputs)
            files = pending['trial_inputs']
            return dict(result, preflight_id=preflight_id, phase_id=phase_id,
                        reference_version=pending['candidate']['reference_version'],
                        source_card_sha256=self.operation.binding['sha256'],
                        model_sha256=files['model.mjb']['sha256'],
                        reset_sha256=files['INITIALIZATION.npz']['sha256'],
                        real_probe_arguments=dict(preflight_id=preflight_id, phase_id=phase_id, object_id=object_id,
                            window_s=window_s, **({'edits':edits} if edits is not None else {}),
                            **({'case_edit_artifact':case_edit_artifact} if case_edit_artifact is not None else {}),
                            **({'preserve_through_s':preserve_through_s} if preserve_through_s is not None else {}),
                            **({'through_phase_id':through_phase_id} if through_phase_id is not None else {})))
        key=identity(dict(preflight=preflight_id,inputs=pending['trial_inputs'],protocol=self.protocol,
                          control_edits=edited,intent=pending['intent']['sha256'],
                          phase=phase_id,observation_phases=windows,object=object_id,window=window_s,preserve_through_s=preserve_through_s,mujoco=mujoco.__version__,
                          code=[file_digest(__file__),
                                file_digest(object_revision.__file__),file_digest(native_operation_edits.__file__),file_digest(control_window.__file__),
                                file_digest(reference_execution.__file__),*[file_digest(p) for p in (execution.__file__,evaluation.__file__,mujoco._functions.__file__)]]))
        folder=Path(pending['intent']['path']).parent/'control_windows'/key
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/'request.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            receipt=folder/'completed.json'
            reused=receipt.is_file()
            if reused:
                bound=json.loads(receipt.read_bytes())
                if bound['path']!=str(folder/'result.json') or file_digest(bound['path'])!=bound['sha256']:
                    raise ValueError('Retained control-window result changed')
                result=json.loads(Path(bound['path']).read_bytes())
            else:
                result=control_window.probe(pending['candidate']['prepared'],self.protocol,window_s,object_id,
                                            self.root/'control_prefixes', pose_archive=folder/'poses.npz',
                                            preserve_through_s=preserve_through_s, draft_prefix=self._draft_prefix(pending,probe=True), **self_inputs)
                dump(folder/'result.json',result)
                bound=binding(folder/'result.json')
                from ..common import atomic_text
                atomic_text(receipt,json.dumps(bound))
        from .operation_control_probe_view import object_decision_context, phase_terminal_samples, remember
        decision = object_decision_context(self.operation, phase_id, result)
        from .source_probe_context import bound_goal_effect
        source_effects = bound_goal_effect(self.operation,self.original,pending,result,
            parent_folder=self.draft_diagnostic_folder(pending,retained=True) if result.get('changed_channels') else None,
            observed_pair=comparison_pair)
        refinement = remember(self.root, pending, phase_id, result, bound, decision=decision,
                              source_effects=source_effects, relative_to=relative_to)
        if refinement and refinement['status'] == 'missing_source_checks':
            refinement['planned_check_windows'] = [
                {k: check[k] for k in ('phase_id','measure','window_s','source_check_id') if k in check}
                for check in checks if same_target or check['measure'] == 'joint_position'][:8]
        rows=result['observations']
        visual_state = result.get('visual_state')
        if visual_state and (visual_state['path'] != str(folder/'poses.npz')
                             or file_digest(visual_state['path']) != visual_state['sha256']):
            raise ValueError('Stored short-window visual state does not match the control execution.')
        from .source_probe_context import observe
        try:
            source_comparison=observe(self.source,self.operation,phase_id,object_id,rows,
                                      self.received_source_examples(phase_id))
        except (ValueError,KeyError,OSError) as e:
            source_comparison=dict(available=False,reason=str(e))
        observation = dict(phase_id=phase_id, object_id=object_id, window_s=window_s,
                           probe_id=key, preflight_id=preflight_id, first=rows[0], has_poses=bool(visual_state))
        if relative_to is not None:
            observation['relative_to'] = relative_to
        from .operation_control_probe_view import probe_actions, probe_workbench_cards
        workbench_inputs=probe_workbench_cards(pending,key,result,bound)
        actions = probe_actions(observation, bool(result['changed_channels']))
        actions.pop('workbench_inputs',None)
        from .operation_control_probe_view import bound_python
        if cmd:=bound_python(dict(observation,workbench_inputs=workbench_inputs)):
            actions['recorded_python']=dict(tool='run_case_command',arguments=cmd)
        from .operation_workspace import short_experiment
        ordered_phases=list(self.source_phases)
        last_idx=ordered_phases.index(through_phase_id or phase_id)
        next_phase=ordered_phases[last_idx+1] if last_idx+1<len(ordered_phases) else None
        return {'probe_actions':actions, 'workbench_inputs':workbench_inputs, 'source_effects':source_effects,
                'experiment':short_experiment(pending,phase_id,next_phase,key,result,bound['sha256']),
                'available_measurement_methods':self.failure_methods(observation, phase_id),
                **{k:v for k,v in result.items() if k not in ('observations','control_edits')},
                'control_edits':result['control_edits'] if len(json.dumps(result['control_edits']))<=1600 else None,
                'control_archive':workbench_inputs['result.json'], 'samples':len(rows),
                'phase_terminal_samples':phase_terminal_samples(result),
                'probe_id':key, 'preflight_id':preflight_id,
                **({'recorded_python': actions['recorded_python']} if 'recorded_python' in actions else {}),
                **({'observe_actual_contact':dict(event_id=phase_id, probe_id=key,
                       first_s=visual_state['first_s'], last_s=visual_state['last_s'])} if visual_state else {}),
                **({'case_edit_artifact': artifact_receipt} if artifact_receipt else {}),
                **({'object_revision_context': decision} if decision is not None else {}),
                **({'same_window_original_source':source_comparison} if source_comparison is not None else {}),
                'first':rows[0],'last':rows[-1],'evidence':bound,'reused':reused,'refinement':refinement,
                'simulated_microsteps_this_call':0 if reused else result['warmup_microsteps']+result['sampled_microsteps']}

    def read_control_probe(self, preflight_id, phase_id, object_id, probe_id=None, analysis=None, analyses=None):
        from .operation_control_probe_view import analyze_many, read
        pending=self.plans.get(preflight_id)
        if pending is None:
            raise ValueError('Use a retained preflight ID from current_operation_trial.')
        self._check_trial_input_identity(pending)
        if probe_id is None and (analysis is not None or analyses is not None):
            if analyses is not None and analysis is not None:
                raise ValueError('Choose either analysis or analyses.')
            matches = read(pending, phase_id, object_id).get('probes', [])
            if len(matches) == 1:
                probe_id = matches[0]['probe_id']
            elif not matches:
                from .history import draft_workbench_call
                folder = self.draft_diagnostic_folder(pending, retained=True)
                if (folder/'DRAFT_INPUT.json').is_file() and (folder/'EXECUTION.json').is_file():
                    report = json.loads((folder/'EXECUTION.json').read_bytes())
                    view = self._draft_feedback(pending, report, summarize_gt=False)
                    command = draft_workbench_call(view)
                    if command:
                        return dict(available=False, evidence_kind='retained_diagnostic_draft',
                                    preflight_id=preflight_id, workbench_inputs=view['workbench_inputs'],
                                    recorded_python=command, new_simulation_steps=0,
                                    reason='The retained evidence is a draft. Edit this bound workbench call to compute the requested quantity.')
                return dict(available=False, evidence_kind='no_matching_measurement',
                            preflight_id=preflight_id, new_simulation_steps=0,
                            reason='This control candidate has no measured draft or matching short window. Reuse an existing probe from its original parent or measure the needed span.')
            else:
                return dict(available=False, evidence_kind='multiple_matching_short_windows',
                            preflight_id=preflight_id, probes=matches, new_simulation_steps=0)
        if analyses is not None:
            if analysis is not None:
                raise ValueError('Choose either analysis or analyses.')
            return analyze_many(pending, phase_id, object_id, probe_id, analyses)
        value=read(pending, phase_id, object_id, probe_id, analysis)
        if analysis is None and probe_id is not None and value.get('probes'):
            from .operation_control_probe_view import sealed_probe
            from .source_probe_context import bound_goal_effect
            data,_=sealed_probe(pending,phase_id,probe_id)
            value['probes'][0]['source_effects']=bound_goal_effect(self.operation,self.original,pending,data)
        return value

    def read_node_window(self, preflight_id, phase_id, source_frame=None, object_id=None):
        from .operation_node_window import node_window, publish_node_page
        trial = self.trials[preflight_id]
        result = node_window(trial, self.source_phases, self.raw, phase_id, source_frame, object_id)
        page=publish_node_page(self.root / 'node_pages', trial, result)
        return dict(page,compiled_object_context=object_revision.node_context(Path(trial['path'])/'prepared',self.source_phases[phase_id]['time_s']))

    def read_replay(self, preflight_id, phase_id, start, count, load_partners_for=None):
        if preflight_id not in self.trials:
            raise ValueError('Trial contacts require independent replay. For draft loads use inspect_operation_episode '
                             'with this preflight_id or mount draft_response.npz. For a window use the probe receipt.')
        trial = self.trials[preflight_id]
        if trial['contact_report'] is None:
            return dict(available=False, failure=trial['earliest_failure'])
        seal = trial['contact_report']
        from ..retarget.operation_contact_index import read_phase
        value, read_io = read_phase(seal, phase_id, index_ref=trial.get('operation_phase_index'),
                                    cache=self.root/'derived_contact_index')
        pairs = [row for row in value['pairs'] if row['phase_id'] == phase_id]
        if not 0 <= start <= len(pairs) or count < 1:
            raise ValueError(f'Choose a start between 0 and {len(pairs)} and a positive count.')
        stop = min(start + min(count, 64), len(pairs))
        tracking = trial.get('phase_tracking', {}).get(phase_id)
        windows = []
        measurement_name = f'{identity(phase_id)[:16]}_EXECUTION_MEASURES.json'
        measurement = next((entry for entry in trial.get('phase_measurement_files', [])
                            if Path(entry['path']).name == measurement_name), None)
        if measurement:
            path = Path(measurement['path'])
            if digest(path) != measurement['sha256']:
                raise ValueError('Retained tracking measurements changed')
            data = json.loads(path.read_text())
            rows = data['rows']
            if tracking is None:
                peak = max(rows, key=lambda row: row['palm_tracking_error_m'])
                tracking = [dict(side=data['side'], source_time_s=peak['time_s'], error_m=peak['palm_tracking_error_m'])]
            window_size = max(1, (len(rows)+7)//8)
            for offset in range(0, len(rows), window_size):
                span = rows[offset:offset+window_size]
                hand_peak = max(span, key=lambda row: row['palm_tracking_error_m'])
                body_peak = max(span, key=lambda row: row['object_position_error_m'])
                windows.append(dict(time_s=[span[0]['time_s'],span[-1]['time_s']], side=data['side'],
                    palm=dict(time_s=hand_peak['time_s'], error_m=hand_peak['palm_tracking_error_m'],
                              offset_world_m=hand_peak.get('actual_minus_target_palm_world_m')),
                    object=dict(time_s=body_peak['time_s'], error_m=body_peak['object_position_error_m'])))
        from agent_retarget.retarget.operation_contacts import (
            cross_digit_contact_witnesses, hand_penetration_witnesses, load_partner_summary,
        )
        result = dict(available=True, pairs=pairs[start:stop], count=len(pairs),
                    next_start=stop if stop < len(pairs) else None, contact_summary_io=read_io,
                    hand_penetration=hand_penetration_witnesses(value,phase_id),
                    same_hand_cross_digit_contacts=cross_digit_contact_witnesses(value,phase_id),
                    object_motion=[row for row in value['object_motion'] if row['phase_id'] == phase_id],
                    drives=value['drive_checks'].get(phase_id), palm_tracking_peaks=tracking,
                    tracking_windows=windows, timing=value['timing'])
        if load_partners_for is not None:
            result['concurrent_loads'] = load_partner_summary(value, phase_id, load_partners_for)
            from .terminal_evidence import judge_terminal_load
            material = next((entry['runs'] for entry in value.get('hand_material_runs', ())
                             if entry['phase_id'] == phase_id and entry['object_id'] == load_partners_for), [])
            result['last_solver_material_pairs'] = material[-1] if material else None
            for hand in ('left', 'right'):
                names = {p[1] for row in material for p in row['pairs'] if p[0] == hand}
                if names:
                    summary = judge_terminal_load(material, hand=hand, hand_geometries=names,
                        rule=dict(expect='loaded', basis_kind='diagnostic', basis='Any eligible hand material'),
                        end_time=material[-1]['last_source_time_s'], instance_id=load_partners_for)
                    result.setdefault('measured_hand_load_windows', {})[hand] = {
                        k: summary[k] for k in ('met_steps','solver_steps','first_gap','last_gap','gap_count')}

        return result

    def supervisor_feedback(self):
        from .supervisor_feedback import matched
        from .native_dynamics import verify_replay_pair

        directory = self.root / 'supervisor_feedback' / 'packets'
        if not directory.is_dir() or not any(directory.iterdir()):
            return {}, []
        reference_version = digest(self.parent/'reference.npz')
        execution, _ = self._paired_execution(reference_version)
        found, summaries = {}, []

        def attach(prepared, execution, version, scope):
            files, receipts = matched(self.root, source_card_sha256=self.operation.binding['sha256'],
                model_sha256=digest(prepared/'model.mjb'), reference_sha256=version,
                execution_sha256=digest(execution/'execution.npz'), allowed_phases=self.source_phases, scope=scope)
            found.update(files)
            summaries.extend(receipts)

        if execution is not None:
            attach(self.parent, execution, reference_version, 'current_parent')
        if isinstance(getattr(self, 'baseline', None), dict):
            prepared = Path(self.baseline['prepared'])
            baseline_version = digest(prepared/'reference.npz')
            if execution is None or baseline_version != reference_version:
                baseline_execution = Path(self.baseline['execution'])
                verify_replay_pair(prepared, baseline_execution, reference_version=baseline_version)
                attach(prepared, baseline_execution, baseline_version, 'prior_independent_replay')
        return found, summaries

    def pending_supervisor_feedback(self):
        return self.supervisor_feedback()[1]

    def workbench_inputs(self, tracking_sha):
        from .case_workbench import compiled_inputs
        from .native_instance_identity import phase_assignment_inputs

        state = self.state()
        version = state['reference_version']
        parent_version = digest(self.parent/'reference.npz')
        values = compiled_inputs(None, prepared=state['prepared'])
        from .operation_node_window import page_inputs
        values.update(self.returned_inputs)
        if getattr(self, 'native_images', None) is not None:
            values.update(self.native_images.source_context_inputs())
        if self.reviewed_delivery_selection is not None:
            values['reviewed_dynamics_selection.json'] = self.reviewed_delivery_selection
        values.update(self.supervisor_feedback()[0])
        values.update(page_inputs(self.root / 'node_pages'))
        from .operation_control_probe_view import recent_workbench_inputs
        values.update(recent_workbench_inputs(self.root,self.pending))
        from ..common import verified_digest

        def draft_inputs(record, prefix=''):
            reference_version = record['candidate']['reference_version']
            draft = self.draft_diagnostic_folder(record, retained=True)
            receipt = draft/'DRAFT_INPUT.json'
            if receipt.is_file():
                seal = json.loads(receipt.read_bytes())
                report = draft/'EXECUTION.json'
                report_data = json.loads(report.read_bytes())
                report_inputs = report_data['input_sha256']
                if (seal['reference']['sha256'] != reference_version or seal['source_card'] != self.operation.binding
                        or verified_digest(report) != seal['report']
                        or report_inputs['model.mjb'] != record['trial_inputs']['model.mjb']['sha256']
                        or report_data['independently_replayed']):
                    raise ValueError('Draft diagnostic differs from its staged controls or compiled model.')
                archive = draft/'execution.npz'
                execution_sha = report_inputs['execution.npz']
                if verified_digest(archive) != execution_sha:
                    raise ValueError('Retained full draft execution archive changed.')
                inputs = {'draft_EXECUTION.json': dict(path=report, sha256=seal['report']),
                          'draft_execution.npz': dict(path=archive, sha256=execution_sha),
                          'draft_protocol.json': dict(path=draft/'protocol.json', sha256=report_inputs['protocol.json'])}
                if prefix:
                    inputs['draft_model.mjb'] = dict(path=draft/'model.mjb', sha256=report_inputs['model.mjb'])
                response = draft/'DRAFT_RESPONSE.npz'
                bound = report_inputs.get(response.name)
                if bound:
                    if verified_digest(response) != bound:
                        raise ValueError('Retained draft contact and pose samples changed.')
                    inputs['draft_response.npz'] = dict(path=response, sha256=bound)
                return {prefix + name: binding for name, binding in inputs.items()}
            return {}

        if self.pending is not None:
            values.update(draft_inputs(self.pending))
        retained_draft = None
        for previous in reversed(self.plans.values()):
            if previous is self.pending:
                continue
            if previous_inputs := draft_inputs(previous, 'retained_'):
                values.update(previous_inputs)
                retained_draft = dict(preflight_id=previous['id'],
                    reference_version=previous['candidate']['reference_version'], handles=list(previous_inputs))
                break
        roles = {}

        def attach(role, prefix, reference_version):
            execution, trial = self._paired_execution(reference_version)
            if execution is None:
                return
            values.update({prefix + alias: path for alias,path in
                           compiled_inputs(None, execution=execution).items()})
            report = json.loads((execution/'EXECUTION.json').read_text())
            sealed = report.get('input_sha256', {})
            model_sha = sealed.get('model.mjb', report.get('model_sha256'))
            execution_sha = sealed.get('execution.npz', report.get('execution_sha256'))
            if role == 'current' and trial is not None:
                pins = (self.plans.get(trial['preflight_id']) or {}).get('trial_inputs') or {}
                bound = (pins.get('BINDINGS.json') or {}).get('sha256')
                if (bound and model_sha and (pins.get('model.mjb') or {}).get('sha256') == model_sha
                        and (pins.get('reference.npz') or {}).get('sha256') == reference_version):
                    values['compiled_BINDINGS.json'] = dict(path=Path(state['prepared'])/'BINDINGS.json', sha256=bound)
            roles[role] = dict(reference_version=reference_version, model_sha256=model_sha,
                               execution_sha256=execution_sha, archive=prefix+'actual_execution.npz',
                               receipt=prefix+'actual_EXECUTION.json',
                               trial_id=trial['preflight_id'] if trial else None)
            if scores := report.get('object_surface_metrics'):
                path = execution/scores['file']
                if digest(path) != scores['sha256']:
                    raise ValueError('Object surface measurements changed for the named replay')
                handle = prefix+'object_surface_metrics.json'
                values[handle] = dict(path=path, sha256=scores['sha256'])
                roles[role]['object_surface_metrics'] = handle
            if trial is not None:
                values[prefix+'operation_round.json'] = execution.parent/'OPERATION_ROUND.json'
            key = execution_sha[:16] + '_' + model_sha[:16]
            aligned = self.root/'source_camera'/key/'REGISTERED_PROJECTIONS.json'
            if aligned.is_file():
                values[prefix+'registered_source_projections.json'] = aligned
                from agent_retarget.retarget.source_hand_observations import matching_registered_hand_observations
                hands = matching_registered_hand_observations(execution, Path(self.source['manifest']), aligned,
                                                              model_sha=model_sha, execution_sha=execution_sha)
                if hands is not None:
                    values[prefix+'registered_hand_observations.json'] = hands

        attach('current', '', version)
        values['parent_compiled_reference.npz'] = dict(path=self.parent/'reference.npz', sha256=parent_version)
        if parent_version != version:
            attach('selected_parent', 'parent_', parent_version)
        newest = next((row for row in reversed(self.trials.values()) if row['completed_replay']), None)
        if newest and newest['reference_version'] not in (version, parent_version):
            attach('latest_historical_trial', 'latest_trial_', newest['reference_version'])
        if isinstance(self.baseline, dict):
            baseline = Path(self.baseline['execution'])
            values['prior_independent_replay.npz'] = baseline/'execution.npz'
            values['prior_independent_replay_receipt.json'] = baseline/'EXECUTION.json'
        elif isinstance(self.baseline, (str, Path)):
            values['prior_independent_replay.npz'] = self.baseline

        prepared = Path(state['prepared'])
        assignments,_ = phase_assignment_inputs(self.root/'instance_assignments', self.operation.binding['sha256'],
            digest(prepared/'model.mjb'), self.source_phases, tracking_sha)
        values.update(assignments)
        selection = dict(current_reference_version=version, selected_parent_version=parent_version,
                         current_preflight=self.pending['id'] if self.pending else None, actual_replay_roles=roles,
                         **(dict(retained_draft=retained_draft) if retained_draft else {}),
                         original_archive='prior_independent_replay.npz' if self.baseline else None)
        selections = self.root/'replay_selections'
        selections.mkdir(exist_ok=True)
        selection_path = selections/(identity(selection)+'.json')
        if not selection_path.exists():
            dump(selection_path, selection)
        values['case_replay_selection.json'] = selection_path
        values['task_card.json'] = self.operation.binding['path']
        values['source.json'] = self.source['manifest']
        if self.source.get('source_kind') == 'provided_human_reference':
            reference = self.source.get('reference_artifact') or {}
            if reference.get('human_or_object_gt_modified') is False:
                for field, handle in (('source_motion', 'source_gt_motion.npz'),
                                      ('source_geometry', 'source_gt_hand_geometry.npz')):
                    path, signature = reference.get(field), reference.get(field + '_sha256')
                    if path and signature and self.source['input_sha256'].get(path) == signature:
                        values[handle] = dict(path=path, sha256=signature)
        # Distinct immutable first guide, current proposal, and actual replay. The
        # original native input never follows parent/candidate control revisions.
        values['original_native_reference.npz'] = dict(self.state_inputs['first_reference'])
        values['original_native_model.mjb'] = dict(self.state_inputs['first_model'])
        if self.source.get('kinematic_delivery'):
            values['kinematic_delivery.json'] = self.source['kinematic_delivery']
        adopted=self.root/'RETAINED_ADOPTION.json'
        if adopted.is_file():
            values['retained_adoption.json']=adopted
            current=next(reversed(self.trials.values()),None)
            if current and current.get('source_review'):
                values['retained_independent_source_review.json']=current['source_review']
        from .object_first_policy import paper_field,public_receipt
        # Do not expose offline paper data files. Keep physical evidence and source GT.
        for h in list(values):
            if 'object_surface_metrics' in h:
                values.pop(h);continue
            if h.endswith(('EXECUTION.json','operation_round.json','replay_selection.json','replay_receipt.json')):
                entry=values[h]
                raw=Path(entry['path'] if isinstance(entry,dict) else entry)
                if raw.is_file():
                    redacted=public_receipt(raw,self.root/'physical_workbench_views')
                    if redacted!=raw:values[h]=dict(path=redacted,sha256=digest(redacted))
        return values

    def inspect_kinematic_pose_alignment(self, phase_id, object_ids, times_s):
        """Show the exact released GT to compiled-reference pose path."""
        import mujoco
        from ..common import verified_digest
        from ..retarget.pose_alignment import inspect_pose_alignment
        from ..retarget.reference_execution import replay_binding_scope

        phase = self.source_phases[phase_id]
        start, end = phase['time_s']
        if any(not start<=float(t)<=end for t in times_s):
            raise ValueError(f'Choose source times from {phase_id}, between {start} and {end} seconds.')
        binding = self.source.get('reference_artifact') or {}
        if (self.source.get('source_kind')!='provided_human_reference'
                or binding.get('human_or_object_gt_modified') is not False):
            return dict(phase_id=phase_id, available=False, reference_kind='No authoritative released GT track')
        path = binding['source_motion']
        if verified_digest(path)!=binding['source_motion_sha256']:
            raise ValueError('The published original object GT track changed.')
        root = Path(self.original)
        model = mujoco.MjModel.from_binary_path(str(root/'model.mjb'))
        bindings,_ = replay_binding_scope(root)
        with np.load(path, allow_pickle=False) as motion, np.load(root/'reference.npz',allow_pickle=False) as reference:
            evidence = inspect_pose_alignment(model,reference,bindings,motion,object_ids,times_s)
        return dict(phase_id=phase_id, available=True, source_motion_sha256=binding['source_motion_sha256'],
                    reference_sha256=digest(root/'reference.npz'), task_card=self.operation.binding, **evidence)

    def inspect_kinematic_hand_object(self, phase_id, hand_sides, object_ids=None, source_frames=None, dense=False):
        """Read the original IK on its own model; optionally apply the historical contact witness."""
        from .kinematic_contact_evidence import clearance, inspect

        if dense:
            result = clearance(self.original, self.operation, phase_id, hand_sides)
            examples = result.pop('failed_frame_witnesses')
            result['example_failed_frames'] = sorted(examples, key=lambda row: row['signed_distance_m'])[:5]
            return result
        if not (object_ids and source_frames):
            raise ValueError('Provide the object IDs and source frames, or use dense=True for the node sweep.')
        return inspect(self.original, self.operation, phase_id, object_ids, source_frames, hand_sides)

    def read_source_object_gt(self, phase_id, object_ids, times_s, relative_to=None, hand_sides=()):
        """Read the immutable source object track at selected times on the semantic node."""
        from ..retarget.stage_source import inspect_source_reference, load

        phase = self.source_phases[phase_id]
        source = load(self.source['bundle'])
        clock = np.asarray(source.sample()['source_time_s'])
        start, stop = phase['time_s']
        if any(not np.isfinite(t) or not start <= t <= stop for t in times_s):
            raise ValueError(f'Choose source times inside {phase_id} [{start}, {stop}] s.')
        indices = [int(np.argmin(abs(clock-t))) for t in times_s]
        reference = inspect_source_reference(source, list(dict.fromkeys(indices)))
        available_hands = set(source.active_hands)
        requested_hands = set(hand_sides)
        requested_ids = set(object_ids) | ({relative_to} if relative_to else set())
        rows = {}
        observed = set()
        for index, sample in zip(dict.fromkeys(indices), reference['samples'], strict=True):
            transforms = (sample.get('object_transforms_original_world')
                          or sample['object_transforms_world'])
            observed.update(transforms)
            row = dict(source_index=index, source_frame_id=sample.get('source_frame_id'),
                       source_time_s=sample['source_time_s'],
                       original_world={key: transforms[key] for key in object_ids if key in transforms})
            hand_joints = sample.get('hand_joints_original_world_m') or sample.get('hand_joints_world_m', {})
            if hand_sides:
                row['source_hand_joints_world_m'] = {side: hand_joints[side] for side in hand_sides if side in hand_joints}
            if relative_to and relative_to in transforms:
                anchor = np.asarray(transforms[relative_to])
                row['relative_to_object'] = {key: np.linalg.solve(anchor, transform).tolist()
                    for key, transform in row['original_world'].items()}
                if hand_sides:
                    row['source_hand_joints_in_relative_object_m'] = {
                        side: np.linalg.solve(anchor[:3, :3], (np.asarray(points) - anchor[:3, 3]).T).T.tolist()
                        for side, points in row['source_hand_joints_world_m'].items()}
            rows[index] = row
        return dict(phase_id=phase_id, interval_s=phase['time_s'],
                    reference_kind=reference['reference_kind'],
                    task_card=self.operation.binding, relative_to=relative_to,
                    absent_hand_tracks=sorted(requested_hands-available_hands),
                    source_motion_sha256=self.source.get('reference_artifact', {}).get('source_motion_sha256'),
                    coordinates=reference.get('coordinates', 'Published estimate world, metres'),
                    simulation_world_from_original_world=reference.get('simulation_world_from_original_world'),
                    absent_object_tracks=sorted(requested_ids-observed),
                    available_source_object_ids=sorted(observed),
                    samples=[dict(rows[index], requested_source_time_s=t) for index,t in zip(indices,times_s,strict=True)])

    def run(self, *, session_runner=None):
        from functools import wraps
        from .session import run

        dispatch = run if session_runner is None else session_runner

        def tool(name, method, description, schema):
            @wraps(method)
            def guarded(*args, **kwargs):
                try:
                    return method(*args, **kwargs)
                except (ValueError, KeyError, TypeError, OSError, IndexError) as error:
                    raise ToolFeedbackError(str(error)) from error
            return Tool(name, description, guarded, schema, dict(type='object'))

        def source_stage(phase_id, *, compact=False):
            trial = next(reversed(self.trials.values()), None)
            failure = trial['earliest_failure'] if trial else None
            visual_rechecks = trial.get('visual_rechecks', {}) if trial else {}
            experiment = trial.get('experiment') if trial else None
            bounds=self.source_phases[phase_id]['time_s'] if phase_id else None
            from .operation_control_probe_view import recent, probe_actions
            short_windows=recent(self.root, self.pending, phase_id)
            decision = next((window['object_revision_context'] for window in short_windows
                             if 'object_revision_context' in window), None)
            visible_windows = [{key: value for key, value in window.items()
                                if key in ('preflight_id','probe_id','phase_id','object_id','window_s','refinement')}
                               if compact else {key: value for key, value in window.items() if key != 'object_revision_context'}
                               for window in short_windows]
            for item, original in zip(visible_windows, short_windows):
                item['probe_actions'] = probe_actions(original, bool(original.get('changed_channels')))
                if item is visible_windows[0]:
                    from .operation_control_probe_view import bound_python
                    if call:=bound_python(original):
                        item['probe_actions']['recorded_python']=dict(tool='run_case_command',arguments=call)
            compact_owner = trial.get('owner_source_assessment') if trial else None
            return dict(latest_real_control_probes=visible_windows,
                        **({'owner_source_assessment': {
                            k: compact_owner[k] for k in ('pending_phases','failed_phases','reused_prefix_phases','status') if k in compact_owner}}
                           if compact and compact_owner else {}),
                        **({'current_object_revision': decision,
                            'compiled_object_context': object_revision.node_context(self.parent,bounds)}
                           if not compact else {}),
                        **({'object_preflight_requirements': object_revision.planning_contract(self.operation,self.source_phases,phase_id)}
                           if phase_id is not None else {}),
                        parent_reference_version=digest(self.parent/'reference.npz'),
                        successful_baseline=self.successful_baseline['preflight_id'] if self.successful_baseline else None,
                        retained_parent_reason=(trial.get('parent_retained') or {}).get('reason') if trial else None,
                        current_reference_version=self.state()['reference_version'],
                        staged_preflight=self.pending['id'] if self.pending else None,
            staged_conflicts=[dict(phase_id=row['phase_id'],cause=row['cause'])
                              for row in self.pending['physical_conflicts']] if self.pending else [],
                        previous_trial=trial['preflight_id'] if trial else None,
                        earliest_failure=failure if not phase_id or not failure or
                        failure.get('phase_id') in (None, phase_id) else None,
                        **(dict(visual_rechecks={k:v for k,v in visual_rechecks.items()
                                                 if phase_id is None or phase_id == k}) if visual_rechecks else {}),
                        **(dict(experiment=experiment) if experiment and phase_id in (None, experiment['phase_id']) else {}),
                        retained_attempts=len(self.trials),
                        **(dict(returned_workbench_evidence=dict(
                            parent_reference_version=self.initial_operation['first_native_input_version'],
                            input_handles=sorted(self.returned_inputs),
                            use='Use read_case_file(path="/inputs/<handle>") for text or run_case_command for arrays. '
                                'Check their stated parent and source frame before reusing a diagnosis. '
                                'Choose and verify any control revision in this role.'))
                           if phase_id is None and self.returned_inputs else {}),
                        **(dict(received_original_rgb=self.received_source_examples(phase_id))
                           if phase_id in self.source_phases else {}))

        def record_phase_read(phase_id, task_card_sha256):
            if task_card_sha256 != self.operation.binding['sha256']:
                raise ValueError('Use the bound source operation for this trial')
            if phase_id is not None:
                self.read_nodes.add(phase_id)
                self.round_observation_focus = phase_id
            else:
                self.read_summary = True
            self._save_state()

        source_tools = self.operation.tools(('kinematics', 'dynamics'), inspect=self.rgb.inspect_frames,
                                            current=source_stage, on_read=record_phase_read)
        from .native_instance_identity import instance_tool
        identity_tools = [instance_tool(self.operation, lambda: self.state()['prepared'], lambda: self.source.get('bundle'),
                                        bindings_root=self.root/'instance_assignments')]
        string, integer = dict(type='string'), dict(type='integer')
        probe_query = _object(preflight_id=string, phase_id=string, object_id=string)
        probe_query['properties']['probe_id']=string
        analysis = _object(kind=dict(enum=['support','palm_relative']))
        analysis['properties'].update(window_s=dict(type='array',minItems=2,maxItems=2,items=dict(type='number')),
                                      side=dict(enum=['left','right']))
        probe_query['properties']['analysis']=analysis
        probe_query['properties']['analyses'] = dict(type='array', minItems=1, maxItems=8,
            items=dict(analysis, properties=dict(analysis['properties'], object_id=string)))
        node_query = _object(preflight_id=string, phase_id=string)
        node_query['properties'].update(source_frame=integer, object_id=string)
        replay_query = _object(preflight_id=string, phase_id=string, start=integer, count=integer)
        replay_query['properties']['load_partners_for'] = string
        view_query = _object(phase_id=string)
        view_query['properties'].update(frame_indices=dict(type='array', items=integer, minItems=1),
            window=dict(type='array', items=integer, minItems=2, maxItems=2),
            detail_box=dict(type='array', items=dict(type='number', minimum=0, maximum=1), minItems=4, maxItems=4),
            preflight_id=string)
        windows = {phase: row['time_s'] for phase, row in self.source_phases.items()}
        assessment_check = _object(check_id=string, frame=integer, verdict=dict(enum=['preserved','violated','undetermined']),
                                   basis=string, measurements=dict(type='array', items=string))
        assessment_check['properties']['functional_effect'] = string
        assessment_check['properties']['workbench_evidence'] = dict(type='array', items=_object(
            job=string, path=string, sha256=string, basis=dict(enum=['parent_replay']), finding=string, informs=string))
        assessment = _object(phase_id=string, verdict=dict(enum=['preserved','violated','undetermined']), basis=string,
                             images=dict(type='array', items=string), checks=dict(type='array', items=assessment_check))
        scope = _object(object_id=string, side=dict(enum=['left','right']))
        scope['properties']['component_joint'] = string
        assessment['properties']['measurement_scope'] = scope
        assessment['required'].remove('images')
        assessment_arguments=_object(preflight_id=string,disposition=dict(enum=['continue','select','refine']),
                                     assessments=dict(type='array',items=assessment))
        assessment_arguments['properties']['gt_review']=_object(
            whole_motion_basis=string,
            judgments=dict(type='array',items=_object(check_id=string,verdict=dict(enum=['preserved','violated','undetermined']),basis=string)))
        review_query = _object(preflight_id=string, phase_id=string)
        review_query['properties'].update(evidence=dict(type='boolean'), measurement_scope=scope)
        hand_query = _object(sides=dict(type='array', items=dict(enum=['left', 'right'])))
        hand_query['properties']['part'] = dict(enum=['wrist','palm','thumb','index','middle','ring','pinky'])
        draft_query = _object()
        draft_query['properties'].update(preflight_id=string, preserve_through_s=dict(type='number'), edits=dict(type='array', items=control_edit_schema()),
            phase_ids=dict(type='array', items=string, minItems=1), case_edit_artifact=_object(job=string, path=string, sha256=string))
        observation = _object(phase_id=string, object_id=string)
        observation['properties'].update(relative_to=string, window_s=dict(type='array',items=dict(type='number'),minItems=2,maxItems=2))
        draft_query['properties']['observe'] = observation
        replay_request = _object(preflight_id=string)
        replay_request['properties']['visual_checks'] = dict(type='array', items=_object(phase_id=string,
            verdict=dict(enum=['supported','uncertain','violated']), basis=string, native_handles=dict(type='array', minItems=1, items=string)))
        replay_request['required'].append('purpose')
        replay_request['properties'].update(purpose=dict(enum=['explore_window','explore_full','delivery']),
            observe=observation, recommendation=string, through_phase_id=string)
        episode_query = _object()
        episode_query['properties']['preflight_id'] = string
        episode_query['properties']['with_source_views'] = dict(type='boolean')
        gt_trace=dict(type='object',properties=dict(only=dict(type='boolean'),detail=dict(type='boolean'),phase_ids=dict(type='array',items=string,uniqueItems=True),object_ids=dict(type='array',items=string,uniqueItems=True),
            relative_pairs=dict(type='array',items=dict(type='array',items=string,minItems=2,maxItems=2)),
            position_m=dict(type='number',minimum=0),angle_deg=dict(type='number',minimum=0),
            motion_position_m=dict(type='number',exclusiveMinimum=0),motion_angle_deg=dict(type='number',exclusiveMinimum=0),
            motion_look_s=dict(type='number',exclusiveMinimum=0)),additionalProperties=False)
        episode_query['properties']['gt_trace']=gt_trace
        transfer_query = _object(object_id=string,
            window_s=dict(type='array', minItems=2, maxItems=2, items=dict(type='number')),
            hand_sides=dict(type='array', minItems=1, uniqueItems=True, items=dict(enum=['left','right'])))
        transfer_query['properties']['supporting_objects'] = dict(type='array', items=string, uniqueItems=True)
        episode_query['properties']['transfer'] = transfer_query

        def parent_state():
            return dict(prepared=str(self.parent), reference_version=digest(self.parent/'reference.npz'))

        def paired_state(state):
            execution, _ = self._paired_execution(state['reference_version'])
            if execution is None:
                available = [(row['preflight_id'], row['reference_version'][:12])
                             for row in self.trials.values() if row['completed_replay']]
                parent_version = digest(self.parent/'reference.npz')
                parent = (' Use reference_scope=parent for that replay.' if parent_version != state['reference_version']
                          and self._paired_execution(parent_version)[0] is not None else '')
                raise ValueError(f'Current {state["reference_version"][:12]} has no independent replay.{parent} '
                                 f'Retained independent IDs: {available[-4:]}. Use the draft diagnostics or select/read '
                                 'an explicit retained trial if that is the version you intend to measure.')
            return dict(state, execution=str(execution))

        def actual_state():
            return paired_state(self.state())

        def parent_actual_state():
            return paired_state(parent_state())

        def first_actual_state():
            return dict(self.baseline, reference_version=self.baseline.get('reference_version') or
                        digest(Path(self.baseline['prepared'])/'reference.npz'))

        baseline = first_actual_state if isinstance(self.baseline, dict) else None
        object_gt_query = _object(phase_id=string,
            object_ids=dict(type='array', items=string, minItems=1, maxItems=3, uniqueItems=True),
            times_s=dict(type='array', items=dict(type='number'), minItems=1, maxItems=8, uniqueItems=True))
        object_gt_query['properties']['relative_to'] = string
        object_gt_query['properties']['hand_sides'] = dict(type='array', minItems=1, maxItems=2, uniqueItems=True,
            items=dict(enum=['left', 'right']))
        alignment_query = _object(phase_id=string,
            object_ids=dict(type='array', items=string, minItems=1, maxItems=3, uniqueItems=True),
            times_s=dict(type='array', items=dict(type='number'), minItems=1, maxItems=8, uniqueItems=True))
        geometry_query = _object(phase_id=string,
            hand_sides=dict(type='array', items=dict(enum=['left','right']), minItems=1, maxItems=2, uniqueItems=True))
        geometry_query['properties'].update(
            object_ids=dict(type='array', items=string, minItems=1, maxItems=3, uniqueItems=True),
            source_frames=dict(type='array', items=dict(type='integer'), minItems=1, maxItems=5, uniqueItems=True),
            dense=dict(type='boolean'))
        tools = [*source_tools, *identity_tools,
            tool('inspect_kinematic_pose_alignment', self.inspect_kinematic_pose_alignment,
                 'Compare released object GT, bound kinematic goals and actual compiled object poses at same-source times. '
                 'Shows coordinate registration and per-body residuals, and identifies absent tracks. '
                 'Use source RGB and contact geometry to judge whether a visible or functional mismatch needs repair.',
                 alignment_query),
            tool('inspect_kinematic_hand_object', self.inspect_kinematic_hand_object,
                 'Inspect the original kinematic trajectory before gravity or control using the old RUA1 material-surface verifier. '
                 'Use the current semantic node, actual source frames and bound object IDs. The report identifies each finger/palm '
                 'surface and a nearest witness in the compiled object frame. Set dense=True to inspect every saved sample of the '
                 'node for gross penetrations independently of mask settings. Optional evidence for your choice of local edit and '
                 'source-video review, never a physical success decision.',
                 geometry_query),
            tool('read_source_object_gt', self.read_source_object_gt,
                 'Read the bound original object reference first in a repair. Give phase_id, source clock '
                 'times_s and object_ids. Set relative_to for another tracked object. Returns original '
                 'data provenance, actual sampled times, and original-world or counterpart-relative poses. '
                 'On the same immutable samples, hand_sides=[left,right] also returns source hand joints.',
                 object_gt_query),
            *calculation_tools(self.state, self.root/'calculations', event_windows=windows,
                               execution_provider=actual_state, baseline=baseline,
                               parent_provider=parent_state, parent_execution_provider=parent_actual_state),
            *self.native_images.tools(),
            tool('current_operation_trial', self.current, 'Read the live parent, source phase clock, first measured failure, staged replay coverage and current workbench witnesses.', _object()),
            tool('inspect_operation_episode', self.inspect_operation_episode,
                 'Read actual object motion, named contacts and same-clock GT for a selected replay or diagnostic draft. gt_trace={only:true} reads retained pose evidence without contacts or simulation; detail=true, object_ids, phase_ids and relative_pairs select detailed fields. Draft evidence cannot establish delivery. '
                 'With with_source_views=true, get original and simulated views over that replay. Use transfer={object_id,window_s,hand_sides,supporting_objects} '
                 'to read continuous hand and named receiver loads and vertical object velocity through a phase boundary.', episode_query),
            tool('inspect_registered_source_view', self.inspect_source_camera,
                 'Compare source RGB and actual replay on the same camera. Pass phase_id alone or window=[first,last] to sample the motion on its original clock, or frame_indices for exact frames. detail_box crops both panes identically. Pass a preflight_id for an unexecuted staged FK preview or a retained independent replay. The result identifies which state was rendered.',
                 view_query),
            tool('read_operation_trial_review', self.read_trial_review,
                 'Read saved source judgments, or pass evidence=True to get exact frame anchors, delivered image handles and numerical field names for one independent replay. Use the same measurement_scope in the assessment.',
                 review_query),
            tool('record_operation_source_assessment', self.record_owner_source,
                 'Cite observed source frame(s) and this preflight; image handles are optional and resolved from exact current or original observations. If a cited frame is genuinely unobserved the same broker delivers it before the owner may sign. Use read_operation_trial_review with evidence=True for exact citations. Multiple in-phase frames may support the same check ID. Use one verdict for that check and include the applicable original frame anchors. For unplanned phases, measurement_scope with object_id and side reads actual numbers on demand; use actual workbench evidence for custom or ambiguous instance bindings. Record your own source decisions after this exact actual replay. Submit only new or changed phases. With disposition=continue, record a violated or undetermined phase with the observed check IDs; you can leave unrelated checks open. The owning Agent decides if each phase is achieved in the represented task, including justified hand adaptation or an explicitly unknown or out-of-simulation effect. Record every source check honestly, preserve the limitation in its basis, and do not claim an unobserved external result. Select/refine only when the source action, Humanlike functional hand relations AND reliable GT for each object (world position, rotation, functional relative pose, active windows and quiet holds, release and true terminal) are adequately reproduced on this replay. Material reliable GT differences are unresolved, not optional optimization. Read owner_gt_review and submit your own gt_review in this same call with a concrete basis for each measured check and whole_motion_basis. Use continue to repair; no host numerical cutoff, second reviewer or new replay. Unknown external effects remain unknown and do not by themselves decide an otherwise reproduced observable task. Use measured comparisons to choose the delivery. Refine preserves the earlier baseline by default when a candidate regresses. Pass any owner-verified ID with assessments=[] and disposition=select to deliver your chosen replay. Keep unknown source quantities undetermined; distinguish the demonstrated mechanical input from any unmodeled downstream effect, and do not iterate on unavailable state. For a witnessed hand variation with the action preserved, document functional_effect and cite measured object or support evidence.',
                 assessment_arguments),
            tool('inspect_operation_trial_model', self.inspect_model, 'For a wrist or finger edit, supply sides and part (wrist/thumb/index/middle/ring/pinky) for separate joint_position_edit and actuator_commands, axes, units and ranges in one short reply. Use part=palm for exact compiled body, site and collision names, including for workbench code. For a command edit use the actuator_commands name. Omit part for the full compiled scene and hand inventory.',
                 hand_query),
            tool('inspect_operation_trial_motion', self.inspect_native_motion,
                 'Read bounded current, parent and available first-coarse native coordinates for one original phase.',
                 _object(phase_id=string, qpos_indices=dict(type='array', items=integer), start=integer, count=integer)),
            tool('select_operation_trial_parent', self.select_parent,
                 'Choose a retained control preflight_id, exact full-draft evidence ID that uniquely binds a preflight, or physical replay trial_id as the parent of later edits. A draft selects controls without claiming independent replay. A new experiment preserves earlier controls and the successful baseline. Pass null to keep the current parent and clear staging.',
                 _object(trial_id=dict(type=['string','null']))),
            tool('prepare_operation_trial', self.prepare,
                'Use a retained preflight_id directly for probe or draft. Stage coordinated wrist, finger or drive edits to test a specific question. Optional plan.focus '
                'selects one existing phase_id and check field to receive its prediction and actual result immediately. '
                'Each source_checks row needs id, measurement and expected, or map ID to a descriptive string. '
                'Use plan.responds_to with the failed trial_id and the specific changed decision when acting on a rebuttal. '
                'When repairing object support, carry, slip, turn or surface operation, read the actual parent response or workbench load evidence; '
                'link it through calculation_ids/workbench_evidence and object_response_decision (failure window, diagnosis, control hypothesis, '
                'expected object response, verification window). Include a physical check that can refute it. A pure geometry fix needs no load prescription.',
                _object(plan=plan_schema(REPLAY_FIELDS))),
            tool('extend_operation_preflight', self.extend_preflight,
                 'Keep the staged control and all prior phase checks. Read the missing source phases, submit only '
                 'their specifications, and supply additional_relations only for those phases (or []).',
                 _object(preflight_id=string, additional_phases=plan_schema(REPLAY_FIELDS)['properties']['phases'],
                         additional_relations=plan_schema(REPLAY_FIELDS)['properties']['contact_relations'])),
            tool('inspect_operation_preflight', self.read_preflight, 'Page preflight witnesses, or section visual_evidence for generated, received and unassessed contact images (conflicts: up to 50).',
                 _object(preflight_id=string, phase_id=string, section=string, start=dict(type='integer',minimum=0),
                         count=dict(type='integer',minimum=1,maximum=64))),
            tool('inspect_operation_nearby_geometry', self.inspect_optional_nearby,
                 'Resolve a concrete hand/object hypothesis with exact compiled distances at explicit source times. '
                 'The default preflight has no optional neighbors. Choose hand_to_object for grasp clearance or '
                 'all_selected_pairs for all eligible geometry with a selected hand or object. The complete exact results are paged.',
                 _object(preflight_id=string,phase_id=string,object_id=string,hypothesis=string,
                         sides=dict(type='array',items=dict(enum=['left','right']),minItems=1,uniqueItems=True),
                         window_s=dict(type='array',items=dict(type='number'),minItems=2,maxItems=2),
                         scope=dict(enum=['hand_to_object','all_selected_pairs']),start=integer,count=integer)),
            *([] if self.resume and (self.root/'session/TOOLS.json').is_file()
                 and getattr(self, 'runtime_epoch', None) is None
                 and not any(t.get('name') == 'rehearse_operation_control_window' for t in
                             json.loads((self.root/'session/TOOLS.json').read_bytes())) else [
                tool('rehearse_operation_control_window', self.rehearse_control_window,
                     'Screen proposed actuator controls on the same compiled input and source window without stepping physics. '
                     'Optionally choose named hand/material or interference geometry_pairs. Compare the command and geometry with '
                     'object/hand GT and required load. You can revise here, use existing measurements, or choose the real probe. '
                     'Not a prerequisite and not evidence of successful grasp or support.',
                     dict(type='object',required=['phase_id','object_id','window_s'],additionalProperties=False,
                         properties=dict(preflight_id=string,phase_id=string,through_phase_id=string,object_id=string,
                         window_s=dict(type='array',items=dict(type='number'),minItems=2,maxItems=2),
                         edits=dict(type='array',items=control_edit_schema()),
                         case_edit_artifact=_object(job=string,path=string,sha256=string),
                         preserve_through_s=dict(type='number'),
                         geometry_pairs=dict(type='array',maxItems=8,
                             items=dict(type='array',minItems=2,maxItems=2,items=string)))))
            ]),
            tool('probe_operation_control_window',self.probe_control_window,
                 'Prefer this for a local physical hypothesis. Integrate the required source window on the retained preflight_id with edits or case_edit_artifact. relative_to requests same-clock object pair errors. '
                 'Use through_phase_id to observe the immediately following phase in the same integration. A request ending between control samples extends to its first endpoint; read requested_window_s and window_s for exact coverage. '
                 'Edits may span adjoining phases when both are in the staged plan. Successful probes return '
                 'the exact deltas to use in a formal plan. Identical inputs reuse the result. '
                 'Known original object and wrist evidence is summarized on the same clock as the probe. '
                 'For a local hypothesis, set preserve_through_s to lock all preceding sampled actuator controls. '
                 'For a visual contact question, use the returned probe_id with request_operation_contact_images. '
                 'Read the referenced original RGB frames only when their visual evidence could change your diagnosis. '
                 'When the source object checks are supported, use stage_operation_control_probe to retain the exact controls. '
                 'If refinement asks to change the hypothesis, choose a different force or contact strategy instead of increasing the same knob.',
                 dict(type='object', required=['phase_id','object_id','window_s'],
                      additionalProperties=False, properties=dict(preflight_id=string,phase_id=string,through_phase_id=string,object_id=string,relative_to=string,
                      window_s=dict(type='array',items=dict(type='number'),minItems=2,maxItems=2),
                      edits=dict(type='array',items=control_edit_schema()),
                      case_edit_artifact=_object(job=string,path=string,sha256=string), preserve_through_s=dict(type='number')))),
            tool('stage_operation_control_probe', self.stage_control_probe,
                 'Retain the exact controls from a measured probe, including a failed hypothesis, for comparison or whole replay. The probe keeps its observed findings.',
                 _object(preflight_id=string, phase_id=string, probe_id=string)),
            tool('run_operation_draft_diagnostic', self.run_draft_diagnostic,
                 'Whole-episode baseline or coupled effects. Start from signed IK or a retained preflight_id. A measured draft can be the next control parent. Reports object responses across all phases, per-hand forces, first limit and workbench arrays. Use observe={phase_id,object_id,window_s?,relative_to?} for a compact timed force, signed descent and receiver offset instead of paging history. This tool integrates the full clip, even when observe.window_s is set. For one local physical hypothesis use probe_operation_control_window. Existing draft measurements reuse the saved integration.',
                 draft_query),
            tool('run_operation_trial', self.replay_by_purpose,
                 (
                  'Choose explore_window with a named object, phase and time window for a local physics question; '
                  'explore_full for one full diagnostic integration without a reset replay; or delivery to verify a candidate you recommend. '
                  'For delivery, independently replay the finished candidate you intend to sign. Use an existing measured draft or short trial to refine a candidate you still expect to edit. '
                  'Existing same-candidate evidence is reused. The original Agent judges source semantics; no exploratory test is required.'),
                 replay_request),

            tool('read_operation_control_probe', self.read_control_probe,
                 'Read completed real-control diagnostic windows for this preflight, source phase and object, even before the first full replay. '
                 'Give probe_id for one exact result, or omit it for the latest results. The report includes tested edits and ready-to-call actions. '
                 'With probe_id and analysis.kind support or palm_relative, reduce saved endpoints/poses over any measured time window; '
                 'phase names do not truncate measured coverage. Complete result/pose/contact handles are workbench inputs; '
                 'Use analyses=[{kind, window_s?, object_id?, side?}, ...] to read chosen support/palm summaries in one call with one set of mounts. For many support windows use the existing batch Skill. Missing counterpart loads are reported.',
                 probe_query),
            tool('read_operation_node_window', self.read_node_window,
                'Locate the signed physics batches for a semantic node. Supply an original frame to see all boundary owners, actual bracketing endpoint times, RGB identity and object load summaries. When between endpoints neither sample is attributed to the exact RGB instant.', node_query),
            tool('read_operation_trial_contacts', self.read_replay,
                'Independent trial only. For drafts use inspect_operation_episode or the sealed draft response. Read actual contact pairs, effort and constraint reactions. Set load_partners_for to see the object’s concurrent loads, cutoff geometry pairs and solver-step gaps.',
                replay_query)]
        schema = _object(state=dict(enum=['working','ready','blocked']), reason=string)
        def terminal():
            if self.selected:
                return dict(state='ready', reason='Verified actual replay and the owning agent’s source-grounded phase decisions agree')
            return None
        def accept(value, _seen):
            if value['state'] == 'ready' and self.selected:
                return True, 'Selected replay passed physical and source-task checks'
            if value['state']=='blocked' and value['reason'].strip():
                return False, 'Original work retained pending the external dependency. No selection was made.'
            return False, 'Continue from the earliest measured failure on the current model. Select a verified replay to finish.'
        from .native_instance_identity import tracking_binding
        current_tracking_sha = tracking_binding(self.source.get('bundle'))
        def case_inputs():
            return self.workbench_inputs(current_tracking_sha)

        source_authority = (
            'Use the supplied ground-truth object pose and motion alongside reviewed original RGB. '
            if self.source.get('source_kind') == 'provided_human_reference' else
            'Use reviewed original RGB and attributed estimated object motion. Carry uncertain poses or timings as hypotheses. '
        )
        from .round_contact_observation import RoundContactObservation, native_focus

        round_observation = RoundContactObservation(
            self.operation, self.native_images, lambda history=None: native_focus(self, history),
            background_source=None)
        result = dispatch(stage='reference.native_operation', context=dict(self.rgb.context(),
            source_operation=self.operation.overview(), current_operation=self.initial_operation),
            tools=tools, output_schema=schema, output=self.root/'session', max_rounds=self.max_rounds,
            resume=self.resume,
            program_wall_s=1800, image_records=self.records, image_paths=self.paths,
            on_image_receipt=self.record_received, accept=accept, terminal_result=terminal,
            recovery_state=lambda: source_stage(None, compact=True),case_inputs=case_inputs,
            resolve_case_input=self.resolve_case_input,
            workbench_histories=getattr(self, 'workbench_histories', ()),
            on_selected=getattr(self, 'publish_selected', None),
            runtime_epoch=getattr(self, 'runtime_epoch', None),
            verify_runtime_epoch=getattr(self, 'verify_runtime_epoch', False),
            pending_feedback=self.pending_supervisor_feedback,
            round_observation=round_observation,
            instructions=(
                'Retarget the original object and human hand motion with real controls, using the signed scene and reset. '
                + source_authority +
                'Read the semantic overview and key nodes as the source clock and functional relations, not independent tasks. '
                'All reliably tracked moving and stationary objects matter: position, rotation, functional pair-relative pose, '
                'quiet holds, active motion, release, withdrawal and true terminal. Prioritize the main and actually affected '
                'objects without neglecting neighbors. Use the original hand reference by default; make necessary local wrist '
                'and finger changes for material contact, clearance, load and realistic coordinated action. Do not freeze nonparticipating '
                'digits or an entire hand, or let functional success excuse substantial reliable GT or humanlike deviation. '
                'If a concrete cause is known, directly construct the next control. Use ordinary workbench code on complete bound '
                'source and measured archives, the exact retained control parent and relevant Skill/Code; combine computations in one '
                'program. Search relevant methods if the task or physical problem is new; use an applicable method or adapt it, or freely write code. '
                'Use the measured object GT and round_object_targets to locate the earliest material deviation or missing functional effect. When a cause is known, make a changed control on the retained parent and measure the affected window with probe_operation_control_window. '
                'If the unresolved question genuinely needs a whole-task baseline, use run_operation_draft_diagnostic once; reuse its measured archive and preflight_id for subsequent local hypotheses. Reuse the same whole-action baseline for local variants while it answers the relevant physical question. '
                'When an effective grasp or support is established, use the original object trajectory and measured loaded material points to carry that relationship along the intended motion, fit the needed continuous wrist/finger controls and extend the window via through_phase_id to the next load transfer, handoff or release. '
                'Keep an effective control parent when a candidate loses its support or worsens material source fidelity; try a changed physical hypothesis. Choose a whole draft when coupled effects, terminal evidence or the actual reuse cost make it appropriate. '
                'When the coherent candidate achieves the source action, proceed to the original independent replay and signoff. Reuse an identical prefix on the exact parent with edits or a case_edit_artifact. '
                'Source object GT drives the correction under original hand, timing and functional constraints. Use the semantic node and same-clock registered motion, COM and real contact loads to change the relevant hand drives in one program. A failed local edit or one overlap alone cannot establish scene impossibility. Keep a useful grip as the exact parent for the next edit. A second hand can undo the first. '
                'For paired actions observe object_id, relative_to and window_s together. mean_gt_mm_deg compares that window with the actual parent. Preserve purchase through the joint motion and check release. Keep probe edits via probe_actions.keep_exact_controls.arguments with stage_operation_control_probe '
                'and continue from its returned preflight_id. For slip, anchor on measured loaded surfaces before loss, '
                'fit_guide_material along the hand/object guide and blend back at release. For an earlier limit in a protected prefix, '
                'edit before its onset. Whole drafts measure coupled effects. Independent full replay remains required. '
                'Existing exact probe and draft inputs can be consumed directly. Preserve successful controls and meaningful continuous grasp '
                'across source-node boundaries; use preserve_through_s, stage_operation_control_probe or parent selection when relevant. '
                'Keep the already working grasp and applied controls when extending the next motion. Use an exploratory result as the control parent while the plan is still changing. ' 
                'Read current tool evidence/GT or inspect_operation_episode for the selected draft/replay; gt_trace allows targeted detailed readback. '
                'Keep the signed scene and reliable source evidence fixed. Record any demonstrated scene dependency with same-version measurements. '
                'At a new grasp, changed contact role, or repeated physical failure, proactively choose the source evidence that can change the next control: '
                'original same-camera RGB, detailed source hand state, numeric hand GT and 245 or free close-ups. The workbench original_native_reference, '
                'source_gt motion/hand geometry and actual replay are separate same-clock inputs; use them together with the original guide as default, not a blank slate. '
                'If a fingertip pinch becomes palm enclosure, understand the change and try a targeted source-relative repair rather than equating object success with hand fidelity. '
                'Existing images and source registration may be reused; '
                'for complex contact choose useful 245 (2 context, 4 manipulation, 5 closeup) or selected scales, opposing sides, '
                'custom time/angle/crop. Judge the actual pixels and named contact/force from the same evidence; only add views that improve understanding. '
                'No fixed image count, independent diagnostic report, or mandatory per-round GT scan. '
                'Recommend delivery only when the whole independent real reset replay supports the action and quality. Compare the original and '
                'actual chronology; the existing owner source assessment includes owner_gt_review / gt_review for all reliably tracked '
                'objects, functional pairs, each key window and genuine terminal. Use available same-replay pose, images, contact/load '
                'and continuous transfer evidence, getting genuinely missing evidence when needed. A real violation requires continuing '
                'repair, not functional-only acceptance, fabricated unknowns, or a second reviewer. Source ambiguity or justified adaptation '
                'needs specific evidence and scope. Paper metrics are offline only. Agent selects the physical method, parent, experiments and signoff. '
                'Continue solving contact, approach, control and tracking on the given reference. If progress really depends on an unavailable external input, return state blocked with the concrete dependency and existing evidence in reason. This preserves your checkpoint without selecting or routing a replay. '
                'Use the existing retrospective to preserve concrete successful Code, precise task experience, applicable variants and real counterexamples.'))
        return result
