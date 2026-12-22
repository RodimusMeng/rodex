"""Offer source-bound camera evidence while the owning role continues."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from agent_retarget.common import digest, dump
from agent_retarget.retarget.operation_contacts import geometry_roles
from .contact_iteration import _prepared
from .contact_observations import GROUPS, DEFAULT_VIEW_COUNTS
from .operation_control_probe_view import recent
from .program import ToolFeedbackError, InfrastructureToolError


def native_focus(cycle):
    """Use current physical evidence or the node the role actually opened."""
    state = cycle.state()
    preferred = getattr(cycle, 'round_observation_focus', None)
    rows = recent(cycle.root, cycle.pending, limit=1) if cycle.pending else []
    if rows and (preferred is None or preferred == rows[0]['phase_id']):
        row = rows[0]
        return row['phase_id'], row.get('window_s'), {'probe_id': row['probe_id']}
    if cycle.pending is not None:
        staged = cycle.pending.get('summary', ())
        preferred = preferred or next(iter(staged), None)
        draft = cycle.draft_diagnostic_folder(cycle.pending, retained=True)
        if (draft/'DRAFT_INPUT.json').is_file():
            return preferred, None, {'execution_source': {'kind': 'draft', 'preflight_id': cycle.pending['id']}}
    for trial in reversed(tuple(cycle.trials.values())):
        if not trial['completed_replay'] or trial['reference_version'] != state['reference_version']:
            continue
        report = trial.get('earliest_failure') or {}
        phase = preferred or (report.get('phase_id') if isinstance(report, dict) else None)
        return phase, None, {'execution_source': {'kind': 'independent_replay', 'preflight_id': trial['preflight_id']}}
    return preferred, None, {}


class RoundContactObservation:
    def __init__(self, operation, observations, focus, *, background_source=None):
        self.operation = operation
        self.observations = observations
        self.focus = focus
        self.camera_plans = {}
        self.background_source = background_source
        self.capture_process = None
        self.imported_captures = set()
        from .round_object_targets import RoundObjectTargets
        self.object_targets = RoundObjectTargets(operation, observations.source_adapter)
        self.pose_target_checks = {}

    def _phase(self, preferred):
        phases = self.operation.phases
        if preferred in phases:
            return phases[preferred]
        return next((phase for phase in phases.values()
                     if phase.get('key_hand_states') and phase.get('grasp_relationships')),
                    next(iter(phases.values())))

    def _times(self, phase, window):
        clock = self.operation.clock
        begin, end = float(clock[phase['start']]), float(clock[phase['end']])
        if window is not None:
            begin, end = max(begin, window[0]), min(end, window[-1])
        anchors = sorted({float(clock[row['frame']])
                          for row in [*phase.get('key_hand_states', ()),
                                      *phase.get('checkpoint', {}).get('samples', ())]
                          if begin <= clock[row['frame']] <= end})
        middle = min(anchors, key=lambda a:abs(a-(begin+end)/2)) if anchors else (begin + end)/2
        return dict(context=begin, manipulation=middle, contact_detail=end)

    @staticmethod
    def _targets(model, bindings, phase):
        from agent_retarget.retarget.kinematic import contact_capable_geometries

        roles = geometry_roles(model, bindings)
        ids = set(phase['entity_ids'])
        enabled = contact_capable_geometries(model)
        objects, hands, surroundings = defaultdict(list), defaultdict(list), []
        for geom, role in roles.items():
            name = role['geom']
            if not name or geom not in enabled:
                continue
            if role.get('object_id') in ids:
                objects[role['object_id']].append(name)
            elif role.get('hand'):
                hands[role['hand'], role['actor']].append(name)
            elif int(model.geom_bodyid[geom]) == 0:
                surroundings.append(name)
        workpieces = [name for group in objects.values() for name in group[:4]]
        hand_sites = [group[0] for group in hands.values()]
        if not workpieces or len(workpieces + hand_sites) < 2:
            raise ValueError('No compiled surface pair was resolved for this original node')
        by_side = {side:[group[0] for (h,_),group in hands.items() if h==side]
                   for side in ('left','right')}
        detail_options = {}; finger_options={}
        grasps = phase.get('grasp_relationships', ())
        functional = {side for node in phase.get('key_hand_states', ())
                      for action in node.get('actions', ()) if action.get('function')
                      for side in action.get('actors', ()) if side in by_side}
        for side, sites in by_side.items():
            related = [row['entity_id'] for row in grasps
                       if row.get('hand')==side and row.get('entity_id') in objects]
            parts = [name for oid in dict.fromkeys(related) for name in objects[oid][:4]]
            if sites and (parts or workpieces):
                detail_options[side] = (parts or workpieces) + sites
                for (hand,actor),geoms in hands.items():
                    if hand==side and geoms:
                        finger_options[side+':'+actor]=list(dict.fromkeys([*(parts or workpieces)[:4],*geoms]))
        # One working hand on its named material surfaces is the useful
        # default, not both hands simply because both occur in a source node.
        # Keep a cooperative pair only when the source names a shared object;
        # actual camera framing can separate distant hands at that pose.
        same_object = any(a.get('entity_id')==b.get('entity_id') and
                          a.get('hand')!=b.get('hand') for a in grasps for b in grasps)
        if not same_object and detail_options:
            primary = next((side for side in ('right','left') if side in functional and side in detail_options),
                           next((side for side in ('right','left') if side in detail_options), None))
            detail = detail_options[primary]
        else:
            detail=workpieces + hand_sites
        return dict(context=workpieces + hand_sites + surroundings[:2],
                    manipulation=workpieces + hand_sites, contact_detail=detail,
                    detail_options=detail_options,finger_options=finger_options)

    @staticmethod
    def _usable(rows, images):
        groups = {group: {} for group in GROUPS}
        for handle in rows:
            row = images[handle]
            status = row.get('assessment')
            if status in (None, 'effective'):
                groups[row['scale_group']].setdefault(row['image_sha256'], handle)
        return {k: list(v.values()) for k, v in groups.items()}

    def __call__(self, round_index):
        state = self.observations.current()
        preferred, window, pose = self.focus()
        phase = self._phase(preferred)
        recoverable = (OSError, ValueError, RuntimeError, KeyError, TypeError,
                       InfrastructureToolError, ToolFeedbackError)
        try:
            targets = self.object_targets.describe(phase['id'])
        except recoverable as error:
            targets = dict(phase_id=phase['id'], authority='source_video_and_reviewed_task_relations',
                           expected_change=phase['change'], preserve=phase['preserve'], diagnostic=str(error))
        if not state.get('prepared'):
            return dict(status='awaiting_kinematic_candidate', phase_id=phase['id'], object_targets=targets)
        try:
            result = self._prepare(state, round_index, phase, window, pose, targets)
        except recoverable as error:
            result = dict(status='observation_available_on_retry', phase_id=phase['id'], diagnostic=str(error),
                          note='Continue using the available source and physical evidence. The role can request an alternate view.')
        return dict(result, object_targets=targets)

    def _automatic_capture(self, request, objective, state, artifact, phase):
        if self.background_source is None or artifact is None:
            return None, 0
        root = self.observations.output/'default_camera'
        folder = root/objective
        reply = folder/'RESULT.json'
        if reply.is_file():
            completed = json.loads(reply.read_bytes())
            if completed['status'] != 'rendered':
                return completed, 0
            receipt = dict(status='available', requested_objective=objective,
                           pose_archive_sha256=artifact['sha256'])
            if objective in self.imported_captures:
                return receipt, 0
            binding = dict(state=state, artifact=artifact)
            if completed['binding'] != binding:
                return dict(status='different_candidate'), 0
            observed = json.loads((folder/'capture'/'IMAGES.json').read_bytes())
            existing = self.observations.images
            existing_views = {(row['camera_request_sha256'], row['image_sha256'])
                              for row in existing.values() if row['objective_id'] == objective}
            rows = {}
            for handle in completed['handles']:
                row = observed[handle]
                identity = (row['camera_request_sha256'], row['image_sha256'])
                if identity in existing_views or handle in existing:
                    continue
                if (row['objective_id'] != objective or row['event_id'] != phase
                        or row['reference_version'] != state['reference_version']
                        or row['prepared'] != state['prepared']):
                    raise ValueError('Default camera output differs from its bound observation.')
                rows[handle] = dict(row, retained_probe_delivery=True)
                existing_views.add(identity)
            if rows:
                original = self.observations.output/'source_comparisons'
                original.mkdir(exist_ok=True)
                for path in (folder/'capture'/'source_comparisons').glob('observation_source_*.json'):
                    dest = original/path.name
                    if not dest.is_file():
                        dump(dest, json.loads(path.read_bytes()))
                dump(self.observations.ledger, existing | rows)
                existing.update(rows)
            self.imported_captures.add(objective)
            return receipt, len(rows)
        if (folder/'REQUEST.json').is_file():
            return dict(status='background_requested', requested_objective=objective), 0
        if not request:
            return None, 0
        if self.capture_process is not None and self.capture_process.poll() is None:
            return dict(status='background_busy'), 0

        folder.mkdir(parents=True, exist_ok=True)
        packet = folder/'REQUEST.json'
        # A background render reads only a sealed actual candidate. The original
        # Agent still selects the views, asks follow-ups and interprets pixels.
        dump(packet, dict(request=request, state=state, artifact=artifact,
                          source=str(self.background_source),
                          interval=self.observations._interval(phase)))
        source_root = Path(__file__).resolve().parents[2]
        environment = {k: v for k, v in os.environ.items()
                       if not k.startswith('ASTRA_') and k not in ('OPENAI_API_KEY', 'ANTHROPIC_API_KEY')}
        environment.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        isolated = ('import runpy, sys; root, module = sys.argv[1:3]; '
                    'sys.path.insert(0, root); sys.argv = sys.argv[2:]; '
                    'runpy.run_module(module, run_name="__main__")')
        with (folder/'render.log').open('ab') as log:
            self.capture_process = subprocess.Popen(
                [sys.executable, '-IB', '-c', isolated, str(source_root), __name__,
                 '--default-camera-capture', str(packet)],
                env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        return dict(status='background_requested', requested_objective=objective), 0

    def _prepare(self, state, round_index, phase, window, pose, targets):
        event = phase['id']
        state, artifact = self.observations._pose_source(event, state, pose.get('probe_id'), pose.get('execution_source'))
        if artifact:
            with np.load(artifact['path'], allow_pickle=False) as frames:
                clock = frames[artifact.get('clock', 'time_s')]
                limits = [float(clock[0]), float(clock[-1])]
            window = limits if window is None else [max(limits[0], window[0]), min(limits[-1], window[-1])]
        times = self._times(phase, window)
        objective = 'round-source:' + hashlib.sha256(json.dumps(
            [state, artifact, event, times], sort_keys=True).encode()).hexdigest()[:24]
        if targets['authority']=='provided_human_reference':
            from .round_object_targets import compare_selected_poses
            if objective not in self.pose_target_checks:
                try:
                    measured = compare_selected_poses(state, artifact, times.values(),targets["semantic_attention"]["relative_pairs"])
                except (OSError, ValueError, KeyError, TypeError) as error:
                    measured = dict(status='matching_pose_evidence_unavailable', diagnostic=str(error))
                self.pose_target_checks[objective] = measured
                if len(self.pose_target_checks)>16:
                    self.pose_target_checks.pop(next(iter(self.pose_target_checks)))
            targets['matching_pose_evidence'] = self.pose_target_checks[objective]
        images = self.observations.images
        focused = []
        selection = self.observations.owner_camera_focus
        owner_question=None
        if selection.is_file():
            plan = json.loads(selection.read_bytes())
            focused = [h for h in plan.get('prioritized_handles', ())
                       if h in images and not images[h].get('received_sha256')]
            q=plan.get('multiscale_query')
            if q and q.get('event_id')==event and q.get('probe_id')==pose.get('probe_id') and q.get('execution_source')==pose.get('execution_source'):
                prior=[(h,r) for h,r in images.items() if r['objective_id']==q['objective_id'] and r['event_id']==event
                       and r['reference_version']==state['reference_version'] and r.get('probe_id')==pose.get('probe_id')
                       and r.get('execution_source')==pose.get('execution_source') and r.get('prepared')==state['prepared']
                       and r.get('pose_archive_sha256')==(artifact['sha256'] if artifact and 'execution_source' in pose else None)]
                if prior:
                    summary=self.observations._assess_views([r for _,r in prior],state['reference_version'],q['objective_id'],'multiscale')
                    owner_question=dict(objective_id=q['objective_id'],progress=self.observations.view_progress(prior,summary,query=q))
                    # Retain only this exact owner-chosen query. The role decides whether to use it.

        rows = [h for h,row in images.items()
                if row['objective_id'] == objective and row['event_id'] == event
                and row['reference_version'] == state['reference_version']
                and row.get('probe_id') == pose.get('probe_id')
                and row.get('execution_source') == pose.get('execution_source')
                and row.get('pose_archive_sha256') ==
                    (artifact['sha256'] if artifact and 'execution_source' in pose else None)]
        records=[(h,images[h]) for h in rows]
        summary=self.observations._assess_views([row for _,row in records],state['reference_version'],objective,'multiscale')
        progress=self.observations.view_progress(records,summary)
        available = {group: len(item['effective']) for group,item in progress['groups'].items()}
        handles=list(dict.fromkeys([*focused,*(h for item in progress['groups'].values() for h in
            [*item['waiting_delivery'],*item['awaiting_agent_reading'],*item['effective']])]))
        if objective not in self.camera_plans:
            try:
                model, _, bindings, _ = _prepared(state, reference_fields=())
                surfaces = self._targets(model, bindings, phase)
            except (OSError, ValueError, RuntimeError, KeyError):
                surfaces = {}
            self.camera_plans[objective] = surfaces
            if len(self.camera_plans)>16:
                self.camera_plans.pop(next(iter(self.camera_plans)))
        surfaces = self.camera_plans[objective]
        groups=[]
        for group in GROUPS:
            item=progress['groups'][group]
            if group not in surfaces or not item['proposed_new_views']:continue
            # Avoid a deterministic re-render of a previously ineffective
            # view. The agent can override every field of the proposed call.
            groups.append(item.get('replacement_group') or dict(name=group,time_s=times[group],
                target_geometries=surfaces[group],count=item['proposed_new_views']))
        request = dict(event_id=event, objective_id=objective, groups=groups,
                       use_for_next_round=True, **pose) if groups else None
        # The most recent owner-selected full question can be continued
        # rather than starting a new default objective with the same physics.
        if owner_question is not None:
            objective=owner_question['objective_id'];progress=owner_question['progress']
            available={g:len(item['effective']) for g,item in progress['groups'].items()}
            prior_groups=([dict(name=g,**q['three_scale']) for g in GROUPS] if q.get('three_scale') else q['groups'])
            req_groups=[]
            for original in prior_groups:
                g=original['name'];item=progress['groups'][g]
                actual=next((r['source_time_s'] for _,r in prior if r['scale_group']==g),None)
                times[g]=actual if actual is not None else original['time_s']
                if item['proposed_new_views']:
                    req_groups.append(item.get('replacement_group') or dict(original,count=item['proposed_new_views']))
            handles=list(dict.fromkeys([*focused,*(h for item in progress['groups'].values() for h in
                  [*item['waiting_delivery'],*item['awaiting_agent_reading'],*item['effective']])]))
            request=dict(event_id=event,objective_id=objective,groups=req_groups,use_for_next_round=True,**pose) if req_groups else None
        capture, added = self._automatic_capture(request, objective, state, artifact, event)
        if added:
            return self._prepare(state, round_index, phase, window, pose, targets) | {'new_rendered_views': added}
        # Use the source node and its exact clock to put usable existing methods
        # next to the question. No prediction, program or policy is applied.
        methods = []
        active = next((row.get('entity_id') for row in targets.get('entities', ())
                       if isinstance(row,dict) and row.get('entity_id')), None)
        if active:
            methods.append(dict(tool='inspect_operation_load',
                 for_question='force, torque, support or opposition',
                 query=dict(event_id=event,object_id=active,time_s=times['manipulation'])))
        if pose.get('execution_source',{}).get('kind')=='draft':
            methods.append(dict(tool='read_case_workbench_method',for_question='slip or motion relative to the palm',
                 method='review-native-transition',operation='grip_path_draft',
                 note='Use its exact bound run_case_skill invocation for the intended draft. Set object_id and window_s.'))
        # Owner-callable workbench card. Do not schedule or judge the action.
        source_frames=sorted({int(np.argmin(abs(np.asarray(self.operation.clock)-t))) for t in times.values()})
        object_ids=list(targets.get('object_tracks',{}))
        source_calls=[dict(tool='inspect_source_operation_frames',arguments=dict(
            phase_id=event,indices=source_frames,reason='Compare original hand and object effects at this observation node.'))]
        if object_ids and self.observations.probe_source is not None:
            source_calls.append(dict(tool='read_source_object_gt', arguments=dict(
                phase_id=event,object_ids=object_ids,times_s=sorted(set(times.values())),hand_sides=['left','right'])))
        if self.observations.probe_source is None:
            source_calls.append(dict(tool='read_binding_source_gt',arguments=dict(phase_id=event,frames=source_frames)))
        card=dict(default_view_counts=DEFAULT_VIEW_COUNTS.copy(), when='Routine for every physical/FK correction loop on the current state, before choosing a revised hypothesis and again on a newly measured changed state. Choose the actual times, orientations and framing yourself; preserve an already assessed unchanged-state investigation.',
            program='request_operation_contact_images(query=context["round_contact_observation"]["default_camera_request"])' if request else None,
            source_calls=source_calls,
            after_delivery='When possible issue the selected 2/4/5 and its source/GT/load readbacks in one program. After actual images arrive, assess them under the same objective, phase and candidate/probe; use the already retrieved numbers and pictures together to choose a coordinated control. Do not consume separate model turns merely to reread an already available result.',
            simple_alternative='The routine 2/4/5 and freely directed single, opposing-side or finger shots complement each other. Use targeted repeats before and after revisions; no photo count is a host acceptance or editing gate.')
        full_groups=[dict(name=g,time_s=times[g],target_geometries=surfaces[g],count=DEFAULT_VIEW_COUNTS[g]) for g in GROUPS if g in surfaces]
        if len(full_groups)==len(GROUPS):
            card['routine_245_request']=dict(event_id=event,objective_id=objective,groups=full_groups,use_for_next_round=True,**pose)
            card['routine_245_program']='request_operation_contact_images(query=context["round_contact_observation"]["multiscale_workbench"]["routine_245_request"])'
            card['routine_245_usage']='Use default_camera_request to fill missing/unclear views when this same state already has a partial investigation; use routine_245_request for the current state or edit each group time, angle, target, focus or distance to answer the next physical question. Do not re-render identical already-assessed evidence.'
        card['single_group_requests']={g:dict(event_id=event,objective_id=objective,
            groups=[dict(name=g,time_s=times[g],target_geometries=surfaces[g],count=1,
                         registered_source_view=False)], use_for_next_round=True, **pose)
            for g in GROUPS if g in surfaces}
        if 'manipulation' in surfaces:
            card['single_registered_request']=dict(event_id=event,objective_id=objective+':registered',
                groups=[dict(name='manipulation',time_s=times['manipulation'],target_geometries=surfaces['manipulation'],
                             count=1,registered_source_view=True)],use_for_next_round=True,**pose)
        if 'contact_detail' in surfaces:
            card['opposing_sides_request']=dict(event_id=event,objective_id=objective+':opposing',
                view_mode='opposing_sides',groups=[dict(name='contact_detail',time_s=times['contact_detail'],
                target_geometries=surfaces['contact_detail'],count=2,registered_source_view=False)],use_for_next_round=True,**pose)
            card['opposing_sides_program']='request_operation_contact_images(query=context["round_contact_observation"]["multiscale_workbench"]["opposing_sides_request"])'
        if surfaces.get('finger_options'):
            card['finger_focus_base']=dict(event_id=event,objective_id=objective,use_for_next_round=True,**pose)
            card['finger_focus_options']={key:dict(name='contact_detail',time_s=times['contact_detail'],
                target_geometries=geoms,count=1,registered_source_view=False,camera_search=dict(distance_scale=.8))
                for key,geoms in surfaces['finger_options'].items()}
            card['finger_focus_program']='c=context["round_contact_observation"]["multiscale_workbench"]; k=CHOSEN_FINGER; request_operation_contact_images(query=dict(c["finger_focus_base"], objective_id=c["finger_focus_base"]["objective_id"]+":finger:"+k,groups=[c["finger_focus_options"][k]]))'
            card['finger_focus_usage']='Replace CHOSEN_FINGER with an actual listed side:digit (or palm). Edit its group to choose joint/pad geometry, object material face, count, clock, azimuth/elevation, focus and zoom. Only that hand unit and its material counterpart are targeted.'
        card['single_group_program']='request_operation_contact_images(query=context["round_contact_observation"]["multiscale_workbench"]["single_group_requests"]["context"])'
        card['single_group_usage']='Choose context, manipulation or contact_detail; change time, count (1-5), target, azimuth/elevation, focus and zoom. For a new angle specify camera_search.azimuths/elevations or use the offered replacement_call. For the source viewpoint set registered_source_view=true. No extra request or render is made until you choose it.'
        if surfaces.get('detail_options'):
            card['detail_focus_options']={side:dict(event_id=event,
                objective_id=objective+':detail:'+side, groups=[dict(name='contact_detail',
                time_s=times['contact_detail'],target_geometries=geoms,count=5)], use_for_next_round=True, **pose)
                for side,geoms in surfaces['detail_options'].items()}
            card['detail_focus_usage']='For a distinct left/right finger or palm question choose the corresponding ready query; change count, time, focus, angles or zoom freely. The other hand stays visible in context/manipulation.'
        if request:
            card['then']='Use the actual source_calls returned with the camera receipt (they follow the rendered sample clock). Assess the received handles; obtain only missing information, keeping the exact probe and objective.'
            card['alternate_time']='For one decisive source time, change each requested group time_s to that in-phase captured time, or use three_scale with your own named targets. This is your choice.'
        return dict(status='ready_to_observe', multiscale_workbench=card, useful_existing_methods=methods,
                    automatic_capture=capture, phase_id=event, objective_id=objective,
                    source_times_s=times, **pose, view_mode='multiscale',
                    state_basis=artifact.get('basis', 'real_control_probe') if artifact else 'prepared_reference_FK',
                    camera_owner='agent', default_camera_request=request, observation_progress=progress, owner_multiscale_question=owner_question,
                    agent_requested_handles=focused, available_by_group=available,
                    preferred_handles=handles, new_rendered_views=0,
                    prior_readings={h:images[h].get('paired_reading') or images[h].get('visible_relation')
                                    for h in handles if images[h].get('assessment') == 'effective'},
                    next='Each actual correction loop uses the owner-chosen routine 2/4/5 on the current saved state, and a fresh inspection when the physical state changes; fill missing views without reproducing already assessed identical evidence. Single, opposing and digit-focused shots are freely available between these routine inspections. '
                         'Read the original clip and same-clock object/hand GT with it. Inspect and assess the delivered batch, '
                         'then use free targeted retakes to resolve missing facts before choosing the coordinated control. '
                         'Single registered or free views remain useful for a specific local question. '
                         'Proceed with other useful work when images are unavailable; no host decision or automatic rerun.')


def _render_default_camera(packet):
    from agent_retarget.retarget.stage_source import load as load_source
    from .contact_observations import ContactObservations

    # Lower CPU priority than the owning session and its requested tools.
    try:
        os.nice(10)
    except OSError:
        pass
    payload = json.loads(packet.read_bytes())
    request = payload['request']
    state, artifact = payload['state'], payload['artifact']
    folder = packet.parent/'capture'
    folder.mkdir(exist_ok=True)
    source = None

    def source_adapter():
        nonlocal source
        if source is None:
            source = load_source(Path(payload['source']))
        return source

    observation = ContactObservations(
        lambda: state, folder, source_adapter=source_adapter,
        source_phase_intervals={request['event_id']: payload['interval']},
        probe_source=lambda *_: (state, artifact),
        execution_source=lambda *_: (state, artifact))
    try:
        reply = observation.request(request)
        handles = [row['handle'] for row in reply['candidates']]
        value = dict(status='rendered' if handles else 'render_unavailable', handles=handles,
                     binding=dict(state=state, artifact=artifact))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError,
            InfrastructureToolError, ToolFeedbackError) as error:
        value = dict(status='render_unavailable', diagnostic=str(error))
    dump(packet.with_name('RESULT.json'), value)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--default-camera-capture':
        _render_default_camera(Path(sys.argv[2]))
    else:
        raise SystemExit('Expected a bound background camera request.')
