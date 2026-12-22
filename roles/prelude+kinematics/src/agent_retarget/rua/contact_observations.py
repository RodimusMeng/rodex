"""Attach individual native views to the existing model image broker."""
import json
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

from agent_retarget.common import dump
from .perception import digest
from .contact_iteration import PREPARED_NAMES, _object, _prepared
from .program import InfrastructureToolError, Tool, ToolFeedbackError


class CameraTargetsRequired(ValueError):
    def __init__(self, event, missing, choices):
        super().__init__('Choose the current compiled surfaces that answer the observation question.')
        self.details = dict(event_id=event, missing=missing, geometry_choices=choices)


GROUPS = ('context', 'manipulation', 'contact_detail')
from .adaptive_contact_views import DEFAULT_VIEW_COUNTS
VIEW_MODES = ('multiscale', 'opposing_sides')


def contact_request_schema():
    numbers = dict(type='array', items=dict(type='number'))
    angles = dict(azimuths=dict(numbers, minItems=1, maxItems=12),
                  elevations=dict(numbers, minItems=1, maxItems=4))
    search = dict(type='object', additionalProperties=False, properties={
        **angles, **{k+'_deg': value for k, value in angles.items()},
        'distance_scale': dict(type='number', minimum=.5, maximum=2),
        'distance_m': dict(type='number', minimum=.03, maximum=3),
        'focus_world_m': dict(numbers, minItems=3, maxItems=3)})
    group = dict(type='object', required=['name','time_s'], additionalProperties=False,
        properties=dict(name=dict(enum=list(GROUPS)), time_s=dict(type='number'),
            target_geometries=dict(type='array', minItems=2, items=dict(type='string'),
                description='Two or more different current compiled geometry names for the question. Omit only for a unique intended pair in the current phase.'),
            count=dict(type='integer', minimum=1, maximum=5), camera_search=search,
            registered_source_view=dict(type='boolean')))
    schema = _object(event_id=dict(type='string',minLength=1), objective_id=dict(type='string',minLength=1),
                     groups=dict(type='array',minItems=1,maxItems=3,items=group))
    schema['required'].remove('groups')
    schema['properties']['three_scale'] = _object(time_s=dict(type='number'),
        target_geometries=dict(type='array', minItems=2, items=dict(type='string')))
    schema['properties']['probe_id'] = dict(type='string', pattern='^[a-f0-9]{64}$')
    schema['properties']['execution_source'] = _object(
        preflight_id=dict(type='string', pattern='^[a-f0-9]{64}$'),
        kind=dict(enum=['draft','independent_replay']))
    schema['properties']['view_mode'] = dict(enum=list(VIEW_MODES))
    schema['properties']['use_for_next_round'] = dict(type='boolean')
    return schema


def _render_selected_groups(root, pending, state, pose_artifact, executed, basis, prefer_hardware):
    if not pending:return {}
    from agent_retarget.rgbd.stage_gpu import GpuAdmissionDeferred, stage_gpu
    from .perception import run_provider
    from .program import record_tool_time
    from time import monotonic
    plans={};history={x['name']:[] for x in pending}
    for backend in (('hardware','software') if prefer_hardware else ('software',)):
        todo=[x for x in pending if x['name'] not in plans]
        if not todo:break
        batch=root/('render_batch_'+backend);batch.mkdir(parents=True)
        items=[]
        for x in todo:
            attempt=root/x['name']/backend;attempt.mkdir(parents=True)
            items.append(dict(group=x['name'],time_s=x['time_s'],geometries=x['geoms'],search=x['search'],output=str(attempt/'views')))
        request=dict(prepared=state['prepared'],items=items,label='Current FK preview' if pose_artifact is None else
              (basis.replace('_',' ') if executed else 'Actual short-window control'))
        if pose_artifact is not None:
            request.update(actual_poses=pose_artifact['path'],actual_poses_sha256=pose_artifact['sha256'],
                           clock=pose_artifact['clock'] if executed else 'time_s')
        packet=batch/'RENDER_BATCH.json';dump(packet,request)
        config=dict(python=sys.executable,device='cuda:0' if backend=='hardware' else 'cpu',software_egl=backend=='software')
        error=None
        try:
            if backend=='hardware':
                # Camera work is owner-requested but must not park the
                # whole control loop waiting for an accelerator. Try the
                # existing lease pool once; use the already-qualified
                # EGL software backend immediately when not available.
                waiting=monotonic()
                with stage_gpu(batch/'RESOURCE.json','reference/native-contact-observation',wait_timeout_s=0):
                    record_tool_time('queue_wait',monotonic()-waiting)
                    run_provider('adaptive_contact_views',config,batch,'agent_retarget.rua.adaptive_contact_views',['--batch',packet],{})
            else:
                run_provider('adaptive_contact_views',config,batch,'agent_retarget.rua.adaptive_contact_views',['--batch',packet],{})
        except (GpuAdmissionDeferred,InfrastructureToolError,ToolFeedbackError,OSError) as exc:
            error=exc
            if isinstance(exc,GpuAdmissionDeferred):record_tool_time('queue_wait',exc.wait_s)
        for x in todo:
            name=x['name'];attempt=root/name/backend;views=attempt/'views/VIEWS.json'
            try:
                plan=json.loads(views.read_bytes())
                if not plan.get('views') or plan.get('physics_steps')!=0:raise ValueError('No complete view evidence')
                if any(digest(v['image'])!=v['image_sha256'] for v in plan['views']):raise ValueError('View bytes changed')
                plans[name]=plan;history[name].append(dict(backend=backend,status='rendered'))
            except (OSError,ValueError,KeyError,TypeError) as exc:
                diagnostic=error or exc
                history[name].append(dict(backend=backend,status='unavailable',error_type=type(diagnostic).__name__))
                dump(attempt/'RENDER_FAILURE.json',dict(history[name][-1],diagnostic=str(diagnostic)))
    for x in pending:dump(root/x['name']/'RENDER_ATTEMPTS.json',history[x['name']])
    return plans


class ContactObservations:
    def __init__(self, current, output, *, source_phase_intervals=None, source_adapter=None, phase_plan=None,
                 probe_source=None, execution_source=None, source_evidence=None):
        self.phase_plan = phase_plan
        self.probe_source = probe_source
        self.execution_source = execution_source
        self.source_evidence = source_evidence
        self.source_adapter = source_adapter
        self.current = current
        self.output = Path(output)
        self.source_phase_intervals = source_phase_intervals
        self.ledger = self.output/'IMAGES.json'
        self.owner_camera_focus = self.output/'OWNER_CAMERA_FOCUS.json'
        self.images = json.loads(self.ledger.read_text()) if self.ledger.is_file() else {}
        self._retirement_checked_version = None

    def equivalent_previous(self, handle):
        row = self.images.get(handle)
        if not row or not (old_handle := row.get('retained_contact_handle')):
            return None
        old = self.images.get(old_handle)
        if not self._same_received_assessment(row, old):
            raise ValueError('Retained native image and assessment do not match')
        state = self.current()
        signatures = [digest(Path(state['prepared']) / name) for name in PREPARED_NAMES]
        if row['reference_version'] != state['reference_version'] or row['input_sha256'] != signatures:
            raise ValueError('Retained native image does not bind the current candidate')
        return old_handle, row

    @staticmethod
    def _same_received_assessment(row, old):
        # Identical pixel hashes alone do not identify a camera or question.
        keys = ('render_equivalence_sha256', 'event_id', 'objective_id', 'scale_group',
                'source_time_s', 'azimuth_deg', 'elevation_deg', 'source_camera_pair', 'probe_id',
                'execution_source', 'pose_archive_sha256', 'image_sha256', 'assessment', 'visible_relation', 'new_information',
                'paired_outcome', 'paired_reading', 'view_mode', 'operating_side', 'source_comparison')
        return bool(old and row.get('render_equivalence_sha256')
                    and row.get('assessment') == 'effective'
                    and row.get('received_sha256') == row['image_sha256']
                    and old.get('received_sha256') == old['image_sha256']
                    and all(row.get(k) == old.get(k) for k in keys)
                    and not row.get('retired_pixel') and not old.get('retired_pixel')
                    and Path(row['path']).is_file() and Path(old['path']).is_file()
                    and digest(row['path']) == row['image_sha256']
                    and digest(old['path']) == old['image_sha256'])

    def current_equivalent_handle(self, handle, *, event_id):
        """Resolve a previous assessment only to a registered current exact-render alias."""
        old = self.images.get(handle)
        if not old or old['event_id'] != event_id:
            return None
        state = self.current()
        if old['reference_version'] == state['reference_version']:
            return None
        signatures = [digest(Path(state['prepared']) / name) for name in PREPARED_NAMES]
        source_handle = old.get('retained_contact_handle', handle)
        for candidate, row in self.images.items():
            if (row['reference_version'] != state['reference_version']
                    or row['input_sha256'] != signatures
                    or row.get('retained_contact_handle') != source_handle
                    or not self._same_received_assessment(row, old)):
                continue
            if self.equivalent_previous(candidate) is not None:
                return candidate
        return None

    def _interval(self, event):
        if self.source_phase_intervals is None:
            return None
        if event not in self.source_phase_intervals:
            raise ValueError(f'Choose a source event from read_source_operation, not {event!r}')
        return self.source_phase_intervals[event]

    def release_superseded_views(self, version):
        """A received and assessed older candidate is history, not a live render cache.
        Keep unreceived and unassessed observations, current candidate aliases,
        and the text+camera+receipt so the owner can request a fresh view later.
        """
        if version is None or self._retirement_checked_version == version:return
        self._retirement_checked_version=version
        by_path={}
        queued=set()
        queue=self.output.parent/'session'/'IMAGE_RECALL_QUEUE.json'
        if queue.is_file():
            try:queued=set(json.loads(queue.read_bytes()).get('handles',[]))
            except (OSError,ValueError,TypeError):return
        for handle,row in self.images.items():
            if row.get('path'):
                by_path.setdefault(row['path'],[]).append((handle,row))
        retire=[]
        for name,rows in by_path.items():
            if any(handle in queued or row.get('reference_version')==version or not row.get('received_sha256')
                   or not row.get('assessment') for handle,row in rows):continue
            path=Path(name)
            if (not path.is_file() or path.is_symlink() or
                    not path.resolve().is_relative_to(self.output.resolve())):continue
            if any(row.get('image_sha256')!=row.get('received_sha256') for _,row in rows):continue
            try:
                if any(digest(path)!=row['image_sha256'] for _,row in rows):continue
            except OSError:continue
            for handle,row in rows:
                row['retired_pixel']=True
            retire.append(path)
        if retire:
            try:dump(self.ledger,self.images)
            except OSError:
                for name,rows in by_path.items():
                    if Path(name) in retire:
                        for _,row in rows:row.pop('retired_pixel',None)
                return
            for path in retire:
                try:path.unlink()
                except OSError:pass

    def records(self, extra_handles=()):
        state = self.current()
        version = state.get('reference_version')
        self.release_superseded_views(version)
        # Only the owner-requested recent focus or an explicit recall survives
        # a version change automatically; do not append all older pending views.
        selected=set(extra_handles)
        if self.owner_camera_focus.is_file():
            try:selected.update(json.loads(self.owner_camera_focus.read_bytes()).get('prioritized_handles',()))
            except (OSError,ValueError,TypeError):pass
        pending = [(handle, row) for handle, row in self.images.items()
                   if 'received_sha256' not in row and
                   (row['reference_version'] == version or row.get('retained_probe_delivery') or
                    (handle in selected and (row.get('probe_id') or row.get('execution_source'))))]
        if not pending:
            return []
        hashes = ([digest(Path(state['prepared'])/name) for name in PREPARED_NAMES]
                  if state.get('prepared') else [])
        old = {}
        accepted = []
        for handle, row in pending:
            if row['reference_version'] == version and row['input_sha256'] == hashes:
                accepted.append((handle,row))
            elif row.get('retained_probe_delivery') or row.get('probe_id') or row.get('execution_source'):
                key = (row['event_id'], row.get('probe_id'), json.dumps(row.get('execution_source'), sort_keys=True))
                if key not in old:
                    try:
                        candidate, artifact = self._pose_source(
                            key[0], state, key[1], row.get('execution_source'),
                            expected_pose_sha256=row.get('pose_archive_sha256'))
                        old[key] = (candidate['reference_version'],
                                    [digest(Path(candidate['prepared'])/name) for name in PREPARED_NAMES],
                                    artifact['sha256'] if row.get('execution_source') else None)
                    except (OSError, ValueError, KeyError):
                        old[key] = None
                if old[key] == (row['reference_version'],row['input_sha256'],row.get('pose_archive_sha256')):
                    accepted.append((handle,row))
        return [dict(image_handle=handle, image_sha256=row['image_sha256'],
                     reference_version=row['reference_version'], kind='native_contact_observation',
                     delivery_group='contact:'+handle.split(':')[1],
                     event_id=row['event_id'], objective_id=row['objective_id'],
                     source_time_s=row['source_time_s'], scale_group=row['scale_group'],
                     view_mode=row.get('view_mode', 'multiscale'),
                     azimuth_deg=row['azimuth_deg'], elevation_deg=row['elevation_deg'],
                     state_basis=row.get('state_basis', 'prepared_reference_FK'),
                     **(dict(probe_id=row['probe_id'], matches_staged_controls=row['matches_staged_controls']) if row.get('probe_id') else {}),
                     **({k:row[k] for k in ('execution_source','pose_archive_sha256') if k in row}),
                     **({'registered_source_frame':row['source_camera_pair']['frame']}
                        if row.get('source_camera_pair') else {}))
                for handle, row in accepted]

    def path(self, handle):
        return Path(self.images[handle]['path'])

    def received(self, seen):
        changed = False
        for record in seen:
            if record.get('kind') != 'native_contact_observation':
                continue
            row = self.images[record['image_handle']]
            if record['image_sha256'] != row['image_sha256'] or digest(row['path']) != row['image_sha256']:
                raise ToolFeedbackError('Native contact image receipt does not match its pixels')
            row['received_sha256'] = row['image_sha256']
            changed = True
        if changed:
            dump(self.ledger, self.images)

    @staticmethod
    def has_source_camera(adapter):
        from agent_retarget.retarget.source_observations import _camera_inputs
        if adapter is None:
            return False
        inputs = _camera_inputs(adapter)
        return bool(inputs.get('remote_camera_binding.json') or
                    inputs.get('calibrated_observation_source.json') or
                    getattr(adapter, 'record', {}).get('camera_trajectory') or
                    (str(getattr(adapter, 'dataset', '')).casefold() == 'oakink2' and
                     {'camera.npz', 'camera.json'} <= set(inputs)))

    def _view_targets(self, groups, event, state, model, bindings, hashes):
        names = {model.geom(i).name for i in range(model.ngeom) if model.geom(i).name}
        def valid(values):
            return (isinstance(values, list) and all(isinstance(x,str) and x in names for x in values)
                    and len(set(values)) >= 2)
        targets = [g.get('target_geometries') for g in groups]
        if all(valid(t) for t in targets):
            return targets
        from agent_retarget.retarget.operation_contacts import geometry_roles
        plan = self.phase_plan(event, state, hashes) if self.phase_plan else None
        roles = list(geometry_roles(model, bindings).values())
        phase, relations = plan if plan else ({}, [])
        objects = {phase.get('object_id'), *phase.get('other_active_objects', [])} - {None}
        active_names = {g['geom'] for g in roles if g.get('object_id') in objects}
        intended = {tuple(sorted(pair['geoms'])) for pair in relations
                    if pair.get('relation') == 'intended' and valid(pair.get('geoms'))
                    and active_names.intersection(pair['geoms'])}
        if len(intended) == 1:
            targets = [list(next(iter(intended))) if t is None else t for t in targets]
        invalid = [f"groups[{i}] ({groups[i]['name']}).target_geometries"
                   for i,t in enumerate(targets) if not valid(t)]
        if invalid:
            options = {}
            for g in roles:
                name = g['geom']
                if not name or not (model.geom_contype[g['geom_id']] or model.geom_conaffinity[g['geom_id']]):
                    continue
                label = g.get('object_id') or g.get('body')
                if g.get('hand'):
                    if phase.get('side') in ('right','left') and g['hand'] != phase['side'] and g['hand'] not in phase.get('other_sides', []):
                        continue
                    label = g['hand']+'/'+str(g.get('actor','hand'))
                subset = options.setdefault(label, [])
                if len(subset)<3:
                    subset.append(name)
            ordered = sorted(options, key=lambda k: (k not in objects, '/' not in str(k), str(k)))
            choices = {k:options[k] for k in ordered[:18]}
            raise CameraTargetsRequired(event, invalid, choices)
        return targets

    def _pose_source(self, event, state, probe_id, execution_source, *, expected_pose_sha256=None):
        if execution_source is not None:
            if probe_id is not None or self.execution_source is None:
                raise ValueError('Choose one short-window probe or one full execution from this case.')
            if expected_pose_sha256:
                return self.execution_source(execution_source, expected_pose_sha256=expected_pose_sha256)
            return self.execution_source(execution_source)
        if probe_id is not None:
            if self.probe_source is None:
                raise ValueError('This role does not have a bound real-control probe.')
            return self.probe_source(event, state, probe_id)
        return state, None

    def source_context_inputs(self):
        folder = self.output/'source_comparisons'
        return {path.name: path for path in folder.glob('observation_source_*.json')}

    def _matched_source_context(self, source, event, interval, stamps, executed):
        from agent_retarget.retarget.stage_source import inspect_source_reference
        from agent_retarget.rgbd.observations import load

        source_record = getattr(source, 'record', {})
        file = source_record.get('source_manifest')
        if not file:
            return dict(status='source_video_unavailable')
        manifest = Path(file).resolve()
        source_hash = digest(manifest)
        if source_record.get('input_sha256', {}).get(str(manifest)) != source_hash:
            raise ValueError('Original video manifest differs from its source binding.')
        video = load(manifest)['frames']
        clock = np.asarray([row['source_time_s'] for row in video])
        reference_clock = np.asarray(source.sample()['source_time_s'])
        local = np.flatnonzero((clock >= interval[0]) & (clock <= interval[1])) if interval else np.arange(len(clock))
        if not len(local):
            return dict(status='no_original_rgb_in_phase')
        pairs = {}
        for group, stamp in stamps.items():
            i = int(local[np.argmin(abs(clock[local]-stamp))])
            j = int(np.argmin(abs(reference_clock-stamp)))
            frame = manifest.parent/video[i]['rgb']
            pairs[group] = dict(simulation_source_time_s=stamp, original_rgb_index=i, original_rgb_time_s=float(clock[i]),
                                original_rgb_sha256=digest(frame), source_motion_index=j, source_motion_time_s=float(reference_clock[j]))
        key = hashlib.sha256(json.dumps([executed, event, source_hash, pairs], sort_keys=True).encode()).hexdigest()
        folder = self.output/'source_comparisons'
        folder.mkdir(exist_ok=True)
        path = folder/f'observation_source_{key}.json'
        if not path.is_file():
            value = inspect_source_reference(source, list(dict.fromkeys(p['source_motion_index'] for p in pairs.values())))
            dump(path,dict(event_id=event, **executed, video_manifest_sha256=source_hash, alignments=pairs,
                           source_reference=value))
        return dict(status='aligned', alignments=pairs, workbench_handle=path.name,
                    next='Use the original RGB indices in inspect_source_operation_frames. Read the bound source motion in the workbench. Use the real simulation views and measured load to test the same relation.')

    def request(self, query):
        from contextlib import ExitStack
        with ExitStack() as scratch:
            return self._request_with_pixels(query, scratch)

    def _request_with_pixels(self, query, scratch):
        from .camera_lifetime import render_inputs, release_private_reports
        import mujoco
        from .adaptive_contact_views import scaled_camera_search

        state = self.current()
        probe_id = query.get('probe_id')
        event, objective = query['event_id'], query['objective_id']
        mode = query.get('view_mode', 'multiscale')
        if compact := query.get('three_scale'):
            if 'groups' in query or mode != 'multiscale':
                raise ValueError('Use three_scale for a new three-scale batch, or groups to choose individual views.')
            groups = [dict(name=name, count=DEFAULT_VIEW_COUNTS[name], **compact) for name in GROUPS]
        else:
            groups = query.get('groups', [])
        if not groups:
            raise ValueError('Choose three_scale or supply individual groups.')
        if mode not in VIEW_MODES or (mode == 'opposing_sides' and len(groups) != 1):
            raise ValueError('Choose multiscale groups or one focus group for the operating and opposing side.')
        execution_source = query.get('execution_source')
        state, pose_artifact = self._pose_source(event, state, probe_id, execution_source)
        basis = 'prepared_reference_FK'
        executed = dict(execution_source=execution_source, pose_archive_sha256=pose_artifact['sha256']) if execution_source else {}
        model, ref, bindings, hashes = _prepared(state, reference_fields=() if pose_artifact else ('time_s', 'qpos'))
        if pose_artifact is not None:
            if pose_artifact['model_sha256'] != next(iter(hashes.values())):
                raise ValueError('The real-control poses use another compiled model.')
            with np.load(pose_artifact['path'], allow_pickle=False) as actual:
                ref = dict(time_s=actual[pose_artifact.get('clock', 'time_s')], qpos=actual['qpos'])
            if (ref['time_s'].shape != (pose_artifact['samples'],)
                    or ref['qpos'].shape != (pose_artifact['samples'], model.nq)):
                raise ValueError('The real-control archive does not match its bound sample count.')
            basis = pose_artifact.get('basis', 'real_control_probe')
        if (not all(isinstance(value, str) and value.strip() for value in (event, objective))
                or not state.get('reference_version')):
            raise ValueError('Name the current source event and observation question')
        interval = self._interval(event)
        indices = np.arange(len(ref['time_s']))
        if interval:
            lo, hi = interval
            indices = indices[(ref['time_s'] >= lo) & (ref['time_s'] <= hi)]
        if not 1 <= len(groups) <= 3 or len({row['name'] for row in groups}) != len(groups):
            raise ValueError('Request up to three distinct observation scale groups')
        from .source_clock_bounds import image_groups
        groups, time_adjustments, unfulfilled_groups = image_groups(groups, ref['time_s'], indices, interval)
        timing = dict(time_adjustments=time_adjustments, unfulfilled_groups=unfulfilled_groups)
        if not groups:
            return dict(status='time_scope_unavailable', candidate_state_basis=basis, candidates=[],
                        **timing, **executed, images_attached_next_request=False, task_accepted=False)
        try:
            targets = self._view_targets(groups, event, state, model, bindings, hashes)
        except CameraTargetsRequired as error:
            return dict(status='choose_targets', **error.details, **executed, **timing, view_mode=mode,
                        candidate_state_basis=basis, candidates=[], images_attached_next_request=False,
                        next='Choose the hand, object and support surfaces for each missing group. Reuse this execution and the received views.')
        root = self.output/uuid4().hex
        tasks = []
        registered_indices = {}
        source_view_status = 'separate_source_comparison' if executed else 'not_requested'
        for group, geoms in zip(groups, targets):
            name, time_s = group['name'], float(group['time_s'])
            count = group.get('count', 2 if mode == 'opposing_sides' else DEFAULT_VIEW_COUNTS.get(name,5))
            if (name not in GROUPS or type(count) is not int or not 1 <= count <= 5
                    or not ref['time_s'][0] <= time_s <= ref['time_s'][-1]):
                raise ValueError('Choose a named scale, up to five views and an in-range source time')
            if interval and not lo <= time_s <= hi:
                nearby = float(ref['time_s'][indices[np.argmin(abs(ref['time_s'][indices]-time_s))]])
                raise ValueError(f'{event}: ask for a native view inside [{lo:.6f}, {hi:.6f}] s. '
                                 f'The nearest usable time is {nearby:.6f} s. Keep received in-phase views.')
            ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom) for geom in geoms]
            if len(set(ids)) < 2 or any(i < 0 for i in ids):
                raise ValueError('Choose at least two current compiled geometry names')
            search = dict(scaled_camera_search(name, group.get('camera_search', {})), count=count, framing_group=name)
            index = int(indices[np.argmin(abs(ref['time_s'][indices] - time_s))])
            if (mode == 'multiscale' and self.source_adapter is not None
                    and group.get('registered_source_view', name == 'manipulation')):
                from .reference_preview import original_views
                adapter = self.source_adapter()
                source_view_status = 'source_camera_unavailable'
                if self.has_source_camera(adapter):
                    try:
                        clock, views = original_views(adapter, primary_only=True)
                        # Select the closest original frame that belongs to both
                        # this event and the actual available control window.
                        source_indices = np.arange(len(clock))
                        if interval:
                            source_indices = source_indices[(clock >= lo) & (clock <= hi)]
                        available = ref['time_s'][indices]
                        tolerance = (float(np.median(np.diff(available))) / 2 + 1e-7
                                     if len(available) > 1 else 1e-7)
                        if pose_artifact is not None:
                            stamps = clock[source_indices]
                            source_indices = source_indices[(stamps >= available[0] - tolerance)
                                                            & (stamps <= available[-1] + tolerance)]
                        if len(source_indices):
                            frame = int(source_indices[np.argmin(abs(clock[source_indices]-time_s))])
                            stamp = float(clock[frame])
                            registered = next((v for v in views(frame, scratch.enter_context(render_inputs(root))) if
                                v.get('calibration_sha256') or v.get('archive_encoded_sha256')), None)
                            if registered:
                                index = int(indices[np.argmin(abs(ref['time_s'][indices]-stamp))])
                                search['source_view'] = dict(image=registered['image'], rgb_sha256=digest(registered['image']),
                                    camera_from_world=registered['camera_from_world'], intrinsics=registered['intrinsics'],
                                    view_id=registered['view_id'], frame=frame, source_time_s=stamp)
                                registered_indices[time_s] = index
                                source_view_status = 'registered'
                        elif pose_artifact is not None:
                            source_view_status = 'source_frame_outside_probe'
                    except (OSError, ValueError, KeyError, HTTPException) as error:
                        source_view_status = 'registration_error'
                        dump(root/'SOURCE_CAMERA_FAILURE.json', dict(error_type=type(error).__name__,
                                                                      diagnostic=str(error)))
            tasks.append((time_s, name, index, geoms, ids, search))
        tasks = [(name, registered_indices.get(time_s, index), geoms, ids, search)
                 for time_s, name, index, geoms, ids, search in tasks]
        # A lease forces a hardware EGL device. Respect the host's explicit
        # software renderer choice without changing the views or physics.
        use_hardware = os.environ.get('DEX_STAGE_GPU_WORK') and os.environ.get('LIBGL_ALWAYS_SOFTWARE') != '1'
        rows, cached, reused = {}, {}, {}
        failed_views = []
        prefer_hardware = bool(use_hardware)
        from .contact_view_reuse import render_identity, reuse_assessments
        renderer = dict(backend='egl_with_software_fallback' if use_hardware else 'software_egl',
                        implementation=digest(Path(__file__).with_name('adaptive_contact_views.py')),
                        framing_implementation=digest(Path(__file__).with_name('camera_framing.py')))
        signatures = list(hashes.values())
        prior_groups, equivalent_groups = {}, {}
        for handle, row in self.images.items():
            if row.get('camera_request_sha256'):
                prior_groups.setdefault(row['camera_request_sha256'], {})[handle] = row
                if row.get('render_equivalence_sha256'):
                    equivalent_groups.setdefault(row['render_equivalence_sha256'], {}).setdefault(
                        row['camera_request_sha256'], {})[handle] = row
        pending_render=[]
        for name, index, geoms, ids, search in tasks:
            time_s = float(ref['time_s'][index])
            camera_spec = search.copy()
            if 'source_view' in search:
                camera_spec['source_view'] = {k:v for k,v in search['source_view'].items() if k != 'image'}
            identity = [state['reference_version'], signatures, event, objective, name, time_s, geoms, camera_spec, mode, renderer]
            if pose_artifact is not None:
                identity.extend((probe_id, pose_artifact['sha256']))
            if executed:
                identity.append(executed)
            camera_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            prior = prior_groups.get(camera_key, {})
            if prior and all(Path(row['path']).is_file() and digest(row['path']) == row['image_sha256']
                             for row in prior.values()):
                cached.update(prior)
                continue
            render_key = render_identity(signatures[0], signatures[2], ref['qpos'][index],
                event, interval, objective, name, time_s, geoms, camera_spec,
                dict(renderer, probe_id=probe_id, view_mode=mode, **executed))
            for prior_rows in equivalent_groups.get(render_key, {}).values():
                equivalent = reuse_assessments(prior_rows, digest, version=state['reference_version'],
                                              signatures=signatures, request_sha=camera_key)
                if equivalent:
                    for i, row in enumerate(equivalent):
                        handle = f'operation_contact:{root.name}:{name}:{i}'
                        reused[handle] = dict(row, prepared=state['prepared'])
                    break
            else:
                equivalent = None
            if equivalent:
                continue
            pending_render.append(dict(name=name,time_s=time_s,geoms=geoms,search=search,
                camera_key=camera_key,render_key=render_key))
        rendered=_render_selected_groups(root,pending_render,state,pose_artifact,executed,basis,prefer_hardware)
        for item in pending_render:
            name,time_s,geoms,search,camera_key,render_key=(item[k] for k in ('name','time_s','geoms','search','camera_key','render_key'))
            plan=rendered.get(name)
            if plan is None:
                failed_views.append(dict(scale_group=name,source_time_s=time_s,status='render_unavailable',retryable=True,
                    message='Continue useful physical and control work; request this view again when the renderer is available.'))
                continue
            for i, view in enumerate(plan['views']):
                handle = f'operation_contact:{root.name}:{name}:{i}'
                rows[handle] = dict(path=view['image'], image_sha256=view['image_sha256'],
                    reference_version=state['reference_version'], source_time_s=time_s,
                    prepared=state['prepared'], input_sha256=signatures, camera_request_sha256=camera_key, render_equivalence_sha256=render_key,
                    event_id=event, objective_id=objective, scale_group=name, state_basis=basis, view_mode=mode,
                    target_geometries=list(geoms), requested_time_s=time_s, **executed,
                    camera_position_world_m=view['camera_position_world_m'],look_at_world_m=view['look_at_world_m'],
                    **({k:view[k] for k in ('framing_group','hand_sides','other_hand_outside_detail','framing_bounds_world_m','anatomical_view','auto_fit_distance_m') if k in view}),
                    **(dict(probe_id=probe_id, matches_staged_controls=pose_artifact['matches_staged_controls']) if probe_id is not None else {}),
                    **({'source_camera_pair':view['source_camera_pair']} if 'source_camera_pair' in view else {}),
                    azimuth_deg=view['azimuth_deg'], elevation_deg=view['elevation_above_horizon_deg'])
        current = self.current()
        observed, verified_pose = self._pose_source(event, current, probe_id, execution_source)
        if observed != state or verified_pose != pose_artifact or any(digest(path) != value for path, value in hashes.items()):
            raise ValueError('Native reference changed during observation; inspect the same retained candidate again.')
        cached_metadata_changed = False
        if current != state and pose_artifact is not None:
            cached_metadata_changed = any(not row.get('retained_probe_delivery') for row in cached.values())
            for row in (*rows.values(), *cached.values(), *reused.values()):
                row['retained_probe_delivery'] = True
        known_pixels = {row['image_sha256']: handle for handle, row in self.images.items()
                        if row['reference_version'] == state['reference_version']
                        and row['input_sha256'] == signatures and row.get('probe_id') == probe_id
                        and row.get('execution_source') == execution_source}
        duplicates = []
        fresh = dict.fromkeys((name for name, *_ in tasks), 0)
        for handle, row in rows.items():
            key = row['image_sha256']
            if key in known_pixels:
                duplicates.append(dict(handle=handle, same_pixels_as=known_pixels[key],
                                       scale_group=row['scale_group']))
            else:
                fresh[row['scale_group']] += 1
                known_pixels[key] = handle
        for handle, row in cached.items():
            duplicates.append(dict(handle=handle, same_pixels_as=handle, scale_group=row['scale_group']))
        if rows or reused or cached_metadata_changed:
            self.images.update(rows | reused)
            dump(self.ledger, self.images)
            release_private_reports(root, rows)
        comparison = {}
        if self.source_adapter is not None:
            try:
                if (adapter := self.source_adapter()) is not None:
                    stamps = {name:float(ref['time_s'][index]) for name,index,*_ in tasks}
                    source_binding = dict(reference_version=state['reference_version'])
                    if pose_artifact is not None:
                        source_binding.update(executed or dict(probe_id=probe_id, pose_archive_sha256=pose_artifact['sha256']))
                    comparison = self._matched_source_context(adapter, event, interval, stamps, source_binding)
            except (OSError, ValueError, KeyError, TypeError, HTTPException) as error:
                comparison = dict(status='source_alignment_unavailable', diagnostic=str(error),
                                  next='Use the available source node, original RGB and source-clock records.')
        source_calls=[]
        if comparison.get('status')=='aligned':
            aligned=list(comparison['alignments'].values())
            rgb=sorted({x['original_rgb_index'] for x in aligned})
            source_calls.append(dict(tool='inspect_source_operation_frames',arguments=dict(phase_id=event,indices=rgb,
                reason='Review the original object, hand and support at these exact rendered source times.')))
            if pose_artifact is not None:
                tracked=list(dict.fromkeys(x['object_id'] for x in bindings if x.get('object_id')))
                if tracked:
                    source_calls.append(dict(tool='read_source_object_gt',arguments=dict(phase_id=event,object_ids=tracked,
                        times_s=sorted({x['simulation_source_time_s'] for x in aligned}),hand_sides=['left','right'])))
            elif self.probe_source is None:
                source_calls.append(dict(tool='read_binding_source_gt',arguments=dict(phase_id=event,frames=rgb)))
        return dict(candidate_state_basis=basis, comparison_source=comparison, source_calls=source_calls, view_mode=mode, **timing, **executed, **({'probe_id':probe_id} if probe_id is not None else {}), candidates=[dict(handle=h, **{k: v for k, v in row.items()
                                                if k not in ('path', 'prepared', 'input_sha256', 'camera_request_sha256','target_geometries')})
                                for h, row in (rows | cached | reused).items()],
                    manipulation_source_view=source_view_status, new_pixels_by_scale_group=fresh, duplicate_candidates=duplicates,
                    reused_camera_handles=list(cached),
                    reused_verified_contact_assessments={h: row['retained_contact_handle'] for h, row in reused.items()},
                    images_attached_next_request=any(fresh.values()), task_accepted=False,
                    **(dict(unavailable_views=failed_views) if failed_views else {}),
                    **(dict(next='For an unresolved scale with duplicate pixels, change the focus, camera '
                                 'distance, angle or source time. Recall one exact handle only when the old '
                                 'pixels answer the current question.') if duplicates else {}))

    def request_from_owner(self, query):
        result = self.request(query)
        if query.get('use_for_next_round') and result.get('candidates'):
            prioritized = []
            if self.owner_camera_focus.is_file():
                previous = json.loads(self.owner_camera_focus.read_bytes())
                prioritized = [h for h in previous.get('prioritized_handles', ())
                               if h in self.images and not self.images[h].get('received_sha256')]
            newest = [row['handle'] for row in result['candidates']]
            prioritized = [h for h in dict.fromkeys([*newest, *prioritized])
                           if not self.images[h].get('received_sha256')]
            focus=dict(prioritized_handles=prioritized[:15])
            if self.owner_camera_focus.is_file():
                previous=json.loads(self.owner_camera_focus.read_bytes())
                if 'multiscale_query' in previous:focus['multiscale_query']=previous['multiscale_query']
            if query.get('three_scale') or len(query.get('groups',[]))==3:
                focus['multiscale_query']=query
            dump(self.owner_camera_focus, focus)
        return result

    @staticmethod
    def view_progress(records, summary, *, query=None):
        # Arithmetic on existing owner-authored assessments and real image
        # receipts; no semantic opinion and no automated camera execution.
        effective={records[r['index']][0] for r in summary['effective']}
        by_group={}
        for group in GROUPS:
            rows=[(h,r) for h,r in records if r['scale_group']==group]
            good=[h for h,r in rows if h in effective]
            waiting=[h for h,r in rows if not r.get('received_sha256')]
            unread=[h for h,r in rows if r.get('received_sha256') and
                    (not r.get('assessment') or (r.get('assessment')=='effective' and r.get('source_camera_pair') and not r.get('paired_reading')))]
            bad=[dict(handle=h,assessment=r.get('assessment'),azimuth_deg=r.get('azimuth_deg'),
                      elevation_deg=r.get('elevation_deg')) for h,r in rows if h not in effective and h not in waiting and h not in unread]
            hashes={r['image_sha256'] for h,r in rows if h in good}
            pending=set(r['image_sha256'] for h,r in rows if h in waiting or h in unread)-hashes
            target_count=DEFAULT_VIEW_COUNTS[group]
            missing=max(0,target_count-len(good));to_capture=max(0,missing-len(pending))
            row=dict(effective=good,waiting_delivery=waiting,awaiting_agent_reading=unread,ineffective=bad,
                     effective_missing=missing,proposed_new_views=to_capture,default_view_count=target_count)
            if to_capture and rows:
                old_angles=[float(r['azimuth_deg']) for _,r in rows if r.get('azimuth_deg') is not None]
                options=[a for a in range(0,360,30) if all(abs((a-b+180)%360-180)>=15 for b in old_angles)]
                if not options:options=[(a+15)%360 for a in range(0,360,30)]
                last=next((r for _,r in reversed(rows) if r.get('target_geometries')),None)
                if last:
                    row['replacement_group']=dict(name=group,time_s=last['source_time_s'],target_geometries=last['target_geometries'],
                        count=to_capture,registered_source_view=False,
                        camera_search=dict(azimuths=options[:12],elevations=[15,35,55,75]))
            by_group[group]=row
        result=dict(groups=by_group,scope='Declared exact candidate, source phase and observation question; Agent decides what to request or conclude.')
        if query:
            replacements=[x['replacement_group'] for x in by_group.values() if 'replacement_group' in x]
            if replacements:
                result['replacement_call']=dict(tool='request_operation_contact_images',arguments=dict(query=dict(
                    **{k:query[k] for k in ('event_id','objective_id','probe_id','execution_source','view_mode','candidate_id') if k in query},
                    groups=replacements,use_for_next_round=True)))
            result['pending_handles']=[h for row in by_group.values() for h in row['waiting_delivery']]
        return result

    @staticmethod
    def _assess_views(images, version, objective, mode):
        from .adaptive_contact_views import assess_observation_batch, azimuth_separation

        if mode == 'multiscale':
            return assess_observation_batch(images, reference_version=version, objective_id=objective,
                minimum_effective=sum(DEFAULT_VIEW_COUNTS.values()), scale_groups=DEFAULT_VIEW_COUNTS, distinct_directions=True)
        result = assess_observation_batch(images, reference_version=version, objective_id=objective, minimum_effective=2)
        useful = [row['index'] for row in result['effective']]
        primary = next((i for i in useful if images[i].get('operating_side')), None)
        opposite = None
        if primary is not None:
            base = images[primary]
            opposite = next((i for i in useful if i != primary and
                images[i]['source_time_s'] == base['source_time_s'] and
                images[i]['scale_group'] == base['scale_group'] and
                azimuth_separation(images[i]['azimuth_deg'],base['azimuth_deg']) >= 135), None)
        result.update(batch_ready_for_reasoning=opposite is not None, opposing_sides_ready=opposite is not None,
                      operating_side_index=primary, opposing_side_index=opposite,
                      next_action='reason_with_opposing_views' if opposite is not None else 'obtain_missing_side',
                      missing_opposite_views=[] if opposite is not None else ['operating_side' if primary is None else 'opposing_side'],
                      observation_decision='Use both visible cues to test the same relation against the source node.' if opposite is not None
                      else 'Name a useful operating-side image, then obtain a complementary opposing view on the same pose.')
        if primary is not None:
            result['requested_opposing_azimuth_deg'] = (images[primary]['azimuth_deg']+180) % 360
        return result

    def assess(self, query):
        handles = [row['handle'] for row in query['assessments']]
        untracked = [handle for handle in handles if handle not in self.images]
        registered = [handle for handle in untracked if handle.startswith('source_camera:')]
        if registered:
            raise ToolFeedbackError(
                f'Use these registered source views as citations on their original replay: {registered}. '
                'For independent replay call read_operation_trial_review with its preflight_id, phase_id '
                'and evidence=True, then cite the received comparison handle in '
                'record_operation_source_assessment. For a preview or draft use the views as observations '
                'for your next edit. No new image is needed. This tool assesses native contact views '
                'returned by request_operation_contact_images.')
        if untracked:
            raise ToolFeedbackError(f'Use saved contact image handles from this question: unknown {untracked}.')
        if not query.get('event_id') or not query.get('objective_id'):
            raise ToolFeedbackError('Use the event_id and objective_id returned for these contact views.')
        state = self.current()
        event, objective = query['event_id'], query['objective_id']
        interval = self._interval(event)
        modes = {self.images[h].get('view_mode', 'multiscale') for h in handles}
        if len(modes) != 1 or ('view_mode' in query and query['view_mode'] not in modes):
            raise ValueError('Assess multiscale images and opposing-side images in separate calls.')
        mode = next(iter(modes))
        primary = query.get('operating_side_handle')
        if primary is not None and mode != 'opposing_sides':
            raise ValueError('Choose an operating-side handle only in the opposing_sides observation.')
        source_comparison = None
        source_feedback = None
        if self.source_evidence is not None and (source := query.get('source_comparison')):
            try:
                source_comparison = self.source_evidence(event, source)
            except (ValueError, KeyError, OSError) as error:
                source_feedback = str(error)
        probes = {self.images[h].get('probe_id') for h in handles}
        if len(probes) != 1 or ('probe_id' in query and query['probe_id'] not in probes):
            raise ValueError('Assess a single reference preview or a single real-control probe per question.')
        probe_id = next(iter(probes))
        sources = {json.dumps(self.images[h].get('execution_source'), sort_keys=True) for h in handles}
        if len(sources) != 1:
            raise ValueError('Assess images from one execution per question.')
        execution_source = json.loads(next(iter(sources)))
        if 'execution_source' in query and query['execution_source'] != execution_source:
            raise ValueError('Use the same full execution that supplied these images.')
        rendered_poses = {self.images[h].get('pose_archive_sha256') for h in handles}
        if len(rendered_poses) != 1:
            raise ValueError('Assess images from one stored integration per question.')
        state, pose = self._pose_source(event, state, probe_id, execution_source,
                                       expected_pose_sha256=next(iter(rendered_poses)))
        pose_sha = pose['sha256'] if execution_source else None
        if not state.get('prepared'):
            raise ValueError('Prepare the native reference before assessing views.')
        version = state['reference_version']
        hashes = [digest(Path(state['prepared'])/name) for name in PREPARED_NAMES]
        changes = {}
        pending_delivery = []
        pending_comparison = {}
        for assessment in query['assessments']:
            row = self.images[assessment['handle']]
            if (row['reference_version'] != version or row['event_id'] != event
                    or row['objective_id'] != objective or row['input_sha256'] != hashes
                    or row.get('pose_archive_sha256') != pose_sha):
                context = (row['reference_version'][:12], row['event_id'], row['objective_id'], row.get('probe_id'))
                expected = (version[:12], event, objective, probe_id)
                raise ValueError(f'{assessment["handle"]}: saved (reference, phase, question, probe) {context}; '
                                 f'requested {expected}. Reuse a matching group or request only the changed view.')
            if row.get('received_sha256') is None:
                pending_delivery.append(assessment['handle'])
                continue
            if row.get('retired_pixel'):
                raise ToolFeedbackError('This observation belongs to retired pixels. Its history is retained; request a fresh image for this state and question.')
            if row['received_sha256'] != digest(row['path']):
                raise ValueError(f'{assessment["handle"]}: received image bytes differ from the stored view.')
            if interval and not interval[0] <= row['source_time_s'] <= interval[1]:
                raise ValueError(f'View {assessment["handle"]} is outside {event}. Request an in-phase replacement.')
            if row.get('source_camera_pair') and assessment['assessment'] == 'effective':
                from .paired_observation import comparison_outcome, grip_appearance
                reading = assessment.get('paired_reading')
                if reading is None:
                    reading = row.get('paired_reading')
                try:
                    outcome = comparison_outcome(reading)
                    grip_appearance(reading)
                except ValueError as error:
                    pending_comparison[assessment['handle']] = str(error)
                else:
                    row = dict(row, paired_reading=reading, paired_outcome=outcome)
            changes[assessment['handle']] = dict(row, **{key: assessment[key] for key in
                                                  ('assessment', 'visible_relation', 'new_information')})
            if source_comparison:
                changes[assessment['handle']]['source_comparison'] = source_comparison
        records = [(handle, row) for handle, row in self.images.items()
                   if row['reference_version'] == version and row['event_id'] == event
                   and row['objective_id'] == objective and row['input_sha256'] == hashes
                   and row.get('probe_id') == probe_id and row.get('view_mode','multiscale') == mode
                   and row.get('execution_source') == execution_source and row.get('pose_archive_sha256') == pose_sha
                   and (interval is None or interval[0] <= row['source_time_s'] <= interval[1])]
        if primary is not None:
            if not any(handle == primary for handle, _ in records):
                raise ValueError('Use an actual operating-side handle from this event and view mode.')
            for handle, row in records:
                status = changes.get(handle, row)
                if handle == primary or status.get('operating_side'):
                    changes[handle] = dict(status, operating_side=handle == primary)
        selected = [changes.get(handle, row) for handle, row in records]
        result = self._assess_views(selected, version, objective, mode)
        result['view_mode'] = mode
        result['source_comparison'] = source_comparison or next(
            (row['source_comparison'] for row in selected if row.get('source_comparison')), None)
        if mode == 'opposing_sides':
            for label in ('operating_side','opposing_side'):
                i = result[label+'_index']
                result[label+'_handle'] = records[i][0] if i is not None else None
        if probe_id is not None:
            result.update(probe_id=probe_id, candidate_state_basis='real_control_probe')
        if execution_source:
            result.update(execution_source=execution_source, pose_archive_sha256=pose_sha,
                          candidate_state_basis=pose['basis'])
        if pending_delivery:
            result['awaiting_image_delivery'] = pending_delivery
            result['image_delivery_next'] = 'Recall just these existing handles with request_stage_images.'
        if pending_comparison:
            result['partial_pair_readings'] = pending_comparison
            result['pair_reading_next'] = 'Local observations saved. Add a paired reading when the original comparison matters.'
        if source_feedback:
            result['source_comparison_feedback'] = source_feedback
        for row in [*result['effective'], *result['not_counted']]:
            row['handle'] = records[row['index']][0]
        if mode=='multiscale':
            result['observation_progress']=self.view_progress([(h,changes.get(h,row)) for h,row in records],result,query=dict(query,**({'probe_id':probe_id} if probe_id is not None else {}),**({'execution_source':execution_source} if execution_source else {})))
        self.images.update(changes)
        dump(self.ledger, self.images)
        return result

    def batches(self, event_id, *, interval=None, for_staged_trial=False):
        """Return exact current-version assessments without rendering or delivering images again."""
        state = self.current()
        signatures = [digest(Path(state['prepared'])/name) for name in PREPARED_NAMES]
        by_objective = {}
        for handle, row in self.images.items():
            if (row['event_id'] != event_id or row['reference_version'] != state['reference_version']
                    or row['input_sha256'] != signatures):
                continue
            if interval and not interval[0]-1e-8 <= row['source_time_s'] <= interval[1]+1e-8:
                continue
            if row.get('retired_pixel'):continue
            if row.get('received_sha256') and digest(row['path']) != row['received_sha256']:
                raise ValueError(f'Received contact image {handle} changed; request a replacement.')
            if for_staged_trial and row.get('probe_id') and not row.get('matches_staged_controls'):
                continue
            by_objective.setdefault((row['objective_id'], row.get('probe_id'), row.get('view_mode','multiscale'),
                                     json.dumps(row.get('execution_source'), sort_keys=True)), []).append((handle, row))
        source_camera_required = self.has_source_camera(self.source_adapter()) if self.source_adapter else False
        for (objective, probe_id, mode, execution_source), images in by_objective.items():
            summary = self._assess_views([row for _,row in images], state['reference_version'], objective, mode)
            summary['view_mode'] = mode
            if probe_id is not None:
                summary.update(probe_id=probe_id, candidate_state_basis='real_control_probe')
            camera = summary['manipulation_source_camera']
            real_execution = bool(probe_id or json.loads(execution_source))
            summary['source_comparison'] = next((row['source_comparison'] for _,row in images
                                                  if row.get('source_comparison')), None)
            camera.update(required=mode == 'multiscale' and source_camera_required and not real_execution,
                          delivered=any(row.get('received_sha256') and row.get('source_camera_pair')
                                        for _, row in images))
            if camera['required'] and not camera['effective']:
                summary['batch_ready_for_reasoning'] = False
            summary['effective_handles'] = [images[row['index']][0] for row in summary['effective']]
            # List already rendered bytes separately from actual receipt and visual judgement.
            # A role can request exactly these images without repeating its camera search.
            summary['pending_delivery'] = [h for h,row in images if not row.get('received_sha256')]
            summary['pending_assessment'] = [h for h,row in images if row.get('received_sha256')
                                             and not row.get('assessment')]
            summary['pending_source_comparison'] = [
                h for h,row in images if row.get('received_sha256') and row.get('source_camera_pair')
                and not row.get('paired_reading')]
            yield summary

    def tools(self):
        def bind(name, description, method):
            def call(query):
                try:
                    if name == 'assess_operation_contact_images' and set(query) == {'query'} and isinstance(query['query'], dict):
                        query = query['query']
                    from .history import history_argument_hint
                    for item in (query, query.get('assessments'), query.get('groups')):
                        if hint := history_argument_hint(item):
                            raise ToolFeedbackError(hint)
                    return method(query)
                except InfrastructureToolError:
                    raise
                except (KeyError, ValueError, TypeError, OSError, RuntimeError, IndexError) as error:
                    raise ToolFeedbackError(str(error)) from error
            schema = contact_request_schema() if name == 'request_operation_contact_images' else dict(type='object')
            return Tool(name, description, call, _object(query=schema), dict(type='object'))
        return [
            bind('request_operation_contact_images',
                 'For each actual kinematic/physical correction loop use the owner-selected routine 2/4/5 plan; choose all group clocks, angles, targets and framing freely. Call the workbench routine_245_request for this state or default_camera_request to fill missing slots. Single, opposing-side and finger/palm-specific views are free supplements, not substitutes for a new-state routine investigation.") At a task-defining source node, use query={event_id, objective_id, three_scale:{time_s, target_geometries}} for the default context=2, manipulation=4, contact_detail=5 on the current kinematic FK. Explicit groups/count, single frames and supplements are freely supported, not an acceptance requirement. For dynamics add probe_id or execution_source for the exact saved real-control poses. Use distinct simulation angles to inspect scene support, the manipulation and material contact; read comparison_source for matching original RGB and GT. Keep effective views and use groups to retake only missing views. For per-group direction or time use query={event_id, objective_id, groups:[{name, time_s, target_geometries, count, camera_search}]}. Set view_mode=multiscale for three-scale observations, or view_mode=opposing_sides and one group for an operating-side and opposite-side pair. Pass probe_id for a short probe or execution_source={kind: draft or independent_replay, preflight_id: the saved candidate ID} for full simulation. Both use saved states without solving again. For a direct single image comparison, use count=1 and registered_source_view=true on the group to match original RGB and candidate clock, camera and scale. Inspect the object pose, working part and support along with its hand contact. For an occluded material pair, use a freely aimed palm-facing or opposing view and retain the calibrated source pair for the direct comparison. Choose targets separately: scene and supports for context, whole hand-object roles for manipulation, and named hand/object material surfaces for contact_detail. Each group can choose its own time, target and angles. For changing contact use the discriminating moments and retain operating-side and opposing views. Context, manipulation and contact_detail use distinct default distances. Choose up to 12 azimuths and 4 elevations between -80 and 80 degrees. Adjust the focus and camera to resolve hidden surfaces. For an exact generated shot use one group with count=1, a single azimuth and elevation, exact time and target geoms, and registered_source_view=false. Repeat freely within a node or after FK edits. Set use_for_next_round=true to prioritize these pixels in the next request. Default observation remains available.',
                 self.request_from_owner),
            bind('assess_operation_contact_images',
                 'Assess actually received multiscale or opposing-side observations for one exact probe or preview, retaining useful views. query={event_id, objective_id, assessments:[{handle, assessment, visible_relation, new_information}]}. For an effective registered RGB/FK pair add paired_reading={subject, reference, question, basis, source, native, source_witness, native_witness}. Ask the same yes/no question about the same ordered material parts in both panes; answer yes/no/unknown separately, name each visible cue or occluder. Basis: image_plane, line_of_sight, oriented_surface, gravity, object_frame, event_order or contact_load. For visible grip form alone, set paired_reading.comparison_role=grip_appearance and object_effect_to_verify to the target effect the replay must establish. Keep actual object motion, support, grossly reversed operation and functional relations under operation_relation (default). Infer physical support from measured loads when available. Use assessment=effective only if the image adds a distinct visible fact. For multiscale, the default is two context, four manipulation and five detail views with distinct facts, not a mandatory gate. Add or retake any needed view freely. For opposing_sides, pass operating_side_handle for a received effective operating-side image and fill the opposite side on the same pose. Retain useful images from either investigation. For a source comparison cite received original RGB handles or a registered source pair. Source comparison is optional for local observations. Pending delivery or a missing pair reading does not discard the other observed views.',
                 self.assess),
        ]
