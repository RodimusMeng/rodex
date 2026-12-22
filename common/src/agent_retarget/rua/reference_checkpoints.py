"""RAX-style perception checkpoints bound to actual RUA1 reference revisions.

Images answer a precise interaction question; code supplies geometry. A tool
return is not a passed checkpoint. Only a subsequent model reply that actually
received its images can supply the structured judgement.
"""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
from agent_retarget.common import dump,digest
from .program import ToolFeedbackError


CHECKPOINT_HANDLE = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,63}')


def version(source):
    from .reference_preview import identity
    return hashlib.sha256(json.dumps(identity(source),sort_keys=True).encode()).hexdigest()


def validate_judgements(events,findings,witnessed,current_version):
    """No invisible frames, stale approvals or missing registered checkpoints."""
    if not events:return False,'Inspect actual interaction checkpoints before accepting a reference.'
    found={}
    for finding in findings:
        key=finding['event_id']
        if key in found or key not in events:return False,'Judgements must name distinct inspected checkpoints.'
        event=events[key]
        if event['reference_version']!=current_version:return False,'Reference changed; inspect its new kinematics and original views.'
        if not set(event['image_handles'])<=set(witnessed):return False,'Checkpoint images have not yet been received by a model request.'
        if not finding['reason'].strip():return False,'Explain the observed contact/reach relation.'
        if finding['verdict']!='pass':return False,'An interaction checkpoint requires correction or further observation: '+key
        found[key]=finding
    if set(found)!=set(events):return False,'Review every inspected interaction checkpoint, including unresolved ones.'
    return True,'Current-version interaction checkpoints have witnessed judgements; dynamics is evaluated in the native replay stage.'


def witnessed_source_holds(plan, events, witnessed, current_version, allowed_phases=None,
                           requested_objects=()):
    """Identify a declared, witnessed already-held start for a diagnostic."""
    held = set()
    witnessed = set(witnessed)
    for event_id, planned in (plan or {}).get('interactions', {}).items():
        objective = planned.get('contact_observation_objective') or {}
        event = events.get(event_id) or {}
        node_ids = set(planned.get('source_event_ids', ()))
        if (planned['phase'] != 'initial' or planned['times_s'][0] != 0 or not node_ids
                or (allowed_phases is not None and not node_ids <= set(allowed_phases))
                or objective.get('support_mode') != 'hand_held'
                or objective.get('reference_version') != current_version
                or event.get('reference_version') != current_version
                or not event.get('image_handles')
                or not set(event['image_handles']) <= witnessed):
            continue
        held.update(row['object_id'] for row in objective['expected_contacts'])
    missing = sorted(set(requested_objects).difference(held))
    if missing:
        raise ToolFeedbackError('Missing current initial hand-held source evidence for '
            + ', '.join(missing)
            + '. Read and receive the initial source checkpoint for each object and declare its contact objective.')
    return sorted(held)


def native_geometry_complete(measurements,objects,hands):
    if len(measurements)!=3:return False
    for row in measurements:
        native=row.get('nearest_native_geometry',{})
        for side in hands:
            for oid in objects:
                witnesses=native.get(side,{}).get(oid,[])
                if not witnesses:return False
                for w in witnesses:
                    if w.get('distance_semantics')=='strict_separating_axis_lower_bound':
                        d=w.get('signed_distance_m')
                        if type(d) not in (float,int) or not np.isfinite(d) or d<=0:return False
                        continue
                    values=[w.get('signed_distance_m'),*w.get('closest_hand_point_object_m',[]),*w.get('closest_object_point_object_m',[])]
                    if len(values)!=7 or any(type(v) not in (float,int) for v in values) or not np.isfinite(values).all():return False
    return True


def summarize_clearance(report):
    """Keep the first failing interval and physical pair visible across edits."""
    rows = report.get('failed_frame_witnesses', [])
    if not rows:
        return dict(passed=report.get('passed'), invalid_frame_count=report.get('invalid_frame_count'))
    spans = []
    for row in sorted(rows, key=lambda entry: entry['frame']):
        pair = row['hand_geom'], row['target_geom']
        if (spans and spans[-1]['pair'] == pair and spans[-1]['last_frame'] + 1 == row['frame']):
            span = spans[-1]
            span.update(end_time_s=row['source_time_s'], last_frame=row['frame'])
            span['minimum_signed_distance_m'] = min(span['minimum_signed_distance_m'], row['signed_distance_m'])
        else:
            spans.append(dict(pair=pair, start_time_s=row['source_time_s'], end_time_s=row['source_time_s'],
                first_frame=row['frame'], last_frame=row['frame'],
                minimum_signed_distance_m=row['signed_distance_m']))
    return dict(passed=False, invalid_frame_count=report['invalid_frame_count'],
        first=spans[0], worst=report.get('worst'), first_intervals=spans[:6],
        total_failure_intervals=len(spans), threshold_m=report.get('gross_penetration_bound_m'))


class Checkpoints:
    def __init__(self,current,output,*,maximum_queries=16,resume=False,observed_events=None):
        self.current=current;self.output=Path(output);self.output.mkdir(parents=True,exist_ok=resume)
        if type(maximum_queries) is not int or maximum_queries < 0:
            raise ToolFeedbackError('Checkpoint query limit must be a nonnegative host allocation')
        self.maximum_queries=maximum_queries;self.queries=0;self.events={};self.images={};self.witnessed=set();self.plan=None
        self.observation_readings = {}
        self.observed_events=observed_events or []
        if resume:
            saved=json.loads((self.output/'CHECKPOINTS.json').read_text())
            self.events=saved['events'];self.queries=saved['queries'];self.plan=saved['interaction_plan'];self.witnessed=set(saved['witnessed_image_handles'])
            self.observation_readings = saved.get('observation_readings', {})
            previous_limit = saved.get('maximum_queries', maximum_queries)
            if type(previous_limit) is not int or previous_limit < 0:
                raise ToolFeedbackError('Retained checkpoint query allocation is invalid')
            self.maximum_queries = max(previous_limit, maximum_queries)
            if self.plan and self.plan.get('observed_events',[])!=self.observed_events:
                raise ToolFeedbackError('Original observed event inventory changed on restoration')
            if not 0<=self.queries<=self.maximum_queries:raise ToolFeedbackError('Checkpoint query budget cannot be reset on restoration')
            for event in self.events.values():
                packet=json.loads(Path(event['evidence']).read_text())
                if len(packet['images'])!=len(event['image_handles']):raise ToolFeedbackError('Prior event image inventory changed')
                for handle,row in zip(event['image_handles'],packet['images']):
                    if digest(row['path'])!=row['sha256']:raise ToolFeedbackError('Prior event image changed')
                    self.images[handle]=dict(row,reference_version=event['reference_version'],event_id=event['event_id'])
            if 'images' in saved:
                self.images=saved['images']
                for row in self.images.values():
                    if digest(row['path'])!=row['sha256']:raise ToolFeedbackError('Retained event image changed')

    def current_clearance(self, revision=None):
        revision = revision or version(self.current['adapter'])
        preview = self.output / ('preview_' + revision[:16]) / 'PREVIEW.json'
        if not preview.is_file():
            return None
        metadata = json.loads(preview.read_text())
        bound = hashlib.sha256(json.dumps(metadata['input_sha256'], sort_keys=True).encode()).hexdigest()
        if bound != revision:
            raise ToolFeedbackError('Full-clock clearance belongs to an earlier native reference')
        matches = [(Path(path), sha) for path, sha in metadata['output_sha256'].items()
                   if Path(path).name == 'FULL_NATIVE_CLEARANCE.json']
        if len(matches) != 1 or digest(matches[0][0]) != matches[0][1]:
            raise ToolFeedbackError('Use the verified current full-clock clearance evidence')
        report = json.loads(matches[0][0].read_text())
        result = dict(summarize_clearance(report), reference_version=revision,
                      clearance_sha256=matches[0][1])
        if metadata.get('quality_path'):
            path = Path(metadata['quality_path'])
            if digest(path) != metadata['quality_sha256']:
                raise ToolFeedbackError('Use the verified current native motion quality evidence')
            quality = json.loads(path.read_text())['quality']
            if peak := quality.get('maximum_palm_acceleration_witness'):
                result['palm_acceleration'] = peak
        return result

    def event_states(self, revision):
        """Use this role's existing observations to route the next source check."""
        interactions=self.plan['interactions'] if self.plan else {}
        events=[]
        for key,planned in interactions.items():
            event=self.events.get(key)
            current=bool(event and event['reference_version']==revision)
            witnessed=bool(current and set(event['image_handles'])<=self.witnessed)
            flags=event.get('full_source_kinematic_quality',{}).get('flags') if current else None
            clearance=event.get('full_source_native_clearance',{}) if current else {}
            action=('inspect_current_reference' if not current else
                    'receive_and_judge_images' if not witnessed else
                    'diagnose_native_geometry' if event.get('native_geometry_complete') is not True else
                    'correct_full_clock_native_clearance' if clearance.get('passed') is not True else
                    'correct_contact_part' if event.get('interaction_geometry',{}).get('passed') is False else
                    'correct_or_diagnose_kinematics' if flags else 'judge_observed_relation')
            events.append(dict(event_id=key,planned=planned,current_version_inspected=current,
                images_received_by_model=witnessed,native_geometry_complete=event.get('native_geometry_complete') if current else None,
                full_kinematic_flags=flags,full_source_native_clearance=clearance,
                interaction_geometry=event.get('interaction_geometry') if current else None,
                retained_observation_recipe=bool(event),next_action=action,approved=False))
        return events

    def pending_work(self, revision):
        events = self.event_states(revision)
        pending = [row for row in events if row['next_action'] != 'judge_observed_relation']
        pending.sort(key=lambda row: row['planned']['times_s'][0])
        readings = [row for row in self.observation_readings.values() if row['reference_version'] == revision]
        unread = [row['event_id'] for row in events if row['images_received_by_model']
                  and self._latest_reading(row['event_id'], revision) is None]
        return dict(events=len(events), current_views=sum(row['current_version_inspected'] for row in events),
                    received=sum(row['images_received_by_model'] for row in events),
                    events_needing_readout=unread[:3], recent_observation_readings=readings[-3:],
                    first_pending=[dict(event_id=row['event_id'], source_times_s=row['planned']['times_s'],
                                        next_action=row['next_action'])
                                   for row in pending[:3]],
                    final_requires_source_judgement=True)

    def inventory(self):
        """Expose current executable checkpoint state, not inferred approval."""
        from .session import continuous_refinement

        source=self.current['adapter'];revision=version(source)
        return dict(reference_version=revision,source_frames=len(source.sample()['source_time_s']),
            complete_source_interval_s=[0.,source.duration],active_hands=source.active_hands,
            object_ids=list(map(str,source.sample()['object_ids'])),
            object_roles=self.plan['object_roles'] if self.plan else None,events=self.event_states(revision),
            first_blocking_full_source_clearance=self.current_clearance(revision),
            interaction_plan_required=self.plan is None,queries_used=self.queries,
            queries_remaining=self.maximum_queries-self.queries,
            new_queries_extend_current_allocation=continuous_refinement('reference'),
            reference_accepted=False,physics_steps=0,ground_truth_loaded=False,
            workflow='Read current state first; preserve a valid event plan. Inspect missing/stale windows, receive actual views, correct the responsible estimate, then reinspect that new version. Measurements or a completed call never count as an agent pass.')

    def define(self,object_roles,interactions):
        source=self.current['adapter'];ids=set(map(str,source.sample()['object_ids']))
        roles={r['object_id']:r for r in object_roles}
        if len(roles)!=len(object_roles) or set(roles)!=ids or any(not r['reason'].strip() for r in object_roles):
            raise ToolFeedbackError('Account for each actual object as interaction-relevant or uninvolved, with an observed reason')
        events={e['event_id']:e for e in interactions}
        if len(events)!=len(interactions) or not events:raise ToolFeedbackError('Define distinct observed interaction events')
        if any(not CHECKPOINT_HANDLE.fullmatch(key) for key in events):
            raise ToolFeedbackError('Use checkpoint handles that start with a letter and contain only letters, digits, underscores, or hyphens')
        for e in interactions:
            t=np.asarray(e['times_s'],float)
            if (not set(e['object_ids'])<=ids or not set(e['hands'])<=set(source.active_hands)
                    or not e['hands'] or t.shape!=(3,) or not np.isfinite(t).all() or np.any(np.diff(t)<=0)
                    or min(t)<0 or max(t)>source.duration or not e['reason'].strip()):
                raise ToolFeedbackError('Each event needs actual object/hand identities and before/during/after source times')
            pairs=e.get('contact_pairs',[])
            if e['phase']=='contact' and not pairs:
                raise ToolFeedbackError('Name the actual acting-hand/object pair at contact; observing both hands does not mean both touch every object')
            for pair in pairs:
                if pair['hand'] not in e['hands'] or pair['object_id'] not in e['object_ids']:
                    raise ToolFeedbackError('Contact pairs must use this event\'s actual observed hand/object identities')
        phases={e['phase'] for e in interactions}
        if not {'initial','contact','final'}<=phases:
            raise ToolFeedbackError('Cover original initial state, actual contact acquisition/use and final state; add motion/release/handoff events when observed')
        if not any(e['phase']=='initial' and e['times_s'][0]==0 for e in interactions) or not any(e['phase']=='final' and abs(e['times_s'][-1]-source.duration)<1e-8 for e in interactions):
            raise ToolFeedbackError('Initial/final events must include the complete original endpoints')
        covered=set().union(*(set(e['object_ids']) for e in interactions))
        if any(r['role']=='interaction' and oid not in covered for oid,r in roles.items()):
            raise ToolFeedbackError('Every interaction-relevant object needs a planned checkpoint')
        if set().union(*(set(e['hands']) for e in interactions))!=set(source.active_hands):
            raise ToolFeedbackError('Account for both acting and supporting/parked hands')
        observed_ids={e['event_id'] for e in self.observed_events}
        linked=set().union(*(set(e.get('source_event_ids',[])) for e in interactions))
        if self.observed_events and linked!=observed_ids:
            raise ToolFeedbackError('Account for every source-observed event by source_event_ids; missing='+str(sorted(observed_ids-linked))+' unexpected='+str(sorted(linked-observed_ids)))
        self.plan=dict(object_roles=object_roles,interactions=events,observed_events=self.observed_events)
        self.events={};self.save()
        return dict(plan=self.plan,judged=False,required_next='Inspect every planned current-reference event and resolve geometry/observation discrepancies')

    def inspect(self,event_id,times_s,question,pass_if,on_fail,contact_focus=None,viewpoints=None):
        from .reference_preview import prepare,inspect
        if not CHECKPOINT_HANDLE.fullmatch(event_id):
            raise ToolFeedbackError('Use the exact checkpoint handle returned by define_reference_interactions')
        if any(not str(x).strip() for x in (question,pass_if,on_fail)):
            raise ToolFeedbackError('A checkpoint needs its exact question, pass condition and failure action')
        source=self.current['adapter']
        planned=None
        if self.plan is not None:
            planned=self.plan['interactions'].get(event_id)
            if planned is None:
                raise ToolFeedbackError('Choose a registered event from reference_checkpoint_inventory')
            if times_s is None:
                times_s=planned['times_s']
        times=np.asarray(times_s,float)
        if times.shape!=(3,) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
            raise ToolFeedbackError('Inspect three distinct source instants before, during and after the interaction')
        if planned is not None and not np.allclose(times,planned['times_s'],rtol=0,atol=1e-9):
            raise ToolFeedbackError(f"Event {event_id} is bound to source times {planned['times_s']}. "
                                    'Pass times_s=null to reuse them, or revise the plan to inspect a new window.')
        prior = self.events.get(event_id, {})
        has_sealed_observation = bool(prior.get('evidence_sha256'))
        if not has_sealed_observation:
            self._ensure_query(event_id)
        rev=version(source)
        objects=planned['object_ids'] if planned else list(map(str,source.sample()['object_ids']))
        hands=planned['hands'] if planned else source.active_hands
        from agent_retarget.retarget.source_observations import _camera_inputs

        source_record = getattr(source, 'record', {})
        cameras = _camera_inputs(source)
        camera_receipt = (source_record.get('camera_trajectory') or {}).get('receipt')
        source_files = [source_record.get('source_manifest'), source_record.get('metric_manifest'),
                        camera_receipt, cameras.get('calibrated_observation_source.json'),
                        cameras.get('calibrated_observation_index.json')]
        source_binding = {str(path): digest(path) for path in source_files if path}
        recipe = dict(reference_version=rev, event_id=event_id, times_s=times.tolist(),
                      question=question, pass_if=pass_if, on_fail=on_fail,
                      contact_focus=contact_focus, viewpoints=viewpoints,
                      objects=objects, hands=list(hands), source_binding=source_binding)
        if has_sealed_observation and prior.get('observation_recipe') == recipe:
            packet = Path(prior['evidence'])
            if digest(packet) != prior['evidence_sha256']:
                raise ToolFeedbackError('Retained checkpoint measurements changed; restore the original receipt.')
            evidence = json.loads(packet.read_text())
            if len(prior['image_handles']) != len(evidence['images']):
                raise ToolFeedbackError('The retained checkpoint image set changed.')
            for handle, row in zip(prior['image_handles'], evidence['images']):
                registered = self.images.get(handle, {})
                if (registered.get('path') != row['path'] or registered.get('sha256') != row['sha256']
                        or digest(row['path']) != row['sha256']):
                    raise ToolFeedbackError('Retained checkpoint images changed; restore the original receipt.')
            return self._inspection_result(prior, evidence, reused=True)
        if has_sealed_observation:
            self._ensure_query(event_id)
        job=self._query_directory('query')
        if __import__('os').environ.get('DEX_STAGE_GPU_WORK'):
            import sys
            from agent_retarget.rgbd.stage_gpu import stage_gpu
            from .perception import run_provider
            job.mkdir();evidence_dir=job/'views'
            with stage_gpu(job/'RESOURCE.json','reference/kinematic-preview'):
                run_provider('reference_preview',dict(python=sys.executable,device='cuda:0'),job,
                    'agent_retarget.rua.reference_preview',[
                        '--source',source.bundle,'--preview',self.output/('preview_'+rev[:16]),
                        '--output',evidence_dir,'--times',json.dumps(times.tolist()),
                        '--objects',json.dumps(objects),'--hands',json.dumps(hands),
                        '--contact-focus',json.dumps(contact_focus),'--viewpoints',json.dumps(viewpoints),
                        *(['--original-guidance-root',str(source.original_guidance_root)]
                          if getattr(source,'original_guidance_root',None) else [])],{})
            evidence=json.loads((evidence_dir/'EVIDENCE.json').read_text())
        else:
            preview=prepare(source,self.output/('preview_'+rev[:16]))
            evidence_dir=job
            evidence=inspect(source,preview,times,evidence_dir,focus_objects=objects,focus_hands=hands,
                             contact_focus=contact_focus,viewpoints=viewpoints)
        self.queries+=1;handles=[]
        for row in evidence['images']:
            serial=max([int(h.rsplit('_',1)[-1]) for h in set(self.images)|self.witnessed],default=-1)+1
            handle='reference_event_'+str(serial).zfill(4);handles.append(handle)
            self.images[handle]=dict(row,reference_version=rev,event_id=event_id,question=question)
        self.events[event_id]=dict(event_id=event_id,reference_version=rev,times_s=times.tolist(),
            question=question,answer='pass | revise | uncertain, plus observed reason',pass_if=pass_if,on_fail=on_fail,
            image_handles=handles,evidence=str(evidence_dir/'EVIDENCE.json'))
        self.events[event_id].update(contact_focus=contact_focus,viewpoints=viewpoints)
        self.events[event_id]['full_source_kinematic_quality']=evidence['full_source_kinematic_quality']
        self.events[event_id]['full_source_native_clearance']=evidence.get('full_source_native_clearance',{})
        self.events[event_id]['native_geometry_complete']=native_geometry_complete(evidence['measurements'],objects,hands)
        from .reference_acceptance import interaction_geometry
        self.events[event_id]['interaction_geometry']=interaction_geometry(planned or {},evidence)
        self.events[event_id].update(observation_recipe=recipe, evidence_sha256=digest(evidence_dir/'EVIDENCE.json'))
        self.save()
        return self._inspection_result(self.events[event_id], evidence, reused=False)

    def _inspection_result(self, event, evidence, *, reused):
        reading = self._latest_reading(event['event_id'], event['reference_version'])
        return dict(checkpoint={k:v for k,v in event.items()
                                if k not in ('evidence','evidence_sha256','observation_recipe')},
            measurements=evidence['measurements'],full_source_kinematic_quality=evidence['full_source_kinematic_quality'],
            images_attached_next_request=not set(event['image_handles']) <= self.witnessed,
            reused_observation=reused, passed=False, remaining_queries=self.maximum_queries-self.queries,
            observation_reading=reading,
            next='Once received, record the visible relation, whether it matches the source intent, and '
                 'what evidence would resolve any remaining uncertainty. Reuse received views when sufficient.')

    def _latest_reading(self, event_id, revision):
        return next((row for row in reversed(self.observation_readings.values())
                     if row['event_id'] == event_id and row['reference_version'] == revision), None)

    def record_observation(self, event_id, image_handles, verdict, observed_relation, next_action):
        """Keep an actionable reading of actually delivered images; this does not pass the event."""
        if (verdict not in ('pass', 'revise', 'uncertain')
                or any(not isinstance(text, str) or not text.strip() for text in (observed_relation, next_action))
                or not image_handles or len(set(image_handles)) != len(image_handles)):
            raise ToolFeedbackError('Cite distinct received views, a verdict, the observed relation and a concrete next action.')
        revision = version(self.current['adapter'])
        images = [self.images.get(handle, {}) for handle in image_handles]
        if any(handle not in self.witnessed or row.get('event_id') != event_id
               or row.get('reference_version') != revision or digest(row['path']) != row['sha256']
               for handle, row in zip(image_handles, images)):
            raise ToolFeedbackError('Cite images this role received for this event and exact current revision.')
        reading = dict(event_id=event_id, reference_version=revision, image_handles=image_handles,
                       questions=list(dict.fromkeys(row['question'] for row in images if row.get('question'))),
                       verdict=verdict, observed_relation=observed_relation, next_action=next_action)
        key = hashlib.sha256(json.dumps(reading, sort_keys=True).encode()).hexdigest()
        if key not in self.observation_readings:
            self.observation_readings[key] = reading
            self.save()
        return dict(reading=reading, passed=False)

    def recheck(self, event_id):
        """Repeat the agent's own documented observation on the current candidate."""
        event = self.events.get(event_id)
        if event is None:
            raise ToolFeedbackError('No retained observation recipe for this event. Use inspect_reference_event with the current question and views.')
        return self.inspect(event_id, event['times_s'], event['question'], event['pass_if'], event['on_fail'],
                            contact_focus=event.get('contact_focus'), viewpoints=event.get('viewpoints'))

    def save(self):
        dump(self.output/'CHECKPOINTS.json',dict(events=self.events,observation_readings=self.observation_readings,
            queries=self.queries,maximum_queries=self.maximum_queries,
            interaction_plan=self.plan,witnessed_image_handles=sorted(self.witnessed),images=self.images,physics_steps=0))

    def _query_directory(self, prefix):
        base=self.output/f'{prefix}_{self.queries:03d}'
        path,attempt=base,0
        while path.exists():
            attempt+=1
            path=base.with_name(f'{base.name}_attempt_{attempt:03d}')
        return path

    def inspect_contact_views(self,event_id,time_s,distance_scale,azimuths,elevations):
        """Replacement observation with actual visibility witnesses, never a pass."""
        import mujoco,sys,os
        from .reference_preview import prepare
        from .adaptive_contact_views import render
        if not self.plan or event_id not in self.plan['interactions']:
            raise ToolFeedbackError('Name an existing observed interaction event')
        event=self.plan['interactions'][event_id]
        if not event.get('contact_observation_objective'):
            raise ToolFeedbackError('First state a falsifiable contact/support hypothesis and the specific observations it needs using declare_reference_contact_objective')
        if not event['times_s'][0]<=time_s<=event['times_s'][-1]:
            raise ToolFeedbackError('Choose a source instant inside the named event')
        source=self.current['adapter'];rev=version(source)
        preview=prepare(source,self.output/('preview_'+rev[:16]))
        model=mujoco.MjModel.from_binary_path(str(preview/'model.mjb'))
        pairs=event.get('contact_pairs',[])
        names=set(n for pair in pairs for n in pair['hand_geometries'])
        bindings=json.loads((preview/'BINDINGS.json').read_text())
        bodies={int(b['body_id']) for b in bindings if str(b['object_id']) in {p['object_id'] for p in pairs}}
        for g in range(model.ngeom):
            name=model.geom(g).name or ''
            if int(model.geom_bodyid[g]) in bodies and not name.endswith('_visual'):names.add(name)
        if not pairs or '' in names:raise ToolFeedbackError('An observed named finger/part contact plan is required')
        ids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,n) for n in sorted(names)]
        if any(g<0 for g in ids):raise ToolFeedbackError('Contact plan names absent native geometries')
        self._ensure_query(event_id)
        search=dict(distance_scale=distance_scale,azimuths=azimuths,elevations=elevations)
        job=self._query_directory('adaptive')
        if os.environ.get('DEX_STAGE_GPU_WORK'):
            from agent_retarget.rgbd.stage_gpu import stage_gpu
            from .perception import run_provider
            job.mkdir()
            with stage_gpu(job/'RESOURCE.json','reference/adaptive-contact-camera'):
                run_provider('adaptive_contact_views',dict(python=sys.executable,device='cuda:0'),job,
                    'agent_retarget.rua.adaptive_contact_views',['--preview',preview,'--time',str(time_s),
                        '--geometries',json.dumps(sorted(names)),'--output',job/'views','--search',json.dumps(search)],{})
            result=json.loads((job/'views/VIEWS.json').read_text())
        else:
            data=mujoco.MjData(model)
            with np.load(preview/'reference.npz',allow_pickle=False) as z:data.qpos[:]=z['qpos'][int(np.argmin(abs(z['time_s']-time_s)))]
            mujoco.mj_fwdPosition(model,data);render(model,data,ids,job,**search)
            result=json.loads((job/'VIEWS.json').read_text())
        serial=max([int(h.rsplit('_',1)[-1]) for h in set(self.images)|self.witnessed],default=-1)+1
        handle='reference_event_'+str(serial).zfill(4)
        self.images[handle]=dict(path=result['image'],sha256=result['image_sha256'],reference_version=rev,
            event_id=event_id,source_time_s=float(time_s),kind='generated_native_contact_reobservation',camera_ids=[],
            question=event['contact_observation_objective']['question'])
        self.queries+=1;self.save()
        return dict(image_handle=handle,images_attached_next_request=True,views=result['views'],
            invalid_attempts=[a for a in result['attempts'] if not a['valid']],
            observation_only=True,passed=False,remaining_queries=self.maximum_queries-self.queries,
            next='Record what the received image answers about the contact. If still hidden, name the '
                 'occluder or scale problem and choose a view that would resolve it. Keep the original-camera '
                 'comparison and whole-event review.')

    def _ensure_query(self,event_id):
        if self.queries < self.maximum_queries:
            return
        from .session import REFINEMENT_ROUND_BATCH, continuous_refinement
        if not continuous_refinement('reference'):
            raise ToolFeedbackError('Reference observation query budget exhausted')
        dump(self.output/f'QUERY_EXTENSION_{self.queries:03d}.json',
             dict(previous_limit=self.maximum_queries, additional_queries=REFINEMENT_ROUND_BATCH,
                  consumed_queries=self.queries, event_id=event_id,
                  reference_version=version(self.current['adapter'])))
        self.maximum_queries+=REFINEMENT_ROUND_BATCH
        self.save()

    def declare_contact_objective(self,event_id,support_mode,expected_contacts,question,falsified_if,evidence_needed,reason_from_source):
        """A hypothesis directs observations; it never becomes measured truth."""
        if not self.plan or event_id not in self.plan['interactions']:
            raise ToolFeedbackError('Name an existing source-observed interaction event')
        event=self.plan['interactions'][event_id]
        if not all(str(x).strip() for x in (question,falsified_if,reason_from_source)) or not evidence_needed:
            raise ToolFeedbackError('State an exact question, original-source reason, falsifier and necessary evidence')
        for pair in expected_contacts:
            if (pair['hand'] not in event['hands'] or pair['object_id'] not in event['object_ids']
                    or pair['actor'] not in ('thumb','index','middle','ring','pinky','palm')
                    or not pair['object_part'].strip()):
                raise ToolFeedbackError('Name the actual participants and specific object patch; do not substitute a whole hand for a finger')
        if support_mode in ('hand_held','transfer') and not expected_contacts:
            raise ToolFeedbackError('Name the hypothesized load-bearing/controlling actors')
        value=dict(reference_version=version(self.current['adapter']),support_mode=support_mode,
            expected_contacts=expected_contacts,question=question,falsified_if=falsified_if,
            evidence_needed=evidence_needed,reason_from_source=reason_from_source,
            status='hypothesis_not_verified',not_a_force_or_contact_claim=True)
        event['contact_observation_objective']=value;self.save()
        return dict(objective=value,next='Collect only the evidence needed to test this hypothesis. Seek other views when its specific contact patch is hidden. Reject or revise on contradiction; do not pick views only to confirm it.',passed=False)

    def inspect_contact_motion(self,event_id,hand,object_id):
        """Actual native motion data to accompany observations, cached by version."""
        from .reference_preview import prepare
        from .contact_coordination import audit, read_environment
        import hashlib
        if not self.plan or event_id not in self.plan['interactions']:
            raise ToolFeedbackError('Name an existing observed interaction phase')
        event=self.plan['interactions'][event_id]
        if hand not in event['hands'] or object_id not in event['object_ids']:
            raise ToolFeedbackError('Use the actual hand/object participants in this phase')
        source=self.current['adapter'];rev=version(source)
        key=hashlib.sha256(json.dumps([rev,event_id,hand,object_id,event['times_s']]).encode()).hexdigest()[:20]
        output=self.output/('coordination_'+key)
        shared_key=hashlib.sha256(json.dumps([rev,hand,object_id]).encode()).hexdigest()
        preview=prepare(source,self.output/('preview_'+rev[:16]))
        if (output/'REPORT.json').exists():
            report=json.loads((output/'REPORT.json').read_text())
            for p,h in report['input_sha256'].items():
                if digest(p)!=h:raise ToolFeedbackError('Prior native motion evidence changed')
        else:
            report=audit(preview,hand,object_id,[event['times_s'][0],event['times_s'][-1]],output,
                         geometry_cache=self.output/'shared_contact_geometry'/shared_key)
        try:
            environment = read_environment(report, output/'MEASUREMENTS.npz')
        except ValueError as error:
            raise ToolFeedbackError(str(error)) from error
        return dict(reference_version=rev,event_id=event_id,hand=hand,object_id=object_id,
            complete_native_frames=report['complete_native_frames'],diagnostic_phase_s=report['diagnostic_phase_s'],
            actor_measurements=report['actors'],object_environment=environment,
            object_in_palm_translation_range_m=report['object_in_palm_translation_range_m'],
            role_changes=report['role_changes'][:12],total_role_changes=len(report['role_changes']),
            shared_full_clock_geometry_reused=report.get('shared_full_clock_geometry_reused', False),
            semantics=report['semantics'],physics_steps=0,contact_verdict='requires_current_event_review',
            next='Compare these signed distances, actor-role changes and rotation-aware material-point velocities with raw multi-camera pixels. Explain genuine rolling/regrasp/release; do not treat low whole-hand distance or equal scalar speeds as sufficient.')

    def image_records(self):
        rev=version(self.current['adapter'])
        # Keep the current revision only. Old evidence remains addressable in
        # its archive and program history, never masquerading as new geometry.
        unseen={h for h,r in self.images.items() if r['reference_version']==rev and h not in self.witnessed}
        return [dict(image_handle=h,image_sha256=r['sha256'],reference_version=rev,
            event_id=r['event_id'],source_time_s=r['source_time_s'],kind=r['kind'],camera_ids=r['camera_ids'],
            **({'pose_comparison_view':'registered_source_camera','source_frame':r['source_camera_pair']['frame']}
               if r.get('source_camera_pair') else {}))
            for h,r in self.images.items() if h in unseen]

    def image_paths(self,handles):
        result=[]
        for handle in handles:
            row=self.images[handle]
            if digest(row['path'])!=row['sha256']:raise ValueError('Checkpoint image changed')
            result.append(Path(row['path']))
        return result

    def mark_received(self,seen):
        """Record verified successful-request attachments before dependent tools run."""
        for row in seen:
            if row.get('kind') not in ('reference_event_comparison', 'generated_native_contact_reobservation'):
                continue
            handle=row['image_handle'];known=self.images.get(handle)
            if (known is None or row.get('image_sha256')!=known['sha256']
                    or digest(known['path'])!=known['sha256']):
                raise ToolFeedbackError('Received checkpoint image is not the exact registered evidence')
            self.witnessed.add(handle)
        revision=version(self.current['adapter'])
        def identity(row):
            return row['sha256'],row['source_time_s'],tuple(row['camera_ids'])
        delivered={identity(row):handle for handle,row in self.images.items()
                   if handle in self.witnessed and row['reference_version']==revision}
        for handle,row in self.images.items():
            if handle in self.witnessed or row['reference_version']!=revision:
                continue
            original=delivered.get(identity(row))
            if original and digest(row['path'])==digest(self.images[original]['path'])==row['sha256']:
                self.witnessed.add(handle)
        self.save()

    def assess(self,findings,seen):
        # Called only after a real model reply/program, with the actual image
        # list supplied by session.run; tool-created unseen images do not count.
        self.mark_received(seen)
        if self.plan is None:return False,'First define the observed interaction inventory, relevant objects and event windows.'
        if set(self.events)!=set(self.plan['interactions']):return False,'Inspect all planned interactions, not only the easiest registered checkpoint.'
        for event in self.events.values():
            if event.get('interaction_geometry',{}).get('passed') is not True:
                return False,'Correct observed contact/reach/material geometry before passing: '+str(event.get('interaction_geometry'))
            if event.get('native_geometry_complete') is not True:
                return False,'The observation tool did not return native geometry witnesses for this event. Diagnose or repair the observation interface and inspect again; absent measurements are not contact evidence.'
            packet=json.loads(Path(event['evidence']).read_text())
            clearance=packet.get('full_source_native_clearance',{})
            if clearance.get('complete') is not True or clearance.get('passed') is not True:
                return False,'Correct full-clock native target-hand clearance independently of contact masks; inspect its worst measured instant: '+str(clearance.get('worst'))
            from .reference_acceptance import blocking_kinematic_flags
            flags=event.get('full_source_kinematic_quality',{}).get('flags')
            blocking=blocking_kinematic_flags(event.get('full_source_kinematic_quality',{}))
            if blocking:
                return False,'Correct or diagnose the full current target-hand preview using actual original observations and geometry: '+str(flags)
        decision=validate_judgements(self.events,findings,self.witnessed,version(self.current['adapter']))
        if not decision[0]:return decision
        times=[t for event in self.events.values() for t in event['times_s']]
        if min(times)!=0 or abs(max(times)-self.current['adapter'].duration)>1e-8:
            return False,'Include actual initial and final kinematics along with contact event windows.'
        return decision
