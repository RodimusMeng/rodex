"""Public late-stage native-hand repair tool; current evidence, not task IDs."""
from pathlib import Path
import json
import numpy as np
from .program import Tool,ToolFeedbackError
from .observe import obj


def tools(current,editor,checkpoints,output):
    output=Path(output)
    def refine(event_id,hand,object_id,anchor_time_s,transition_times_s,actors,reason):
        from .reference_checkpoints import version
        from .reference_preview import prepare
        from .native_grasp_follow import propose
        from .contact_coordination import audit
        from agent_retarget.rgbd.native_target_reference import bind
        from agent_retarget.common import dump
        from agent_retarget.scene_init.source import hand_targets
        from agent_retarget.retarget.kinematic import reference_quality
        import mujoco
        source=current['adapter'];rev=version(source)
        if editor.pending and editor.pending['edits']:raise ToolFeedbackError('Commit or resolve pending human-hand edits first')
        if not checkpoints.plan or event_id not in checkpoints.plan['interactions']:raise ToolFeedbackError('Name an observed interaction phase')
        planned=checkpoints.plan['interactions'][event_id];event=checkpoints.events.get(event_id)
        hypothesis=planned.get('contact_observation_objective') or {}
        expected={p['actor'] for p in hypothesis.get('expected_contacts',[]) if p['hand']==hand and p['object_id']==object_id and p['role'] in ('oppose','support','stabilize')}
        if hand not in planned['hands'] or object_id not in planned['object_ids']:
            raise ToolFeedbackError('Choose the hand/object pair defined in the current interaction plan')
        if (hypothesis.get('reference_version') != rev or
                hypothesis.get('support_mode') not in ('hand_held','transfer','environment_supported')):
            raise ToolFeedbackError('Declare the current contact objective. A grasp or stabilizing hold can coexist with table support.')
        unexpected = sorted(set(actors) - expected)
        if unexpected or not actors or not reason.strip():
            raise ToolFeedbackError('Use observed holding actors from this event and give a reason. '
                                    f'Declared actors: {sorted(expected)}. Undeclared requested actors: {unexpected}. '
                                    'If evidence supports a different actor, revise the event contact objective.')
        if not event or event['reference_version'] != rev:
            raise ToolFeedbackError(f'Inspect current checkpoint {event_id} at its registered source times; '
                                    'other event images cannot witness this repair.')
        missing = sorted(set(event['image_handles']) - checkpoints.witnessed)
        if missing:
            raise ToolFeedbackError('Request and receive these existing checkpoint images before revising: '
                                    + ', '.join(missing))
        first, last = planned['times_s'][0], planned['times_s'][-1]
        if not first-.0005 <= transition_times_s[0] <= anchor_time_s <= transition_times_s[-1] <= last+.0005:
            raise ToolFeedbackError(f'Keep the hold adjustment inside this witnessed source window [{first:.9f}, {last:.9f}] s.')
        transition_times_s = [max(first, transition_times_s[0]), *transition_times_s[1:-1],
                              min(last, transition_times_s[-1])]
        root=output/'native_adaptations';root.mkdir(exist_ok=True)
        serial=max([int(p.name.rsplit('_',1)[-1]) for p in root.glob('proposal_*')],default=-1)+1
        job=root/f'proposal_{serial:03d}';job.mkdir()
        old=prepare(source,checkpoints.output/('preview_'+rev[:16]))
        parent,record=propose(old,hand,object_id,anchor_time_s,transition_times_s,actors,job/'target',
            evidence=[event['evidence'],dict(observation_hypothesis=hypothesis,reason=reason)])
        model=mujoco.MjModel.from_binary_path(str(parent/'model.mjb'))
        with np.load(parent/'reference.npz',allow_pickle=False) as z:q=z['qpos'].copy();clock=z['time_s'].copy()
        targets={k:v for s in source.active_hands for k,v in hand_targets(source.motion,source.geometry,s,clock).items()}
        with np.load(parent/'reference.npz',allow_pickle=False) as z:commands=z['position_command_targets'].copy() if 'position_command_targets' in z.files else None
        quality,_=reference_quality(model,q,clock,targets,command_targets=commands);dump(job/'QUALITY.json',quality)
        revised=bind(source,parent,job/'target/NATIVE_GRASP_FOLLOW.json',job/'QUALITY.json',job/'source')
        human_parent=revised.prepare_parent(job/'human_parent')
        report=audit(parent,hand,object_id,[planned['times_s'][0],planned['times_s'][-1]],job/'contact_motion')
        current.update(adapter=revised,parent=human_parent,revision=current['revision']+1)
        editor.pending=None
        return dict(reference_handle='current_reference',revision=current['revision'],
            human_and_object_arrays_unchanged=True,native_target_proposal_bound=True,
            target_preparation_consumer_will_reuse_this_proposal=True,
            current_native_quality=quality,actor_measurements=report['actors'],
            physics_steps=0,passed=False,
            next='Reinspect the new native target against original pixels, all relevant phases and full-source clearance before handoff to native dynamics and independent replay.')
    def boundary_diagnosis():
        from .reference_preview import prepare
        from .reference_checkpoints import version
        from agent_retarget.retarget.execution import restore_integration_state
        from agent_retarget.retarget.robot_binding import hands
        import mujoco
        source=current['adapter'];parent=prepare(source,checkpoints.output/('preview_'+version(source)[:16]))
        model=mujoco.MjModel.from_binary_path(str(parent/'model.mjb'))
        with np.load(parent/'INITIALIZATION.npz',allow_pickle=False) as z:native=restore_integration_state(model,z['episode_initial_state'])
        with np.load(parent/'reference.npz',allow_pickle=False) as z:q=z['qpos'].copy();clock=z['time_s'].copy()
        data=mujoco.MjData(model);robot=hands(model);rows=[]
        for i in range(min(6,len(clock))):
            data.qpos[:]=q[i];mujoco.mj_fwdPosition(model,data)
            rows.append(dict(time_s=float(clock[i]),palm_world_m={s:data.site_xpos[b['site']].tolist() for s,b in robot.items()}))
        limited=model.actuator_ctrllimited.astype(bool);bounds=model.actuator_ctrlrange
        return dict(given_initial_qpos_preserved=bool(np.array_equal(q[0],native.qpos)),
            early_native_palm_samples=rows,initial_actual_control_inside_original_ranges=bool(np.all((native.ctrl[limited]>=bounds[limited,0])&(native.ctrl[limited]<=bounds[limited,1]))),
            reference_quality=json.loads((parent.parent/'scene/ROBOT_REFERENCE.json').read_text())['quality'],
            interpretation='Original native state is not a human pose or a position control command. Diagnose the actual boundary; a non-contact native adaptation prefix may need synthesis. Do not smooth or move supplied GT or source arrays.',passed=False)

    def boundary_repair(end_time_s,reason):
        from .reference_checkpoints import version
        from .reference_preview import prepare
        from .native_initial_boundary import propose
        from agent_retarget.rgbd.native_target_reference import bind
        from agent_retarget.scene_init.source import hand_targets
        from agent_retarget.retarget.kinematic import reference_quality
        from agent_retarget.common import dump
        import mujoco
        if editor.pending and editor.pending['edits']:raise ToolFeedbackError('Resolve pending human edits before native boundary adaptation')
        source=current['adapter'];rev=version(source)
        initial=[k for k,v in (checkpoints.plan or {}).get('interactions',{}).items() if v['phase']=='initial' and v['times_s'][0]==0]
        event=next((checkpoints.events.get(k) for k in initial if checkpoints.events.get(k)
            and checkpoints.events[k]['reference_version']==rev
            and set(checkpoints.events[k]['image_handles'])<=checkpoints.witnessed),None)
        contact_start=min((v['times_s'][0] for v in (checkpoints.plan or {}).get('interactions',{}).values() if v.get('contact_pairs')),default=0.)
        if not initial:raise ToolFeedbackError('Register the complete source-linked interaction plan, including an initial phase starting at zero, before this repair')
        if not event:raise ToolFeedbackError('Inspect the registered initial event at its exact planned times and receive its actual current-version images before repair')
        if not reason.strip() or not 0<end_time_s<min(event['times_s'][-1],contact_start):
            raise ToolFeedbackError('Endpoint must be strictly inside the observed non-contact prefix: 0 < end_time_s < '+str(min(event['times_s'][-1],contact_start))+'; it must also be an existing native sample. Do not select the event endpoint or alter the source clock')
        root=output/'native_initializations';root.mkdir(exist_ok=True)
        n=max([int(p.name.rsplit('_',1)[-1]) for p in root.glob('boundary_*')],default=-1)+1
        job=root/f'boundary_{n:03d}';job.mkdir()
        old=prepare(source,checkpoints.output/('preview_'+rev[:16]))
        parent,record=propose(old,end_time_s,job/'target',evidence=[event['evidence'],dict(reason=reason)])
        model=mujoco.MjModel.from_binary_path(str(parent/'model.mjb'))
        with np.load(parent/'reference.npz',allow_pickle=False) as z:r={k:z[k].copy() for k in z.files}
        targets={k:v for s in source.active_hands for k,v in hand_targets(source.motion,source.geometry,s,r['time_s']).items()}
        quality,_=reference_quality(model,r['qpos'],r['time_s'],targets,command_targets=r['position_command_targets']);dump(job/'QUALITY.json',quality)
        revised=bind(source,parent,job/'target/NATIVE_INITIAL_BOUNDARY.json',job/'QUALITY.json',job/'source')
        human_parent=revised.prepare_parent(job/'human_parent')
        current.update(adapter=revised,parent=human_parent,revision=current['revision']+1);editor.pending=None
        return dict(revision=current['revision'],given_native_start_and_source_arrays_unchanged=True,
            positive_time_after_boundary_unchanged=True,current_native_quality=quality,
            changed_target_proposal_bound_for_downstream=True,physics_steps=0,passed=False,
            next='Receive and judge a fresh full-clock preview and current-version initial/contact/final events before native dynamics.')

    def motion_evidence(interval_s,hands):
        from .reference_preview import prepare
        from .reference_checkpoints import version
        from .native_motion_evidence import inspect
        source=current['adapter'];parent=prepare(source,checkpoints.output/('preview_'+version(source)[:16]))
        return inspect(source,parent,interval_s,hands)

    def actor_inventory():
        from .native_motion_evidence import inventory
        return inventory(current['adapter'])

    def remap(event_id,hands,anchor_times_s,transition_s,reason):
        from .reference_preview import prepare
        from .reference_checkpoints import version
        from .native_observed_mapping import propose
        from agent_retarget.rgbd.native_target_reference import bind
        from agent_retarget.scene_init.source import hand_targets
        from agent_retarget.retarget.kinematic import reference_quality
        from agent_retarget.common import dump
        import mujoco
        if editor.pending and editor.pending['edits']:raise ToolFeedbackError('Commit or resolve pending human-hand edits before native mapping changes')
        source=current['adapter'];rev=version(source);planned=(checkpoints.plan or {}).get('interactions',{}).get(event_id)
        event=checkpoints.events.get(event_id)
        if (not planned or planned['phase'] not in ('initial','approach','release','final')
                or any(p['hand'] in hands for p in planned.get('contact_pairs',[]))):
            raise ToolFeedbackError('This source-grounded native mapping tool applies only to an observed initial/approach/released/withdrawal phase without planned hand-object holding; use the hold tool for a held relation')
        if (not event or event['reference_version']!=rev or not set(event['image_handles'])<=checkpoints.witnessed):
            raise ToolFeedbackError('First inspect and actually receive this planned current-version event')
        if not reason.strip() or not set(hands)<=set(planned['hands']):
            raise ToolFeedbackError('Explain the observed native mapping defect and use planned hands: '
                                    + ', '.join(planned['hands']))
        start, stop = planned['times_s'][0], planned['times_s'][-1]
        if transition_s[0]<start or transition_s[-1]>stop:
            raise ToolFeedbackError(f'Transition for {event_id} must lie inside its current source window '
                                    f'{start:.6f}–{stop:.6f} s. If original RGB warrants a longer window, '
                                    'update it with define_reference_interactions, then use inspect_reference_event '
                                    'and receive the new comparison before repairing.')
        root=output/'native_motion_mappings';root.mkdir(exist_ok=True)
        n=max([int(p.name.rsplit('_',1)[-1]) for p in root.glob('mapping_*')],default=-1)+1
        job=root/f'mapping_{n:03d}'
        old=prepare(source,checkpoints.output/('preview_'+rev[:16]))
        parent,receipt=propose(source,old,anchor_times_s,transition_s,hands,job/'target',
            evidence=[event['evidence'],dict(reason=reason)])
        model=mujoco.MjModel.from_binary_path(str(parent/'model.mjb'))
        with np.load(parent/'reference.npz',allow_pickle=False) as z:r={k:z[k].copy() for k in z.files}
        targets={k:v for side in source.active_hands for k,v in hand_targets(source.motion,source.geometry,side,r['time_s']).items()}
        quality,_=reference_quality(model,r['qpos'],r['time_s'],targets,command_targets=r['position_command_targets']);dump(job/'QUALITY.json',quality)
        if (quality['maximum_hand_object_penetration_m']>.02 or quality['maximum_hand_support_penetration_m']>.02
                or quality['tip_far_fraction']>.35):
            raise ToolFeedbackError('Native proposal retained but NOT committed: it introduces an existing gross-clearance or source-correspondence failure; '+str(quality))
        revised=bind(source,parent,job/'target/NATIVE_OBSERVED_MAPPING.json',job/'QUALITY.json',job/'source')
        human_parent=revised.prepare_parent(job/'human_parent')
        current.update(adapter=revised,parent=human_parent,revision=current['revision']+1);editor.pending=None
        return dict(revision=current['revision'],source_arrays_initial_state_fingers_and_objects_unchanged=True,
            current_native_quality=quality,passed=False,physics_steps=0,
            next='Receive useful current-version images and complete applicable full-clock/event rechecks. Changed native mapping does not prove task success.')

    def commit_position_proposal(source, old, parent, receipt, job):
        from .trajectory_lineage import from_prepared
        from agent_retarget.rgbd.native_target_reference import bind
        from agent_retarget.scene_init.source import hand_targets
        from agent_retarget.retarget.kinematic import reference_quality
        from agent_retarget.common import dump
        import mujoco
        model = mujoco.MjModel.from_binary_path(str(parent/'model.mjb'))
        with np.load(parent/'reference.npz',allow_pickle=False) as z:
            positions,clock,commands = (z[k].copy() for k in ('qpos','time_s','position_command_targets'))
        targets = {key:value for side in source.active_hands for key,value in
                   hand_targets(source.motion,source.geometry,side,clock).items()}
        quality,_ = reference_quality(model,positions,clock,targets,command_targets=commands)
        dump(job/'QUALITY.json',quality)
        revised = bind(source,parent,receipt,job/'QUALITY.json',job/'source')
        revised.original_guidance_root = from_prepared(old).root
        human_parent = revised.prepare_parent(job/'human_parent')
        current.update(adapter=revised,parent=human_parent,revision=current['revision']+1)
        editor.pending = None
        return quality

    def preserve_previous_hand(hand,reason):
        from .reference_checkpoints import version
        from .reference_preview import prepare
        from agent_retarget.rgbd.native_target_reference import preserve_unchanged_hand
        import tempfile

        if not reason.strip() or editor.pending and editor.pending['edits']:
            raise ToolFeedbackError('Resolve pending edits and explain the observed regression on this hand')
        source = current['adapter']
        old = prepare(source, checkpoints.output/('preview_'+version(source)[:16]))
        job = Path(tempfile.mkdtemp(prefix='preserved_hand_',dir=output))
        try:
            parent,receipt = preserve_unchanged_hand(source, old, hand, reason, job/'target')
        except ValueError as exc:
            raise ToolFeedbackError(str(exc)) from exc
        quality = commit_position_proposal(source, old, parent, receipt, job)
        return dict(revision=current['revision'], preserved_hand=hand, current_native_quality=quality,
                    accepted=False, next='Compare full-clock clearance, continuity and current event views. The earlier fit may retain known defects.')

    def refine_wrist_continuity(hand,event_ids,intervals,max_axis_translation_m,reason,contact_bands=(),
                                support_clearance=()):
        from .native_wrist_continuity import propose
        from .reference_checkpoints import version
        from .reference_preview import prepare
        import tempfile

        if not reason.strip() or editor.pending and editor.pending['edits']:
            raise ToolFeedbackError('Resolve pending edits and explain the current continuity failure and contact checks')
        source = current['adapter']
        revision = version(source)
        plan = (checkpoints.plan or {}).get('interactions',{})
        evidence, observed = [], []
        observed_objects = []
        for event_id in event_ids:
            event, planned = checkpoints.events.get(event_id),plan.get(event_id)
            if not planned or hand not in planned['hands']:
                raise ToolFeedbackError(f'Checkpoint {event_id!r} does not cover the {hand} hand. '
                                        'Use reference_checkpoint_inventory to select the affected native event.')
            if (not event or event['reference_version'] != revision
                    or not set(event['image_handles']) <= checkpoints.witnessed):
                raise ToolFeedbackError(f'Use recheck_reference_event for {event_id!r} at revision {revision[:12]} '
                                        f'or inspect_reference_event for new views, then wait for the actual image receipt. '
                                        f'Registered source times: {planned["times_s"]}.')
            observed.append((planned['times_s'][0],planned['times_s'][-1]))
            observed_objects.append(set(planned['object_ids']))
            evidence.append(event['evidence'])
        windows = ', '.join(f'{event}: [{bounds[0]:.9f}, {bounds[1]:.9f}] s'
                            for event, bounds in zip(event_ids, observed))
        effective_intervals = []
        for start, stop in intervals:
            contained = next(([max(a,start),min(b,stop)] for a,b in observed
                              if a-.0005 <= start < stop <= b+.0005 and max(a,start)<min(b,stop)), None)
            if contained is None:
                raise ToolFeedbackError(f'Wrist window [{start:.9f}, {stop:.9f}] s is outside the witnessed '
                    f'event windows ({windows}). Keep the local edit within a witnessed interval, '
                    'or extend the current source and native comparison to cover the proposed window.')
            # Decimal display rounding never authorizes samples outside the
            # exact observed interval. Shrink to the authoritative timestamps.
            effective_intervals.append(contained)
        for band in contact_bands:
            start, stop = band['interval_s']
            if not any(a <= start < stop <= b and band['object_id'] in objects
                       for (a,b), objects in zip(observed, observed_objects)):
                raise ToolFeedbackError(f'Contact band for {band["object_id"]!r} at [{start:.9f}, {stop:.9f}] s '
                    f'needs a witnessed event containing that object and interval. Current windows: {windows}.')
        for band in support_clearance:
            start, stop = band['interval_s']
            if not any(a <= start < stop <= b for a,b in observed):
                raise ToolFeedbackError(f'Support clearance at [{start:.9f}, {stop:.9f}] s '
                                        f'needs a witnessed interval. Current windows: {windows}.')
        old = prepare(source,checkpoints.output/('preview_'+revision[:16]))
        job = Path(tempfile.mkdtemp(prefix='wrist_continuity_',dir=output))
        try:
            parent,receipt = propose(old,hand,effective_intervals,max_axis_translation_m,
                                     [*evidence,dict(reason=reason)],job/'target',
                                     contact_bands=contact_bands,support_clearance=support_clearance)
        except ValueError as exc:
            raise ToolFeedbackError(str(exc)) from exc
        quality = commit_position_proposal(source,old,parent,receipt,job)
        measured = json.loads(receipt.read_text())
        return dict(revision=current['revision'], current_native_quality=quality, accepted=False,
            effective_intervals_s=effective_intervals,
            exact_contact_band_samples=measured['exact_contact_samples'],
            certified_release_clearance_samples=len(measured.get('certified_separation_samples', [])),
            next='Verify actual object-relative contact and function on each affected current event. '
                 'Peak acceleration and clearance describe numerical checks only.')

    wrist_arguments = obj(dict(hand=dict(enum=['left','right']),
        event_ids=dict(type='array',items=dict(type='string'),minItems=1,maxItems=12,uniqueItems=True),
        intervals=dict(type='array',minItems=1,maxItems=12,items=dict(type='array',items=dict(type='number'),minItems=2,maxItems=2)),
        max_axis_translation_m=dict(type='number',exclusiveMinimum=0,maximum=.05),
        reason=dict(type='string',minLength=1),
        contact_bands=dict(type='array',items=obj(dict(object_id=dict(type='string'),
            hand_geometry=dict(type='string'), object_geometry=dict(type='string'),
            interval_s=dict(type='array',items=dict(type='number'),minItems=2,maxItems=2),
            signed_gap_m=dict(type='array',items=dict(type='number'),minItems=2,maxItems=2)))),
        support_clearance=dict(type='array',items=obj(dict(
            hand_geometry=dict(type='string'),support_geometry=dict(type='string'),
            interval_s=dict(type='array',items=dict(type='number'),minItems=2,maxItems=2),
            minimum_gap_m=dict(type='number'))))))
    wrist_arguments['required'].remove('contact_bands')
    wrist_arguments['required'].remove('support_clearance')
    return [Tool('inspect_native_actor_inventory','Read exact current robot actor geometry names and asset-local collision bounds before defining a contact plan. Bounds are not observed contact patches; no history paging or new images are needed.',actor_inventory,obj({}),dict(type='object')),
        Tool('inspect_native_motion','Compare estimated source wrist and native palm speeds and acceleration on the same source-clock interval. Read the exact times, adjacent states and native wrist channels. Use original RGB to verify pace, pauses and transitions. The legacy acceleration marker is a diagnostic.',motion_evidence,obj(dict(interval_s=dict(type='array',minItems=2,maxItems=2,items=dict(type='number')),hands=dict(type='array',minItems=1,maxItems=2,items=dict(enum=['left','right'])))),dict(type='object')),
        Tool('refine_native_observed_mapping','For a witnessed unheld-motion phase, reconstruct the native wrist mapping from full observed palm motion and explicit current native pose anchors. Human/object/finger arrays, original start, clock, physics and outside interval remain unchanged. No temporal filter is applied to source trajectories. Recheck collisions and all affected current-version events.',remap,obj(dict(event_id=dict(type='string'),hands=dict(type='array',minItems=1,maxItems=2,items=dict(enum=['left','right'])),anchor_times_s=dict(type='array',minItems=2,maxItems=8,items=dict(type='number')),transition_s=dict(type='array',minItems=4,maxItems=4,items=dict(type='number')),reason=dict(type='string'))),dict(type='object')),
        Tool('inspect_native_initial_boundary' ,'Read actual native initial state/control semantics, early palm positions and current full-clock quality. Does not change arrays or run dynamics.',boundary_diagnosis,obj({}),dict(type='object')),
        Tool('repair_native_initial_boundary','After actual current initial images establish a non-contact prefix, synthesize a C2 native embodiment-adaptation boundary using the exact supplied robot position/velocity and an existing positive-time target endpoint. Human/object arrays and t0 are immutable. Explicit bounded position setpoints are separate from actual qpos; original physics/thresholds are unchanged. Then recheck the new full-clock version.',boundary_repair,obj(dict(end_time_s=dict(type='number'),reason=dict(type='string'))),dict(type='object')),
        Tool('preserve_previous_native_hand','If a source edit changed another hand and rebuilding native IK regressed this untouched hand, reuse this hand’s prior native trajectory. Same scene, clock and initial state required. Recheck the combined candidate.',
             preserve_previous_hand,obj(dict(hand=dict(enum=['left','right']),reason=dict(type='string'))),dict(type='object')),
        Tool('refine_native_wrist_continuity','Reduce measured palm acceleration within witnessed windows while keeping fingers, other actors, initial state and clock. Optional contact_bands keep observed hand/object gaps. Use support_clearance to specify hand_geometry, support_geometry, interval_s and minimum_gap_m for a compiled fixed surface. Recheck grip and function on the current version.',
             refine_wrist_continuity,wrist_arguments,dict(type='object')),
        Tool('refine_observed_native_hold',
        'After receiving current-version source/native images, fit named opposing/supporting/stabilizing fingers at an observed anchor and transport that pose through the witnessed window. The object may still be supported by the scene. Use four increasing transition times inside the observed event. Recheck the resulting target, including clearance from the support surface.',
        refine,obj(dict(event_id=dict(type='string'),hand=dict(enum=['left','right']),object_id=dict(type='string'),
            anchor_time_s=dict(type='number'),transition_times_s=dict(type='array',minItems=4,maxItems=4,items=dict(type='number')),
            actors=dict(type='array',minItems=1,maxItems=5,items=dict(enum=['thumb','index','middle','ring','pinky'])),reason=dict(type='string'))),dict(type='object'))]
