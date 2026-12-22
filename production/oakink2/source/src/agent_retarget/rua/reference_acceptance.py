"""One integrated RUA1 standard, separate from physical execution.

Transfer: DexAgent's context-appropriate scene gates, RAX's witnessed current
checkpoints, RAPID's separation of effect/mechanism from optimizer diagnostics.
No GT trajectory loss, force-closure/stress test or new task-specific threshold.
"""
from pathlib import Path
import json
import math
from agent_retarget.common import digest

STANDARD='dex-rua1-peer-integrated-v2'
TRACKING_DIAGNOSTIC='fingertip_tracking_over_3cm_for_more_than_35_percent'
ACCELERATION_DIAGNOSTIC='reference_palm_acceleration_over_60_mps2'


def agent_contract():
    """The same public policy the native publisher computes, not an agent vote."""
    return dict(standard=STANDARD,checks=[
        dict(name='observed_scene_and_initial_state',owner='scene_or_source',
             required='Calibrated full-clock scene and attributed estimates; no gross source-floor penetration or assisted object motion.'),
        dict(name='complete_current_sharpa_kinematics',owner='hand_or_mapping',
             required='Complete native preview on the original clock, native clearance and robot bounds. Compare timing, movement and settling to the original video. Review acceleration spikes as diagnostics in their source phase.'),
        dict(name='observed_interaction_fidelity',owner='reference_grounding',
             required='Account for observed event inventory and both hand roles. Inspect useful original multiview before/during/after images, actual surfaces and current target-hand views. Name acting-hand/object contact_pairs and touch_at_event or hold_through_event.')],
        repair='Use actual failed measurements to correct the earliest responsible estimate; changing motion or geometry requires current-version remeasurement and witnessed review.',
        delivery='Agent ready is a proposal. Kinematic publication and native dynamics intake recompute this exact standard on hash-bound reviewed inputs.',
        not_required=['GT trajectory identity','full dynamic rollout','force closure','all background reconstruction'])


def blocking_kinematic_flags(quality):
    flags=quality.get('flags')
    if not isinstance(flags,list):return ['current_full_source_sharpa_preview_missing']
    return [f for f in flags if f not in (TRACKING_DIAGNOSTIC,ACCELERATION_DIAGNOSTIC)]


def input_admission(spatial):
    """Array/frame validation already occurs before this call.

    Legacy plate/contact heuristics remain diagnostics, not a generic admission
    test for arbitrary containers, supports and robot embodiments.
    """
    return not spatial['reasons']


def interaction_geometry(event,packet):
    """Existing coarse20mm native tolerance; no force/closure certification.

    Explicit acting-hand/object pairs avoid demanding that every hand touch
    every object merely because all were included in an observation window.
    """
    rows=packet.get('measurements',[]);failures=[];measured=[]
    pairs=event.get('contact_pairs',[])
    if event.get('phase')=='contact' and not pairs:
        failures.append('Name the observed acting-hand/object contact pair')
    for pair in pairs:
        gaps=[];in_region=[];selected_surfaces=[]
        geometries=pair.get('hand_geometries',[]);region=pair.get('object_region')
        if not geometries or not region:
            failures.append('Bind the observed contact to actual hand_geometries and an object-local material region; whole-hand minimum is insufficient');continue
        point=region.get('point_object_m',[]);radius=region.get('radius_m')
        if (len(point)!=3 or any(type(x) not in (float,int) or not math.isfinite(x) for x in point)
                or type(radius) not in (float,int) or not math.isfinite(radius) or radius<=0):
            failures.append('Finite measured/reasoned object-local contact region required');continue
        for row in rows:
            witnesses=row.get('nearest_native_geometry',{}).get(pair['hand'],{}).get(pair['object_id'],[])
            witnesses=[w for w in witnesses if w.get('hand_geom') in geometries]
            numbers=[w.get('signed_distance_m') for w in witnesses]
            if not numbers or any(type(x) not in (int,float) or not math.isfinite(x) for x in numbers):
                failures.append('Native surface measurement missing for declared contact pair');gaps=[];break
            gaps.append(min(numbers))
            selected_surfaces.append([w['hand_geom'] for w in witnesses if len(w.get('closest_object_point_object_m',[]))==3
                and math.dist(w['closest_object_point_object_m'],point)<=radius
                and -.02<=w['signed_distance_m']<=.02])
            in_region.append(bool(selected_surfaces[-1]))
        if len(gaps)!=3:
            failures.append('Before/during/after native contact geometry incomplete');continue
        close=[-.02<=x<=.02 and part for x,part in zip(gaps,in_region)]
        expectation=pair.get('expectation')
        if expectation not in ('hold_through_event','touch_at_event'):
            failures.append('Contact expectation must name touch_at_event or hold_through_event');continue
        ok=(all(close) if expectation=='hold_through_event' else any(close)) and min(gaps)>=-.02
        measured.append(dict(pair=pair,signed_surface_gap_m=gaps,declared_part_contact_at_instants=in_region,
            measured_hand_geometries_at_instants=selected_surfaces,passed=ok,
            scope='Actual declared hand geometry nearest-surface witness; approach/withdrawal may be outside the part. A missing nearest-part witness is not a measurement of distance to the entire part.'))
        if not ok:failures.append('Declared contact is unreachable, lost or deeply interpenetrating: '+str(pair))
    # Any measured deep material penetration is invalid, including objects not
    # intended as grasp targets. Empty space in a container is not material.
    for row in rows:
        for objects in row.get('nearest_native_geometry',{}).values():
            for oid,witnesses in objects.items():
                if any(type(w.get('signed_distance_m')) in (int,float) and w['signed_distance_m']<-.02 for w in witnesses):
                    failures.append('Native hand/object material penetration exceeds existing bound: '+oid)
    return dict(passed=not failures,failures=failures,measured=measured,
                tolerance_m=.02,contact_force_or_closure_proven=False)


def evaluate(source,prepared,inspection,checkpoints,findings):
    from .reference_checkpoints import version,validate_judgements,native_geometry_complete
    prepared=Path(prepared)
    checks=[];diagnostics={};evidence={}
    def add(name,passed,owner,why,measured=None):
        checks.append(dict(name=name,passed=bool(passed),responsible=owner,reason=why,measured=measured))
    def read(p):
        p=Path(p);evidence[str(p.resolve())]=digest(p)
        return json.loads(p.read_text())
    read(source.manifest)
    # G1: observed scene and real prepared initial state; no repeat settling.
    provided_scene=getattr(source,'record',{}).get('given_original_initialization')
    from agent_retarget.rgbd.scene_geometry import check_path, check_summary
    geometry=Path(source.observed_scene)
    scene_path=check_path(geometry) if geometry.is_file() else geometry.parent/'DEPTH_CHECK.json'
    scene=read(scene_path) if scene_path.is_file() and not provided_scene else {}
    init_path=prepared/'INITIALIZATION.json'
    initial=read(init_path) if init_path.is_file() else {}
    declared=set(map(str,source.sample()['object_ids']))
    if provided_scene:
        from .original_initialization import verify
        supplied=verify(provided_scene['path']);read(provided_scene['path'])
        scene_ok=(digest(prepared/'model.mjb')==supplied['files']['model.mjb']
            and digest(prepared/'INITIALIZATION.npz')==supplied['files']['INITIALIZATION.npz'])
    else:scene_ok=bool(scene and check_summary(geometry)['geometry_consistent'])
    integrity=(initial.get('object_external_force') is False
               and initial.get('object_gravity_compensation') is False
               and initial.get('source_reference_modified') is False)
    # Reuse the existing gross-penetration bound, not another per-paper test.
    maximum=initial.get('maximum_penetration_m')
    penetration_ok=type(maximum) in (float,int) and 0<=maximum<=.02
    source_ok=bool(inspection.get('complete_source_arrays') and inspection.get('reference_trusted'))
    given_ok=True;given_rows=[]
    if getattr(source,'record',{}).get('given_initial_state') and not provided_scene:
        # A supplied initial scene must survive the ORIGINAL initialization
        # check. Never teleport a tipped object back or pin it to conceal bad
        # support geometry. Reuse the original3cm/30deg physical tolerances.
        drift=initial.get('object_motion',{})
        for oid in declared:
            row=drift.get(oid,{})
            ok=all(type(row.get(phase,{}).get('translation_m')) in (int,float)
                and row[phase]['translation_m']<=.03
                and type(row[phase].get('rotation_deg')) in (int,float)
                and row[phase]['rotation_deg']<=30. for phase in ('settling','verification'))
            given_rows.append(dict(object_id=oid,passed=ok,actual_initialization_drift=row));given_ok=given_ok and ok
    add('observed_scene_and_initial_state',scene_ok and integrity and penetration_ok and source_ok and given_ok,
        'scene_or_source', 'Use current calibrated scene, unchanged source clock/assets, no source-force assistance, and existing native initial-state evidence.',
        dict(scene_sensor_consistent=scene.get('sensor_consistent'),initial_integrity=integrity,
             maximum_initial_penetration_m=maximum,source_admissible=source_ok,given_initial_state_stable=given_ok,
             given_initial_objects=given_rows,scene_authority='given_original_native_scene' if provided_scene else (
                 'calibrated_rgb_tracks' if 'visual_consistent' in scene else 'estimated_observed_scene'),
             given_model_and_start_state_identical=scene_ok if provided_scene else None))
    diagnostics['initial_object_settling']=initial.get('object_motion')
    diagnostics['legacy_reference_heuristics']=inspection.get('legacy_diagnostic_reasons',[])
    # G2/G3: measured current preview and all registered relevant interactions.
    plan=checkpoints.get('interaction_plan') or {}
    interactions=plan.get('interactions',{});events=checkpoints.get('events',{})
    quality=[];native=True;current=True;contact_reports={};full_native=[]
    for key,event in events.items():
        current=current and event.get('reference_version')==version(source)
        packet=read(event['evidence'])
        planned=interactions.get(key,{})
        contact_reports[key]=interaction_geometry(planned,packet)
        native=native and native_geometry_complete(packet.get('measurements',[]),planned.get('object_ids',[]),planned.get('hands',[]))
        q=packet.get('full_source_kinematic_quality',{})
        native_path=packet.get('full_source_native_clearance_path')
        if native_path:
            actual_native=read(native_path)
            if (evidence[str(Path(native_path).resolve())]!=packet.get('full_source_native_clearance_sha256')
                    or {k:v for k,v in actual_native.items() if k!='failed_frame_witnesses'}!=packet.get('full_source_native_clearance')):
                current=False
        else:current=False
        full_native.append(packet.get('full_source_native_clearance',{}))
        quality.append(q)
        if q!=event.get('full_source_kinematic_quality'):current=False
    flags=sorted(set(f for q in quality for f in blocking_kinematic_flags(q)))
    full_clearance_ok=bool(full_native) and all(r.get('complete') is True and r.get('passed') is True
        and len(r.get('full_source_interval_s',[]))==2
        and abs(r['full_source_interval_s'][0])<=1e-8 and abs(r['full_source_interval_s'][1]-source.duration)<=1e-8 for r in full_native)
    add('complete_current_sharpa_kinematics',bool(events) and current and not flags and full_clearance_ok,
        'hand_or_mapping','Current full-clock preview must obey native clearance and robot bounds. Evaluate timing and movement against the witnessed original event.',
        dict(current_version=current,full_source_flags=flags,full_native_clearance=full_native,inspected_events=len(events)))
    roles=plan.get('object_roles',[])
    covered={r['object_id'] for r in roles}
    witnesses=checkpoints.get('witnessed_image_handles',[])
    judged,reason=validate_judgements(events,findings,witnesses,version(source))
    required={'initial','contact','final'}
    phases={e.get('phase') for e in interactions.values()}
    full=(bool(interactions) and set(interactions)==set(events) and covered==declared and required<=phases)
    observed=plan.get('observed_events',[])
    if observed:
        full=full and {e['event_id'] for e in observed}==set().union(*(set(e.get('source_event_ids',[])) for e in interactions.values()))
    geometry_valid=all(r['passed'] for r in contact_reports.values())
    add('observed_interaction_fidelity',full and native and judged and geometry_valid,
        'reference_grounding',reason if not judged else 'All planned relevant initial/contact/final and observed transition windows judged on the current reference; irrelevant objects do not require extra checkpoints.',
        dict(planned_events=len(interactions),inspected_events=len(events),all_declared_objects_accounted=covered==declared,
             native_witnesses_complete=native,judged=judged,contact_geometry=contact_reports))
    diagnostics.update(current_preview_flags=flags,
        human_tip_tracking_is_not_acceptance=True,gt_trajectory_error_required=False,
        fixed_palm_acceleration_marker_is_diagnostic=True,
        force_closure_or_dynamic_stress_required=False)
    return dict(schema='dex-rua1-engineering-acceptance-v1',standard=STANDARD,
        accepted=all(c['passed'] for c in checks),checks=checks,diagnostics=diagnostics,
        reference_motion_sha256=digest(source.motion_path),reference_geometry_sha256=digest(source.geometry_path),
        prepared_model_sha256=digest(prepared/'model.mjb'),input_sha256=evidence,
        physics_steps=0,rua2_physical_success=None,
        failure_action='Repair the responsible stage, then remeasure the changed reference. Never average a failed gate away or convert missing work into a physical-task failure.')
