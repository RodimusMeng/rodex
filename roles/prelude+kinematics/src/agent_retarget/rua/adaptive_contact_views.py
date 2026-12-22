"""Camera candidates and iterative evidence accounting for contact observation.

Ray probes help frame named parts; semantic usefulness remains an explicit
agent assessment after receiving the actual pixels. Neither is task acceptance.
"""
from pathlib import Path
import re
import numpy as np
from PIL import Image, ImageDraw


CONTACT_SCALE_DEFAULTS = {'context': 1.0, 'manipulation': 1.0, 'contact_detail': 1.0}
DEFAULT_VIEW_COUNTS = dict(context=2, manipulation=4, contact_detail=5)


def validate_camera_search(*, distance_scale=1., azimuths=None, elevations=None,
                           focus_world_m=None, distance_m=None):
    """Validate the worker's camera domain before allocating any render or GPU job."""
    for name, choices, maximum in (('azimuths',azimuths,12), ('elevations',elevations,4)):
        if choices is None:
            continue
        angles = np.asarray(choices)
        if (angles.ndim != 1 or not 1 <= angles.size <= maximum
                or angles.dtype.kind not in 'fiu' or not np.isfinite(angles).all()):
            raise ValueError(f'{name} needs 1 to {maximum} finite angles in degrees')
        if name == 'elevations' and (invalid := angles[np.abs(angles) > 80].tolist()):
            raise ValueError(f'Unsupported elevations {invalid} degrees. Use -80 to 80 degrees '
                             'and retain the other valid angles when requesting this group again.')
    for name, value, low, high in (('distance_scale',distance_scale,.5,2),
                                   ('distance_m',distance_m,.03,3)):
        if value is None and name == 'distance_m':
            continue
        value_array = np.asarray(value)
        if (value_array.ndim != 0 or value_array.dtype.kind not in 'fiu'
                or not low <= value_array.item() <= high):
            raise ValueError(f'{name} must be finite and between {low:g} and {high:g}')
    if focus_world_m is not None:
        focus = np.asarray(focus_world_m)
        if focus.shape != (3,) or focus.dtype.kind not in 'fiu' or not np.isfinite(focus).all():
            raise ValueError('focus_world_m must be three finite current world coordinates in metres')


def azimuth_separation(a,b):
    return abs((a-b+180) % 360-180)


def scaled_camera_search(group, overrides):
    search = dict(overrides)
    for name in ('azimuths', 'elevations'):
        alias = name + '_deg'
        if alias in search:
            degrees = search.pop(alias)
            if name in search and not np.array_equal(search[name], degrees):
                raise ValueError(f'{group}: {alias} and {name} specify different angles. Supply one list in degrees.')
            search[name] = degrees
    supported = {'azimuths', 'elevations', 'distance_scale', 'distance_m', 'focus_world_m'}
    unknown = sorted(set(search) - supported)
    if unknown:
        raise ValueError(f'{group}: unknown camera controls {unknown}. Use {", ".join(sorted(supported))}; '
                         'azimuths and elevations are in degrees, distance_m and focus_world_m are in metres.')
    if 'distance_m' not in search:
        search.setdefault('distance_scale', CONTACT_SCALE_DEFAULTS[group])
    validate_camera_search(**search)
    return search


def camera_witness(model, data, look_at, distance, azimuth, elevation, *, scene=None):
    """Use MuJoCo's actual free-camera transform, including its azimuth sign."""
    import mujoco
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = look_at
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = -float(elevation)
    if scene is None:
        scene = mujoco.MjvScene(model, maxgeom=max(1000, model.ngeom * 2))
    mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, cam,
                          mujoco.mjtCatBit.mjCAT_ALL, scene)
    eye = np.mean([c.pos for c in scene.camera], axis=0).astype(float)
    return cam, eye


def choose(model, data, target_geoms, *, up=(0., 0., 1.), count=6,
           distance_scale=1., azimuths=None, elevations=None, focus_world_m=None,
           distance_m=None, source_view=None, framing_group=None, bindings=None, aspect=4/3):
    """Rank actual-camera ray probes; retain failed candidates for replanning.

    count is the number of candidate views to render, NOT a claim that that
    many effective observations have been obtained. Use assess_observation_batch
    only after the agent has received and assessed the actual images.
    """
    import mujoco
    ids = np.asarray(sorted(set(map(int, target_geoms))), int)
    if len(ids) < 2 or np.any(ids < 0) or np.any(ids >= model.ngeom) or not 1 <= count <= 8:
        raise ValueError('Name at least two native part geometries; choose one to eight candidates')
    up = np.asarray(up, float)
    if up.shape != (3,) or not np.isfinite(up).all() or np.linalg.norm(up) == 0:
        raise ValueError('Finite nonzero world up required')
    up = up / np.linalg.norm(up)
    automatic_angles=azimuths is None and elevations is None
    azimuths = list(range(0, 360, 30)) if azimuths is None else list(azimuths)
    elevations = ([28., 42., 58., 75.] if framing_group=='context' else [20., 35., 55., 75.] if framing_group=='manipulation' else [10., 30., 55., 75.]) if elevations is None else list(elevations)
    validate_camera_search(distance_scale=distance_scale, azimuths=azimuths, elevations=elevations,
                           focus_world_m=focus_world_m, distance_m=distance_m)
    if not np.allclose(up, [0, 0, 1]):
        raise ValueError('Native scene must use its explicitly registered z-up world')
    points = data.geom_xpos[ids].copy()
    from .camera_framing import geom_points,hand_scope,camera_angles,perspective_distance
    frame_points,framing,anatomy=(hand_scope(model,data,ids,bindings,framing_group) if framing_group else
          (geom_points(model,data,ids),dict(framing_group=None,framing_geom_ids=ids.tolist()),[]))
    if not len(frame_points):frame_points=points
    if focus_world_m is not None:
        # Explicit focus is a new question. Use its selected local target geometry.
        frame_points=geom_points(model,data,ids)
        if not len(frame_points):frame_points=points
    center = ((frame_points.min(0)+frame_points.max(0))*.5 if focus_world_m is None else np.asarray(focus_world_m,float))
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError('Finite current-native focus required')
    radius = max(.025, float(np.max(np.linalg.norm(points-center, axis=1) + model.geom_rbound[ids])))
    planes = [g for g in range(model.ngeom)
              if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
              and (model.geom_contype[g] or model.geom_conaffinity[g])]
    floor = max((float(data.geom_xpos[g, 2]) for g in planes), default=-np.inf)
    attempts = []
    scene = mujoco.MjvScene(model, maxgeom=max(1000, model.ngeom * 2))
    candidates=[(float(a),float(e),None) for e in elevations for a in azimuths]
    if framing_group=='contact_detail' and automatic_angles:
        preferred=[]
        for label,direction in anatomy:
            if direction is None:continue
            a,e=camera_angles(direction)
            distance,_=perspective_distance(frame_points,center,a,e,float(model.vis.global_.fovy),aspect,.92)
            distance=float(distance_m) if distance_m is not None else distance*distance_scale
            if center[2]+distance*np.sin(np.radians(e))<=floor+.01:
                # Preserve the anatomical azimuth where possible; stay above the actual floor.
                e=max(e,5.)
            # Alternative rays cost no image render. Prefer an unobstructed
            # nearby anatomical direction instead of blindly rendering a blocked orbit.
            preferred.extend((a+da,float(np.clip(e+de,-79.,79.)),label)
                             for da,de in ((0,0),(-30,12),(30,12),(0,22),(-45,24),(45,24)))

        candidates=preferred+candidates
    hand_witnesses=[]
    if framing_group=='contact_detail':
        # Use one collision surface per finger/palm body, not just the two
        # specifically requested material points. A visual hull on that same
        # body still counts as visible at this cheap ray-planning stage.
        by_body={}
        for g in framing['framing_geom_ids']:
            if model.geom_contype[g] or model.geom_conaffinity[g]:
                by_body.setdefault(int(model.geom_bodyid[g]),g)
        hand_witnesses=list(by_body.values())
    for azimuth,elevation,anatomical_view in candidates:
            ideal,_=perspective_distance(frame_points,center,azimuth,elevation,float(model.vis.global_.fovy),aspect,
                                         .94 if framing_group=='contact_detail' else .93 if framing_group=='manipulation' else .86)
            distance = float(distance_m) if distance_m is not None else distance_scale*ideal
            _, eye = camera_witness(model, data, center, distance, azimuth, elevation, scene=scene)
            visible, occluders = [], []
            for g, p in zip(ids, points):
                ray = p - eye
                length = float(np.linalg.norm(ray))
                hit = np.array([-1], np.int32)
                if length > 1e-9:
                    mujoco.mj_ray(model, data, eye, ray / length, None, 1, -1, hit)
                ok = int(hit[0]) == int(g)
                visible.append(ok)
                occluders.append(None if ok else
                                 (model.geom(int(hit[0])).name or str(hit[0])) if hit[0] >= 0 else 'no_hit')
            hand_visibility=[]
            for g in hand_witnesses:
                ray=data.geom_xpos[g]-eye;length=float(np.linalg.norm(ray));hit=np.array([-1],np.int32)
                if length>1e-9:mujoco.mj_ray(model,data,eye,ray/length,None,1,-1,hit)
                hand_visibility.append(hit[0]>=0 and model.geom_bodyid[hit[0]]==model.geom_bodyid[g])
            row = dict(hand_part_ray_fraction=float(np.mean(hand_visibility)) if hand_visibility else None,azimuth_deg=float(azimuth), elevation_above_horizon_deg=float(elevation),
                       look_at_world_m=center.tolist(), distance_m=distance,
                       camera_position_world_m=eye.tolist(),
                       named_geometries=[model.geom(int(g)).name or str(g) for g in ids],
                       visible_named_geometry=visible, occluders=occluders,
                       visible_fraction=float(np.mean(visible)),
                       camera_above_floor=bool(eye[2] > floor + .01),
                       framing_sphere_radius_m=radius, **framing, anatomical_view=anatomical_view,
                       framing_bounds_world_m=[frame_points.min(0).tolist(),frame_points.max(0).tolist()],
                       auto_fit_distance_m=ideal,
                       selection_is_not_contact_acceptance=True,
                       effective_observation='pending_received_image_assessment')
            # A centre ray can miss a visible surface patch, especially when a
            # visual mesh covers its collision primitive. Keep feasible camera
            # proposals and leave contact usefulness to the received-image review.
            row['valid'] = row['camera_above_floor']
            row['centre_ray_has_target_hit'] = bool(any(visible))
            attempts.append(row)
    chosen = []
    remaining = [r for r in attempts if r['valid']]
    if source_view is not None:
        # The registered primary has its own roll, optics and eye. The other
        # views still use ray visibility and include the opposing side.
        eye = np.linalg.inv(source_view['camera_from_world'])[:3, 3]
        direction = center - eye
        azimuth = float(np.degrees(np.arctan2(direction[1],direction[0])))
        elevation = float(np.degrees(np.arctan2(-direction[2],np.linalg.norm(direction[:2]))))
        chosen.append(dict(source_camera_pair={k:v for k,v in source_view.items() if k!='image'},
            azimuth_deg=azimuth, elevation_above_horizon_deg=elevation,
            camera_position_world_m=eye.tolist(), look_at_world_m=center.tolist(),
            visible_named_geometry=[False]*len(ids)))
    if framing_group=='contact_detail' and automatic_angles:
        for label,_ in anatomy:
            if len(chosen)>=count:break
            pool=[r for r in remaining if r.get('anatomical_view')==label and
                  all(_view_direction(r) @ _view_direction(c) <= np.cos(np.radians(15.)) for c in chosen)]
            if not pool:continue
            primary=next(r for r in attempts if r.get('anatomical_view')==label)
            best=max(pool,key=lambda r: .53*(r['hand_part_ray_fraction'] or 0.)+
                     .25*r['visible_fraction']+.22*float(_view_direction(r)@_view_direction(primary)))
            chosen.append(best)
        remaining=[r for r in remaining if r not in chosen and not r.get('anatomical_view')]
    while remaining and len(chosen) < count:
        def score(r):
            diversity = min((abs((r['azimuth_deg']-c['azimuth_deg']+180) % 360-180) / 180
                             + abs(r['elevation_above_horizon_deg']-c['elevation_above_horizon_deg']) / 90
                             for c in chosen), default=1.)
            covered = np.any([c['visible_named_geometry'] for c in chosen], axis=0) if chosen else np.zeros(len(ids), bool)
            unseen = np.asarray(r['visible_named_geometry']) & ~covered
            return r['visible_fraction'] + .25 * diversity + .2 * float(np.mean(unseen))
        # Start with separated azimuths, then allow closer views if the visible
        # geometry leaves no other choice. Actual image usefulness is reviewed.
        separated = [r for r in remaining if all(
            abs((r['azimuth_deg']-c['azimuth_deg']+180) % 360-180) >= 45
            for c in chosen)]
        opposite = [r for r in remaining
                    if azimuth_separation(r['azimuth_deg'],chosen[0]['azimuth_deg']) >= 135] if len(chosen)==1 else []
        diverse = [r for r in remaining if all(
            _view_direction(r) @ _view_direction(c) <= np.cos(np.radians(25.)) for c in chosen)]
        preferred = [r for r in (opposite or separated) if r in diverse]
        best = max(preferred or diverse or opposite or separated or remaining, key=score)
        best['initial_azimuth_separation_preferred'] = bool(separated or not chosen)
        chosen.append(best)
        remaining = [r for r in remaining
                     if abs((r['azimuth_deg']-best['azimuth_deg']+180) % 360-180) >= 30
                     or abs(r['elevation_above_horizon_deg']-best['elevation_above_horizon_deg']) >= 20]
    covered = np.any([v['visible_named_geometry'] for v in chosen], axis=0) if chosen else np.zeros(len(ids), bool)
    return dict(schema='dex-adaptive-native-contact-views-v2', views=chosen, attempts=attempts,
                unseen_named_geometries=[model.geom(int(g)).name or str(g) for g, ok in zip(ids, covered) if not ok],
                any_actor_unseen_requires_targeted_reobservation=bool(not covered.all()),
                actual_named_target_geometries=ids.tolist(),
                source='Current native geometry; ray origins are actual MuJoCo camera positions',
                information_limit='Geom-centre visibility is a framing proxy, not contact-patch visibility or force evidence',
                effective_observations_certified=0,
                on_insufficient='Receive and assess pixels; change native focus/parts/scale/angles or track motion; keep observing and revising')


def _view_direction(record):
    if 'camera_position_world_m' in record and 'look_at_world_m' in record:
        v = np.asarray(record['camera_position_world_m']) - np.asarray(record['look_at_world_m'])
        if np.isfinite(v).all() and np.linalg.norm(v) > 0:
            return v / np.linalg.norm(v)
    angles = [record.get('azimuth_deg', np.nan), record.get('elevation_deg', np.nan)]
    if np.isfinite(angles).all():
        a, e = np.radians(angles)
        return np.array([-np.cos(a)*np.cos(e), -np.sin(a)*np.cos(e), np.sin(e)])
    return None


def assess_observation_batch(records, *, reference_version, objective_id, minimum_effective=6,
                             scale_groups=None, require_opposed_sides=False, distinct_directions=False):
    """Account for host-bound image receipts and agent-declared information gain.

    The host must set received_sha256 from the real successful API image receipt,
    not from student assertions. This validates the ledger structure, not the
    truth of semantic assessments. A missing batch continues the workflow.
    Motion tracks supplement images and remain available throughout the loop.
    """
    if not reference_version or not objective_id or minimum_effective < 2:
        raise ValueError('Use the current reference, the question and at least two effective images.')
    groups = {} if scale_groups is None else dict(scale_groups)
    if groups and (set(groups) != {'context', 'manipulation', 'contact_detail'}
                   or any(type(n) is not int or n < 1 for n in groups.values())):
        raise ValueError('Use context/manipulation/contact_detail with positive intended view counts')
    accepted, rejected, hashes, information = [], [], set(), set()
    directions = {group: [] for group in groups}
    for i, r in enumerate(records):
        h = r.get('image_sha256', '')
        delta = ' '.join(str(r.get('new_information', '')).lower().split())
        reasons = []
        if not re.fullmatch('[0-9a-f]{64}', h) or r.get('received_sha256') != h:
            reasons.append('no_matching_actual_image_receipt')
        if r.get('reference_version') != reference_version or r.get('objective_id') != objective_id:
            reasons.append('stale_or_different_objective')
        if groups and r.get('scale_group') not in groups:
            reasons.append('missing_declared_scale_group')
        if r.get('assessment') != 'effective' or not str(r.get('visible_relation', '')).strip():
            reasons.append('relation_not_visually_resolved_for_declared_question')
        if r.get('source_camera_pair') and not r.get('paired_outcome'):
            reasons.append('assess_existing_source_and_native_panes_for_the_same_material_relation')
        if h in hashes:
            reasons.append('duplicate_pixels')
        if not delta or delta in information:
            reasons.append('no_distinct_information_recorded')
        group = r.get('scale_group')
        direction = _view_direction(r) if distinct_directions else None
        if distinct_directions and group in directions:
            if direction is None:
                reasons.append('missing_camera_direction')
            elif any(np.allclose(direction, prior, rtol=0, atol=1e-5) for prior in directions[group]):
                reasons.append('repeat_camera_direction_in_scale_group')
        if reasons:
            rejected.append(dict(index=i, image_sha256=h, reasons=reasons))
        else:
            accepted.append(dict(index=i, image_sha256=h, new_information=r['new_information'],
                                 visible_relation=r['visible_relation'],
                                 scale_group=r.get('scale_group')))
            hashes.add(h)
            information.add(delta)
            if direction is not None and group in directions:
                directions[group].append(direction)
    group_counts = {g:sum(v['scale_group'] == g for v in accepted) for g in groups}
    group_missing = {g:max(0, n-group_counts[g]) for g,n in groups.items()}
    required_total = max(minimum_effective, sum(groups.values()))
    sides = {}
    if require_opposed_sides:
        for group in groups:
            views = [records[row['index']] for row in accepted if row['scale_group'] == group]
            views.sort(key=lambda view: not bool(view.get('source_camera_pair')))
            angles = [view['azimuth_deg'] for view in views if np.isfinite(view.get('azimuth_deg',np.nan))]
            primary=angles[0] if angles else None
            opposite=(primary+180) % 360 if primary is not None else None
            sides[group]=dict(primary_azimuth_deg=primary, opposite_azimuth_deg=opposite,
                opposite_observed=primary is not None and any(azimuth_separation(a,primary)>=135 for a in angles[1:]))
    default_ready = len(accepted) >= required_total and not any(group_missing.values())
    ready = default_ready and all(row['opposite_observed'] for row in sides.values())
    source_candidates = [i for i, row in enumerate(records) if row.get('scale_group') == 'manipulation'
                         and row.get('source_camera_pair') and row.get('reference_version') == reference_version
                         and row.get('objective_id') == objective_id]
    source_seen = any(row['index'] in source_candidates for row in accepted)
    if source_candidates and not source_seen:
        ready = False
    comparisons = [dict(frame=records[i]['source_camera_pair']['frame'], reading=records[i]['paired_reading'],
                        verdict=records[i]['paired_outcome']) for i in source_candidates
                   if any(v['index'] == i for v in accepted)]
    opposed_missing = [group for group, row in sides.items() if not row['opposite_observed']]
    from .paired_observation import grip_appearance
    if any(row['verdict'] == 'violated' and not grip_appearance(row['reading']) for row in comparisons):
        decision = 'Correct the observed source mismatch or obtain evidence that the two panes are misregistered.'
    elif any(row['verdict'] == 'violated' for row in comparisons):
        decision = 'Retain the grasp-form difference and check the intended object effect in the actual replay.'
    elif any(row['verdict'] == 'undetermined' for row in comparisons):
        decision = 'Identify the unknown material relation and choose a view or measurement that can resolve it.'
    elif not ready:
        decision = 'Use the missing counts and sides to fill gaps. Keep the views that already answer the question.'
    else:
        decision = 'Use the visible relations to decide which source requirement holds and what still needs a repair or an actual measurement.'
    return dict(manipulation_source_camera=dict(offered=bool(source_candidates), effective=source_seen,
                                                comparisons=comparisons),
                schema='dex-contact-observation-batch-v1', reference_version=reference_version,
                objective_id=objective_id, minimum_effective=required_total,
                scale_group_counts=group_counts, missing_by_scale_group=group_missing,
                effective_count=len(accepted), effective=accepted, not_counted=rejected,
                **(dict(view_side_coverage=sides, missing_opposite_views=opposed_missing) if require_opposed_sides else {}),
                batch_ready_for_reasoning=ready, task_accepted=False,
                observation_decision=decision,
                next_action='reason_or_revise_then_reobserve_current_version' if ready else 'adapt_camera_or_track_motion_then_obtain_missing_effective_images',
                semantic_assessments_are_agent_claims=True,
                motion_tracking_allowed=True, stops_iteration=False)


RELATION_REVIEW_CHECKS = (
    'action_effect', 'grasp_region_and_load', 'actor_material_roles',
    'support_transfer_and_release', 'material_motion_coherence',
    'actor_role_changes', 'penetration_and_environment', 'current_version_recheck')


def assess_relation_review(records, *, reference_version, verified_evidence,
                           required_checks=RELATION_REVIEW_CHECKS):
    """Make each applicable review obligation actionable, never self-certify it.

    verified_evidence is a host-built registry of actual successful current-version
    image/measurement receipts, not learner-provided evidence flags. Semantic facts
    and applicability remain reviewable claims. Missing evidence continues the loop.
    """
    by_id = {}
    for record in records:
        key = record.get('check_id')
        if key in by_id:
            raise ValueError('One explicit current assessment per check')
        by_id[key] = record
    rows, followups = [], []
    for key in required_checks:
        r = by_id.get(key, {})
        status = r.get('status', 'unreviewed')
        handles = list(r.get('evidence_handles', []))
        bound = [h for h in handles if h in verified_evidence
                 and verified_evidence[h].get('reference_version') == reference_version]
        has_test = bool(str(r.get('question', '')).strip() and str(r.get('observable_fact', '')).strip())
        scoped_na = status == 'not_applicable' and bool(str(r.get('applicability_reason', '')).strip())
        supported = status == 'established' and has_test and bool(bound)
        complete = scoped_na or supported
        row = dict(check_id=key, status=status, evidence_handles=bound,
                   invalid_or_stale_handles=[h for h in handles if h not in bound],
                   accounted_for=complete)
        rows.append(row)
        if not complete:
            followups.append(dict(check_id=key, status=status, owner=r.get('owner'),
                next_action=r.get('next_test') or 'Specify the unresolved relation; obtain useful views or track its motion; repair its responsible owner and recheck',
                observed_fact=r.get('observable_fact'), evidence_handles=bound))
    return dict(schema='dex-contact-relation-review-v1', reference_version=reference_version,
                checks=rows, followups=followups, review_accounted_for=not followups,
                task_accepted=False, native_acceptance_unchanged=True,
                semantic_assessments_are_agent_claims=True, stops_iteration=False)


def plan_observation_followups(image_history, review_records, *, reference_version,
                               objective_id, verified_evidence, scale_groups=None):
    """Reassess the planned scale slots and request only the missing evidence.

    Host supplies images in actual receipt order, preserving previous records.
    A newer image replaces an earlier image in the same group/slot for the
    current assessment; history itself is never discarded or counted twice.
    Review records can identify a group/slot for a more informative replacement.
    This is a diagnostic plan, not a visibility oracle or acceptance decision.
    """
    names = ('context', 'manipulation', 'contact_detail')
    counts = dict(DEFAULT_VIEW_COUNTS if scale_groups is None else scale_groups)
    if set(counts)!=set(names) or any(type(n) is not int or not 1<=n<=5 for n in counts.values()):raise ValueError('Choose one to five default slots per scale')
    latest = {}
    for row in image_history:
        group, slot = row.get('scale_group'), row.get('slot')
        if group not in names or type(slot) is not int or not 1 <= slot <= 5:
            raise ValueError('Use context/manipulation/contact_detail slot 1..5')
        latest[(group, slot)] = row
    ordered_keys = [(g, slot) for g in names for slot in range(1, 6) if (g, slot) in latest]
    selected = [latest[k] for k in ordered_keys]
    batch = assess_observation_batch(selected, reference_version=reference_version,
        objective_id=objective_id, scale_groups=counts)
    followups = [dict(scale_group=g, slot=slot, reason='image_not_yet_received')
                 for g in names for slot in range(1, counts[g]+1) if (g, slot) not in latest]
    for rejected in batch['not_counted']:
        g, slot = ordered_keys[rejected['index']]
        followups.append(dict(scale_group=g, slot=slot, reason=rejected['reasons']))
    review = assess_relation_review(review_records, reference_version=reference_version,
                                    verified_evidence=verified_evidence)
    for item in review['followups']:
        source = next((r for r in review_records if r.get('check_id') == item['check_id']), {})
        group, slot = source.get('next_scale_group'), source.get('next_slot')
        if group in names and type(slot) is int and 1 <= slot <= 5:
            followups.append(dict(scale_group=group, slot=slot, check_id=item['check_id'],
                                  reason=item['next_action']))
    return dict(schema='dex-iterative-observation-followups-v1', batch=batch,
                relation_review=review, requested_replacements=followups,
                unchanged_slots_retained=True, old_version_approval_reused=False,
                needs_more_observation=bool(followups) or not review['review_accounted_for'],
                motion_tracking_allowed=True, task_accepted=False, stops_iteration=False)


def render(model, data, target_geoms, output, *, label='current proposed contact',
           width=1024, height=768, keep_montage=True, **camera_search):
    import mujoco
    from agent_retarget.common import dump, digest
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if not 960 <= width <= 1920 or not 720 <= height <= 1440:
        raise ValueError('Use a readable individual image size, not a montage thumbnail')
    q = data.qpos.copy()
    plan = choose(model, data, target_geoms, aspect=width/height, **camera_search)
    cols = min(3, max(1, len(plan['views'])))
    rows = max(1, (len(plan['views']) + cols - 1) // cols)
    canvas = Image.new('RGB', (cols * 400, rows * 440), (12, 20, 28)) if keep_montage else None
    draw = ImageDraw.Draw(canvas) if canvas is not None else None
    old_buffer = (int(model.vis.global_.offwidth), int(model.vis.global_.offheight))
    model.vis.global_.offwidth = max(old_buffer[0], width)
    model.vis.global_.offheight = max(old_buffer[1], height)
    try:
      with mujoco.Renderer(model, width=width, height=height) as renderer:
        for i, row in enumerate(plan['views']):
            if 'source_camera_pair' in row:
                from agent_retarget.retarget.source_pose_view import render_source_grid
                source = camera_search['source_view']
                if digest(source['image']) != source['rgb_sha256']:
                    raise ValueError('Source camera pixels changed; request this source frame again.')
                with Image.open(source['image']) as rgb:
                    original = rgb.convert('RGB')
                size = original.size
                original.thumbnail((width,height))
                cam = mujoco.MjvCamera()
                mujoco.mjv_defaultCamera(cam)
                actual = render_source_grid(renderer,data,cam,np.linalg.inv(source['camera_from_world']),
                                           source['intrinsics'],size,original.size)
                w,h = original.size
                pixels = Image.new('RGB',(2*w,h+22),'#111820')
                pixels.paste(original,(0,22))
                pixels.paste(actual,(w,22))
                ink = ImageDraw.Draw(pixels)
                ink.text((4,3),f"Source RGB F{source['frame']}",fill='white')
                ink.text((w+4,3),label+' | source camera',fill='white')
                individual = output / ('candidate_%02d.jpg' % i)
                pixels.save(individual,quality=95)
                row.update(image=str(individual),image_sha256=digest(individual))
                row['source_camera_pair'].update(pane_size_px=[w,h],label_height_px=22)
                if canvas is not None:
                    thumb = pixels.copy()
                    thumb.thumbnail((400,300))
                    canvas.paste(thumb,(i%cols*400,i//cols*440+40))
                continue
            cam, expected_eye = camera_witness(model, data, row['look_at_world_m'], row['distance_m'],
                                                row['azimuth_deg'], row['elevation_above_horizon_deg'])
            renderer.update_scene(data, camera=cam)
            actual_eye = np.mean([c.pos for c in renderer.scene.camera], axis=0)
            if not np.allclose(expected_eye, actual_eye, atol=1e-6):
                raise RuntimeError('Ray-test and actual rendered camera disagree')
            pixels = Image.fromarray(renderer.render().copy())
            individual = output / ('candidate_%02d.jpg' % i)
            pixels.save(individual, quality=95)
            row.update(image=str(individual), image_sha256=digest(individual),
                       rendered_camera_position_world_m=actual_eye.tolist())
            if canvas is not None:
                x, y = i % cols * 400, i // cols * 440
                canvas.paste(pixels.resize((400, 300)), (x, y + 40))
                draw.text((x+4, y+3), f'{label} | az {cam.azimuth:g} el {-cam.elevation:g}', fill='white')
                draw.text((x+4, y+20), 'Assess visible contact and material relations', fill='white')
    finally:
        model.vis.global_.offwidth, model.vis.global_.offheight = old_buffer
    montage = {}
    if canvas is not None:
        image = output / 'views.jpg'
        canvas.save(image, quality=95)
        montage = dict(image=str(image), image_sha256=digest(image))
    assert np.array_equal(q, data.qpos)
    dump(output / 'VIEWS.json', dict(plan, **montage, physics_steps=0,
                                    source_or_model_modified=False))
    return plan


def render_multiscale(model, data, groups, output):
    """Render the default 2/4/5 or explicitly selected number at three purposeful framing scales.

    The agent supplies native part targets, focus and camera search for each
    group. A larger crop of an already occluded surface cannot reveal it.
    Actual semantic assessment and iterative replanning remain necessary.
    """
    from agent_retarget.common import dump
    if len(groups) != 3 or {g['name'] for g in groups} != {'context', 'manipulation', 'contact_detail'}:
        raise ValueError('Plan context, manipulation and contact_detail groups explicitly')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for g in groups:
        search = dict(scaled_camera_search(g['name'], g.get('camera_search', {})),framing_group=g['name'])
        search['count'] = g.get('count', DEFAULT_VIEW_COUNTS[g['name']])
        plan = render(model, data, g['target_geoms'], output/g['name'],
                      label=g['name']+' | CANDIDATE', **search)
        for v in plan['views']:
            v['scale_group'] = g['name']
        results.append(dict(name=g['name'], views=plan['views'], attempts=plan['attempts']))
    result = dict(schema='dex-multiscale-contact-observation-v1', groups=results,
                  candidate_images=sum(len(g['views']) for g in results),
                  required_effective_by_group={g['name']:g.get('count',DEFAULT_VIEW_COUNTS[g['name']]) for g in groups},
                  effective_observations_certified=0, task_accepted=False,
                  source_or_model_modified=False, physics_steps=0,
                  next_action='Receive individual full-resolution images; assess relation and information gain; replace unhelpful views, then reason/revise/reobserve')
    dump(output/'OBSERVATION.json', result)
    return result


def render_batch(packet):
    """One model, immutable saved poses and renderer for independently chosen camera groups."""
    import json,mujoco
    from agent_retarget.common import dump,verified_digest
    p=Path(packet);request=json.loads(p.read_bytes());root=Path(request['prepared'])
    model=mujoco.MjModel.from_binary_path(str(root/'model.mjb'))
    pose_path=Path(request.get('actual_poses') or root/'reference.npz')
    if request.get('actual_poses') and verified_digest(pose_path)!=request['actual_poses_sha256']:
        raise ValueError('Real-control pose archive changed before batch rendering.')
    with np.load(pose_path,allow_pickle=False) as z:
        clock=z[request.get('clock','time_s')];qpos=z['qpos']
    binding_path=root/'BINDINGS.json';bindings=json.loads(binding_path.read_bytes()) if binding_path.is_file() else None
    results=[]
    for item in request['items']:
        output=Path(item['output'])
        try:
            data=mujoco.MjData(model)
            index=int(np.argmin(abs(clock-float(item['time_s']))));data.qpos[:]=qpos[index]
            mujoco.mj_fwdPosition(model,data)
            search=dict(item['search'])
            if search.get('framing_group') and bindings is not None:search['bindings']=bindings
            ids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,n) for n in item['geometries']]
            if any(i<0 for i in ids):raise ValueError('Requested native geometry does not exist')
            render(model,data,ids,output,label=request['label'],keep_montage=False,**search)
            results.append(dict(group=item['group'],status='rendered',output=str(output)))
        except (OSError,ValueError,RuntimeError,TypeError,KeyError) as exc:
            # Other selected camera groups remain usable; the caller may
            # retry only the failed group or choose another angle.
            dump(output.parent/'GROUP_FAILURE.json',dict(error_type=type(exc).__name__,diagnostic=str(exc)))
            results.append(dict(group=item['group'],status='unavailable',error_type=type(exc).__name__))
    dump(p.parent/'BATCH_RESULT.json',dict(groups=results,physics_steps=0,model_or_source_modified=False))


if __name__ == '__main__':
    import argparse, json, mujoco
    p = argparse.ArgumentParser()
    p.add_argument('--batch')
    for k in ('preview', 'time', 'geometries', 'output', 'search'):
        p.add_argument('--'+k)
    p.add_argument('--individual-only', action='store_true')
    p.add_argument('--actual-poses')
    p.add_argument('--actual-poses-sha256')
    p.add_argument('--actual-poses-clock', choices=('time_s','reference_source_time_s'), default='time_s')
    p.add_argument('--actual-poses-label', default='Actual short-window control')
    a = p.parse_args()
    if a.batch:
        render_batch(a.batch)
        raise SystemExit(0)
    if not all(getattr(a,k) is not None for k in ('preview','time','geometries','output','search')):
        p.error('Choose --batch or the original individual camera arguments.')
    root = Path(a.preview)
    model = mujoco.MjModel.from_binary_path(str(root/'model.mjb'))
    data = mujoco.MjData(model)
    pose_path = Path(a.actual_poses) if a.actual_poses else root/'reference.npz'
    if a.actual_poses:
        from agent_retarget.common import verified_digest
        if verified_digest(pose_path) != a.actual_poses_sha256:
            raise ValueError('Real-control pose archive changed before rendering.')
    with np.load(pose_path, allow_pickle=False) as z:
        index = int(np.argmin(abs(z[a.actual_poses_clock]-float(a.time))))
        data.qpos[:] = z['qpos'][index]
    mujoco.mj_fwdPosition(model, data)
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in json.loads(a.geometries)]
    if any(i < 0 for i in ids):
        raise ValueError('Requested native geometry does not exist')
    label = a.actual_poses_label if a.actual_poses else 'Current FK preview'
    search=json.loads(a.search)
    if search.get('framing_group') and (root/'BINDINGS.json').is_file():
        search['bindings']=json.loads((root/'BINDINGS.json').read_bytes())
    render(model, data, ids, a.output, label=label, keep_montage=not a.individual_only, **search)
