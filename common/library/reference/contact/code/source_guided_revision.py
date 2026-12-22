"""Quantitative source/coarse-guided approach, role coordination and function review.

All arrays must be in the caller's explicit common frame/clock. None are GT
targets. Thresholds, actors, features and event intervals are current-task inputs.
These functions propose/measure; the existing native host executes and accepts.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def _clock(t):
    t = np.asarray(t, float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('Use a finite strictly increasing complete clock')
    return t


def _unit(x):
    x = np.asarray(x, float)
    n = np.linalg.norm(x)
    if not np.isfinite(x).all() or n < 1e-12:
        raise ValueError('A directed material feature cannot have a zero axis')
    return x / n


def audit_approach(time_s, coarse_palm_position_object, coarse_palm_rotation_object,
                   native_palm_position_object, native_palm_rotation_object,
                   interval_s):
    """Compare the mapped source/coarse guide with the proposed embodiment path.

    Supply the inspected human-to-native palm offset, never compare raw human
    wrist origins directly with robot palm frames. Explicit source uncertainty
    determines whether a discrepancy warrants correction or another observation.
    """
    t = _clock(time_s)
    arrays = [np.asarray(x, float) for x in (coarse_palm_position_object,
              coarse_palm_rotation_object, native_palm_position_object,
              native_palm_rotation_object)]
    p, R, q, Q = arrays
    if p.shape != (len(t), 3) or q.shape != p.shape or R.shape != (len(t), 3, 3) or Q.shape != R.shape:
        raise ValueError('Use aligned full position/rotation arrays in the same object frame')
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('Finite source/coarse and current native geometry required')
    a, b = map(float, interval_s)
    ii = np.flatnonzero((t >= a) & (t <= b))
    if len(ii) < 2:
        raise ValueError('Approach interval needs at least two actual samples')
    dt = np.diff(t[ii]); pv = np.diff(p[ii], axis=0) / dt[:, None]; qv = np.diff(q[ii], axis=0) / dt[:, None]
    angles = (Rotation.from_matrix(Q[ii]) * Rotation.from_matrix(R[ii]).inv()).magnitude()
    out = dict(start_translation_difference_m=(q[ii[0]] - p[ii[0]]).tolist(),
        start_orientation_difference_rad=float(angles[0]),
        palm_orientation_difference_max_rad=float(angles.max()),
        position_difference_max_m=float(np.linalg.norm(q[ii] - p[ii], axis=1).max()),
        coarse_path_length_m=float(np.linalg.norm(np.diff(p[ii], axis=0), axis=1).sum()),
        native_path_length_m=float(np.linalg.norm(np.diff(q[ii], axis=0), axis=1).sum()),
        coarse_peak_speed_m_s=float(np.linalg.norm(pv, axis=1).max()),
        native_peak_speed_m_s=float(np.linalg.norm(qv, axis=1).max()),
        source_intent_not_automatically_decided=True, accepted=False)
    # Keep the discrepancy localized. Matching the first/final pose cannot
    # establish a human-like entry path or closure tempo in between.
    coarse_speed = np.linalg.norm(pv, axis=1)
    native_speed = np.linalg.norm(qv, axis=1)
    midpoint_time = (t[ii][1:] + t[ii][:-1]) / 2
    position_error = np.linalg.norm(q[ii] - p[ii], axis=1)
    out.update(
        compared_source_interval_s=[float(t[ii[0]]), float(t[ii[-1]])],
        maximum_position_difference_time_s=float(t[ii[int(position_error.argmax())]]),
        maximum_orientation_difference_time_s=float(t[ii[int(angles.argmax())]]),
        coarse_peak_speed_time_s=float(midpoint_time[int(coarse_speed.argmax())]),
        native_peak_speed_time_s=float(midpoint_time[int(native_speed.argmax())]),
        speed_samples=dict(time_s=midpoint_time.tolist(),
                          coarse_m_s=coarse_speed.tolist(), native_m_s=native_speed.tolist()),
        decision_scope='Locate start/path/orientation/tempo discrepancies. Source uncertainty, embodiment mapping, preshape and contact readiness decide whether to revise; no universal speed or forced source equality.')
    x, y = p[ii[-1]] - p[ii[0]], q[ii[-1]] - q[ii[0]]
    out['net_approach_direction_difference_rad'] = None if min(np.linalg.norm(x), np.linalg.norm(y)) < 1e-9 else float(np.arccos(np.clip(_unit(x) @ _unit(y), -1., 1.)))
    return out


def follow_successful_phase(time_s, qpos, master_columns, follower_columns,
                            open_index, master_closed_indices, follower_closed_index,
                            change_interval_s, return_interval_s, *, reserved_columns=(),
                            feasible=None):
    """Keep successful masters; coordinate followers with their OWN amplitudes.

    Columns are homologous anatomical DOFs resolved from the native chain,
    never guessed numeric mesh suffixes. Each row of master_columns is one
    successful actor; follower_columns selects corresponding DOFs for ONE actor.
    Functional actors (e.g. an operating digit) are explicitly reserved.

    A current-model feasible(sample_index, proposed_qpos) callback MUST protect
    imminent contact, existing loaded patches and whole-segment interference.
    The maximal connected feasible fraction is sought from the baseline; this
    does not assume feasible scales form a globally convex set.
    """
    t = _clock(time_s); q = np.asarray(qpos, float)
    masters = np.asarray(master_columns, int); followers = np.asarray(follower_columns, int)
    closed = np.asarray(master_closed_indices, int)
    if q.ndim != 2 or len(q) != len(t) or masters.ndim != 2 or masters.shape[1] != len(followers):
        raise ValueError('Aligned native path and homologous master/follower DOFs required')
    if len(closed) != len(masters) or set(followers) & set(masters.ravel()) or set(followers) & set(reserved_columns):
        raise ValueError('Preserve masters and functional/reserved actors')
    if len(set(followers)) != len(followers) or min([open_index, follower_closed_index, *closed]) < 0 or max([open_index, follower_closed_index, *closed]) >= len(t):
        raise ValueError('Use unique follower DOFs and current phase-specific anchors')
    if feasible is None:
        raise ValueError('Supply whole-hand current-material feasibility; unguarded phase copying is not an executable proposal')
    a, b = map(float, change_interval_s); c, d = map(float, return_interval_s)
    if not t[0] <= a < b <= c < d <= t[-1]:
        raise ValueError('A bounded entry/change/return interval must preserve the successful suffix')
    S = lambda x: np.clip(x, 0., 1.) ** 3 * (10 - 15 * np.clip(x, 0., 1.) + 6 * np.clip(x, 0., 1.) ** 2)
    phases = []
    for cols, end in zip(masters, closed):
        amp = q[end, cols] - q[open_index, cols]
        if np.any(abs(amp) < 1e-6):
            raise ValueError('A stationary master joint cannot define flexion progress; choose another measured master/DOF')
        progress = np.clip((q[:, cols] - q[open_index, cols]) / amp, 0., 1.)
        progress[t <= t[open_index]] = 0.; progress[t >= t[end]] = 1.
        phases.append(np.maximum.accumulate(progress, axis=0))
    progress = np.mean(phases, axis=0)
    own_open, own_closed = q[open_index, followers], q[follower_closed_index, followers]
    goal = own_open + progress * (own_closed - own_open)
    envelope = S((t - a) / (b - a)) * (1 - S((t - c) / (d - c)))
    delta = (goal - q[:, followers]) * envelope[:, None]
    result = q.copy(); scales = np.zeros(len(t))
    for k in range(len(t)):
        if envelope[k] == 0:
            continue
        if not feasible(k, q[k].copy()):
            raise ValueError('Baseline itself fails current geometry; return to its responsible owner, not silently zero the correction')
        lower, upper = 0., 1.
        for scale in np.linspace(0., 1., 21)[1:]:
            candidate = q[k].copy(); candidate[followers] += delta[k] * scale
            if not feasible(k, candidate):
                upper = float(scale); break
            lower = float(scale)
        for _ in range(7):
            if lower == 1.: break
            mid = (lower + upper) / 2; candidate = q[k].copy(); candidate[followers] += delta[k] * mid
            if feasible(k, candidate): lower = mid
            else: upper = mid
        scales[k] = lower; result[k, followers] += delta[k] * lower
    result[0] = q[0]
    return dict(qpos=result, master_progress=progress, feasible_fraction=scales,
                unchanged_columns=sorted(set(range(q.shape[1])) - set(followers)),
                status='kinematic_proposal_requires_full_path_and_native_replay', accepted=False)


def native_material_guard(model, baseline_qpos, hand_geometry_ids, object_body_ids,
                          overlap_limits_m, near_distance_m, maximum_gap_increase_m,
                          loaded_material_patches=None):
    """Ready-to-use native guard for the follower proposer, not a controller.

    All tolerances are declared task-local review bands, not global defaults.
    Protect ALL segments/palm, near future contact and known loaded material
    points. The original baseline overlap is retained for comparison. A new
    gross collision is not excused by a good selected-pad distance.
    """
    import mujoco as mj
    q = np.asarray(baseline_qpos, float); base, proposed = mj.MjData(model), mj.MjData(model)
    hand = set(map(int, hand_geometry_ids)); bodies = set(map(int, object_body_ids))
    if set(overlap_limits_m) != {'object', 'environment', 'self'} or any(not np.isfinite(v) or v < 0 for v in overlap_limits_m.values()):
        raise ValueError('Explicit per-category finite nonnegative contact review bands required')
    if not np.isfinite([near_distance_m, maximum_gap_increase_m]).all() or min(near_distance_m, maximum_gap_increase_m) < 0:
        raise ValueError('Explicit finite imminent-contact preservation distances required')
    object_geoms = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in bodies and (model.geom_contype[i] or model.geom_conaffinity[i])]
    if not hand or not object_geoms: raise ValueError('Current native hand and object-subtree collision identities required')
    cache = {}
    def prepare(k):
        if k in cache: return cache[k]
        base.qpos[:] = q[k]; mj.mj_fwdPosition(model, base)
        overlaps = {tuple(sorted(map(int, c.geom))): max(0., -float(c.dist)) for c in base.contact}
        gaps = {g: min(mj.mj_geomDistance(model, base, g, other, 1., None) for other in object_geoms) for g in hand}
        patches = []
        for p in (loaded_material_patches or {}).get(k, []):
            g = int(p['geometry_id']); local = np.asarray(p['point_geometry_m'], float)
            patches.append((g, local, base.geom_xpos[g] + base.geom_xmat[g].reshape(3, 3) @ local, p))
        cache[k] = overlaps, gaps, patches
        return cache[k]
    def feasible(k, candidate):
        overlaps, gaps, patches = prepare(k)
        proposed.qpos[:] = candidate; mj.mj_fwdPosition(model, proposed)
        for c in proposed.contact:
            a, b = map(int, c.geom)
            if a not in hand and b not in hand: continue
            category = ('self' if a in hand and b in hand else 'object'
                        if int(model.geom_bodyid[a]) in bodies or int(model.geom_bodyid[b]) in bodies else 'environment')
            if -float(c.dist) > max(overlap_limits_m[category], overlaps.get(tuple(sorted((a, b))), 0.)) + 1e-8:
                return False
        for g, gap in gaps.items():
            if gap <= near_distance_m:
                now = min(mj.mj_geomDistance(model, proposed, g, other, 1., None) for other in object_geoms)
                if now > gap + maximum_gap_increase_m: return False
        for g, local, previous, p in patches:
            moved = proposed.geom_xpos[g] + proposed.geom_xmat[g].reshape(3, 3) @ local - previous
            normal = _unit(p['normal_world']); n = float(moved @ normal)
            if not p['normal_displacement_range_m'][0] <= n <= p['normal_displacement_range_m'][1]: return False
            if np.linalg.norm(moved - n * normal) > p['maximum_tangent_displacement_m']: return False
        return True
    return feasible


def measure_directed_function(time_s, object_rotations_world, part_rotations_world,
                              feature_axis_part, reference_direction_world,
                              interval_s):
    """Measure working-feature direction and part motion RELATIVE to its body.

    This distinguishes an articulated function from the entire object rotating.
    Part motion can legitimately be absent; asset/capability completion then
    belongs to its owner. Required effect/amplitude comes from the task sheet.
    """
    t = _clock(time_s); O = np.asarray(object_rotations_world, float); P = np.asarray(part_rotations_world, float)
    if O.shape != (len(t), 3, 3) or P.shape != O.shape:
        raise ValueError('Current actual object and part rotation samples required')
    ii = np.flatnonzero((t >= interval_s[0]) & (t <= interval_s[1]))
    if len(ii) < 2: raise ValueError('Functional event needs multiple actual samples')
    direction = np.einsum('nij,j->ni', P[ii], _unit(feature_axis_part))
    deviation = np.arccos(np.clip(direction @ _unit(reference_direction_world), -1., 1.))
    relative = np.einsum('nji,njk->nik', O[ii], P[ii]); rr = Rotation.from_matrix(relative)
    motion = (rr * rr[0].inv()).magnitude()
    return dict(part_relative_rotation_max_rad=float(motion.max()),
                part_relative_rotation_final_rad=float(motion[-1]),
                feature_direction_deviation_max_rad=float(deviation.max()),
                feature_direction_world=direction.tolist(), accepted=False,
                effect_requires_task_specific_evidence=True)


def evaluate_event_measurements(time_s, measurements, checks):
    """Evaluate caller-declared, source/asset-grounded numerical obligations.

    Examples of fields: native internal joint travel, working-feature angular
    deviation, material slip, environmental/hand bearing, actual actor arrival.
    Limits are attributed current-task inputs; no global success threshold is
    learned from a case. This is one component of the full semantic review.
    """
    t = _clock(time_s); rows = []
    for c in checks:
        if not c.get('basis') or not c.get('id'):
            raise ValueError('Each numerical condition needs an obligation id and source/asset basis')
        ii = np.flatnonzero((t >= c['interval_s'][0]) & (t <= c['interval_s'][1]))
        if not len(ii): raise ValueError('Declared event is outside the actual clock')
        if c['field'] not in measurements:
            rows.append(dict(id=c['id'], finding='uncertain', reason='missing actual quantity')); continue
        all_values = np.asarray(measurements[c['field']], float)
        if all_values.shape != t.shape or not np.isfinite(all_values[ii]).all():
            raise ValueError('Use finite aligned actual scalar measurements for ' + c['field'])
        values = all_values[ii]
        if c['mode'] == 'range_throughout':
            lo, hi = map(float, c['range'])
            if lo > hi: raise ValueError('Ordered range required')
            supported = bool(np.all((values >= lo) & (values <= hi)))
        elif c['mode'] == 'excursion_at_least':
            supported = bool(np.max(np.abs(values - values[0])) >= float(c['minimum_excursion']))
        elif c['mode'] == 'terminal_range':
            lo, hi = map(float, c['range']); supported = bool(lo <= values[-1] <= hi)
        else: raise ValueError('Choose an explicit observed numerical outcome mode')
        rows.append(dict(id=c['id'], finding='supported' if supported else 'contradicted',
                         minimum=float(values.min()), maximum=float(values.max()),
                         final=float(values[-1]), basis=c['basis']))
    return dict(findings=rows, accepted=False, scope='numerical event evidence; original-video intent and native acceptance remain separate')
