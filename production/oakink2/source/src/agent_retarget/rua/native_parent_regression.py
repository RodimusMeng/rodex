"""Protect the retained parent by comparing the same tracked surfaces across the episode."""
import numpy as np

from .object_first_policy import ACTION_FIELDS

_BODY_PATH_FIELDS = frozenset((
    'peak_object_position_error_m', 'terminal_object_position_error_m',
    'peak_object_orientation_error_rad', 'terminal_object_orientation_error_rad',
    'object_origin_height_change_m',
))

from agent_retarget.retarget.object_surface_metrics import window_scores


def compare(previous, candidate, phases):
    if previous is None:
        return dict(checked=False, regressions=[], reason='no independently measured parent')
    if candidate is None:
        return dict(checked=False, regressions=[dict(reason='candidate has no comparable object surface replay')])
    if not np.array_equal(previous['source_time_s'], candidate['source_time_s']):
        return dict(checked=False, regressions=[dict(reason='candidate and parent use different source clocks')])
    clock = previous['source_time_s']
    windows = [*sorted(phases.items(), key=lambda item: item[1][0]), ('full_episode', (clock[0], clock[-1]))]
    regressions = []
    total = 0
    for object_id, old in sorted(previous['tracked'].items()):
        row = candidate['tracked'].get(object_id)
        identities = ('mesh_sha256', 'target_sha256', 'distance_scale_m')
        if row is None or any(row[name] != old[name] for name in identities):
            regressions.append(dict(object_id=object_id, reason='same-mesh same-target metric comparison unavailable'))
            continue
        scale_mm = 1000 * old['distance_scale_m']
        for phase, interval in windows:
            before = window_scores(previous, object_id, interval)
            after = window_scores(candidate, object_id, interval)
            if before is None or after is None:
                continue
            for statistic in ('mean', 'terminal', 'worst_cd'):
                total += 1
                a, b = before[statistic], after[statistic]
                cd_increase = b['cd_mm'] - a['cd_mm']
                f_loss = max((a[m] - b[m] for m in ('f_5', 'f_10') if m in a), default=0)
                # The existing F-10 distance defines the geometric scale.
                # If scores are already saturated, substantial geometric divergence still matters.
                if cd_increase > max(.1 * scale_mm, .25 * a['cd_mm']) and (
                        f_loss >= 10. or cd_increase > .5 * scale_mm):
                    regressions.append(dict(phase_id=phase, object_id=object_id, statistic=statistic,
                                            interval_s=list(interval), previous=a, candidate=b))
    return dict(checked=True, comparisons=total, regressions=regressions)


def compare_failed_object_goal(prior, candidate, phases):
    """Compare physical goals on the failed source node and its successor using the original bounds."""
    if not prior or not all(row.get('completed_replay') and row.get('physical_valid') for row in (prior,candidate)):
        return None
    failed = (prior.get('earliest_failure') or {}).get('phase_id')
    chronology = sorted(phases, key=lambda phase: phases[phase][0])
    if failed not in chronology:
        return None
    index = chronology.index(failed)
    affected = chronology[index:index+2]
    return _compare_object_bounds(prior, candidate, affected)


def compare_verified_object_goals(prior, candidate, phases):
    """Protect the original witnessed bounds across every node that already passed."""
    if not prior:
        return None
    return _compare_object_bounds(prior, candidate, sorted(phases, key=lambda phase: phases[phase][0]),
                                  prior_only=True)


def _compare_object_bounds(prior, candidate, affected, *, prior_only=False):
    # These describe motion of the operated object or the recipient; hand posture
    # and surface reconstruction scores retain their own diagnostics.
    fields = {'peak_object_position_error_m', 'object_origin_height_change_m',
              'functional_joint_signed_travel', 'functional_joint_excursion',
              'peak_actual_in_hand_displacement_m','peak_incidental_object_translation_m',
              'peak_incidental_object_rotation_rad','terminal_object_position_error_m','terminal_object_orientation_error_rad',
              'peak_object_orientation_error_rad','longest_acting_load_gap_s','min_acting_hand_upward_N',
              'mean_acting_hand_upward_N','mean_planned_hands_upward_N','samples_without_acting_contact',
              'object_reference_contact_normal_impulse_Ns','object_reference_contact_peak_force_N'}
    if prior_only:
        fields |= ACTION_FIELDS
    comparisons = []
    def violation(value, low, high):
        return max(0., low - value if low is not None else 0., value - high if high is not None else 0.)
    for phase in affected:
        scope = prior.get('phase_measurement_scope', {}).get(phase)
        candidate_scope = candidate.get('phase_measurement_scope', {}).get(phase)
        if not scope or not candidate_scope:
            continue
        original = prior.get('measurements', {}).get(phase, {})
        updated = candidate.get('measurements', {}).get(phase, {})
        seen = set()
        checks = prior['phase_results'].get(phase, [])
        if not prior_only:
            checks = [*checks, *candidate['phase_results'].get(phase, [])]
        for row in checks:
            if prior_only and row.get('finding') != 'supported':
                continue
            field,low,high = row.get('field'),row.get('min'),row.get('max')
            if prior_only and field in _BODY_PATH_FIELDS:
                # Whole-body position and orientation are measured on the same original object clock
                # even when the redesigned grasp uses another hand or contact relation.
                if scope['object_id'] != candidate_scope['object_id']:
                    continue
            elif scope != candidate_scope:
                continue
            if field not in fields or (low is None and high is None) or (field,low,high) in seen:
                continue
            seen.add((field,low,high))
            a,b = original.get(field),updated.get(field)
            if not all(type(x) in (float,int) and np.isfinite(x) for x in (a,b)):
                continue
            va,vb = violation(a,low,high),violation(b,low,high)
            change = 'unchanged'
            if not np.isclose(va,vb,rtol=1e-7,atol=1e-10):
                change = 'improved' if vb < va else 'worse'
            comparisons.append(dict(phase_id=phase,object_id=scope['object_id'],field=field,min=low,max=high,
                                    previous=a,candidate=b,previous_violation=va,candidate_violation=vb,change=change))
    if not comparisons:
        return None
    return dict(phases=affected, comparisons=comparisons,
                retain_previous=(any(r['change']=='worse' for r in comparisons)
                                 and not any(r['change']=='improved' for r in comparisons)))
