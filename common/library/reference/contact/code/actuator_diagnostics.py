"""Explain compiled actuator effort headroom without choosing grasp or controls.

All effort quantities retain the actuator's native force units. Joint torque
requires the actual transmission; do not label these universally as Nm.
"""
import math


def inspect(plan):
    rows = []
    for a in plan.get('actuators', []):
        row = {k: a[k] for k in ('name', 'joint') if k in a}
        bounds = a.get('force_bounds')
        if bounds is None:
            row['status'] = 'capacity_not_reported'
            rows.append(row)
            continue
        lo, hi = map(float, bounds)
        if not all(map(math.isfinite, (lo, hi))) or lo > hi:
            raise ValueError('Ordered finite compiled effort bounds required')
        row.update(status='compiled_capacity', effort_bounds=[lo, hi],
                   positive_effort_available=max(0., hi),
                   negative_effort_available=max(0., -lo),
                   zero_effort_reachable=lo <= 0 <= hi)
        current = a.get('current_servo_force')
        if current is not None:
            current = float(current)
            if not math.isfinite(current):
                raise ValueError('Finite current servo effort required')
            row.update(current_servo_effort=current,
                       increase_margin=hi-current, decrease_margin=current-lo,
                       current_effort_in_bounds=lo <= current <= hi,
                       current_control=a.get('current_control'),
                       current_effort_authority='Evaluated servo law at supplied state/control; not measured object contact force')
        witness = a.get('proposed_force')
        if plan.get('calculation', {}).get('discretized_model_feasible') and witness is not None:
            witness = float(witness)
            if not math.isfinite(witness):
                raise ValueError('Finite static witness required')
            row.update(static_witness_effort=witness,
                       witness_lower_margin=witness-lo,
                       witness_upper_margin=hi-witness,
                       witness_effort_in_bounds=lo <= witness <= hi,
                       change_from_current=None if current is None else witness-current,
                       static_witness_control=a.get('required_control_for_static_witness'))
        rows.append(row)
    return dict(actuators=rows, automatically_applied=False,
                capacity_authority='Compiled control range, servo law and actuator force limits at this exact state',
                interpretation=[
                    'Use the contact Jacobian and transmission to select the relevant effort direction; positive is not automatically closing.',
                    'A contact pose at a limit may have little usable effort in the needed direction. Coordinate permitted adjacent articulation or palm/region changes while retaining source intent; recompute mesh contacts and the whole approach.',
                    'This diagnostic remains available when the shared force allocation is infeasible; small headroom alone does not prove the cause of infeasibility.',
                    'A feasible static witness is neither issued control nor proof of tracking. Verify actual controls, acquisition, support transfer and replay before accepting.'
                ])
