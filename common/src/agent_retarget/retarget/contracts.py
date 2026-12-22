"""Small validation boundary for the implemented physics budget."""
import math

def validate_protocol(protocol):
    if protocol.get('search_policy','full_source_cap') not in ('full_source_cap','retain_per_plan'):raise ValueError('Unknown search policy')
    for key in ('integration_dt_s','control_hold_s','horizon_s','commit_window_s','knot_dt_s'):
        value=protocol[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
            raise ValueError('Positive finite time required: '+key)
    hold=protocol['control_hold_s'];dt=protocol['integration_dt_s']
    for key,unit in [('control_hold_s',dt),('horizon_s',hold),('commit_window_s',hold),('knot_dt_s',hold)]:
        ratio=protocol[key]/unit
        if abs(ratio-round(ratio))>1e-8:raise ValueError('Incompatible clocks: '+key)
    if protocol['commit_window_s']>protocol['horizon_s']:raise ValueError('Commit exceeds planning horizon')
    if protocol['knot_dt_s']>protocol['horizon_s']:raise ValueError('Knot exceeds planning horizon')
    for key in ('num_samples','iterations','surface_points','surface_worst_topk'):
        if type(protocol[key]) is not int or protocol[key]<1:raise ValueError('Positive integer required: '+key)
    # Upstream mean step normalizes a top-10% subset with unbiased std.
    if protocol['num_samples']<20:raise ValueError('At least 20 samples required by upstream top-k normalization')
    if protocol['selection'] not in ('mean','best'):raise ValueError('Unknown optimizer selection')
    if set(protocol['weights'])!={'pos_rew_scale','rot_rew_scale','base_pos_rew_scale','base_rot_rew_scale','joint_rew_scale','vel_rew_scale'}:
        raise ValueError('Unknown or missing implemented base objective')
    for key,value in protocol['weights'].items():
        if not math.isfinite(value) or value<0:raise ValueError('Invalid objective weight: '+key)
    if type(protocol['seed']) is not int or protocol['seed']<0:raise ValueError('Nonnegative integer seed required')
    for group in ('physical_thresholds','functional_thresholds'):
        for key,value in protocol[group].items():
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:raise ValueError('Positive finite evaluation threshold required: '+key)
    return protocol
