"""Causal, role-specific summaries from actual saved execution, not uniform frames."""
import numpy as np


def interaction_events(metrics, observations, physics_clock, source_clock, stages):
    source_clock=np.asarray(source_clock);physics_clock=np.asarray(physics_clock)
    if len(observations)!=len(source_clock) or len(physics_clock)!=len(source_clock):raise ValueError('Failure event clocks differ from actual contacts')
    result=[];important=set()
    threshold=float(metrics['functional_thresholds']['contact_force_n'])
    for stage_index,stage in enumerate(stages):
        for side,suffix in [('left','lh'),('right','rh')]:
            interval=stage.get('role_intervals_source_s',{}).get(side)
            if interval is None:continue
            indices=np.flatnonzero((source_clock>=interval[0])&(source_clock<interval[1]))
            if not len(indices):continue
            for oid in stage['annotation'].get('obj_list_'+suffix) or []:
                if oid not in metrics['object_tracking']:continue
                force=np.array([sum(row[oid]['normal_force_n'][side+'_'+part] for part in ('distal','other')) for row in observations])
                contact=force[indices]>=threshold
                position=np.asarray(metrics['object_tracking'][oid]['position_error_m'])
                rotation=np.asarray(metrics['object_tracking'][oid]['rotation_error_deg'])
                events=[]
                def add(kind,index):
                    index=int(index);important.update(range(max(0,index-3),min(len(source_clock),index+4)))
                    events.append(dict(kind=kind,source_s=float(source_clock[index]),physics_s=float(physics_clock[index]),
                        hand_normal_force_n=float(force[index]),position_error_m=float(position[index]),rotation_error_deg=float(rotation[index])))
                touched=np.flatnonzero(contact)
                if len(touched):
                    add('first_actual_role_contact',indices[touched[0]])
                    loss=np.flatnonzero(contact[:-1]&~contact[1:])
                    for event in loss[:4]:add('actual_role_contact_lost',indices[event+1])
                else:add('no_actual_role_contact_in_observed_interval',indices[0])
                far=indices[position[indices]>metrics['thresholds']['position_m']]
                if len(far):add('first_position_tolerance_exceeded',far[0])
                turned=indices[rotation[indices]>metrics['thresholds']['rotation_deg']]
                if len(turned):add('first_rotation_tolerance_exceeded',turned[0])
                previous=source_clock[indices[0]-1] if indices[0]>0 else 0.
                widths=np.diff(np.r_[max(interval[0],previous),source_clock[indices]])
                result.append(dict(stage_id=f'stage_{stage_index:03d}',official_hand=side,object_id=oid,
                    official_interval_source_s=interval,observed_interval_source_s=[float(source_clock[indices[0]]),float(source_clock[indices[-1]])],
                    role_contact_exposure_fraction=float(np.sum(widths[contact])/max(np.sum(widths),1e-12)),
                    events=events,unobserved_tail=bool(source_clock[-1]<interval[1]-.01)))
    return result,sorted(important)
