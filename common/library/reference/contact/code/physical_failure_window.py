"""Same-version recorded mechanics across acquisition and load transfer.
Returns evidence and competing hypotheses, never a task verdict or force closure proof.
"""
from pathlib import Path
import json
import numpy as np
from physical_state_evidence import inspect

def summarize_frames(frames):
    rows=[]
    for f in frames:
        g=np.asarray(f['gravity_world_m_s2'],float);gn=float(np.linalg.norm(g))
        up=-g/gn if gn else np.zeros(3);weight=f['mass_kg']*gn
        a=f['actual'];target=f['target'];w=f['wrench_world_about_com_by_owner']
        hand=np.asarray(w['acting_hand']);env=np.asarray(w['environment'])
        force=hand[:3];lateral=force-up*np.dot(force,up)
        contacts=[c for c in f['contacts_on_object'] if c['ownership']['owner']=='acting_hand']
        row=dict(time_s=f['actual_source_time_s'],requested_time_s=f['requested_time_s'],
          weight_N=weight,hand_up_N=float(force@up),environment_up_N=float(env[:3]@up),
          hand_lateral_force_world_N=lateral.tolist(),hand_moment_about_com_Nm=hand[3:].tolist(),
          actual_com_world_m=a['com_world_m'],object_velocity_world_m_s=a['com_velocity_world_m_s'],
          object_angular_velocity_world_rad_s=a['angular_velocity_world_rad_s'],
          object_target_error_world_m=(np.array(a['body_origin_world_m'])-target['body_origin_world_m']).tolist(),
          palm_target_error_world_m=(np.array(a['palm_position_world_m'])-target['palm_position_world_m']).tolist(),
          hand_contact_geoms=sorted(set(c['other_geom'] for c in contacts)),contacts_on_object=contacts,
          downward_hand_load=bool(force@up<0),no_recorded_acting_hand_contact=not bool(contacts),
          demand_m_a_minus_g_N=f['demand_m_a_minus_g_N'])
        rows.append(row)
    transitions=[]
    for previous,current in zip(rows,rows[1:]):
        dt=current['time_s']-previous['time_s']
        if dt<=0:continue
        displacement=np.array(current['actual_com_world_m'])-previous['actual_com_world_m']
        transitions.append(dict(start_s=previous['time_s'],end_s=current['time_s'],
          object_displacement_world_m=displacement.tolist(),
          hand_up_change_N=current['hand_up_N']-previous['hand_up_N'],
          environment_up_change_N=current['environment_up_N']-previous['environment_up_N'],
          contacts_added=sorted(set(current['hand_contact_geoms'])-set(previous['hand_contact_geoms'])),
          contacts_lost=sorted(set(previous['hand_contact_geoms'])-set(current['hand_contact_geoms']))))
    return dict(samples=rows,transitions=transitions,
      interpretation_questions=[
        'Does the first unintended object motion precede closure (initialization/obstruction), occur during one-sided closure (squeeze-out), or follow support removal (insufficient sustained load)?',
        'Do the actual named surfaces match the source grasp region and opposing roles? Inspect mesh normals and contact locations; count alone does not show opposition.',
        'Does lateral force/COM moment coincide with escape, or are tracking error and support collision preventing entry? Compare alternatives with adjacent samples and current images.',
        'Which named DOFs, opening/path and closure order can change this cause without changing the source relationship? Predict load transfer and adjacent-event effects before replay.'
      ],scope='Sampled recorded forces, not continuous contact proof. No inference that negative hand load alone causes ejection. Use denser observations around changes; full replay decides.')

def inspect_window(prepared,execution,object_id,hand,version,times_s):
    times=np.asarray(times_s,float)
    if times.ndim!=1 or not 2<=len(times)<=12 or not np.isfinite(times).all() or not np.all(np.diff(times)>0):
        raise ValueError('Provide 2..12 strictly increasing finite source times spanning the failure and support transition')
    frames=[inspect(prepared,execution,object_id,hand,version,float(t)) for t in times]
    return dict(reference_version=version,input_sha256=frames[0]['input_sha256'],**summarize_frames(frames))
