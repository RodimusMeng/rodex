"""Read the source-owned goal and measured physics of the same short window.
Never translate qualitative semantics into invented acceptance thresholds.
"""
from math import isfinite
from .semantic_gt_focus import role_focus
from .operation_recipe import feedback

def numeric(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and isfinite(x)

def measurements(gt):
    out={}
    for obj,v in gt.get('objects',{}).items():
        m={}
        for k in ('position_error_m','angle_error_deg'):
            a=v.get(k,[])
            if a and numeric(a[-1]):m['terminal_'+k]=a[-1]
        for k in ('peak_position_error_m','peak_rotation_error_deg'):
            if numeric(v.get(k)):m[k]=v[k]
        if m:out[obj]=m
    rel={}
    for v in gt.get('relative_pose_gt',[]) or []:
        if v.get('status')!='measured':continue
        key=v['primary_object_id']+' relative_to '+v['reference_object_id']
        rel[key]={k:v[k] for k in ('terminal_position_error_m','terminal_rotation_error_deg',
                      'peak_position_error_m','peak_rotation_error_deg') if numeric(v.get(k))}
    return dict(objects=out,relative_pairs=rel)

def packet(operation, phase_id, data, gt, preflight, *, node=None):
    node=node or operation.node(phase_id,())
    phase=node['phase'];goal=node['object_goal'];roles=(gt or {}).get('semantic_attention') or role_focus(goal,primary_hint=data.get('target'))
    rows=data['observations'];lo,hi=data['window_s']
    observed=feedback(data)
    loads={k:observed[k] for k in ('weight_N','hand_upward_range_N','environment_upward_range_N','named_partners','groups','actual_net_translation_m') if k in observed}
    # These are actual recorded samples and extrema, not claims of successful support.
    loads['transfer_samples']=[{k:r[k] for k in ('time_s','hand_wrench_world_com','environment_wrench_world_com','named_partners','functional_joints') if k in r} for r in observed.get('samples',[])]
    joints={}
    for name in sorted({k for r in rows for k in r.get('functional_joints',{})}):
        v=[(r['time_s'],r['functional_joints'][name]) for r in rows if name in r.get('functional_joints',{})]
        vals=[x for t,x in v if numeric(x)]
        joints[name]=dict(first=v[0][1],last=v[-1][1],**({'observed_range':[min(vals),max(vals)]} if vals else {}))
    descriptors=measurements(gt or {})
    observed_ids=set(descriptors['objects'])
    primary=roles.get('primary_candidates') or roles.get('manipulated_or_tool_candidates') or roles.get('query_primary_candidates') or []
    secondary=roles.get('secondary_candidates') or list(dict.fromkeys([*roles.get('functional_target_or_receiver_candidates',[]),*roles.get('named_support_or_fixture_candidates',[])]))
    # Only a resolved source track inventory proves a semantic object has
    # no independent pose GT. A failed actual measurement is not that proof.
    missing_authored=list(dict.fromkeys([*roles.get('authored_primary_without_pose_gt',[]),*roles.get('authored_secondary_without_pose_gt',[])]))
    unavailable_role_gt=[o for o in roles.get('manipulated_or_tool_candidates',[]) if o not in observed_ids] if 'tracked_pose_gt_ids' not in roles else []
    role_gt_coverage=dict(primary_pose_gt_observed=[o for o in primary if o in observed_ids],
        secondary_pose_gt_observed=[o for o in secondary if o in observed_ids],
        primary_or_secondary_unmeasured=[o for o in dict.fromkeys([*primary,*secondary]) if o not in observed_ids],
        authored_roles_without_rigid_pose_gt=missing_authored,authored_pose_gt_availability_unresolved=unavailable_role_gt,
        other_observed_pose_gt=sorted(observed_ids-set(primary)-set(secondary)),
        source_semantic_window_s=roles.get('semantic_window_s'),source_active_task_window_s=roles.get('active_task_window_s'),
        source_motion_windows_s=roles.get('source_motion_windows_s',{}),
        interpretation='Missing independent rigid GT (e.g. material/workpiece/contents) is not zero error or success. Use the named object, source frames, functional state and measured MuJoCo contact or motion. Actual measured rigid pose GT remains separate for every available object.')
    return dict(source_card_sha256=operation.binding['sha256'],phase_id=phase_id,
        object_id=data['target'],window_s=[float(lo),float(hi)],
        actual_sample_times_s=[rows[0]['time_s'],rows[-1]['time_s']],sample_count=len(rows),
        comparison_identity=dict(source_card_sha256=operation.binding['sha256'],phase_id=phase_id,
            object_id=data['target'],preflight_id=preflight['id'],reference_version=preflight['candidate']['reference_version'],
            model_sha256=preflight['trial_inputs']['model.mjb']['sha256'],
            reset_sha256=preflight['trial_inputs']['INITIALIZATION.npz']['sha256'],
            window_s=[float(lo),float(hi)],sample_count=len(rows),actual_sample_times_s=[rows[0]['time_s'],rows[-1]['time_s']]),
        authored=dict(label=phase.get('label'),roles=roles,change=goal.get('expected_relative_change'),
            preserve=goal.get('preserve'),support=goal.get('support'),functional_effects=goal.get('effects'),
            parts=goal.get('parts'),reference_relations=goal.get('reference_relations'),
            source_checks=[{k:c[k] for k in ('id','domain','entity_id','reference','when','expected','verification','allowed_variation') if k in c}
                           for c in phase.get('acceptance_checks',[])],
            handoff_state=goal.get('handoff_state'),next_dependency=goal.get('next_dependency'),
            uncertainty=goal.get('uncertainty')),
        gt_status=(gt or {}).get('status','measured' if descriptors['objects'] else 'no_same_clock_pose_measurement'),
        unobserved_object_ids=list(dict.fromkeys([*(gt or {}).get('unobserved_object_ids',[]),*role_gt_coverage['primary_or_secondary_unmeasured'],*missing_authored,*unavailable_role_gt])),
        pose_gt_unobserved_ids=(gt or {}).get('unobserved_object_ids',[]),role_gt_coverage=role_gt_coverage,
        effect_metrics=descriptors,actual_loads=loads,actual_functional_joints=joints,
        scope='Source-authored goals plus same-clock measured object/relative errors and actual force/torque. No pass/fail or synthetic tolerance. Check source hand/vision and functional contact; do not average objects.')

def compare(base,current):
    if not base or not current or base.get('comparison_identity')!=current.get('comparison_identity'):
        return None
    def delta(a,b):
        return {k:{f:b[k][f]-v for f,v in x.items() if f in b[k] and numeric(v) and numeric(b[k][f])}
                for k,x in a.items() if k in b}
    a,b=base['effect_metrics'],current['effect_metrics']
    def changed_load(a,b):
        out={}
        for g in ('groups','named_partners'):
            d={}
            for k,v in a.get(g,{}).items():
                if k not in b.get(g,{}):continue
                w=b[g][k]
                d[k]={f:[y-x for x,y in zip(v[f],w[f])] for f in ('first','last') if f in v and f in w}
                if numeric(v.get('peak_moment_Nm')) and numeric(w.get('peak_moment_Nm')):
                    d[k]['peak_moment_delta_Nm']=w['peak_moment_Nm']-v['peak_moment_Nm']
            out[g]=d
            out[g+'_new']=sorted(set(b.get(g,{}))-set(a.get(g,{})))
            out[g+'_no_longer_measured']=sorted(set(a.get(g,{}))-set(b.get(g,{})))
        return out
    return dict(object_errors=delta(a['objects'],b['objects']),relative_errors=delta(a['relative_pairs'],b['relative_pairs']),
        load_delta=changed_load(base.get('actual_loads',{}),current.get('actual_loads',{})),
        functional_joints_before=base.get('actual_functional_joints',{}),functional_joints_after=current.get('actual_functional_joints',{}),
        scope='Same source, preflight, reset, actual window and measured samples. Negative error delta is closer to GT; load/joint deltas require interpretation. No weighted score or decision.')

def refinement(previous, summary):
    effect=summary.get('source_effects')
    if effect is None:
        return dict(status='source_effect_unavailable',next='Read the source node and actual response; no local numeric claim is available.')
    prior=(previous or {}).get('source_effects')
    delta=compare(prior,effect) if previous and previous.get('probe_id')!=summary['probe_id'] else None
    if delta:
        flags=[x for m in delta['object_errors'].values() for x in m.values()]
        flags += [x for m in delta['relative_errors'].values() for x in m.values()]
        return dict(status='source_effect_compared',previous_probe_id=previous['probe_id'],delta_vs_previous=delta,
                    next='Use the source roles, actual transfer and functional evidence to decide; adapt a reusable method if the intended effect did not improve, rather than repeat the same hypothesis.')
    return dict(status='source_effect_measured',next='Take the bound reusable method or direct solve from the decision desk. Compare a retained same-parent window; infer neither success nor failure from the existence of a measurement.')
