"""Per-object source-motion segmentation and terminal-error backtrace, no acceptance policy.

All times and roles are evidence. Motion thresholds find diagnostic windows only;
source semantics and Agent decisions—not a norm, a threshold or a weighted mean—own signoff.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from .semantic_gt_focus import role_focus

def pose_error(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    p=np.linalg.norm(a[...,:3]-b[...,:3],axis=-1)
    n=np.linalg.norm(a[...,3:],axis=-1)*np.linalg.norm(b[...,3:],axis=-1)
    dot=np.divide(abs(np.sum(a[...,3:]*b[...,3:],axis=-1)),n,
                  out=np.full(n.shape,np.nan),where=n>1e-12)
    return p,np.degrees(2*np.arccos(np.clip(dot,0.,1.)))

def motion_envelope(times,poses,position_m=.002,angle_deg=2.,look_s=.15):
    """Locate observable source movement; keep semantic holds separately."""
    t=np.asarray(times,float);p=np.asarray(poses,float)
    good=np.isfinite(p).all(axis=1)&(np.linalg.norm(p[:,3:],axis=1)>1e-12)&np.isfinite(t)
    t,p=t[good],p[good]
    if not len(t):return dict(status='no_finite_source_samples',active_window_s=None)
    if position_m<=0 or angle_deg<=0 or look_s<=0:raise ValueError('Choose positive diagnostic motion resolution and lookback.')
    # Compare a short temporal neighborhood, not individual-frame speed.
    left=np.searchsorted(t,t-look_s,'left');right=np.minimum(np.searchsorted(t,t+look_s,'right')-1,len(t)-1)
    dx,da=pose_error(p[left],p[right]);active=(dx>=position_m)|(da>=angle_deg)
    from_initial,from_initial_angle=pose_error(p,p[0])
    from_final,from_final_angle=pose_error(p,p[-1])
    peak_p=float(np.nanmax(from_initial));peak_a=float(np.nanmax(from_initial_angle))
    # Slow motion may never exceed the neighborhood resolution. Retain its
    # cumulative displacement and a broad window, rather than call it static.
    if not active.any() and (peak_p>=position_m or peak_a>=angle_deg):
        first=np.flatnonzero((from_initial>=position_m)|(from_initial_angle>=angle_deg))
        last=np.flatnonzero((from_final>=position_m)|(from_final_angle>=angle_deg))
        if len(first) and len(last):
            lo=max(0,min(first[0],last[0])-1);hi=min(len(t)-1,max(first[-1],last[-1])+1)
            if lo>=hi:lo,hi=0,len(t)-1
            active[lo:hi+1]=True
        else:active[:]=True
    idx=np.flatnonzero(active)
    groups=[]
    if len(idx):
        start=prev=int(idx[0])
        for i in idx[1:]:
            i=int(i)
            if t[i]-t[prev]>look_s and i>prev+1:
                groups.append([float(t[start]),float(t[prev])]);start=i
            prev=i
        groups.append([float(t[start]),float(t[prev])])
    return dict(status='moving_source' if len(idx) else 'no_resolved_pose_motion',
        source_samples=len(t),source_window_s=[float(t[0]),float(t[-1])],
        active_window_s=[float(t[idx[0]]),float(t[idx[-1]])] if len(idx) else None,
        motion_intervals_s=groups,source_excursion_m=peak_p,source_excursion_deg=peak_a,
        motion_resolution=dict(position_m=position_m,angle_deg=angle_deg,look_s=look_s),
        interpretation='Motion-derived diagnostic window; do not discard static semantic holds, release, fixed support or functional actions.')

def phase_focus(phase,motion):
    """Preserve source roles; supplement incomplete legacy cards with explicit candidates."""
    goal=phase.get('object_goal',{});role=role_focus(goal)
    ids=set(motion)
    mentions={x for x in phase.get('phase_mentions',()) if x in ids}
    mentions.update(x for x in role['authored_roles'] if x in ids)
    mentions.update(row.get('object_id') for row in goal.get('reference_relations',()) if row.get('object_id') in ids)
    authored=[x for x in role['manipulated_or_tool_candidates'] if x in ids]
    secondary=[x for x in role['functional_target_or_receiver_candidates'] if x in ids and x not in authored]
    supports=[x for x,v in role['authored_roles'].items() if x in ids and x not in authored and set(v.get('roles',[]))&{'support','fixture'}]
    moving=[x for x,v in motion.items() if v.get('status')=='moving_source']
    candidates=[x for x in moving if x not in authored and (not mentions or x in mentions)]
    primary=authored or [x for x in candidates if x not in secondary and x not in supports] or candidates
    inferred_counterparts=[x for x in sorted(mentions) if x not in primary and x not in secondary and x not in supports]
    # Do not infer all-static objects are irrelevant, or declare every moving
    # receiver the active tool. Separate role authority and observable motion.
    explicit=list(role['relative_pairs'])
    for rel in goal.get('reference_relations',()):
        ref=str(rel.get('reference','')).casefold();obj=rel.get('object_id')
        for other in sorted(mentions):
            if obj in ids and other!=obj and other.casefold() in ref and [obj,other] not in explicit:explicit.append([obj,other])
    candidate_pairs=[]
    if not authored and len(primary)==1:
        for other in [*secondary,*supports,*inferred_counterparts]:
            pair=[primary[0],other]
            if other!=primary[0] and pair not in explicit and pair not in candidate_pairs:
                candidate_pairs.append(pair)
    role['relative_pairs']=[*explicit,*candidate_pairs]
    role['relative_pair_basis']=[*role.get('relative_pair_basis',[]),
        *[dict(primary_object_id=a,reference_object_id=b,basis='legacy_source_motion_and_node_mention_candidate') for a,b in candidate_pairs]]
    role['inferred_relative_pair_candidates']=dict(primary_objects=primary,named_counterpart_candidates=[b for b in sorted(mentions) if b not in primary]) if not explicit else {}
    role.update(authored_primary=authored,authored_secondary=secondary,
        named_supports=supports,source_mentioned_objects=sorted(mentions),
        gt_moving_role_candidates=candidates,primary_candidates=primary,
        secondary_candidates=list(dict.fromkeys([*secondary,*supports,*inferred_counterparts])),
        unresolved_moving_objects=[x for x in moving if x not in authored and x not in candidates],
        role_authority='source_roles_plus_motion_candidates' if authored else 'legacy_or_incomplete_role_motion_candidates',
        role_note='Use source overview/key-node intent to choose among candidates. GT motion is evidence of timing, not proof of who operated an object. Static counterparts/supports remain explicit.')
    return role

def anchor(t,i,phases,source_end,simulation_time=None):
    s=float(t[i]);q=dict(source_time_s=s,sample_index=int(i),
        phase_ids=[p['id'] for p in phases if p['time_s'][0]-1e-8<=s<=p['time_s'][1]+1e-8])
    if simulation_time is not None:q['execution_time_s']=float(simulation_time[i])
    if s>source_end+1e-8:q['after_reference_terminal']=True
    if i>0:q['previous_sample_source_time_s']=float(t[i-1])
    return q

def backtrace(t,values,phases,source_end,*,threshold=None,simulation_time=None):
    """Show early/recovered crossings and the beginning of the terminal-persistent branch."""
    x=np.asarray(values,float);t=np.asarray(t,float);good=np.isfinite(x)
    if not len(x) or not good[-1]:return dict(status='terminal_sample_unavailable')
    first=int(np.flatnonzero(good)[0]);end=float(x[-1]);initial=float(x[first])
    peak=int(np.nanargmax(np.where(good,x,np.nan)))
    observed=dict(initial_error=initial,terminal_error=end,peak_error=float(x[peak]),peak=anchor(t,peak,phases,source_end,simulation_time),
                  terminal_increase_from_initial=end-initial)
    level=float(threshold) if threshold is not None else end*.5
    if level<0:raise ValueError('Choose a nonnegative diagnostic error threshold.')
    if level<=1e-12 and threshold is None:return dict(observed,status='near_zero_terminal_error',crossing_level=level)
    crossed=good&(x>=level if level>0 else x>level)
    where=np.flatnonzero(crossed)
    persist=None
    if crossed[-1]:
        # Missing samples cannot prove persistence; split at any unobserved point.
        before=np.flatnonzero(~crossed)
        i=int(before[-1]+1) if len(before) else 0
        persist=anchor(t,i,phases,source_end,simulation_time)
        persist['starts_at_first_measured_sample']=i==first
        persist['preceding_sample_unobserved']=i>0 and not good[i-1]
        persist['previous_error']=float(x[i-1]) if i and good[i-1] else None
    # A larger bounded-window rise is useful when the threshold crossing is gradual.
    prev=np.searchsorted(t,t-.15,'left');valid=good&good[prev]&(np.arange(len(t))>prev)
    rise=np.where(valid,x-x[prev],-np.inf)
    j=int(np.argmax(rise))
    return dict(observed,status='measured',crossing_level=level,
        level_authority='agent_diagnostic_threshold' if threshold is not None else 'half_of_observed_terminal_error_diagnostic_only',
        first_crossing=anchor(t,int(where[0]),phases,source_end,simulation_time) if len(where) else None,
        terminal_persistent_crossing=persist,
        largest_positive_rise=dict(before=anchor(t,int(prev[j]),phases,source_end,simulation_time),after=anchor(t,j,phases,source_end,simulation_time),increase=float(rise[j])) if rise[j]>0 else None,
        interpretation='Compare first and terminal-persistent crossings; a prior crossing may have recovered. Already high at first sample suggests initial/reference alignment or an earlier dependency, not proof of a control fault.')

def window_stats(pos,rot,ix,t):
    if not len(ix):return None
    k=ix[np.isfinite(pos[ix])&np.isfinite(rot[ix])]
    if not len(k):return None
    return dict(samples=len(k),source_window_s=[float(t[k[0]]),float(t[k[-1]])],
        start_position_error_m=float(pos[k[0]]),terminal_position_error_m=float(pos[k[-1]]),
        mean_position_error_m=float(pos[k].mean()),peak_position_error_m=float(pos[k].max()),
        start_rotation_error_deg=float(rot[k[0]]),terminal_rotation_error_deg=float(rot[k[-1]]),
        mean_rotation_error_deg=float(rot[k].mean()),peak_rotation_error_deg=float(rot[k].max()))

def analyze(times,actual,target,ids,phases,source_end,*,simulation_time=None,full_source_coverage=True,
            object_ids=None,relative_pairs=None,detail=False,phase_ids=None,position_m=None,angle_deg=None,motion_position_m=.002,motion_angle_deg=2.,motion_look_s=.15):
    """No physics, no score weighting. Per-object source phase + active interval + final-error trace."""
    t=np.asarray(times,float);a=np.asarray(actual,float);g=np.asarray(target,float)
    if not len(t):return dict(status='no_measured_samples',new_simulation_steps=0)
    if a.shape!=g.shape or a.shape!=(len(t),len(ids),7):raise ValueError('Object poses and source clock must align.')
    if object_ids is not None:
        chosen=set(object_ids)
        missing=sorted(chosen-set(ids))
    else:chosen=set(ids);missing=[]
    p,r=pose_error(a,g);inside=t<=source_end+1e-8
    segments={};all_roles={};active_masks={o:np.zeros(len(t),bool) for o in chosen}
    for phase in phases:
        lo,hi=phase['time_s'];ix=np.flatnonzero(inside&(t>=lo-1e-8)&(t<=hi+1e-8))
        motion={oid:motion_envelope(t[ix],g[ix,j],motion_position_m,motion_angle_deg,motion_look_s) for j,oid in enumerate(ids)}
        attention=phase_focus(phase,motion);all_roles[phase['id']]=attention
        active_candidates=attention['primary_candidates'] or attention['gt_moving_role_candidates']
        active=[motion[o]['active_window_s'] for o in active_candidates if motion[o].get('active_window_s')]
        if not active:
            active=[motion[o]['active_window_s'] for o in attention['secondary_candidates'] if motion[o].get('active_window_s')]
        # Trim only for a separate active summary; retain full source phase/holds.
        window=[min(v[0] for v in active),max(v[-1] for v in active)] if active else None
        active_ix=ix[(t[ix]>=window[0]-1e-8)&(t[ix]<=window[1]+1e-8)] if window else np.array([],dtype=int)
        rows={}
        pair_rows=[]
        relevant=set(attention['primary_candidates'])|set(attention['secondary_candidates'])|set(attention['source_mentioned_objects'])|set(attention['unresolved_moving_objects'])
        phase_chosen=chosen
        for j,oid in enumerate(ids):
            if oid not in phase_chosen:continue
            local=motion[oid].get('active_window_s')
            local_ix=ix[(t[ix]>=local[0]-1e-8)&(t[ix]<=local[1]+1e-8)] if local else active_ix
            if oid in active_masks and oid in relevant and len(local_ix):active_masks[oid][local_ix]=True
            lead=ix[t[ix]<window[0]-1e-8] if window else np.array([],dtype=int)
            trail=ix[t[ix]>window[-1]+1e-8] if window else np.array([],dtype=int)
            rows[oid]=dict(source_motion=motion[oid],semantic_window=window_stats(p[:,j],r[:,j],ix,t),
                active_task_window=window_stats(p[:,j],r[:,j],active_ix,t),
                individual_motion_window=window_stats(p[:,j],r[:,j],local_ix,t) if local else None,
                quiet_lead_window=window_stats(p[:,j],r[:,j],lead,t),
                quiet_trail_window=window_stats(p[:,j],r[:,j],trail,t),
                stationary_phase_window=window_stats(p[:,j],r[:,j],ix,t) if not window else None)
        # Reuse authored relative relations; for old role cards expose candidates
        # separately. Never use an arbitrary combinatorial set as an acceptance score.
        from .semantic_gt_focus import relative_pose_summary
        pairs=list(dict.fromkeys(tuple(x) for x in [*attention['relative_pairs'],*(relative_pairs or [])]))
        pair_ix=active_ix if len(active_ix) else ix
        relative=relative_pose_summary(t[pair_ix],a[pair_ix],g[pair_ix],ids,pairs) if len(pair_ix) else []
        segments[phase['id']]=dict(source_phase_s=[float(lo),float(hi)],active_task_window_s=window,semantic_attention=attention,
            objects=rows,other_tracked_object_ids=sorted(set(ids)-set(rows)),relative_active_window=relative,semantics_includes_nonmoving_holds=True)
    terminal={}
    actual_clock=np.asarray(simulation_time if simulation_time is not None else t,float)
    tail=np.flatnonzero(actual_clock>=actual_clock[-1]-1.-1e-8)
    def persistence(trajectory):
        if len(tail)<2:return dict(status='insufficient_terminal_samples')
        z=trajectory[tail]
        if not np.isfinite(z).all() or (np.linalg.norm(z[:,3:],axis=1)<1e-12).any():
            return dict(status='terminal_samples_unavailable')
        delta=np.linalg.norm(z[:,:3]-z[0,:3],axis=1)
        angle=np.degrees((Rotation.from_quat(z[0,[4,5,6,3]]).inv()*Rotation.from_quat(z[:,[4,5,6,3]])).magnitude())
        return dict(samples=len(tail),source_window_s=[float(t[tail[0]]),float(t[tail[-1]])],
            actual_clock_window_s=[float(actual_clock[tail[0]]),float(actual_clock[tail[-1]])],
            net_translation_m=float(delta[-1]),peak_translation_m=float(delta.max()),
            net_rotation_deg=float(angle[-1]),peak_rotation_deg=float(angle.max()))
    for j,oid in enumerate(ids):
        if oid not in chosen:continue
        roles={pid:{'primary':oid in v['primary_candidates'],'secondary':oid in v['secondary_candidates'],
                    'authored':v['authored_roles'].get(oid)} for pid,v in all_roles.items() if
                    oid in v['primary_candidates'] or oid in v['secondary_candidates']}
        terminal[oid]=dict(source_roles_by_phase=roles,
            terminal_position=backtrace(t,p[:,j],phases,source_end,threshold=position_m,simulation_time=simulation_time),
            terminal_rotation=backtrace(t,r[:,j],phases,source_end,threshold=angle_deg,simulation_time=simulation_time),
            terminal_motion=dict(actual=persistence(a[:,j]),target=persistence(g[:,j]),
                post_source_measured_s=float(max(0,actual_clock[-1]-actual_clock[np.flatnonzero(t>=source_end-1e-6)[0]])) if (t>=source_end-1e-6).any() else None,
                scope='Last measured second (or less). Motion alone does not prove release or support; use the continuous named-load transfer evidence and registered frames.'),
            measured_last_source_time_s=float(t[-1]),actual_xyz_wxyz=a[-1,j].tolist() if np.isfinite(a[-1,j]).all() else None,
            target_xyz_wxyz=g[-1,j].tolist() if np.isfinite(g[-1,j]).all() else None)
    # Same-clock relative terminal traces for source-linked pairs.
    pairs=list(dict.fromkeys([*(tuple(pair) for v in all_roles.values() for pair in v['relative_pairs']),*(tuple(pair) for pair in (relative_pairs or []))]))
    relative_terminal=[]
    where={o:i for i,o in enumerate(ids)}
    for o,b in pairs:
        if o not in chosen and b not in chosen:continue
        if o not in where or b not in where:continue
        i,j=where[o],where[b];good=np.isfinite(a[:,[i,j]]).all(axis=(1,2))&np.isfinite(g[:,[i,j]]).all(axis=(1,2))
        good &= (np.linalg.norm(a[:,[i,j],3:],axis=2)>1e-12).all(axis=1)&(np.linalg.norm(g[:,[i,j],3:],axis=2)>1e-12).all(axis=1)
        pp=np.full(len(t),np.nan);rr=pp.copy()
        if good.any():
            qt=lambda z:Rotation.from_quat(z[:,[4,5,6,3]])
            av,bv,gv,hv=a[good,i],a[good,j],g[good,i],g[good,j]
            ai,gi=qt(bv).inv(),qt(hv).inv()
            pp[good]=np.linalg.norm(ai.apply(av[:,:3]-bv[:,:3])-gi.apply(gv[:,:3]-hv[:,:3]),axis=1)
            rr[good]=np.degrees(((ai*qt(av)).inv()*(gi*qt(gv))).magnitude())
        relative_terminal.append(dict(primary_object_id=o,reference_object_id=b,
            terminal_position=backtrace(t,pp,phases,source_end,threshold=position_m,simulation_time=simulation_time),
            terminal_rotation=backtrace(t,rr,phases,source_end,threshold=angle_deg,simulation_time=simulation_time)))
    active_summary={}
    for j,oid in enumerate(ids):
        if oid in active_masks:
            ix=np.flatnonzero(active_masks[oid]);v=window_stats(p[:,j],r[:,j],ix,t)
            if v is not None:active_summary[oid]=dict(v,scope='Union of this object’s source-relevant active windows; excludes static lead/trail and does not average across objects.')
    if phase_ids is not None:
        selected=set(phase_ids)
        segments={k:v for k,v in segments.items() if k in selected}
    if not detail:
        # Keep the actionable per-object/phase numbers, omit repeated narrative
        # and optional dense presentation; detail=True restores every field.
        for segment in segments.values():
            att=segment['semantic_attention']
            segment['semantic_attention']={k:att[k] for k in ('authored_primary','authored_secondary','named_supports',
                'primary_candidates','secondary_candidates','gt_moving_role_candidates','unresolved_moving_objects',
                'source_mentioned_objects','relative_pairs','relative_pair_basis','inferred_relative_pair_candidates','role_authority') if k in att}
            for row in segment['objects'].values():
                m=row['source_motion'];intervals=m.get('motion_intervals_s',[])
                row['source_motion']={k:m[k] for k in ('status','active_window_s','source_excursion_m','source_excursion_deg') if k in m}
                row['source_motion']['motion_intervals_count']=len(intervals)
                for key in ('semantic_window','active_task_window','individual_motion_window','quiet_lead_window','quiet_trail_window','stationary_phase_window'):
                    if row[key] is not None:
                        row[key]={k:v for k,v in row[key].items() if k in ('samples','source_window_s','terminal_position_error_m',
                              'terminal_rotation_error_deg','mean_position_error_m','mean_rotation_error_deg','peak_position_error_m','peak_rotation_error_deg')}
            segment['relative_active_window']=[{k:r[k] for k in ('primary_object_id','reference_object_id','status','samples','terminal_position_error_m',
                'terminal_rotation_error_deg','peak_position_error_m','peak_position_time_s','peak_rotation_error_deg','peak_rotation_time_s') if k in r}
                  for r in segment['relative_active_window']]
        for row in terminal.values():
            row['source_roles_by_phase']={k:{'primary':v['primary'],'secondary':v['secondary']} for k,v in row['source_roles_by_phase'].items()}
        for row in [*terminal.values(),*relative_terminal]:
            for key in ('terminal_position','terminal_rotation'):
                row[key].pop('interpretation',None)
    # Distinguish source-moving primaries from contacted/held-static objects without
    # overriding authored semantics. Roles can overlap/change; the owner resolves them.
    moving_primary=[];held_primary=[];counterparts=[];last_action={}
    for phase in phases:
        segment=segments.get(phase['id'])
        if not segment:continue
        att=segment['semantic_attention']
        for oid,obj in segment['objects'].items():
            if oid not in terminal:continue
            is_moving=obj['source_motion'].get('status')=='moving_source'
            if oid in att.get('primary_candidates',[]):
                (moving_primary if is_moving else held_primary).append(oid)
            if oid in att.get('secondary_candidates',[]):counterparts.append(oid)
            if is_moving and (oid in att.get('primary_candidates',[]) or oid in att.get('secondary_candidates',[])):
                stats=obj.get('individual_motion_window') or obj.get('active_task_window') or {}
                last_action[oid]=dict(phase_id=phase['id'],window_s=stats.get('source_window_s'),
                    position_error_m=stats.get('terminal_position_error_m'),rotation_error_deg=stats.get('terminal_rotation_error_deg'))
    movers=list(dict.fromkeys(moving_primary))
    focus=dict(source_moving_primary_candidates=movers,
        contacted_or_held_static_candidates=[x for x in dict.fromkeys(held_primary) if x not in movers],
        functional_counterpart_candidates=list(dict.fromkeys(counterparts)),
        held_or_affected_counterpart_review_candidates=list(dict.fromkeys([*counterparts,*[x for x in held_primary if x not in movers]])),
        last_source_motion_end_by_object=last_action,
        review='Source overview and each key node define all primary/secondary roles in that source phase (motion alone is not role proof); source_phase_segments provides each object separately in the semantic and GT-active windows, not a whole-clip mean. Exclude quiet lead/trail from active error aggregation but retain required stationary holds and true terminal verification. Read terminal_by_object for each; compare last motion end, actual release/withdrawal with named-load evidence and true terminal. If an error is material backtrace the earliest sustained divergence, separating bad arrival from release drift. No hard threshold or new simulation.')
    return dict(status='measured_full_terminal' if full_source_coverage and t[-1]>=source_end-1e-6 else 'measured_partial_window_terminal_not_full_task',
        source_terminal_s=float(source_end),measured_source_window_s=[float(t[0]),float(t[-1])],
        missing_requested_object_ids=missing,detail=detail,source_phase_segments=segments,active_operation_summary_by_object=active_summary,terminal_by_object=terminal,
        terminal_by_relative_pair=relative_terminal,terminal_focus=focus,new_simulation_steps=0,
        use='Read each task-critical terminal error, then its earliest and persistent crossing/phase. Inspect preceding hand-object GT, actual load and registered source/actual frames at that window. Preserve successful prefixes; active-window means do not hide long static or failed terminal behavior. No metric is a signoff threshold.')


def phase_specs(operation):
    return [dict(p,object_goal=(node:=operation.node(p['id'],()))['object_goal'],
                 phase_mentions=node['phase'].get('entity_ids',[])) for p in operation.overview()['phases']]

def attach_repair_calls(trace,phases,preflight_id,independent):
    lookup={p['id']:p for p in phases}
    for oid,row in trace.get('terminal_by_object',{}).items():
        for name in ('terminal_position','terminal_rotation'):
            result=row[name]
            point=result.get('terminal_persistent_crossing') or result.get('first_crossing')
            if not point:continue
            t=point['source_time_s'];known=point.get('phase_ids',[])
            previous=[p for p in phases if p['time_s'][0]<=t+1e-8]
            if not known and not previous:continue
            phase=lookup[known[-1]] if known else previous[-1]
            lo,hi=phase['time_s'];at=min(hi,max(lo,t))
            if at>=hi-1e-8:window=[max(lo,hi-.35),hi]
            elif at<=lo+1e-8:window=[lo,min(hi,lo+.35)]
            else:window=[max(lo,at-.2),min(hi,at+.2)]
            if window[0]>=window[1]:continue
            args=dict(phase_id=phase['id'],object_ids=[oid],times_s=[at],hand_sides=['left','right'])
            result['inspect_preceding_effect']=dict(phase_id=phase['id'],diagnostic_window_s=window,
                gt=dict(tool='read_source_object_gt',arguments=args),
                real_window=dict(tool='probe_operation_control_window',arguments=dict(preflight_id=preflight_id,phase_id=phase['id'],object_id=oid,window_s=window)),
                **({'source_comparison':dict(tool='inspect_registered_source_view',arguments=dict(preflight_id=preflight_id,phase_id=phase['id']))} if independent else {}),
                use='Inspect the preceding source hand/objects and actual support before choosing a correction; this is an error onset, not proof of its cause.')


def brief(trace,preflight_id):
    if not trace.get('terminal_by_object'):return trace
    # Progressive disclosure: keep the terminal and localizable error at hand;
    # detailed phase/object/relative tables are a targeted read-only tool call.
    result={k:v for k,v in trace.items() if k not in ('source_phase_segments','terminal_by_relative_pair')}
    def compact_window(s):
        if s is None:return None
        return {k:s[k] for k in ('samples','source_window_s','mean_position_error_m','peak_position_error_m',
            'terminal_position_error_m','mean_rotation_error_deg','peak_rotation_error_deg','terminal_rotation_error_deg') if k in s}
    segments={}
    for pid,v in trace['source_phase_segments'].items():
        role=v['semantic_attention'];pri=set(role.get('primary_candidates') or []);sec=set(role.get('secondary_candidates') or [])
        objects={}
        for oid,obj in v.get('objects',{}).items():
            objects[oid]=dict(primary=oid in pri,secondary=oid in sec,
                semantic_window=compact_window(obj.get('semantic_window')),
                active_task_window=compact_window(obj.get('active_task_window')),
                individual_motion_window=compact_window(obj.get('individual_motion_window')) if obj.get('individual_motion_window')!=obj.get('active_task_window') else None,
                quiet_lead_window=compact_window(obj.get('quiet_lead_window')),
                quiet_trail_window=compact_window(obj.get('quiet_trail_window')),
                stationary_phase_window=compact_window(obj.get('stationary_phase_window')))
        pairs=[{k:r[k] for k in ('primary_object_id','reference_object_id','status','terminal_position_error_m','terminal_rotation_error_deg',
              'peak_position_error_m','peak_rotation_error_deg') if k in r} for r in v.get('relative_active_window',[])]
        segments[pid]=dict(source_phase_s=v['source_phase_s'],active_task_window_s=v['active_task_window_s'],semantic_attention=role,
                           task_object_errors=objects,relative_active_errors=pairs)
    result['source_phase_segments']=segments
    result['relative_pair_terminal']=[dict(primary_object_id=r['primary_object_id'],reference_object_id=r['reference_object_id'],
        position_error_m=r['terminal_position'].get('terminal_error'),angle_error_deg=r['terminal_rotation'].get('terminal_error')) for r in trace['terminal_by_relative_pair']]
    result['full_readback']=dict(tool='inspect_operation_episode',arguments=dict(preflight_id=preflight_id,gt_trace={'only':True,'detail':True}))
    return result

def draft_brief(trace, preflight_id):
    """One compact result from an existing draft, with complete detail on demand."""
    result={k:trace[k] for k in ('status','evidence_kind','independent_full_replay',
        'source_terminal_s','measured_source_window_s','missing_requested_object_ids','new_simulation_steps','reason') if k in trace}
    if trace.get('terminal_by_object'):
        def error_summary(row):
            return {k:row[k] for k in ('terminal_error','first_crossing','terminal_persistent_crossing',
                                     'measured_terminal_source_time_s') if k in row}
        result['terminal_by_object']={oid:dict(
            position=error_summary(row['terminal_position']),rotation=error_summary(row['terminal_rotation']),
            actual_xyz_wxyz=row['actual_xyz_wxyz'],target_xyz_wxyz=row['target_xyz_wxyz'])
            for oid,row in trace['terminal_by_object'].items()}
        result['terminal_by_relative_pair']=[dict(primary_object_id=row['primary_object_id'],
            reference_object_id=row['reference_object_id'],position=error_summary(row['terminal_position']),
            rotation=error_summary(row['terminal_rotation'])) for row in trace.get('terminal_by_relative_pair',[])]
        result['detail_call']=dict(tool='inspect_operation_episode',
            arguments=dict(preflight_id=preflight_id,gt_trace={'only':True,'detail':True}))
    return result


def owner_gt_review_rows(trace, phase_id=None, *, include_terminal=False):
    """Identity and evidence for the existing original-owner source signoff.

    No score/threshold/host verdict. Each row is a measured source relation that
    the owner must judge; unavailable non-GT pairs remain qualitative.
    """
    rows=[]
    segments=trace.get('source_phase_segments') or {}
    for pid,segment in segments.items():
        if phase_id is not None and pid!=phase_id:continue
        for oid,v in segment.get('task_object_errors',{}).items():
            if not isinstance(v,dict):continue
            semantic=v.get('semantic_window') or {}
            active=v.get('active_task_window') or {}
            if not (semantic.get('samples') or active.get('samples')):continue
            rows.append(dict(check_id=f'phase:{pid}:object:{oid}',phase_id=pid,object_id=oid,
                primary=bool(v.get('primary')),secondary=bool(v.get('secondary')),
                source_phase_s=segment.get('source_phase_s'),active_task_window_s=segment.get('active_task_window_s'),
                semantic_window=semantic,active_task_window=active,individual_motion_window=v.get('individual_motion_window'),
                quiet_lead_window=v.get('quiet_lead_window'),quiet_trail_window=v.get('quiet_trail_window'),stationary_phase_window=v.get('stationary_phase_window'),
                use='Judge the full phase including required quiet hold separately from the active motion. Position and rotation both matter, whether moving, braced, receiving or held stationary.'))
        for pair in segment.get('relative_active_errors',[]):
            if pair.get('status')!='measured':continue
            a,b=pair['primary_object_id'],pair['reference_object_id']
            rows.append(dict(check_id=f'phase:{pid}:pair:{a}|{b}',phase_id=pid,
                primary_object_id=a,reference_object_id=b,relative_active_error=pair,
                use='Judge source functional relation and motion; a correct relative pose does not excuse wrong world pose of either object.'))
    if include_terminal or phase_id is None:
        focus=trace.get('terminal_focus') or {}
        for oid,v in trace.get('terminal_by_object',{}).items():
            pos=v.get('terminal_position') or {};rot=v.get('terminal_rotation') or {}
            if pos.get('terminal_error') is None or rot.get('terminal_error') is None:continue
            rows.append(dict(check_id=f'terminal:object:{oid}',object_id=oid,
                position_error_m=pos['terminal_error'],rotation_error_deg=rot['terminal_error'],
                source_roles_by_phase=v.get('source_roles_by_phase',{}),terminal_motion=v.get('terminal_motion'),
                last_source_motion_end=focus.get('last_source_motion_end_by_object',{}).get(oid),
                first_sustained_position_divergence=pos.get('terminal_persistent_crossing') or pos.get('first_crossing'),
                first_sustained_rotation_divergence=rot.get('terminal_persistent_crossing') or rot.get('first_crossing'),
                use='Compare action-end, release/withdrawal and the true terminal with source. Verify stable physical support and pose. Backtrace a material error and continue repair.'))
        for pair in trace.get('relative_pair_terminal',[]):
            if pair.get('position_error_m') is None or pair.get('angle_error_deg') is None:continue
            a,b=pair['primary_object_id'],pair['reference_object_id']
            rows.append(dict(check_id=f'terminal:pair:{a}|{b}',relative_terminal=pair,
                use='Terminal functional relative pose AND both objects’ world poses must agree with the source.'))
    return list({row['check_id']:row for row in rows}.values())


def validate_owner_gt_judgments(rows, review):
    """Check coverage of the owner’s own verdict, never use numeric thresholds."""
    expected={r['check_id'] for r in rows}
    if not isinstance(review,dict) or not isinstance(review.get('whole_motion_basis'),str) or not review['whole_motion_basis'].strip():
        raise ValueError('GT signoff is an original-owner decision: compare the whole original/actual motion and describe quiet hold, action windows, hand interaction and withdrawal in whole_motion_basis.')
    findings=review.get('judgments')
    if not isinstance(findings,list):raise ValueError('Supply gt_review.judgments for the measured checks in owner_gt_review.')
    actual={}
    for x in findings:
        if not isinstance(x,dict) or x.get('check_id') in actual:raise ValueError('Give each measured GT check one owner judgment.')
        actual[x.get('check_id')]=x
    missing=expected-set(actual);unknown=set(actual)-expected
    if missing or unknown:raise ValueError(f'GT review coverage missing {sorted(missing)}; unknown {sorted(unknown)}. Read same-replay source phase and terminal GT evidence; no new simulation.')
    unresolved=[key for key,v in actual.items() if v.get('verdict')!='preserved' or not isinstance(v.get('basis'),str) or not v['basis'].strip()]
    if unresolved:raise ValueError(f'Your own GT assessment is not satisfied: {unresolved}. Continue the original repair; do not select a partially reproduced action.')
    return dict(whole_motion_basis=review['whole_motion_basis'],judgments=list(actual.values()))
