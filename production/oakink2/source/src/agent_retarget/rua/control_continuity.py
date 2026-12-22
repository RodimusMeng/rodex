"""Read composed wrist/digit command continuity; produce owner-chosen join edits.

No simulation steps, selection, acceptance threshold, or implicit control rewrite.
The command audit uses the exact bounded schedule consumed by MuJoCo.
"""
import numpy as np


def _channels(model):
    from ..retarget.hand_model import inventory
    result = {}
    for side in ('left', 'right'):
        try:
            hand = inventory(model, side)
        except ValueError:
            continue
        groups = {'wrist': hand['wrist_coordinates'],
                  **{k: v['joints'] for k, v in hand['actors'].items()}}
        for group, joints in groups.items():
            for joint in joints:
                if joint['position_unit'] not in ('rad', 'm'):
                    continue
                for drive in joint['actuators']:
                    name = drive['name']
                    unit = joint['position_unit']
                    aid = model.actuator(name).id
                    result[aid] = dict(actuator=name, joint=joint['name'],
                        group=side+'.'+group, unit=unit,
                        scale=180/np.pi if unit=='rad' else 1000.)
    return result


def _selection(channels, actuators=None, groups=None):
    wanted=set(actuators or ())
    wanted_groups=set(groups or ())
    names={v['actuator'] for v in channels.values()}
    known_groups={v['group'] for v in channels.values()}
    if wanted-names or wanted_groups-known_groups:
        raise ValueError('Unknown actuator/group: '+str(sorted((wanted-names)|(wanted_groups-known_groups))))
    return [a for a,v in channels.items() if not (wanted or wanted_groups)
            or v['actuator'] in wanted or v['group'] in wanted_groups]


def _phases(phases):
    return {k: tuple(v['time_s'] if isinstance(v, dict) else v) for k,v in (phases or {}).items()}


def _nodes(phases, first, last):
    entries=[]
    for label,(lo,hi) in phases.items():
        if lo <= last+1e-9 and hi >= first-1e-9:
            entries.append(label)
    return entries


def audit(model, clock, commands, initial, *, phases=None, edits=(), window_s=None,
          actuators=None, groups=None, limit=4, basis='actual_bounded_actuator_schedule'):
    """Rank local isolated changes and view actual adjacent samples, not a pass/fail score."""
    clock=np.asarray(clock,float)
    values=np.vstack((np.asarray(initial,float), np.asarray(commands,float)))
    if values.shape!=(len(clock),model.nu) or len(clock)<2 or np.any(np.diff(clock)<=0):
        raise ValueError('Continuity requires exact command-clock samples, including initialization.')
    table=_channels(model); ids=_selection(table,actuators,groups)
    if not ids:
        return dict(status='no_mapped_hand_drives',physics_steps=0)
    phases=_phases(phases)
    steps=np.diff(values[:,ids],axis=0)
    dt=np.diff(clock)
    scale=np.array([table[a]['scale'] for a in ids])
    # Compare to the surrounding velocity on the same channel; ranking is
    # diagnostic (degrees or mm), not physical feasibility or an acceptance gate.
    speed=steps/dt[:,None]
    left=np.vstack((speed[:1],speed[:-1]))
    right=np.vstack((speed[1:],speed[-1:]))
    transient=abs(speed-(left+right)/2)*dt[:,None]*scale
    magnitude=abs(steps)*scale
    def row(i, restricted=None):
        js=[j for j,a in enumerate(ids) if restricted is None or a in restricted]
        if not js:return None
        js=sorted(js,key=lambda j:(transient[i,j],magnitude[i,j]),reverse=True)[:8]
        details=[]
        for j in js:
            a=ids[j]; info=table[a]
            if steps[i,j]==0 and transient[i,j]==0:continue
            details.append(dict(**{k:info[k] for k in ('actuator','joint','group','unit')},
                before=float(values[i,a]),after=float(values[i+1,a]),delta=float(steps[i,j]),
                delta_degrees_or_mm=float(steps[i,j]*scale[j]),
                preceding_delta=float(steps[i-1,j]) if i else None,
                following_delta=float(steps[i+1,j]) if i+1<len(steps) else None))
        return dict(before_s=float(clock[i]),after_s=float(clock[i+1]),dt_s=float(dt[i]),
            source_nodes=_nodes(phases,clock[i],clock[i+1]),
            channels=details,largest_isolated_change_deg_or_mm=float(max(transient[i,j] for j in js)))
    eligible=np.arange(len(steps))
    if window_s is not None:
        lo,hi=map(float,window_s)
        if lo>hi:raise ValueError('Use an increasing continuity window.')
        eligible=eligible[(clock[eligible+1]>=lo-1e-9)&(clock[eligible]<=hi+1e-9)]
    # A phase/hand boundary can be inherited from a much older exploratory
    # candidate, so never limit the default audit to this edit or short probe.
    rank=np.max(transient,axis=1)
    picks=[]
    for i in sorted(eligible,key=lambda i:float(rank[i]),reverse=True):
        if (i==0 and basis=='actual_bounded_actuator_schedule') or any(abs(i-k)<=1 for k in picks):continue
        if not np.any(steps[i]):continue
        picks.append(int(i))
        if len(picks)>=limit:break
    edges={}
    for phase,(lo,hi) in phases.items():
        for t in (lo,hi):
            # Include both sides of the phase transition, even if source phases
            # have a gap or the boundary lies between two control endpoints.
            i=int(np.searchsorted(clock,t+1e-9,side='right')-1)
            for k in (i-1,i):
                if 0<=k<len(steps) and (window_s is None or k in eligible):
                    edges.setdefault(k,[]).append(phase)
    edge_picks=sorted(edges,key=lambda i:float(rank[i]),reverse=True)
    edge_rows=[]
    for i in edge_picks:
        if any(abs(i-k)<=1 for k,_ in edge_rows):continue
        if not np.any(steps[i]):continue
        edge_rows.append((i,dict(row(i),near_source_boundaries=list(dict.fromkeys(edges[i])))))
        if len(edge_rows)>=2:break
    # Explicitly report the entry and the first sample after an exploratory
    # edit, even when the source-node boundary is somewhere else.
    edit_edges={}
    by_joint={v['joint']:a for a,v in table.items()}
    by_actuator={v['actuator']:a for a,v in table.items()}
    for e in edits:
        a=(by_joint if e['channel']=='position' else by_actuator).get(e['name'])
        if a not in ids:continue
        for kind,t in (('entry',e['delta_waypoints'][0][0]),('exit',e['delta_waypoints'][-1][0])):
            idx=int(np.searchsorted(clock,t+(1e-9 if kind=='exit' else -1e-9),side='right' if kind=='exit' else 'left')-1)
            if 0<=idx<len(steps):
                edit_edges.setdefault((idx,kind),set()).add(a)
    edit_rows=[]
    for (i,kind), selected in sorted(edit_edges.items(),
            key=lambda item:max(transient[item[0][0],ids.index(a)] for a in item[1]),reverse=True)[:3]:
        v=row(i,selected)
        if v is not None:edit_rows.append(dict(v,edit_edge=kind))
    return dict(status='measured_command_continuity',basis=basis,physics_steps=0,
        clock_s=[float(clock[0]),float(clock[-1])],hand_drive_count=len(ids),
        ranked_local_changes=[row(i) for i in picks],source_boundary_changes=[v for _,v in edge_rows],
        edited_boundary_changes=edit_rows,
        interpretation='Ranked actual adjacent command changes, not failures or contact success. For intended retained grasp, inspect source node and actual named contact/loads; choose an explicit joined continuation or smooth release. No automatic edit.')


def _known_schedule():
    """Only enable scalar-only readback for the qualified unchanged executor."""
    return _schedule_identity()


from functools import lru_cache
@lru_cache(maxsize=1)
def _schedule_identity():
    from ..retarget import reference_execution, reference
    from ..common import digest
    return (digest(reference_execution.__file__)=='dc50f124edad5802d42eb2574f619a2d2369cb2464f1cf6d3688de0e0d56903c'
            and digest(reference.__file__)=='c1b5327601796678791ccee34aeccad97d69bfd639bd952ee2012e8e1e575e00')


def read_schedule(model,initial,raw,tracked,protocol):
    """Read the exact current execution commands, skip unrelated free-body FK.

    The unchanged native executor resamples every qpos/quat and differentiates
    velocities even though scalar actuator commands only use scalar columns.
    The optimized projection is qualified bit-for-bit against that executor;
    another implementation falls back to its actual full schedule.
    """
    import mujoco
    from ..retarget.reference_execution import control_schedule
    if not _known_schedule():
        return control_schedule(model,initial,raw,tracked,protocol)
    t=np.asarray(raw['time_s'])
    if len(t)<2 or t[0]!=0 or not np.all(np.diff(t)>0) or raw['qpos'].shape!=(len(t),model.nq):
        raise ValueError('Invalid original reference clock/shape')
    duration=t[-1]; dt=protocol['control_hold_s']
    count=int(np.ceil(duration/dt-1e-9))
    clock=np.minimum(np.arange(count+1)*dt,duration);clock[-1]=duration
    ticks=np.diff(np.ceil((clock-1e-10)/model.opt.timestep).astype(int))
    if np.any(ticks<1):raise ValueError('Degenerate control clock')
    if 'position_command_targets' in raw:
        targets=raw['position_command_targets']
        if targets.shape!=(len(t),model.nu) or not np.isfinite(targets).all() or not np.allclose(targets[0],initial.ctrl,rtol=0,atol=1e-9):
            return control_schedule(model,initial,raw,tracked,protocol)
        commands=np.column_stack([np.interp(clock[1:],t,column) for column in targets.T]) if model.nu else np.empty((len(ticks),0))
        authority='explicit_position_command_targets'
    else:
        joints=np.asarray(model.actuator_trnid[:,0],int)
        if np.any(model.actuator_trntype!=mujoco.mjtTrn.mjTRN_JOINT) or np.any(model.jnt_type[joints]<2):
            return control_schedule(model,initial,raw,tracked,protocol)
        adr=model.jnt_qposadr[joints]
        commands=np.column_stack([np.interp(clock[1:],t,raw['qpos'][:,i]) for i in adr]) if model.nu else np.empty((len(ticks),0))
        authority='scalar_joint_position_targets'
    limited=model.actuator_ctrllimited.astype(bool); bound=model.actuator_ctrlrange
    values=commands[:,limited]
    clipped=int(np.count_nonzero((values<bound[limited,0])|(values>bound[limited,1])))
    excess=np.maximum(np.maximum(bound[limited,0]-values,values-bound[limited,1]),0)
    clipping=dict(raw_changed_values=clipped,maximum_target_excess=float(excess.max(initial=0)),
        values_exceeding_original_joint_tolerance=int(np.count_nonzero(excess>protocol['physical_thresholds']['maximum_joint_limit_violation'])),
        interpretation='Raw count includes floating-point boundary corrections; use magnitude before attributing failure')
    commands[:,limited]=np.clip(values,bound[limited,0],bound[limited,1])
    return clock,commands,ticks,authority,clipping


def prepared(root,protocol,*,phases=None,edits=(),boundary_edits=(),query=None):
    from pathlib import Path
    from ..scene_init.pipeline import restore
    from ..retarget.reference_execution import control_schedule,replay_binding_scope
    from .native_operation_edits import edited_reference
    root=Path(root); model,initial=restore(root)
    with np.load(root/'reference.npz',allow_pickle=False) as f:
        raw={k:f[k] for k in f.files}
    query=query or {}
    tracked,physical=(replay_binding_scope(root,raw) if edits or query.get('mode','inspect')!='inspect' or not _known_schedule() else (None,None))
    if edits:
        raw,_=edited_reference(root,model,physical,raw,edits,[],exploratory=True)
    clock,commands,_,_,_=read_schedule(model,initial,raw,tracked,protocol)
    opts={k:query[k] for k in ('window_s','actuators','groups') if k in query}
    result=audit(model,clock,commands,initial.ctrl,phases=phases,edits=edits or boundary_edits,**opts)
    if query.get('mode','inspect')=='inspect':
        return result
    if edits:raise ValueError('Choose a staged exact candidate as the repair parent.')
    packet=propose(root,model,initial,raw,physical,tracked,protocol,phases,query)
    return dict(result,proposal=packet)


def propose(root,model,initial,raw,physical,tracked,protocol,phases,query):
    from .native_initial_boundary import reference_commands
    from .native_operation_edits import edited_reference
    from ..retarget.reference_execution import control_schedule
    mode=query['mode']
    if mode not in ('bridge','retain_offset'):raise ValueError('Choose bridge or retain_offset.')
    if not (query.get('actuators') or query.get('groups')):
        raise ValueError('Select exact affected actuator names or wrist/digit groups first.')
    table=_channels(model); ids=_selection(table,query.get('actuators'),query.get('groups'))
    times=np.asarray(raw['time_s'],float)
    if 'window_s' not in query:raise ValueError('Choose the explicit start/end times of the desired join.')
    def index(t):
        if not times[0]-1e-9<=float(t)<=times[-1]+1e-9:
            raise ValueError('Choose times on the original native reference clock.')
        return int(np.argmin(abs(times-float(t))))
    a,b=map(index,query['window_s'])
    if b<a+2:raise ValueError('Choose a join with at least one intermediate native sample.')
    base=np.asarray(reference_commands(model,raw,root/'INITIALIZATION.npz'),float)
    requested_hold=query.get('hold_through_s')
    h=index(requested_hold) if requested_hold is not None else None
    if mode=='retain_offset' and (h is None or not a+1<=h<=b or (h==b and b!=len(times)-1)):
        raise ValueError('For a retained grasp choose hold_through_s and a later smooth-release end, or hold to the actual terminal sample.')
    t=times[a:b+1]; duration=t[-1]-t[0]; u=(t-t[0])/duration
    plan=[]
    for drive in ids:
        old=base[a:b+1,drive]
        if mode=='retain_offset':
            # Follow the later candidate's relative wrist/finger motion, not an
            # absolute frozen pose. Cancel only the owner-selected discontinuity,
            # retain that offset through the chosen node, then blend out explicitly.
            offset=float(old[0]-old[1])
            if not offset:continue
            k=[[float(times[a]),0.],[float(times[a+1]),offset]]
            if h>a+1:k.append([float(times[h]),offset])
            if b>h:k.append([float(times[b]),0.])
            plan.append(dict(channel='command',name=table[drive]['actuator'],delta_waypoints=k))
        else:
            # Monotone bounded-in-endpoints cubic; slopes from the neighboring
            # retained motion, restrained to avoid geometric overshoot. Preserve
            # the two actual parent commands and every sample outside the join.
            y0,y1=float(old[0]),float(old[-1]); sec=(y1-y0)/duration
            v0=(base[a,drive]-base[a-1,drive])/(times[a]-times[a-1]) if a else 0.
            v1=(base[b+1,drive]-base[b,drive])/(times[b+1]-times[b]) if b+1<len(times) else 0.
            if sec==0:v0=v1=0.
            else:
                v0=float(np.clip(v0/sec,0,3))*sec;v1=float(np.clip(v1/sec,0,3))*sec
                norm=np.hypot(v0/sec,v1/sec)
                if norm>3:v0*=3/norm;v1*=3/norm
            target=(2*u**3-3*u**2+1)*y0+(u**3-2*u**2+u)*duration*v0+(-2*u**3+3*u**2)*y1+(u**3-u**2)*duration*v1
            target[0],target[-1]=y0,y1
            delta=target-old
            if not np.any(delta):continue
            plan.append(dict(channel='command',name=table[drive]['actuator'],
                delta_waypoints=np.column_stack((t,delta)).tolist(),sampled_command_targets=target.tolist()))
    revised,_=edited_reference(root,model,physical,raw,plan,[],exploratory=True)
    clock,old_commands,_,_,_=read_schedule(model,initial,raw,tracked,protocol)
    new_clock,new_commands,_,_,clipping=read_schedule(model,initial,revised,tracked,protocol)
    if not np.array_equal(clock,new_clock):raise AssertionError('Join changed the source clock')
    outside=(clock[1:]<=t[0]) | (clock[1:]>t[-1])
    # The existing Hermite evaluator can produce sub-ulp roundoff at its
    # mathematical zero endpoint. Protected earlier and later samples remain
    # byte identical; the endpoint itself is checked to floating precision.
    join_end=np.isclose(clock[1:],t[-1],rtol=0,atol=1e-12)
    if (mode=='bridge' or h!=b) and not np.allclose(old_commands[join_end],new_commands[join_end],rtol=0,atol=1e-12):
        raise AssertionError('Join did not return to its chosen endpoint')
    other=[i for i in range(model.nu) if i not in ids]
    if not np.array_equal(old_commands[outside],new_commands[outside]) or not np.array_equal(old_commands[:,other],new_commands[:,other]):
        raise AssertionError('Join changed protected neighboring controls')
    if not np.array_equal(raw['qpos'],revised['qpos']) or not np.array_equal(raw['qvel'],revised['qvel']):
        raise AssertionError('Command-only join changed the reference pose or passive motion')
    near=[float(t[0]),float(t[-1])]
    prev_report=audit(model,clock,old_commands,initial.ctrl,phases=phases,window_s=near,
        actuators=[table[i]['actuator'] for i in ids],limit=2)
    next_report=audit(model,clock,new_commands,initial.ctrl,phases=phases,window_s=near,
        actuators=[table[i]['actuator'] for i in ids],limit=2,edits=plan)
    return dict(mode=mode,resolved_window_s=near,hold_through_s=float(times[h]) if h is not None else None,
        edits=plan,before=prev_report,after=next_report,clipping=clipping,
        unchanged_other_drives_and_protected_prefix_suffix=True,source_pose_and_clock_unchanged=True,
        physics_steps=0,owner_choice_required='Use these proposed edits on the exact selected parent in rehearsal or real probe. A continuous command is not proof of maintained material contact, support or humanlike motion. Verify named grasp/load and source/245 across both nodes.')


def compact(report):
    """Keep the inline decision card short; full values are available on demand."""
    if report.get('status')!='measured_command_continuity':return report
    out={k:report[k] for k in ('status','basis','physics_steps','clock_s')}
    seen={}
    for key,n in (('ranked_local_changes',2),('source_boundary_changes',1),('edited_boundary_changes',1)):
        out[key]=[]
        for r in report[key][:n]:
            segment=(r['before_s'],r['after_s'])
            annotations={k:r[k] for k in ('near_source_boundaries','edit_edge') if k in r}
            if segment in seen:
                seen[segment].update(annotations)
                continue
            value=dict(r,channels=[{k:c[k] for k in ('actuator','group','unit','delta','delta_degrees_or_mm')}
                for c in r['channels'][:4]])
            out[key].append(value);seen[segment]=value
    out['interpretation']=report['interpretation']
    return out


def kinematic(model,trajectory,phases,*,basis='kinematic_reference_joint_samples'):
    """Separate FK reference evidence, never claim actual servo/force tracking."""
    joints=np.asarray(model.actuator_trnid[:,0],int)
    if np.any(joints<0) or len(trajectory['time_s'])<2:return dict(status='insufficient_or_unsupported_joint_samples',physics_steps=0)
    values=np.asarray(trajectory['qpos'])[:,model.jnt_qposadr[joints]]
    out=compact(audit(model,trajectory['time_s'],values[1:],values[0],phases=phases,basis=basis))
    if out.get('status')=='measured_command_continuity':
        out['status']='measured_joint_continuity'
        out['interpretation']='Actual adjacent joint samples on the stated basis. Compare source hand GT and the functional contact group; motion continuity alone does not establish grasp or support.'
    return out


def motion_from_archive(model_path,archive_path,phases):
    import mujoco
    model=mujoco.MjModel.from_binary_path(str(model_path))
    with np.load(archive_path,allow_pickle=False) as z:
        time=z['time_s']; qpos=z['qpos']
        if 'reference_source_time_s' in z and z['reference_source_time_s'].shape==time.shape:
            time=z['reference_source_time_s']
        trajectory=dict(time_s=time,qpos=qpos)
    return kinematic(model,trajectory,phases,basis='measured_mujoco_joint_samples')
