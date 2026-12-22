"""Short optional workbench examples. All object, hand, station and time choices belong to the caller."""
import numpy as np
import mujoco as mj
from agent_retarget.rua import probe_trace as pt, joint_control as jc

def measured_hinge(model, archive, joint_name, source_times_s):
    """Read the named coordinate at the actual nearest recorded source stamps."""
    joint=model.joint(joint_name)
    if model.jnt_type[joint.id]!=mj.mjtJoint.mjJNT_HINGE:
        raise ValueError('Choose the modeled hinge, not the last qpos channel.')
    t,q=pt.pose_samples(archive,nq=model.nq,times_s=source_times_s,source_clock=True)
    return t,q[:,int(model.jnt_qposadr[joint.id])]

def _body_loc(record, oid, point):
    """Coordinates in the compiled body, including the explicit center of mass of this body alone."""
    if point is None:
        return None
    if isinstance(point, str):
        if point != 'com':
            raise ValueError("Use 'com' or a local XYZ in meters.")
        binding = record['binding_by_object'][oid]
        model = record['model']
        i = binding.get('body_id')
        if (binding.get('object_id') != oid or type(i) is not int or not 0 < i < model.nbody
                or not binding.get('body_name') or model.body(i).name != binding['body_name']
                or not model.body_mass[i] > 0):
            raise ValueError('Need a bound body with known mass to use its COM.')
        point = model.body_ipos[i]
    xyz = np.asarray(point)
    if xyz.shape != (3,) or xyz.dtype.kind not in 'fiu' or not np.isfinite(xyz).all():
        raise ValueError('Use one finite local XYZ in meters.')
    return xyz.astype(float)

def _tracked_peak(record, oid, other, ids, row, include_world, point, other_point):
    from scipy.spatial.transform import Rotation
    first = _body_loc(record, oid, point)
    second = _body_loc(record, other, other_point)
    gt = record['gt']
    def rot(x):
        return Rotation.from_quat(x[:,[4,5,6,3]])
    def positions(obj, local, kind):
        if local is None:
            return obj[kind+'_xyz_wxyz'][ids,:3]
        body = obj[kind+'_body_xyz_wxyz'][ids]
        return body[:,:3] + rot(body).apply(local)
    def displacement(kind):
        a,b = gt['objects'][oid],gt['objects'][other]
        world = positions(a,first,kind) - positions(b,second,kind)
        # A point uses body-local coordinates. Reporting axes stay in the GT counterpart frame.
        return world,rot(b[kind+'_xyz_wxyz'][ids]).inv().apply(world)
    actual,local = displacement('actual')
    target,goal = displacement('target')
    correction = goal-local
    error = np.linalg.norm(correction,axis=1)
    if not np.isfinite(error).all():
        raise ValueError('Missing measured or target pose in the selected window.')
    i = np.argmax(error)
    k = ids[i]
    def spec(p,loc):
        if p is None:return {'frame':'source_origin'}
        return {'frame':'body_com' if isinstance(p,str) else 'body_point','local_m':loc.tolist()}
    peak=dict(time_s=float(gt['time_s'][k]),position_error_m=float(error[i]),
              rotation_error_deg=float(row['rotation_error_deg'][k]),
              correction_in_counterpart_m=correction[i].tolist(),
              object_point=spec(point,first),counterpart_point=spec(other_point,second))
    if include_world:
        world=target[i]-actual[i]
        peak.update(world_relative_error_m=float(np.linalg.norm(world)),correction_in_world_m=world.tolist())
    return peak

def relative_peak(record, object_id, counterpart, window_s, *, include_world=False, body_point_m=None, other_body_point_m=None):
    """Registered GT origins by default. For a recorded_draft choose either body's local XYZ (m) or 'com'.
    The same material point is used for measured and target poses. Output axes are the counterpart's GT axes.
    include_world returns the simultaneous world correction at the same sample, not a separate peak.
    """
    gt=record['gt']
    row=gt['relative_pairs'][object_id,counterpart]
    t=gt['time_s'];lo,hi=window_s
    ids=np.flatnonzero((lo<=t)&(t<=hi))
    if object_id==counterpart or not ids.size or lo<t[0]-1e-8 or hi>t[-1]+1e-8:
        raise ValueError('Choose distinct registered objects within this measured archive.')
    if body_point_m is not None or other_body_point_m is not None:
        return _tracked_peak(record,object_id,counterpart,ids,row,include_world,body_point_m,other_body_point_m)
    k=ids[np.argmax(row['position_error_m'][ids])]
    peak=dict(time_s=float(t[k]),position_error_m=float(row['position_error_m'][k]),
                rotation_error_deg=float(row['rotation_error_deg'][k]),
                correction_in_counterpart_m=row['translation_m'][k].tolist())
    if include_world:
        # The same released origins, at the same instant. World displacement
        # differs from the relative pose when the counterpart is rotating.
        a=gt['objects'][object_id];b=gt['objects'][counterpart]
        def delta(kind):
            key=kind+'_xyz_wxyz'
            return a[key][k,:3]-b[key][k,:3]
        world=delta('target')-delta('actual')
        peak.update(world_relative_error_m=float(np.linalg.norm(world)),
                    correction_in_world_m=world.tolist())
    return peak

def body_load(record, object_id, body_name, window_s):
    """Use pt.recorded_draft. No new physics. Missing coverage stays unknown."""
    by_object=record.get('hand_loads')
    if by_object is None:return None
    a=by_object[object_id][body_name]
    t=record['measured_time_s'];lo,hi=window_s
    if lo<t[0]-1e-8 or hi>t[-1]+1e-8:raise ValueError('Choose a covered source window.')
    mask=(lo-1e-9<=t)&(t<=hi+1e-9)
    y=a[mask]
    if not len(y) or not np.isfinite(y).all():return None
    return dict(time_s=t[mask],normal_N=y[:,0],force_world_N=y[:,1:4],moment_about_com_Nm=y[:,4:7])

def follow_gt(record,object_id,parent_at,*,side,digits,include_wrist,anchors,window_s,end,fraction=1.,**bounds):
    """For pt.recorded_probe or pt.recorded_draft. parent_at(t) returns chosen parent command vector.
    anchors=[(sample_index, [{hand_geom,local_m,object_local_m?}, ...]),...]. Without object_local_m
    use the measured hand–object relation at that sample. Include it to carry a witnessed grip forward.
    """
    if type(include_wrist) is not bool:
        raise ValueError('Specify a boolean include_wrist for the selected hand.')
    m=record['model'];gt=record['gt']['objects'][object_id]
    names=jc.hand_actuator_names(m,side,digits=digits,include_wrist=include_wrist)
    rows=[]
    for k,stations in anchors:
        t=float(record['time_s'][k])
        fit=jc.gt_material_correction(m,record['qpos'][k],parent_at(t),gt,k,actuators=names,
                                      stations=stations,fraction=fraction,**bounds)
        if fit['linearized_residual_norm_m']>fit['weighted_residual_norm_m']+1e-8:
            return [],fit
        rows.append(dict(target_time_s=t,**fit))
    return jc.compose_anchor_edits(rows,window_s,missing='retain',end=end),rows


def selected_parent(model, reference='/inputs/compiled_reference.npz', initialization='/inputs/compiled_INITIALIZATION.npz'):
    """Use mounted reference and reset of the same control parent. For retained parents pass their exact mounts."""
    from agent_retarget.rua.native_initial_boundary import reference_commands
    with np.load(reference,allow_pickle=False) as z:
        t=z['time_s'].ravel()
        u=reference_commands(model,z,initialization)
    if u.shape!=(len(t),model.nu) or not len(t) or not np.isfinite(t).all() or (np.diff(t)<=0).any():
        raise ValueError('Select a matching control parent and monotonic clock.')
    def parent_at(time_s):
        if not t[0]-1e-8<=time_s<=t[-1]+1e-8:raise ValueError('Outside the selected parent clock.')
        return np.array([np.interp(time_s,t,u[:,j]) for j in range(model.nu)])
    return parent_at


def probe_station_reader(record, result_path, *, object_id, side):
    """Return exact measured events plus a reader. Caller chooses the loaded contacts to keep."""
    from pathlib import Path
    from agent_retarget.common import digest
    from scipy.spatial.transform import Rotation
    path=Path(result_path);contacts=path.with_name(path.name.removesuffix('result.json')+'contact_events.npz')
    if side not in ('left','right') or digest(contacts)!=record['trace']['contact_events']['sha256']:
        raise ValueError('Choose the acting hand and exact measured contacts from this probe.')
    events=pt.contact_series(contacts)
    model=record['model'];world=record['gt']['objects'][object_id]['actual_xyz_wxyz']
    data=mj.MjData(model)
    def material_point(event):
        if not 0<=event<len(events['sample']) or str(events['object_id'][event])!=object_id:
            raise ValueError('Choose an event on the registered object.')
        if not str(events['group'][event]).startswith(side+'_') or not events['normal_force_n'][event]>0:
            raise ValueError('Choose an actual loaded hand contact.')
        t=events['event_time_s'][event];k=int(np.searchsorted(record['time_s'],t))
        if k>=len(world) or record['time_s'][k]!=t:raise ValueError('Contact is outside the mounted pose samples.')
        geom=int(events['other_geom_id'][event]);point=events['position_world_m'][event]
        data.qpos[:]=record['qpos'][k];mj.mj_fwdPosition(model,data)
        local=data.geom_xmat[geom].reshape(3,3).T@(point-data.geom_xpos[geom])
        obj=Rotation.from_quat(world[k,[4,5,6,3]]).inv().apply(point-world[k,:3])
        return k,dict(hand_geom=model.geom(geom).name,local_m=local.tolist(),object_local_m=obj.tolist())
    return events,material_point


from scipy.spatial.transform import Rotation as _R

def _body_series(record,*ids):
    gt=record.get('gt',record)
    t=np.asarray(gt['time_s'],float)
    if len(set(ids))!=len(ids) or t.ndim!=1 or t.size==0 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Choose distinct objects and a finite increasing source clock.')
    poses=[]
    for oid in ids:
        for tag in ('actual','target'):
            row=np.asarray(gt['objects'][oid][tag+'_body_xyz_wxyz'],float)
            if row.shape!=(t.size,7) or not np.isfinite(row).all():
                raise ValueError('Use same-clock registered body poses.')
            poses.append((row[:,:3],_R.from_quat(row[:,[4,5,6,3]])))
    return t,poses

def directed_station(record,object_id,*,axis_body,station_body_m):
    """Axis swing ignores roll. Also return full body rotation and the same material station's world error."""
    t,((x,r),(y,q))=_body_series(record,object_id)
    a=np.asarray(axis_body,float);p=np.asarray(station_body_m,float)
    if a.shape!=(3,) or p.shape!=(3,) or not np.isfinite([a,p]).all() or not 0<np.linalg.norm(a)<np.inf:
        raise ValueError('Use a nonzero body axis and a finite body-local station in metres.')
    a=a/np.linalg.norm(a)
    u,v=r.apply(a),q.apply(a)
    angle=np.arctan2(np.linalg.norm(np.cross(u,v),axis=1),(u*v).sum(1))
    delta=y+q.apply(p)-x-r.apply(p)
    return dict(time_s=t,axis_error_deg=np.degrees(angle),full_rotation_error_deg=np.degrees((q*r.inv()).magnitude()),
                target_minus_actual_world_m=delta,station_error_m=np.linalg.norm(delta,axis=1))

def signed_pair_yaw(record,object_id,counterpart,*,min_projection=1e-6):
    """Project object's +X on counterpart XY, positive about counterpart +Z. Wrapped residual is actual minus target.
    Uses each sample's counterpart, not a constant world marker. Does not infer turns across missing samples.
    """
    t,((_,a),(_,b),(_,c),(_,d))=_body_series(record,object_id,counterpart)
    if not 0<min_projection<=1:raise ValueError('Choose a positive projection bound through one.')
    def component(op,base):
        v=base.inv().apply(op.apply([1.,0.,0.]))[:,:2]
        size=np.linalg.norm(v,axis=1)
        y=np.arctan2(v[:,1],v[:,0]);y[size<min_projection]=np.nan
        return y,size
    actual,pa=component(a,c);target,pt=component(b,d)
    return dict(time_s=t,actual_deg=np.degrees(actual),target_deg=np.degrees(target),
                actual_minus_target_deg=(np.degrees(actual-target)+180.)%360.-180.,
                min_projection=np.minimum(pa,pt),valid=np.isfinite(actual)&np.isfinite(target))

def shared_lead(record,object_id,counterpart,*,window_s,fade_s,max_lead_s,max_rate_change,
                sigma_s,velocity_floor_m_s=.035,angle_weight_m=.06,partner_weight=1.25,relative_weight=.65):
    """Optional monotone retiming from common position lag. No automatic hand choice, control edits or physics.
    Use uniform samples in the chosen span. Preserve a shorter terminal tick. No extrapolation.
    """
    from scipy.ndimage import gaussian_filter1d
    t,((x,a),(y,b),(p,c),(q,d))=_body_series(record,object_id,counterpart)
    lo,hi=window_s
    pars=[lo,hi,fade_s,max_lead_s,max_rate_change,sigma_s,velocity_floor_m_s,angle_weight_m,partner_weight,relative_weight]
    if (not np.isfinite(pars).all() or not t[0]-1e-9<=lo<hi<=t[-1]+1e-9
        or min(fade_s,max_lead_s,sigma_s,velocity_floor_m_s)<=0 or not 0<max_rate_change<1 or min(pars[-3:])<0):
        raise ValueError('Choose a measured window, positive time scales and a speed-change bound in (0,1).')
    clock=t
    first,last=np.searchsorted(t,lo-1e-9),np.searchsorted(t,hi+1e-9,side='right')
    if last-first<3:raise ValueError('Select at least three observations.')
    if abs(t[first]-lo)<=1e-9:lo=t[first]
    if abs(t[last-1]-hi)<=1e-9:hi=t[last-1]
    # A recorded trajectory can legitimately finish between regular control ticks.
    # Keep that exact endpoint in the result and exclude just the short tick from the fit.
    if last==len(t) and t[-1]-t[-2]<t[first+1]-t[first]-1e-9:last-=1
    if last-first<3:raise ValueError('Select at least three regular observations.')
    covered=slice(first,last)
    t=clock[covered];h=np.diff(t)
    if not np.allclose(h,h[0],atol=1e-9,rtol=1e-8):raise ValueError('Use uniform source samples within the selected span.')
    if sigma_s>hi-lo:raise ValueError('Choose a smoothing scale within the local interval.')
    x,a,y,b,p,c,q,d=(v[covered] for v in (x,a,y,b,p,c,q,d))
    def smooth(v,mult=1):
        return gaussian_filter1d(v,sigma_s*mult/h[0],axis=0)
    rx=c.inv().apply(x-p);ry=d.inv().apply(y-q)
    vx,vp,vr=(np.gradient(smooth(v),t,axis=0) for v in (x,p,rx))
    omega=smooth((a[1:]*a[:-1].inv()).as_rotvec()/h[:,None])
    w=np.vstack((omega,omega[-1]))
    v=np.hstack((vx,partner_weight*vp,relative_weight*vr,angle_weight_m*w))
    e=np.hstack((y-x,partner_weight*(q-p),relative_weight*(ry-rx),angle_weight_m*(b*a.inv()).as_rotvec()))
    raw=(e*v).sum(1)/(velocity_floor_m_s**2+(v*v).sum(1))
    both=((vx*(y-x)).sum(1)>0)&((vp*(q-p)).sum(1)>0)
    both&=(np.linalg.norm(vx,axis=1)>1e-9)&(np.linalg.norm(vp,axis=1)>1e-9)&(t>lo)&(t<hi)
    z=np.clip(np.minimum(t-lo,hi-t)/fade_s,0.,1.)
    lead=np.minimum(smooth(np.clip(raw,0.,max_lead_s)*both,2)*z*z*(3-2*z),np.maximum(0.,hi-t))
    lead[~both]=0.
    lag=np.zeros_like(clock)
    active=np.zeros_like(clock,dtype=bool)
    lag[covered]=lead;active[covered]=both
    lag*=min(1.,max_rate_change/max(1e-12,np.max(abs(np.diff(lag)/np.diff(clock)))))
    return dict(time_s=clock,shared_motion=active,lead_s=lag,sample_time_s=clock+lag)


def replay_load_intervals(window_s=None, *, object_ids=None, inputs='/inputs',
                          min_contact_N=.001, loaded_N=.002, with_poses=False, sample_times_s=None):
    """Reconstruct summed normal loads at saved independent replay endpoints.
    Select actual_execution.npz. Keys are (object_id, partner category, partner id or geometry).
    Seconds refer to the source clock. Spans join adjacent saved endpoints above loaded_N.
    with_poses adds registered source-object xyz_wxyz world poses on those same rows.
    To inspect isolated instants, supply increasing sample_times_s instead of window_s.
    Each picks its nearest saved row. Sparse output has intervals_s=None, never a dwell claim.
    No inference between samples, about slip or about the solver's full microstep forces.
    Uses ordinary passive scenes with no hidden activations, moving mocap or plugin state.
    """
    from pathlib import Path
    import json
    from agent_retarget.common import digest
    from agent_retarget.rigid_load import RigidLoadScope
    from agent_retarget.contact_observation import contact_groups
    from agent_retarget.scene_init.source_frame_registration import source_pose_observations
    folder=Path(inputs)
    report=json.loads((folder/'actual_EXECUTION.json').read_bytes())
    path=folder/'actual_execution.npz'
    model=folder/'actual_model.mjb'
    if not model.is_file():model=folder/'compiled_model.mjb'
    sig=report.get('input_sha256') or {}
    if (report.get('independently_replayed') is not True or (report.get('replay') or {}).get('verified') is False
            or digest(path)!=sig.get('execution.npz',report.get('execution_sha256'))
            or digest(model)!=sig.get('model.mjb',report.get('model_sha256'))):
        raise ValueError('Use the selected replay, its verified model and the matching execution report.')
    table=folder/'compiled_BINDINGS.json'
    pin=sig.get('BINDINGS.json')
    if pin is not None and digest(table)!=pin:
        raise ValueError('The binding table differs from this execution receipt.')
    if not np.isfinite([min_contact_N,loaded_N]).all() or min(min_contact_N,loaded_N)<0:
        raise ValueError('Specify finite, non-negative force thresholds in N.')
    m=mj.MjModel.from_binary_path(str(model))
    if m.na or m.nmocap or getattr(m,'npluginstate',0):
        raise ValueError('Endpoint reconstruction needs a model without unrecorded actuator, mocap or plugin state.')
    bodies={}; mapping={}
    bindings=json.loads(table.read_bytes())
    for row in bindings:
        if not row.get('body_name'):continue
        oid=row['object_id']
        index=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,row['body_name'])
        if oid in mapping or index<1 or row.get('body_id',index)!=index:
            raise ValueError('Unmatched object identity in the current binding table.')
        mapping[oid]=(index,row)
        for bid in RigidLoadScope(m,index).ids:
            if bid in bodies:raise ValueError('Overlapping rigid body scopes require explicit component separation.')
            bodies[bid]=oid
    chosen=set(mapping) if object_ids is None else ({object_ids} if isinstance(object_ids,str) else set(object_ids))
    if not chosen or chosen-set(mapping):raise ValueError('Select bodies from the matching current binding table.')
    anchors=report.get('initial_source_alignment') or []
    # Legacy native trials recorded initial world position without a quaternion.
    # Only their own execution-sealed protocol can establish the full object mapping.
    has_quat=['episode_quaternion_world_wxyz' in a for a in anchors]
    legacy_xyz=bool(anchors) and not any(has_quat)
    if any(has_quat) and not all(has_quat):
        raise ValueError('Incomplete orientation records in the selected execution.')
    if legacy_xyz:
        protocol=folder/'actual_protocol.json'
        if (not protocol.is_file() or digest(protocol)!=sig.get('protocol.json') or
                json.loads(protocol.read_bytes()).get('object_bindings')!=bindings):
            raise ValueError('An older replay needs its own sealed protocol and matching object bindings.')
    fields=('reference_source_time_s','qpos','qvel','ctrl')
    try:a=pt.load_arrays(path,*(('initial_integration_state',)+fields if anchors else fields))
    except KeyError:
        a=pt.load_arrays(path,*fields)  # legacy archive without the saved initial solver state
    initial=a.pop('initial_integration_state',None)
    if legacy_xyz and initial is None:
        raise ValueError('The older replay lacks the initial integration state needed to verify registered positions.')
    if anchors and initial is not None:
        # Compare in the original registered object frames. Native origins can legitimately differ.
        spec=mj.mjtState.mjSTATE_INTEGRATION
        if initial.shape!=(mj.mj_stateSize(m,spec),) or not np.isfinite(initial).all():
            raise ValueError('The selected replay does not have the expected initial integration state.')
        first=mj.MjData(m)
        mj.mj_setState(m,first,initial,spec)
        mj.mj_kinematics(m,first)
        keys=[r['object_id'] for r in anchors]
        if len(set(keys))!=len(keys) or not set(keys)<=mapping.keys():
            raise ValueError('The binding table lacks a unique tracked object from this replay.')
        ids,rows=zip(*(mapping[k] for k in keys))
        seen=source_pose_observations(np.column_stack((first.xpos[list(ids)],first.xquat[list(ids)])),rows)
        for obs,row in zip(seen,anchors):
            xyz=np.asarray(row.get('episode_position_world_m'),dtype=float)
            if xyz.shape!=(3,) or not np.allclose(obs[:3],xyz,rtol=0,atol=1e-7):
                raise ValueError('Object identity or registered initial position differs from the selected replay.')
            if legacy_xyz:continue
            rot=np.asarray(row['episode_quaternion_world_wxyz'],dtype=float)
            if (rot.shape!=(4,) or not any(np.allclose(obs[3:],q,rtol=0,atol=1e-7)for q in (rot,-rot))):
                raise ValueError('Object identity or registered initial frame differs from the selected replay.')
    clock=a['reference_source_time_s']
    if (clock.ndim!=1 or not len(clock) or not np.all(np.diff(clock)>0)
            or any(not np.isfinite(v).all() for v in a.values())
            or any(a[k].shape!=(len(clock),width) for k,width in [('qpos',m.nq),('qvel',m.nv),('ctrl',m.nu)])):
        raise ValueError('Need one position, velocity and drive vector per increasing source timestamp.')
    if sample_times_s is not None:
        requested=np.asarray(sample_times_s,dtype=float)
        if (window_s is not None or requested.ndim!=1 or not requested.size or
                not np.isfinite(requested).all() or (np.diff(requested)<=0).any() or
                requested[0]<clock[0]-1e-9 or requested[-1]>clock[-1]+1e-9):
            raise ValueError('Use one increasing list of source seconds inside the measured clock, or one window.')
        lo,hi=requested[0],requested[-1]
    else:lo,hi=window_s if window_s is not None else (clock[0],clock[-1])
    if not np.isfinite([lo,hi]).all() or lo>hi:raise ValueError('Invalid source interval.')
    # Match the existing body_load convention for nanosecond roundoff on source timestamps.
    if sample_times_s is None:
        use=np.flatnonzero((clock>=lo-1e-9)&(clock<=hi+1e-9))
    else:
        right=np.searchsorted(clock,requested).clip(0,len(clock)-1)
        left=np.maximum(right-1,0)
        use=np.where(np.abs(requested-clock[left])<=np.abs(clock[right]-requested),left,right)
        if (np.diff(use)<=0).any():raise ValueError('Two requested times map to the same stored row. Use distinct samples.')
    if not len(use):raise ValueError('No saved endpoint in selected interval.')
    t=clock[use]; groups=contact_groups(m); d=mj.MjData(m); f=np.empty(6); rows={}
    if with_poses:
        if pin is None and not legacy_xyz and (initial is None or not chosen<={r['object_id']for r in anchors}):
            raise ValueError('Use replay bindings verified for every requested pose.')
        selected=sorted(chosen)
        bodies_at,table_rows=zip(*(mapping[oid] for oid in selected))
        indexes=list(bodies_at);poses=np.empty((len(t),len(indexes),7))
    for k,n in enumerate(use):
        d.qpos[:]=a['qpos'][n]; d.qvel[:]=a['qvel'][n]; d.ctrl[:]=a['ctrl'][n]
        mj.mj_forward(m,d)
        if with_poses:
            poses[k,:,:3]=d.xpos[indexes]
            poses[k,:,3:]=d.xquat[indexes]
        for j,c in enumerate(d.contact):
            g,h=map(int,c.geom); left=bodies.get(m.geom_bodyid[g]); right=bodies.get(m.geom_bodyid[h])
            if left==right or (left not in chosen and right not in chosen):continue
            mj.mj_contactForce(m,d,j,f)
            if not np.isfinite(f[0]):raise ValueError('Invalid reconstructed normal force.')
            if f[0]<min_contact_N:continue
            for item,other,z in ((left,right,h),(right,left,g)):
                if item not in chosen:continue
                peer=('object',other) if other is not None else (groups[z],(m.geom(z).name or 'geom')+'#'+str(z))
                key=(item,*peer)
                if key not in rows:rows[key]=np.zeros(len(t))
                rows[key][k]+=f[0]
    spans={}
    if sample_times_s is not None:spans=None
    for key,forces in rows.items() if spans is not None else ():
        ix=np.flatnonzero(forces>loaded_N)
        spans[key]=[(float(t[j[0]]),float(t[j[-1]])) for j in np.split(ix,np.flatnonzero(np.diff(ix)>1)+1) if len(j)]
    coverage=dict(requested_s=[float(lo),float(hi)],sampled_s=[float(t[0]),float(t[-1])],
                  archive_s=[float(clock[0]),float(clock[-1])],samples=len(t),
                  outside_archive=bool(lo<clock[0]-1e-9 or hi>clock[-1]+1e-9),endpoints_only=True)
    if sample_times_s is not None:
        coverage.update(sample_times_s=requested.tolist(),full_window=False)
    result=dict(source_time_s=t,normal_N=rows,intervals_s=spans,basis='reconstructed_endpoint_normal',
                coverage=coverage,min_contact_N=min_contact_N,loaded_N=loaded_N)
    if with_poses:
        observed=source_pose_observations(poses,table_rows)
        if not np.isfinite(observed).all():raise ValueError('Non-finite object pose in the requested interval.')
        result['actual_xyz_wxyz']={oid:observed[:,i]for i,oid in enumerate(selected)}
    return result

