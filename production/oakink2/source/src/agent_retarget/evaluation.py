"""Independent evaluator: no imports from agent decisions or reward presets."""
import json
import numpy as np
from .common import ROOT, digest, dump

PROTOCOL_PATH=ROOT/'configs/protocol.json'

def checked_step(model, data):
    """MuJoCo may auto-reset to finite state on numerical failure; reject that reset."""
    import mujoco
    kinds=[mujoco.mjtWarning.mjWARN_BADQPOS,mujoco.mjtWarning.mjWARN_BADQVEL,mujoco.mjtWarning.mjWARN_BADQACC]
    before=float(data.time)
    warnings=[int(data.warning[k].number) for k in kinds]
    if model.ntext:
        from .scene_init.mechanisms import model_runtime
        model_runtime(model)(data)
    mujoco.mj_step(model,data)
    finite=all(np.isfinite(getattr(data,k)).all() for k in ('qpos','qvel','qacc'))
    grew=any(int(data.warning[k].number)>n for k,n in zip(kinds,warnings))
    continuous=np.isclose(float(data.time),before+model.opt.timestep,atol=1e-9,rtol=0)
    if not finite or grew or not continuous:
        raise FloatingPointError(f'Invalid integration: time {before} -> {data.time}, finite={finite}, numerical_warning={grew}')

def rotation_error_deg(a,b):
    a=np.asarray(a); b=np.asarray(b)
    a=a/np.linalg.norm(a,axis=-1,keepdims=True)
    b=b/np.linalg.norm(b,axis=-1,keepdims=True)
    return np.degrees(2*np.arccos(np.clip(np.abs(np.sum(a*b,axis=-1)),0,1)))

def quaternion_matrix(q):
    q=np.asarray(q);q=q/np.linalg.norm(q,axis=-1,keepdims=True)
    w,x,y,z=np.moveaxis(q,-1,0)
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
       2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
       2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],axis=-1).reshape(q.shape[:-1]+(3,3))

def evaluate_arrays(actual, reference, initial, diagnostics, dt, points):
    protocol=json.loads(PROTOCOL_PATH.read_text())
    actual=np.asarray(actual); reference=np.asarray(reference)
    expected=len(reference); n=min(len(actual),expected)
    if n==0 or not np.all(np.isfinite(actual)):
        raise ValueError('Empty/nonfinite trajectory; runner must record an execution failure')
    actual=actual[:n]; ref=reference[:n]
    pos=np.linalg.norm(actual[:,-7:-4]-ref[:,-7:-4],axis=1)
    rot=rotation_error_deg(actual[:,-4:],ref[:,-4:])
    ra=quaternion_matrix(actual[:,-4:])
    rr=quaternion_matrix(ref[:,-4:])
    pa=np.einsum('tij,kj->tki',ra,points)+actual[:,-7:-4,None].transpose(0,2,1)
    pr=np.einsum('tij,kj->tki',rr,points)+ref[:,-7:-4,None].transpose(0,2,1)
    add=np.linalg.norm(pa-pr,axis=2).mean(axis=1)
    threshold=protocol['tracking']
    bad=(pos>threshold['position_m'])|(rot>threshold['rotation_deg'])
    first=int(np.flatnonzero(bad)[0]) if np.any(bad) else n
    # An early-terminated tail earns zero area, not an artificially good average.
    auc=float(np.clip(1-add/threshold['add_auc_max_m'],0,1).sum()/expected)
    lift=float(actual[-1,-5]-initial[-5])
    final_error=float(pos[-1])
    complete=n==expected
    physical=(diagnostics['finite'] and diagnostics['object_actuators']==0
      and diagnostics['max_penetration_m']<=protocol['physical']['max_penetration_m']
      and diagnostics['joint_limit_violation_max']<=protocol['physical']['joint_limit_tolerance_rad'])
    task=complete and lift>=protocol['success']['lift_m'] and final_error<=protocol['success']['final_position_m']
    success=bool(task and physical)
    return {'protocol':protocol['version'],'protocol_sha256':digest(PROTOCOL_PATH),
      'expected_steps':expected,'observed_steps':n,'coverage':n/expected,
      'spider_lift_success':bool(task),'physical_valid':bool(physical),'task_success':success,
      'tracking_complete_15cm_40deg':bool(complete and first==expected),
      'strict_success':bool(success and first==expected),
      'first_tracking_failure_step':first if first<expected else None,
      'tracking_progress':first/expected,'position_mean_m':float(pos.mean()),
      'position_p95_m':float(np.percentile(pos,95)),'rotation_mean_deg':float(rot.mean()),
      'rotation_p95_deg':float(np.percentile(rot,95)), 'final_position_m':final_error,
      'lift_m':lift,'mesh_vertex_add_mean_m':float(add.mean()),'mesh_vertex_add_auc_0_10m':auc,
      'add_definition':'256 deterministically sampled MuJoCo object mesh vertices, equal correspondences; no symmetry alignment',
      'jpe_deg':None,'rpe_m':None,'not_applicable':{'jpe_deg':'single rigid object, no articulated object joint','rpe_m':'only one manipulated object'},
      'diagnostics':diagnostics,
      'stage_completion':{'lift_10cm':lift>=.1,'final_target_10cm':final_error<=.1,'full_horizon':complete}}

def object_geometry(model, data):
    import mujoco
    joints=np.flatnonzero((model.jnt_type==mujoco.mjtJoint.mjJNT_FREE)&(model.jnt_qposadr==model.nq-7))
    if len(joints)!=1: raise ValueError('This adapter requires exactly one final free object joint')
    body=int(model.jnt_bodyid[joints[0]])
    gids=np.flatnonzero(model.geom_bodyid==body)
    points=[]
    for gid in gids:
        mid=model.geom_dataid[gid]
        if model.geom_type[gid]!=mujoco.mjtGeom.mjGEOM_MESH or mid<0: continue
        verts=model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid]+model.mesh_vertnum[mid]]
        world=verts@data.geom_xmat[gid].reshape(3,3).T+data.geom_xpos[gid]
        points.append((world-data.xpos[body])@data.xmat[body].reshape(3,3))
    if not points: raise ValueError('Object mesh vertices are required for ADD')
    points=np.unique(np.concatenate(points),axis=0)
    points=points[np.linspace(0,len(points)-1,min(256,len(points))).astype(int)]
    return body,set(map(int,gids)),points

def execute_and_record(model, q0, v0, u0, controls, reference, output, *, controller=None, upstream_numerical_failure=None):
    import mujoco
    import time
    data=mujoco.MjData(model); data.qpos[:]=q0; data.qvel[:]=v0; data.ctrl[:]=u0
    # Match SPIDER setup_env's one initialization step, identical for every method.
    checked_step(model,data); mujoco.mj_forward(model,data)
    initial=data.qpos.copy()
    body,gids,points=object_geometry(model,data)
    object_actuators=0
    for aid in range(model.nu):
        jid=int(model.actuator_trnid[aid,0])
        if model.actuator_trntype[aid]==mujoco.mjtTrn.mjTRN_JOINT and jid>=0 and model.jnt_bodyid[jid]==body:
            object_actuators+=1
    if model.neq: # Object welds invalidate unassisted execution.
        for i in range(model.neq):
            if data.eq_active[i] and body in (model.eq_obj1id[i],model.eq_obj2id[i]):
                raise ValueError('Object equality assistance is active')
    rows={k:[] for k in ['qpos','qvel','ctrl','contact_count','object_contact_force_n','penetration_m','actuator_force','time']}
    max_pen=0.; max_joint=0.; finite=True; saturations=0; initial_time=float(data.time)
    numerical_failure=upstream_numerical_failure; attempted_steps=0
    limited=np.flatnonzero(model.jnt_limited)
    limited=limited[np.isin(model.jnt_type[limited],[mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE])]
    started=time.monotonic()
    for step in range(len(controls)):
        ctrl=controls[step] if controller is None else controller(data,step)
        if not np.all(np.isfinite(ctrl)): finite=False; break
        ctrl=np.array(ctrl,copy=True)
        mask=model.actuator_ctrllimited.astype(bool)
        clipped=np.clip(ctrl[mask],model.actuator_ctrlrange[mask,0],model.actuator_ctrlrange[mask,1])
        saturations+=int(np.count_nonzero(clipped!=ctrl[mask])); ctrl[mask]=clipped
        data.ctrl[:]=ctrl; attempted_steps+=1
        try: checked_step(model,data)
        except FloatingPointError as exc:
            finite=False;numerical_failure=str(exc);break
        if not np.all(np.isfinite(data.qpos)): finite=False; break
        pen=0.; count=0; force=0.
        for ci in range(data.ncon):
            c=data.contact[ci]; pen=max(pen,-float(c.dist))
            other=int(c.geom2) if int(c.geom1) in gids else int(c.geom1)
            if ((int(c.geom1) in gids) != (int(c.geom2) in gids)) and model.geom_bodyid[other]!=0:
                name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,other) or ''
                if 'hand' in name or 'thumb' in name or 'finger' in name or 'pinky' in name:
                    count+=1; wrench=np.zeros(6); mujoco.mj_contactForce(model,data,ci,wrench); force+=np.linalg.norm(wrench[:3])
        if len(limited):
            q=data.qpos[model.jnt_qposadr[limited]]
            max_joint=max(max_joint,float(np.maximum(model.jnt_range[limited,0]-q,q-model.jnt_range[limited,1]).max()))
        max_pen=max(max_pen,pen)
        for k,val in [('qpos',data.qpos.copy()),('qvel',data.qvel.copy()),('ctrl',ctrl),('contact_count',count),('object_contact_force_n',force),('penetration_m',pen),('actuator_force',data.actuator_force.copy()),('time',float(data.time-initial_time))]: rows[k].append(val)
    arrays={k:np.asarray(v) for k,v in rows.items()}
    np.savez_compressed(output/'execution.npz',**arrays,initial_qpos=initial,object_mesh_points=points)
    diag={'finite':bool(finite and not numerical_failure),'object_actuators':object_actuators,'max_penetration_m':max_pen,
          'joint_limit_violation_max':max(0.,max_joint),'control_clipped_values':saturations,
          'contact_frame_fraction':float(np.mean(arrays['contact_count']>0)) if len(rows['qpos']) else 0.,
          'object_contact_force_peak_n':float(arrays['object_contact_force_n'].max()) if len(rows['qpos']) else 0.,
          'actuator_force_peak':float(np.abs(arrays['actuator_force']).max()) if len(rows['qpos']) else 0.,
          'execution_wall_s':time.monotonic()-started,'execution_sim_steps':attempted_steps+1,
          'numerical_failure':numerical_failure,'valid_integrated_steps':len(rows['qpos']),
          'state_reset_per_frame':False,'object_external_force':False,'initialization_steps':1}
    metrics=evaluate_arrays(arrays['qpos'],reference,initial,diag,model.opt.timestep,points)
    dump(output/'metrics.json',metrics)
    return metrics,arrays
