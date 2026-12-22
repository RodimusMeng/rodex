"""Compose existing material-patch fits with independent aperture/arrival/closure.
All task regions, phases and entry directions are supplied by the current agent.
"""
from pathlib import Path
import json,hashlib,numpy as np
from scipy.spatial.transform import Rotation

def compose(request,output,*,phase,entry_vector_object,withdraw_up_m=0.):
 import mujoco
 import region_grasp_host
 expected=Path(request['library'])/'code/region_grasp_host.py'
 if Path(region_grasp_host.__file__).resolve()!=expected.resolve():raise ValueError('Mutation module identity differs from the frozen requested library: '+str(region_grasp_host.__file__))
 apply=region_grasp_host.apply
 from agent_retarget.retarget.robot_binding import hands
 r=json.loads(json.dumps(request));out=Path(output);out.mkdir(exist_ok=False);s=r['specification'];root=Path(r['prepared']);m=mujoco.MjModel.from_binary_path(str(root/'model.mjb'));d=mujoco.MjData(m);h=hands(m)[s['hand']];js=h['wrist_joints']+h['finger_joints'];qa=m.jnt_qposadr[js];body=next(x['body_id']for x in json.loads((root/'BINDINGS.json').read_text())if x['object_id']==s['object_id']);a=np.load(root/'reference.npz');t0,clear,pre,entry,close=map(float,phase)
 if not 0<=t0<clear<pre<entry<close<=a['time_s'][-1]:raise ValueError('Ordered precontact clearance, aperture, arrival and closure clocks required')
 sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 def fit(name,rr):
  p=out/name;p.mkdir();rr['anchor_only']=True;rr['input_sha256']={str(f):sha(f)for f in [root/'model.mjb',root/'reference.npz',root/'INITIALIZATION.npz',Path(rr['source'])/'BUNDLE.json',Path(rr['source_plan_path'])]};(p/'REQUEST.json').write_text(json.dumps(rr,indent=2));return apply(p/'REQUEST.json')['chosen']
 closed=fit('closed_anchor',json.loads(json.dumps(r)));cq=np.array(closed['qpos']);op=json.loads(json.dumps(r));op['specification']['material_gap_m']=.004;op['specification']['minimum_object_clearance_m']=.002;op['specification']['aperture_sweep_offsets_object_m']=(np.linspace(0.,1.,5)[:,None]*np.asarray(entry_vector_object,float)).tolist();op['specification']['aperture_clearance_weight']=2.;op['specification']['posture_seed_joints_rad']=[{m.joint(j).name:float(v)for j,v in zip(js,cq[qa])if m.joint(j).name in s['allowed_joints']}];op['specification']['closed_joint_targets_rad']={m.joint(j).name:float(cq[m.jnt_qposadr[j]])for j in h['finger_joints']if m.joint(j).name in s['allowed_joints']};op['specification']['closed_joint_weights']={n:.03 for n in op['specification']['closed_joint_targets_rad']};opened=fit('open_anchor',op);oq=np.array(opened['qpos'])
 def rel(q):
  d.qpos[:]=q;mujoco.mj_fwdPosition(m,d);R=d.xmat[body].reshape(3,3);return R.T@(d.site_xpos[h['site']]-d.xpos[body]),R.T@d.site_xmat[h['site']].reshape(3,3)
 cp,cR=rel(cq);ap,aR=rel(oq);v=np.array(entry_vector_object,float)
 if v.shape!=(3,)or not np.isfinite(v).all():raise ValueError('Explicit object-frame entry standoff in meters required')
 air=ap+v;s['phase']=dict(start_s=t0,pregrasp_s=pre,closure_s=close);s.pop('palm_approach_waypoints_world_m',None);s['pregrasp_offset_fraction']=[0,0,0];s['pregrasp_rotation_delta_object_rotvec']=[0,0,0];s['open_joint_targets_rad']={m.joint(j).name:float(oq[m.jnt_qposadr[j]])for j in h['finger_joints']if m.joint(j).name in s['allowed_joints']};s['actor_aperture_schedule_s']={actor:dict(open_by_s=pre,close_start_s=entry,closed_by_s=close)for actor in sorted({x['actor']for x in s['contacts']})};s['actor_closure_intervals_s']={};s['palm_path_object']=[dict(time_s=t,position_m=p.tolist(),rotation_matrix=A.tolist())for t,p,A in [(pre,air,aR),(entry,ap,aR),(close,cp,cR)]];s['posture_seed_joints_rad']=[{m.joint(j).name:float(cq[m.jnt_qposadr[j]])for j in js if m.joint(j).name in s['allowed_joints']}]
 k=int(np.argmin(abs(a['time_s']-t0)));d.qpos[:]=a['qpos'][k];mujoco.mj_fwdPosition(m,d);p0=d.site_xpos[h['site']].copy();R0=d.site_xmat[h['site']].reshape(3,3).copy();up=-m.opt.gravity/np.linalg.norm(m.opt.gravity);k=int(np.argmin(abs(a['time_s']-pre)));d.qpos[:]=a['qpos'][k];mujoco.mj_fwdPosition(m,d);R=d.xmat[body].reshape(3,3).copy();p=d.xpos[body].copy();s['approach_world_waypoints']=[dict(time_s=t,position_m=x.tolist(),rotation_matrix=A.tolist())for t,x,A in [(t0,p0,R0),(clear,p0+float(withdraw_up_m)*up,R0),(pre,p+R@air,R@aR)]];r.pop('anchor_only',None)
 p=out/'coordinated_proposal';p.mkdir();r['input_sha256']={str(f):sha(f)for f in [root/'model.mjb',root/'reference.npz',root/'INITIALIZATION.npz',Path(r['source'])/'BUNDLE.json',Path(r['source_plan_path'])]};(p/'REQUEST.json').write_text(json.dumps(r,indent=2));result=apply(p/'REQUEST.json');(out/'COMPOSITION.json').write_text(json.dumps(dict(closed_anchor=str(out/'closed_anchor'),open_anchor=str(out/'open_anchor'),phase_s=phase,entry_vector_object_m=v.tolist(),opened_gap_m=.004,actual_trial_run=False,model_or_physics_changed=False,GT_used=False),indent=2));return p
