"""Realize a reviewed native acquisition in the currently observed object frame.

Only an operating hand's six wrist axes are localized. Fingers retain the
reviewed path. Actual contacts gate acquisition; bounded source motion provides
transport lead after capture. No object state, force, gain or mesh is edited.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

class Policy:
 def __init__(self,m,raw,q,clock,bindings,c):
  import mujoco
  from agent_retarget.retarget.robot_binding import hands
  self.m,self.q,self.clock,self.c=m,q,clock,c
  self.h=hands(m)[c['hand']];self.body=next(x['body_id'] for x in bindings if x['object_id']==c['object_id'])
  self.js=np.array(self.h['wrist_joints']);self.qa=m.jnt_qposadr[self.js];self.va=m.jnt_dofadr[self.js]
  self.acts=np.array([next(a for a in range(m.nu) if int(m.actuator_trnid[a,0])==j) for j in self.js])
  self.alljs=np.array(self.h['wrist_joints']+self.h['finger_joints']);self.allqa=m.jnt_qposadr[self.alljs]
  self.allacts=np.array([next(a for a in range(m.nu) if int(m.actuator_trnid[a,0])==j) for j in self.alljs])
  self.subtree=set()
  for b in range(m.nbody):
   p=b
   while p and p!=self.body:p=int(m.body_parentid[p])
   if p==self.body:self.subtree.add(b)
  self.ref=mujoco.MjData(m);self.obs=mujoco.MjData(m);self.fit=mujoco.MjData(m)
  self.rows=[];self.capture=None;self.contact_since=None;self.last=None;self.anchor=float(c['acquisition_time_s'])
 def goal(self,actual_q,t,transport=False):
  import mujoco
  m=self.m
  k=min(int(np.searchsorted(self.clock,t)),len(self.q)-1)
  self.ref.qpos[:]=self.q[k];mujoco.mj_fwdPosition(m,self.ref)
  rp=self.ref.xpos[self.body].copy();rR=self.ref.xmat[self.body].reshape(3,3).copy()
  localp=rR.T@(self.ref.site_xpos[self.h['site']]-rp)
  localR=rR.T@self.ref.site_xmat[self.h['site']].reshape(3,3)
  self.obs.qpos[:]=actual_q;mujoco.mj_fwdPosition(m,self.obs)
  ap=self.obs.xpos[self.body].copy();aR=self.obs.xmat[self.body].reshape(3,3).copy()
  leadp=np.zeros(3);leadR=np.eye(3)
  if transport:
   j=min(int(np.searchsorted(self.clock,t+float(self.c.get('transport_lookahead_s',.06)))),len(self.q)-1)
   self.ref.qpos[:]=self.q[j];mujoco.mj_fwdPosition(m,self.ref)
   leadp=self.ref.xpos[self.body]-rp;cap=float(self.c.get('maximum_translation_lead_m',.015));leadp*=min(1.,cap/max(np.linalg.norm(leadp),1e-12))
   rv=Rotation.from_matrix(self.ref.xmat[self.body].reshape(3,3)@rR.T).as_rotvec();rv*=min(1.,.12/max(np.linalg.norm(rv),1e-12));leadR=Rotation.from_rotvec(rv).as_matrix()
  if transport and self.c.get('accumulate_observed_source_transport',False):
   # Register once at capture, then preserve the accumulated observed source
   # displacement/rotation. Reanchoring every tick erases an intended lift/roll.
   if not hasattr(self,'transport_anchor'):
    self.transport_anchor=(ap.copy(),aR.copy(),rp.copy(),rR.copy())
   p0,R0,pr0,Rr0=self.transport_anchor
   goalR=rR@Rr0.T@R0;goalp=p0+(rp-pr0)
   wantp=goalp+goalR@localp;wantR=goalR@localR
  else:
   wantp=ap+leadp+leadR@aR@localp;wantR=leadR@aR@localR
  base=np.array(actual_q,copy=True)
  scalar_js=np.asarray(m.actuator_trnid[:,0],int);scalar_qa=m.jnt_qposadr[scalar_js];base[scalar_qa]=self.q[k,scalar_qa]
  seed=base[self.qa].copy() if self.last is None else self.last.copy()
  def f(x):
   self.fit.qpos[:]=base;self.fit.qpos[self.qa]=x;mujoco.mj_fwdPosition(m,self.fit)
   return np.r_[(self.fit.site_xpos[self.h['site']]-wantp)/.001,Rotation.from_matrix(wantR@self.fit.site_xmat[self.h['site']].reshape(3,3).T).as_rotvec()/.05]
  lo=m.jnt_range[self.js,0]+1e-7;hi=m.jnt_range[self.js,1]-1e-7
  fit=least_squares(f,np.clip(seed,lo,hi),bounds=(lo,hi),max_nfev=25,ftol=1e-7,xtol=1e-7,gtol=1e-7)
  base[self.qa]=fit.x
  return base,dict(plan_time_s=float(self.clock[k]),object_target_error_m=float(np.linalg.norm(ap-rp)),lead_m=leadp.tolist(),palm_fit_error_m=float(np.linalg.norm(fit.fun[:3])*.001))
 def command(self,i,u,caller):
  import mujoco
  t=float(self.clock[i+1]);out=np.array(u,copy=True)
  if i==0 or t<float(self.c.get('localization_start_s',.2)):return out
  # Use a copy only: solver diagnostics must not change real integrator state.
  mujoco.mj_copyData(self.obs,self.m,caller);mujoco.mj_forward(self.m,self.obs)
  forces={a:0. for a in self.c['capture_actors']}
  for j,c in enumerate(self.obs.contact):
   a,b=int(c.geom1),int(c.geom2);ba,bb=int(self.m.geom_bodyid[a]),int(self.m.geom_bodyid[b])
   if (ba in self.subtree)==(bb in self.subtree):continue
   g=b if ba in self.subtree else a;name=self.m.geom(g).name or '';force=np.zeros(6);mujoco.mj_contactForce(self.m,self.obs,j,force)
   for actor in forces:
    if name.startswith('collision_hand_'+self.c['hand']+'_'+actor+'_'):forces[actor]+=float(force[0])
  paired=all(x>=float(self.c.get('capture_normal_force_N',.05)) for x in forces.values())
  if paired:
   if self.contact_since is None:self.contact_since=t
   if self.capture is None and t-self.contact_since>=.02:self.capture=t
  else:self.contact_since=None
  plan=min(t,self.anchor) if self.capture is None else min(t,self.anchor+max(0.,t-max(self.capture,self.anchor)))
  desired,row=self.goal(caller.qpos,plan,transport=self.capture is not None and t>=self.anchor)
  # Smooth localization engagement, preserving original first state/control.
  a=np.clip((t-float(self.c.get('localization_start_s',.2)))/.15,0,1);a=a*a*(3-2*a)
  k=min(int(np.searchsorted(self.clock,plan)),len(self.q)-1)
  x=(1-a)*self.q[k,self.qa]+a*desired[self.qa]
  dt=float(self.clock[i+1]-self.clock[i]);previous=self.q[max(0,k-1),self.qa] if self.last is None else self.last
  rate=np.r_[[.8]*3,[5.]*3];x=np.clip(x,previous-rate*dt,previous+rate*dt);v=(x-previous)/dt;self.last=x.copy()
  self.fit.qpos[:]=desired;self.fit.qpos[self.qa]=x;self.fit.qvel[:]=0.;self.fit.qvel[self.va]=v;mujoco.mj_forward(self.m,self.fit)
  b=self.m.actuator_biasprm[self.acts,:3];g=self.m.actuator_gainprm[self.acts,0]
  tau=self.fit.qfrc_bias[self.va]-self.fit.qfrc_passive[self.va]
  cmd=(tau-b[:,0]-b[:,1]*x-b[:,2]*v)/g
  out[self.acts]=np.clip(cmd,self.m.actuator_ctrlrange[self.acts,0],self.m.actuator_ctrlrange[self.acts,1])
  if self.capture is None and t>self.anchor:
   # Retain the reviewed closure while waiting. Don't chase a nonexistent lift.
   other=[j for j in self.allacts if j not in self.acts]
   out[other]=self.baseline_commands[max(0,k-1),other]
  self.rows.append(dict(time_s=t,capture_time_s=self.capture,mode='actual_object_transport' if self.capture is not None else 'actual_object_acquisition',normal_force_by_actor_N=forces,**row))
  return out
 def report(self):return dict(policy='Observed acquisition registration, then accumulated source transport rather than cancelling motion by per-tick registration',physics_changed=False,object_actuated=False,GT_used=False,capture_time_s=self.capture,rows=self.rows)
