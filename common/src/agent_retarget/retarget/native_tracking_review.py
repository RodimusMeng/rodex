"""Inspect target/actual robot motion and named endpoint constraints.

The archived replay state is measured by the original simulator. Endpoint
forces here are recomputed with that state and last applied control; they are
NOT relabeled as stored microstep contact measurements.
"""
from pathlib import Path
import json,hashlib
import numpy as np

def summarize(prepared,execution,hand,times_s):
 import mujoco
 from scipy.spatial.transform import Rotation
 from agent_retarget.retarget.robot_binding import hands
 p=Path(prepared);e=Path(execution);m=mujoco.MjModel.from_binary_path(str(p/'model.mjb'));d=mujoco.MjData(m);target=mujoco.MjData(m)
 with np.load(p/'reference.npz',allow_pickle=False) as z:ref={k:z[k].copy() for k in z.files}
 with np.load(e/'execution.npz',allow_pickle=False) as z:act={k:z[k].copy() for k in z.files}
 clock=act['reference_source_time_s']
 if len({len(act[k]) for k in ('qpos','qvel','ctrl','reference_source_time_s')}) != 1:raise ValueError('Endpoint state/control archive lengths differ')
 robot=hands(m)[hand];sid=robot['site'];joints=robot['wrist_joints']+robot['finger_joints'];rows=[]
 for t in times_s:
  i=int(np.argmin(abs(clock-t)));ri=int(np.argmin(abs(ref['time_s']-clock[i])));d.qpos[:]=act['qpos'][i];d.qvel[:]=act['qvel'][i];d.ctrl[:]=act['ctrl'][i]
  mujoco.mj_forward(m,d);target.qpos[:]=ref['qpos'][ri];mujoco.mj_fwdPosition(m,target);cs=[]
  for cix,c in enumerate(d.contact):
   a,b=[m.geom(int(g)).name or '' for g in c.geom]
   if not any(x.startswith('collision_hand_'+hand) for x in [a,b]):continue
   f=np.zeros(6);mujoco.mj_contactForce(m,d,cix,f)
   if f[0]>.1:cs.append(dict(pair=[a,b],distance_m=float(c.dist),normal_force_N=float(f[0])))
  jointrows=[]
  for j in joints:
   qa=int(m.jnt_qposadr[j]);da=int(m.jnt_dofadr[j]);delta=float(d.qpos[qa]-target.qpos[qa])
   if abs(delta)>.005 or abs(d.qfrc_constraint[da])>.1:
    jointrows.append(dict(name=m.joint(j).name,delta=delta,unit='m' if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_SLIDE else 'rad',actual=float(d.qpos[qa]),target=float(target.qpos[qa]),actuator_force=float(d.qfrc_actuator[da]),constraint_force=float(d.qfrc_constraint[da]),bias=float(d.qfrc_bias[da])))
  rows.append(dict(time_s=float(clock[i]),palm_actual=d.site_xpos[sid].tolist(),palm_target=target.site_xpos[sid].tolist(),palm_position_error_m=float(np.linalg.norm(d.site_xpos[sid]-target.site_xpos[sid])),palm_rotation_error_rad=float(Rotation.from_matrix(d.site_xmat[sid].reshape(3,3)@target.site_xmat[sid].reshape(3,3).T).magnitude()),joints=jointrows,recomputed_endpoint_contacts=sorted(cs,key=lambda x:-x['normal_force_N'])[:12]))
 return dict(schema='dex-native-target-tracking-review-v1',prepared=str(p),execution=str(e),input_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [p/'model.mjb',p/'reference.npz',e/'execution.npz']},rows=rows,force_source='Recomputed mj_forward endpoint with archived qpos/qvel and last control; not stored replay microstep forces',physics_steps=0,accepted=False)
