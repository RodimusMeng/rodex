"""Model-bound mechanical inventory for a grasp decision, never force closure.

Volumes of collision pieces can overlap and are never silently summed. Contacts
at a kinematic pose are geometric witnesses; replay wrenches are separate data.
"""
from pathlib import Path
import hashlib,json
import numpy as np


def inspect(prepared, time_s, hand, object_id):
 import mujoco
 from agent_retarget.retarget.hand_model import inventory
 from agent_retarget.rigid_load import component
 from agent_retarget.retarget.operation_contacts import geometry_roles
 p=Path(prepared);m=mujoco.MjModel.from_binary_path(str(p/'model.mjb'));d=mujoco.MjData(m)
 with np.load(p/'reference.npz',allow_pickle=False) as z:
  idx=int(np.argmin(abs(z['time_s']-time_s)));t=float(z['time_s'][idx]);d.qpos[:]=z['qpos'][idx]
 mujoco.mj_forward(m,d)
 binding=next(b for b in json.loads((p/'BINDINGS.json').read_text()) if b['object_id']==object_id);body=int(binding['body_id'])
 obj=component(m,d,body)
 members=set(obj['body_ids'])
 gravity=np.asarray(m.opt.gravity);weight=obj['mass_kg']*gravity;com=obj['com_world_m'];robot=inventory(m,hand)
 roles=geometry_roles(m,[binding])
 geoms=[]
 for g in range(m.ngeom):
  if int(m.geom_bodyid[g]) not in members:continue
  typ=int(m.geom_type[g]);size=m.geom_size[g];vid=int(m.geom_dataid[g]);volume=None;kind='unknown';closed=None;bounds=None
  if typ==mujoco.mjtGeom.mjGEOM_SPHERE:volume=4*np.pi*size[0]**3/3;kind='analytic sphere'
  elif typ==mujoco.mjtGeom.mjGEOM_BOX:volume=8*np.prod(size);kind='analytic box'
  elif typ==mujoco.mjtGeom.mjGEOM_CAPSULE:volume=2*np.pi*size[0]**2*size[1]+4*np.pi*size[0]**3/3;kind='analytic capsule'
  elif typ==mujoco.mjtGeom.mjGEOM_CYLINDER:volume=2*np.pi*size[0]**2*size[1];kind='analytic cylinder'
  elif typ==mujoco.mjtGeom.mjGEOM_ELLIPSOID:volume=4*np.pi*np.prod(size)/3;kind='analytic ellipsoid'
  elif typ==mujoco.mjtGeom.mjGEOM_MESH:
   va=int(m.mesh_vertadr[vid]);fa=int(m.mesh_faceadr[vid]);v=m.mesh_vert[va:va+m.mesh_vertnum[vid]].astype(float);f=m.mesh_face[fa:fa+m.mesh_facenum[vid]].astype(int)
   # Compiled local vertices include the original mesh scale.
   bounds=[v.min(axis=0).tolist(),v.max(axis=0).tolist()];edges=np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]));_,counts=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
   oriented=np.sort(edges,axis=1);_,inverse=np.unique(oriented,axis=0,return_inverse=True);balance=np.bincount(inverse,weights=np.where(edges[:,0]<edges[:,1],1.,-1.));closed=bool(len(counts) and np.all(counts==2) and np.all(balance==0));kind='compiled oriented triangle enclosure estimate'
   if closed:
    centered=v-v.mean(axis=0);signed=np.einsum('ij,ij->i',centered[f[:,0]],np.cross(centered[f[:,1]],centered[f[:,2]])).sum()/6;volume=float(abs(signed))
  geoms.append(dict(name=m.geom(g).name,collision_enabled=bool(m.geom_contype[g] or m.geom_conaffinity[g] or g in m.pair_geom1 or g in m.pair_geom2),shape_type=typ,volume_m3=None if volume is None else float(volume),volume_method=kind,mesh_closed_edge_test=closed,local_bounds_m=bounds,friction_parameters=m.geom_friction[g].tolist(),contact_dimension=int(m.geom_condim[g]),geom_priority=int(m.geom_priority[g])))
 actors=[]
 for actor in ['thumb','index','middle','ring','pinky','palm']:
  gids=[g for g,role in roles.items() if role.get('hand') == hand and role.get('actor') == actor]
  affected=[]
  for joint in robot['wrist_coordinates']+[j for digit in robot['actors'].values() for j in digit['joints']]:
   j=joint['id']
   descendants=[]
   for g in gids:
    b=int(m.geom_bodyid[g])
    while b:
     if b==int(m.jnt_bodyid[j]):descendants.append(m.geom(g).name);break
     b=int(m.body_parentid[b])
   if not descendants:continue
   aids=np.flatnonzero(m.actuator_trnid[:,0]==j)
   affected.append(dict(joint=m.joint(j).name,qpos=float(d.qpos[m.jnt_qposadr[j]]),unit='m' if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_SLIDE else 'rad',joint_range=m.jnt_range[j].tolist() if m.jnt_limited[j] else None,affected_geoms=descendants,actuators=[dict(name=m.actuator(int(a)).name,control_range=m.actuator_ctrlrange[a].tolist() if m.actuator_ctrllimited[a] else None,force_range=m.actuator_forcerange[a].tolist() if m.actuator_forcelimited[a] else None) for a in aids]))
  actors.append(dict(actor=actor,geoms=[m.geom(g).name for g in gids],controls=affected))
 contacts=[]
 for c in d.contact:
  a,b=map(int,c.geom)
  if (a>=0 and int(m.geom_bodyid[a]) in members)==(b>=0 and int(m.geom_bodyid[b]) in members):continue
  if min(a,b)<0:continue
  contacts.append(dict(pair=[m.geom(a).name,m.geom(b).name],distance_m=float(c.dist),position_world_m=c.pos.tolist(),effective_friction=c.friction.tolist(),contact_dimension=int(c.dim),gravity_moment_about_patch_Nm=np.cross(com-c.pos,weight).tolist(),source='kinematic geometric witness, not measured force'))
 return dict(schema='dex-native-mechanics-inventory-v1',prepared=str(p),input_sha256={f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in ['model.mjb','reference.npz','BINDINGS.json']},time_s=t,object_id=object_id,mass_kg=obj['mass_kg'],load_scope=obj['load_scope'],mass_source='supplied compiled physical model',center_of_mass_world_m=com.tolist(),inertia_principal_kg_m2=np.linalg.eigvalsh(obj['inertia_world_kg_m2']).tolist(),inertia_world_kg_m2=obj['inertia_world_kg_m2'].tolist(),gravity_world_mps2=gravity.tolist(),weight_force_world_N=weight.tolist(),geoms=geoms,volume_note='Individual compiled shape enclosures; do not add overlapping pieces or equate enclosure with solid material volume/density.',actors=actors,geometric_contacts=contacts,decision_required=['source-observed grasp region','environment vs hand load transfer','opposed contact patches and friction direction','COM lever arm and rotational load','per-finger/palm roles and explicit joint selection','acquisition then sustained lift/transport then release replay'],physics_steps=0,task_success=None)
