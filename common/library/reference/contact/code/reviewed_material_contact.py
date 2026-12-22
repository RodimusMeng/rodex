"""Actual current material-region, native actor and directed-normal matching.
Extracted from independently replayed physical capture; task patches are inputs.
No named asset, fixed coordinate, grasp preset or teacher trajectory is included.
"""
import numpy as np

def measured_reviewed_normals(model,data,object_body,patches):
 import mujoco as mj
 R=data.xmat[object_body].reshape(3,3);origin=data.xpos[object_body];forces={p['actor']:0. for p in patches};matched=[];counted=set()
 for i,c in enumerate(data.contact):
  a,b=int(c.geom1),int(c.geom2);names=[model.geom(g).name or '' for g in [a,b]];p_local=R.T@(c.pos-origin)
  for p in patches:
   if p['hand_geom'] not in names:continue
   og=b if names[0]==p['hand_geom']else a;on=model.geom(og).name or '';ancestor=int(model.geom_bodyid[og])
   while ancestor and ancestor!=object_body:ancestor=int(model.body_parentid[ancestor])
   if ancestor!=object_body:continue
   if p.get('allowed_object_geometries') and on not in p['allowed_object_geometries']:continue
   if not any(on.startswith(prefix)for prefix in p['object_geom_prefixes']):continue
   distance=float(np.linalg.norm(p_local-np.asarray(p['point_object_m'])))
   if distance>float(p['patch_radius_m']):continue
   outward=np.asarray(c.frame[:3])*(1 if og==a else-1);alignment=float((R.T@outward)@np.asarray(p['outward_normal_object']))
   if alignment<float(p.get('minimum_outward_alignment',0.)):continue
   f=np.zeros(6);mj.mj_contactForce(model,data,i,f);normal=max(0.,float(f[0]));identity=(i,p['actor'])
   if identity in counted:continue
   counted.add(identity);forces[p['actor']]+=normal;matched.append(dict(actor=p['actor'],hand_geom=p['hand_geom'],object_geom=on,point_object_m=p_local.tolist(),patch_distance_m=distance,outward_alignment=alignment,normal_force_N=normal))
 return forces,matched
