"""Current native whole-hand relationships in an agent-selected functional frame.

No task labels, grasp presets, GT targets, mesh edits or success thresholds.
This read-only evidence complements original-video and current-view review.
"""
from pathlib import Path
import hashlib,json,numpy as np

def inspect(prepared,execution,object_id,hand,reference_version,time_s,state,
            region_origin_object_m,basis_object):
 import mujoco as mj
 from agent_retarget.retarget.robot_binding import hands
 from native_actor_anatomy import describe
 P=Path(prepared);m=mj.MjModel.from_binary_path(str(P/'model.mjb'));d=mj.MjData(m)
 origin=np.asarray(region_origin_object_m,float);basis=np.asarray(basis_object,float)
 if origin.shape!=(3,)or basis.shape!=(3,3)or not np.isfinite(origin).all()or not np.isfinite(basis).all():raise ValueError('Finite current object-local functional origin and 3x3 basis required')
 if not np.allclose(basis.T@basis,np.eye(3),atol=1e-6)or np.linalg.det(basis)<.999999:raise ValueError('Functional basis must be right-handed orthonormal, columns are directed axes')
 if state=='target':path=P/'reference.npz';clock_key='time_s'
 elif state=='actual':path=Path(execution)/'execution.npz';clock_key='reference_source_time_s'
 else:raise ValueError('State is target or actual')
 with np.load(path)as z:
  clock=z[clock_key];i=int(np.argmin(abs(clock-float(time_s))));sample=float(clock[i]);dt=float(np.median(np.diff(clock)))
  if abs(sample-float(time_s))>dt+1e-8:raise ValueError('Requested event is outside current observed clock')
  d.qpos[:]=z['qpos'][i]
 mj.mj_fwdPosition(m,d);body=next(x['body_id']for x in json.loads((P/'BINDINGS.json').read_text())if x['object_id']==object_id);subtree=set()
 for b in range(m.nbody):
  p=b
  while p and p!=body:p=int(m.body_parentid[p])
  if p==body:subtree.add(b)
 R=d.xmat[body].reshape(3,3);p=d.xpos[body];h=hands(m)[hand];geoms={g for g in range(m.ngeom)if(m.geom(g).name or'').startswith('collision_hand_'+hand+'_')};rows=[];actors={}
 for g in sorted(geoms):
  name=m.geom(g).name;actor=name[len('collision_hand_'+hand+'_'):].rsplit('_',1)[0];point=basis.T@(R.T@(d.geom_xpos[g]-p)-origin);direction=basis.T@R.T@d.geom_xmat[g].reshape(3,3);kind=int(m.geom_type[g]);row=dict(actor=actor,geometry=name,anatomy=describe(m,g),center_functional_m=point.tolist(),directed_geometry_axes_functional=direction.tolist(),shape=int(kind),shape_size_m=m.geom_size[g].tolist())
  if kind==int(mj.mjtGeom.mjGEOM_CAPSULE):row['axis_endpoints_functional_m']=[(point+sign*direction[:,2]*m.geom_size[g,1]).tolist()for sign in[-1,1]]
  elif kind==int(mj.mjtGeom.mjGEOM_BOX):row['box_face_normals_functional']=[(sign*direction[:,axis]).tolist()for axis in range(3)for sign in[-1,1]]
  rows.append(row);actors.setdefault(actor,[]).append(point)
 contacts=[]
 for c in d.contact:
  a,b=int(c.geom1),int(c.geom2);oa=int(m.geom_bodyid[a])in subtree;ob=int(m.geom_bodyid[b])in subtree
  if oa==ob:continue
  g=b if oa else a
  if g not in geoms:continue
  n=np.asarray(c.frame).reshape(3,3)[0]*(1. if oa else-1.)
  contacts.append(dict(hand_geometry=m.geom(g).name,object_geometry=m.geom(a if oa else b).name,signed_gap_m=float(c.dist),position_functional_m=(basis.T@(R.T@(c.pos-p)-origin)).tolist(),object_outward_normal_functional=(basis.T@R.T@n).tolist()))
 centers={a:np.mean(v,axis=0)for a,v in actors.items()};relations=[]
 for a,pa in centers.items():
  for b,pb in centers.items():
   if a>=b:continue
   na=np.linalg.norm(pa);nb=np.linalg.norm(pb)
   relations.append(dict(actors=[a,b],centroid_separation_m=float(np.linalg.norm(pa-pb)),angle_about_declared_region_deg=None if min(na,nb)<1e-9 else float(np.degrees(np.arccos(np.clip(pa@pb/(na*nb),-1,1))))))
 sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
 return dict(reference_version=reference_version,geometry_state=state,requested_source_time_s=float(time_s),sampled_source_time_s=sample,functional_origin_object_m=origin.tolist(),functional_basis_object=basis.tolist(),palm_center_functional_m=(basis.T@(R.T@(d.site_xpos[h['site']]-p)-origin)).tolist(),palm_directed_axes_functional=(basis.T@R.T@d.site_xmat[h['site']].reshape(3,3)).tolist(),geometries=rows,pair_relationships=relations,native_contact_geometry=contacts,input_sha256={str(P/'model.mjb'):sha(P/'model.mjb'),str(path):sha(path)},actual_contact_force_measured=False,interpretation='Current geometry/pose only. Compare original-video roles, directed part orientation and received complementary views; geometric opposition, contact counts and proximity do not prove support or source fidelity.',accepted=False,physics_modified=False,GT_used=False)
