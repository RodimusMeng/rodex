"""Closest compiled convex hand mesh surface; geometry-local metres and normals."""
import numpy as np

def mesh_surface(model,gid,query,region=None):
 from scipy.spatial import ConvexHull
 import mujoco as mj
 if model.geom_type[gid]!=mj.mjtGeom.mjGEOM_MESH:raise ValueError('This adapter is for compiled mesh geometry')
 mid=int(model.geom_dataid[gid]);a=int(model.mesh_vertadr[mid]);v=np.asarray(model.mesh_vert[a:a+int(model.mesh_vertnum[mid])],float);h=ConvexHull(v);p=np.asarray(query,float);best=None
 for triangle,eq in zip(h.simplices,h.equations):
  A,B,C=v[triangle];normal=eq[:3];q=p-normal*(normal@p+eq[3]);u=B-A;w=C-A;den=(u@u)*(w@w)-(u@w)**2
  if den<1e-18:continue
  rhs=q-A;s=((rhs@u)*(w@w)-(rhs@w)*(u@w))/den;t=((rhs@w)*(u@u)-(rhs@u)*(u@w))/den
  candidates=[q]if s>=0 and t>=0 and s+t<=1 else[]
  for x,y in [(A,B),(B,C),(C,A)]:candidates.append(x+np.clip((p-x)@(y-x)/((y-x)@(y-x)),0,1)*(y-x))
  for q in candidates:
   if region is not None:
    if np.linalg.norm(q-np.asarray(region['center_geometry_m']))>float(region['radius_m']):continue
    if normal@np.asarray(region['outward_normal_geometry'])<float(region['minimum_normal_alignment']):continue
   dist=float(np.linalg.norm(p-q))
   if best is None or dist<best[0]:best=(dist,q,normal)
 if best is None:raise ValueError('No current compiled surface satisfies the selected material region/normal')
 return best[1],best[2]
