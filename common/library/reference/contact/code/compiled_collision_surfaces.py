"""Ray queries against each compiled convex collision piece, never visual faces.

The union preserves decomposition cavities. A single mesh remains its physical
convex hull; do not silently pretend a visual opening is physical clearance.
"""
import numpy as np
from scipy.spatial import ConvexHull
class CompiledCollisionSurfaces:
 def __init__(self,model,data,body_id):
  import mujoco
  self.pieces=[];R=data.xmat[body_id].reshape(3,3);p=data.xpos[body_id];self.body_id=int(body_id)
  self.body_ids=set()
  for candidate in range(model.nbody):
   b=candidate
   while b:
    if b==body_id:self.body_ids.add(candidate);break
    b=int(model.body_parentid[b])
  for gid in range(model.ngeom):
   if int(model.geom_bodyid[gid]) not in self.body_ids or not(model.geom_contype[gid]or model.geom_conaffinity[gid]):continue
   if model.geom_type[gid]!=mujoco.mjtGeom.mjGEOM_MESH:raise ValueError('Compiled surface query currently requires mesh collision pieces; primitive '+str(gid)+' must use its exact analytic query')
   mid=int(model.geom_dataid[gid]);n=int(model.mesh_vertnum[mid]);a=int(model.mesh_vertadr[mid]);v=np.asarray(model.mesh_vert[a:a+n],float);world=data.geom_xpos[gid]+v@data.geom_xmat[gid].reshape(3,3).T;local=(world-p)@R;h=ConvexHull(local)
   self.pieces.append(dict(geometry_id=gid,mesh_id=mid,vertices=n,planes=h.equations.copy(),bounds=np.array([local.min(0),local.max(0)])))
  if not self.pieces:raise ValueError('No active collision pieces for object')
  self.bounds=np.array([np.min([x['bounds'][0]for x in self.pieces],axis=0),np.max([x['bounds'][1]for x in self.pieces],axis=0)])
 def ray(self,start,direction):
  s=np.asarray(start,float);v=np.asarray(direction,float);v=v/np.linalg.norm(v);best=None
  for piece in self.pieces:
   planes=piece['planes'];N=planes[:,:3];c=planes[:,3];den=N@v;f=N@s+c;parallel=np.abs(den)<1e-12
   if np.any(parallel&(f>1e-10)):continue
   entering=np.flatnonzero(den< -1e-12);leaving=np.flatnonzero(den>1e-12)
   lo=-np.inf;hi=np.inf;li=None;ui=None
   if len(entering):ts=-f[entering]/den[entering];k=int(np.argmax(ts));lo=float(ts[k]);li=int(entering[k])
   if len(leaving):ts=-f[leaving]/den[leaving];k=int(np.argmin(ts));hi=float(ts[k]);ui=int(leaving[k])
   if lo>hi+1e-10 or hi<0:continue
   distance,index=(lo,li)if lo>=0 else(hi,ui)
   if index is None or not np.isfinite(distance):continue
   if best is None or distance<best['distance_m']:best=dict(distance_m=distance,point=s+distance*v,normal=N[index].copy(),geometry_id=piece['geometry_id'],mesh_id=piece['mesh_id'],collision_piece_vertices=piece['vertices'],representation='one compiled convex collision piece')
  if best is None:raise ValueError('Declared ray misses actual compiled collision union')
  return best
 def description(self):return dict(body_ids=sorted(self.body_ids),bounds_object_m=self.bounds.tolist(),scope='current compiled component and descendants in root object frame',compiled_collision_piece_count=len(self.pieces),mesh_vertex_counts=sorted(set(x['vertices']for x in self.pieces)),union_not_merged=True,visual_triangles_not_contact_authority=True)
