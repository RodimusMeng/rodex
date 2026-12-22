"""Read-only material surface and bounded point-contact hypotheses."""
import numpy as np
import mujoco as mj
from scipy.optimize import linprog

def nearest_material_surface(model, data, geom, world_point):
    """Closest point on the named compiled collision geom, in its own frame.
    No mesh editing, no integration. Unknown shapes remain explicitly unknown.
    Mesh normals are not silently treated as contact normals."""
    rot=data.geom_xmat[geom].reshape(3,3);origin=data.geom_xpos[geom]
    p=rot.T@(np.asarray(world_point,float)-origin);size=model.geom_size[geom];typ=int(model.geom_type[geom])
    E=mj.mjtGeom
    def direction(v):
        z=np.linalg.norm(v)
        return v/z if z>1e-12 else np.array([1.,0.,0.])
    witness='exact_primitive_surface'
    if typ==int(E.mjGEOM_SPHERE):
        b=direction(p)*size[0]
    elif typ==int(E.mjGEOM_CAPSULE):
        c=np.array([0.,0.,np.clip(p[2],-size[1],size[1])]);b=c+direction(p-c)*size[0]
    elif typ==int(E.mjGEOM_BOX):
        b=np.clip(p,-size,size)
        if np.all(abs(p)<=size):
            k=int(np.argmin(size-abs(p)));b[k]=size[k]*(1 if p[k]>=0 else -1)
    elif typ==int(E.mjGEOM_CYLINDER):
        r=np.linalg.norm(p[:2]);rad=p[:2]/r if r>1e-12 else np.array([1.,0.]);b=np.r_[rad*min(r,size[0]),np.clip(p[2],-size[1],size[1])]
        if r<=size[0] and abs(p[2])<=size[1]:
            if size[0]-r<size[1]-abs(p[2]):b[:2]=rad*size[0]
            else:b[2]=size[1]*(1 if p[2]>=0 else -1)
    elif typ==int(E.mjGEOM_MESH):
        from trimesh.triangles import closest_point
        mesh=int(model.geom_dataid[geom]);va=int(model.mesh_vertadr[mesh]);vn=int(model.mesh_vertnum[mesh]);fa=int(model.mesh_faceadr[mesh]);fn=int(model.mesh_facenum[mesh])
        verts=np.asarray(model.mesh_vert[va:va+vn],float);faces=np.asarray(model.mesh_face[fa:fa+fn],int).reshape(-1,3)
        if not len(faces) or faces.min()<0 or faces.max()>=len(verts):
            return dict(status='mesh_surface_unavailable',geometry_id=model.geom(geom).name)
        triangles=verts[faces]
        try:
            points=closest_point(triangles,np.broadcast_to(p,(len(triangles),3)))
            distances=np.linalg.norm(points-p,axis=1)
        except (ValueError,FloatingPointError,IndexError) as exc:
            return dict(status='mesh_surface_unavailable',geometry_id=model.geom(geom).name,reason=str(exc))
        if not np.isfinite(distances).any():return dict(status='mesh_surface_unavailable',geometry_id=model.geom(geom).name)
        b=points[np.nanargmin(distances)];witness='closest_compiled_mesh_triangle'
    elif typ==int(E.mjGEOM_ELLIPSOID):
        # Radial witness is transparent, useful when an explicitly supplied point
        # is far from the geom; do not present it as the Euclidean nearest point.
        p2=p if np.linalg.norm(p)>1e-12 else np.array([size[0],0.,0.])
        b=p2/np.linalg.norm(p2/size);witness='radial_ellipsoid_surface_not_minimum_distance'
    else:
        return dict(status='unsupported_compiled_geom_type',geometry_id=model.geom(geom).name,geom_type=typ)
    return dict(status='available',geometry_id=model.geom(geom).name,method=witness,
                distance_m=float(np.linalg.norm(b-p)),requested_geom_local_m=p.tolist(),
                surface_geom_local_m=b.tolist(),surface_world_m=(origin+rot@b).tolist())

def residual_wrench(points, normals, friction, center, required, caps, cone_sides=8):
    """Test one world-frame point-contact hypothesis about center with the existing solver.
    Normals point into the object. The six target components are force (N) and
    torque (N m). A feasible allocation does not prove acquisition or actuation.
    """
    from .contact_iteration import _method
    from .joint_control import _lp_lock
    required=np.asarray(required,float)
    if caps is None:caps=np.full(len(points),np.inf)
    with _lp_lock:
        fit=_method('contact_cycle').friction_wrench_feasibility(
            points,normals,friction,center,required,caps,cone_sides=cone_sides)
        if not fit['discretized_model_feasible']:
            if fit['solver_status']!=2:
                return dict(status='diagnostic_unavailable',solver_status=fit['solver_status'],
                            discretized_model_feasible=None,accepted=False,scope=fit['scope'])
            detail=_unmet_wrench(points,normals,friction,center,required,caps,cone_sides)
            return dict(detail,discretized_model_feasible=False,accepted=False)
    res=fit['wrench_residual']
    return dict(status='balanced_in_contact_model',discretized_model_feasible=True,accepted=False,
        force_only_feasible=True,requested_wrench_world=required.tolist(),
        closest_diagnostic_wrench_world=(required+res).tolist(),residual_wrench_world=res.tolist(),
        force_residual_norm_N=float(np.linalg.norm(res[:3])),
        torque_residual_norm_Nm=float(np.linalg.norm(res[3:])),
        patch_forces_N=fit['proposed_patch_forces_N'].tolist(),normal_force_N=fit['normal_force_N'].tolist(),
        characteristic_length_m=max(float(np.linalg.norm(np.asarray(points,float)-center,axis=1).max()),0.01),
        scope=fit['scope'])


def _unmet_wrench(points, normals, friction, center, required, caps, cone_sides=8):
    """Diagnose exact infeasibility without changing the solver's accepted flag.
    Same nonnegative polygonal Coulomb rays and force caps. First determine
    whether force balance alone is feasible; if so retain it and minimize torque
    mismatch. Otherwise minimize normalized force and torque mismatch jointly."""
    p=np.asarray(points,float);n=np.asarray(normals,float);mu=np.asarray(friction,float)
    center=np.asarray(center,float);d=np.asarray(required,float);caps=np.asarray(caps,float)
    n=n/np.linalg.norm(n,axis=1)[:,None]
    cols=[]
    for x,v,f in zip(p,n,mu):
        axis=np.eye(3)[np.argmin(abs(v))];t=np.cross(v,axis);t/=np.linalg.norm(t);u=np.cross(v,t)
        for th in np.arange(cone_sides)*2*np.pi/cone_sides:
            F=v+f*(np.cos(th)*t+np.sin(th)*u);cols.append(np.r_[F,np.cross(x-center,F)])
    W=np.asarray(cols).T;K=W.shape[1];A=np.zeros((len(p),K))
    for i in range(len(p)):A[i,i*cone_sides:(i+1)*cone_sides]=1
    valid=np.isfinite(caps);U=A[valid];lim=caps[valid]
    force=linprog(np.ones(K),A_ub=U if len(U) else None,b_ub=lim if len(U) else None,A_eq=W[:3],b_eq=d[:3],bounds=(0,None),method='highs')
    Fscale=max(float(np.linalg.norm(d[:3])),0.1);Lscale=max(float(np.linalg.norm(p-center,axis=1).max()),0.01)
    # Primary mismatch objective, tiny normal effort tie-break only; no secondary
    # hypothesis is passed to the actual controller or counted as a feasible grip.
    if force.success:
        B=np.block([[W[:3],np.zeros((3,6))],[W[3:],np.eye(3),-np.eye(3)]])
        weights=np.r_[np.full(K,1e-8/Fscale),np.full(6,1/(Fscale*Lscale))]
    else:
        B=np.c_[W,np.eye(6),-np.eye(6)]
        scale=np.r_[np.full(3,Fscale),np.full(3,Fscale*Lscale)]
        weights=np.r_[np.full(K,1e-8/Fscale),1/scale,1/scale]
    pad=B.shape[1]-K
    fit=linprog(weights,A_ub=np.c_[U,np.zeros((len(U),pad))] if len(U) else None,b_ub=lim if len(U) else None,A_eq=B,b_eq=d,bounds=(0,None),method='highs')
    if not fit.success:return dict(status='diagnostic_unavailable',solver_status=int(fit.status),force_only_feasible=bool(force.success))
    x=fit.x[:K];w=W@x;moment=w[3:]-d[3:];res=w-d
    f=np.stack([W[:3,i*cone_sides:(i+1)*cone_sides]@x[i*cone_sides:(i+1)*cone_sides] for i in range(len(p))])
    return dict(status='force_balanced_torque_unmet' if force.success else 'force_balance_unmet',
        force_only_feasible=bool(force.success),requested_wrench_world=d.tolist(),closest_diagnostic_wrench_world=w.tolist(),
        residual_wrench_world=res.tolist(),force_residual_norm_N=float(np.linalg.norm(res[:3])),
        torque_residual_norm_Nm=float(np.linalg.norm(moment)),patch_forces_N=f.tolist(),normal_force_N=(A@x).tolist(),
        characteristic_length_m=Lscale,scope='Point-contact Coulomb counterexample; not a feasible grip certificate, not measured forces, not automatically applied. Include other support or choose different material points/normals and retest.')
