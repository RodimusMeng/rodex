"""Conservative initial-rest evidence for an estimated floor plane.

This changes the environment, never the recorded objects or task targets.
The inherited template's plane is retained unless an untouched stationary
object supplies evidence that it intersects the released initial geometry.
"""
import numpy as np


def infer_floor(object_ids, transforms, vertices, clock, hands, inherited_z=0.,
                rest_s=1., displacement_m=.005, angle_deg=2., clearance_m=.04):
    from scipy.spatial.transform import Rotation
    ids=list(map(str,object_ids));t=np.asarray(clock);poses=np.asarray(transforms)
    if (len(t)<2 or np.any(np.diff(t)<=0) or poses.shape!=(len(t),len(ids),4,4)
            or len(vertices)!=len(ids) or not np.isfinite(poses).all()):
        raise ValueError('Complete finite original source geometry and clock required')
    rows=np.flatnonzero(t<=t[0]+rest_s)
    evidence=[];candidates=[];initial_bottom=[]
    for i,(oid,mesh) in enumerate(zip(ids,vertices)):
        mesh=np.asarray(mesh);R=poses[rows,i,:3,:3];p=poses[rows,i,:3,3]
        cloud=np.einsum('tij,pj->tpi',R,mesh)+p[:,None]
        initial_bottom.append(float(cloud[0,:,2].min()))
        center=(mesh.min(axis=0)+mesh.max(axis=0))/2
        radius=np.linalg.norm(mesh-center,axis=1).max()
        centers=np.einsum('tij,j->ti',R,center)+p
        joints=np.asarray(hands)[rows].reshape(len(rows),-1,3)
        separation=np.linalg.norm(joints-centers[:,None],axis=-1).min(axis=1)-radius
        displacement=np.linalg.norm(p-p[0],axis=-1)
        angular=Rotation.from_matrix(np.einsum('ij,tjk->tik',R[0].T,R)).magnitude()*180/np.pi
        certified=bool(t[rows[-1]]-t[rows[0]]>=rest_s-1e-6
            and np.max(displacement)<=displacement_m and np.max(angular)<=angle_deg
            and np.min(separation)>clearance_m)
        bottom=float(np.min(cloud[:,:,2]))
        evidence.append(dict(object_id=oid,untouched_initial_rest=certified,
            source_interval_s=[float(t[rows[0]]),float(t[rows[-1]])],
            maximum_position_excursion_m=float(displacement.max()),
            maximum_rotation_excursion_deg=float(angular.max()),
            minimum_hand_bounding_clearance_m=float(separation.min()),
            lowest_released_vertex_z_m=bottom))
        if certified:candidates.append(bottom-.0005)
    chosen=float(inherited_z);reason='inherited_plane_retained_no_conflicting_untouched_rest'
    if candidates and min(candidates)<inherited_z-.002:
        chosen=min(candidates);reason='lowered_plane_from_untouched_initial_rest_geometry'
    residual=max((chosen-z for z in initial_bottom),default=0.)
    return dict(version='reference-initial-rest-floor-v1',inherited_z_m=float(inherited_z),
        chosen_z_m=chosen,reason=reason,estimated=True,measured=False,
        object_poses_changed=False,initial_velocities_changed=False,evidence=evidence,
        residual_initial_vertex_intersection_m=max(0.,residual),
        unresolved_initial_geometry=residual>.002,
        interpretation='Estimated floor bound from the full original initial rest interval; original source poses, goals and initial velocity remain unchanged. Independent collision and gravity checks still required.')
