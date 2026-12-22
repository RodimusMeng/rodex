"""Infer fixed environment supports from full-source, untouched rest intervals.

Inspired by FlashDexRetarget's reference-derived support reconstruction, pinned
at 7919f8ae0fce5d88d634f8137e9dfe9a40da22fb. This is an independent, conservative
implementation. Supports are explicit estimated scene fixtures, not constraints,
forces, moving targets, or measured environment geometry.
"""
from dataclasses import asdict, dataclass
import numpy as np


@dataclass(frozen=True)
class SupportSettings:
    sample_period_s: float = .05
    minimum_rest_s: float = .5
    linear_speed_mps: float = .01
    angular_speed_radps: float = .1
    minimum_height_m: float = .008
    hand_clearance_m: float = .04
    contact_band_m: float = .008
    radial_margin_m: float = .01
    surface_clearance_m: float = .0005
    floor_z_m: float = 0.
    footprint: str = "cylinder"
    rest_estimator: str = "speed"
    rest_excursion_m: float = .0025
    rest_excursion_deg: float = 2.

    def __post_init__(self):
        if self.footprint not in ('cylinder','oriented_box'):raise ValueError('Unknown support footprint')
        if self.rest_estimator not in ('speed','bounded_excursion'):raise ValueError('Unknown rest estimator')
        for name, value in asdict(self).items():
            if name in ('footprint','rest_estimator'):continue
            if not np.isfinite(value) or (name != 'floor_z_m' and value <= 0):
                raise ValueError('Finite positive support fitting settings required')


def _intervals(mask, times, duration):
    edges=np.diff(np.r_[False, mask, False].astype(int))
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if times[end - 1] - times[start] >= duration:
            yield int(start), int(end)


def infer_supports(object_ids, transforms_world, vertices, time_s, hand_joints_world, settings=None):
    """Return estimated static fixtures plus evidence for kept/rejected candidates.

    All poses retain their original full-source coordinates. Human joints only
    exclude rest frames where a hand may be providing support. Existing tracked
    objects take precedence over an inferred table. Every candidate is retained
    in the report, including rejected and duplicate candidates.
    """
    from scipy.spatial.transform import Rotation
    cfg=settings or SupportSettings();times=np.asarray(time_s,dtype=float)
    poses=np.asarray(transforms_world,dtype=float);hands=np.asarray(hand_joints_world,dtype=float)
    ids=[str(x) for x in object_ids]
    if len(set(ids)) != len(ids) or len(vertices) != len(ids):
        raise ValueError('Unique object identity and geometry mapping required')
    if (times.ndim != 1 or len(times) < 2 or np.any(np.diff(times) <= 0)
            or poses.shape != (len(times),len(ids),4,4)
            or hands.shape[:1] != (len(times),) or hands.shape[-1] != 3
            or not all(np.isfinite(x).all() for x in (times,poses,hands))):
        raise ValueError('Finite full-source pose, hand and monotone clock arrays required')
    meshes=[np.asarray(v,dtype=float) for v in vertices]
    if any(v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all() for v in meshes):
        raise ValueError('Finite local mesh vertices required')
    picks=np.unique(np.r_[0,np.searchsorted(times,np.arange(times[0],times[-1],cfg.sample_period_s)),len(times)-1])
    clock=times[picks];pose=poses[picks];joint=hands[picks].reshape(len(picks),-1,3)
    candidates=[];supports=[]
    for object_index, (oid, mesh) in enumerate(zip(ids,meshes)):
        positions=pose[:,object_index,:3,3];rotations=pose[:,object_index,:3,:3]
        quaternions=Rotation.from_matrix(rotations).as_quat()
        speed=np.linalg.norm(np.diff(positions,axis=0),axis=1)/np.diff(clock)
        angle=2*np.arccos(np.clip(np.abs(np.sum(quaternions[1:]*quaternions[:-1],axis=1)),0,1))/np.diff(clock)
        still=np.r_[speed[0],speed] < cfg.linear_speed_mps
        still &= np.r_[angle[0],angle] < cfg.angular_speed_radps
        if cfg.rest_estimator=='bounded_excursion':
            # Pose excursion is robust to finite-difference noise in released scans.
            # The original pose/initial velocity remains untouched.
            still=np.zeros(len(clock),dtype=bool)
            for j,c in enumerate(clock):
                a=max(0,np.searchsorted(clock,max(clock[0],min(c-cfg.minimum_rest_s/2,clock[-1]-cfg.minimum_rest_s)),side='right')-1)
                b=min(len(clock),np.searchsorted(clock,min(clock[-1],max(c+cfg.minimum_rest_s/2,clock[0]+cfg.minimum_rest_s)),side='left')+1)
                shift=np.linalg.norm(positions[a:b]-positions[j],axis=-1)
                turn=np.degrees(2*np.arccos(np.clip(np.abs(quaternions[a:b]@quaternions[j]),0,1)))
                still[j]=bool(len(shift)>1 and clock[b-1]-clock[a]>=cfg.minimum_rest_s-1e-8
                    and shift.max()<=cfg.rest_excursion_m and turn.max()<=cfg.rest_excursion_deg)
        local_center=(mesh.min(axis=0)+mesh.max(axis=0))/2
        radius=float(np.linalg.norm(mesh-local_center,axis=1).max())
        centers=np.einsum('tij,j->ti',rotations,local_center)+positions
        clearance=np.linalg.norm(joint-centers[:,None],axis=-1).min(axis=1)-radius
        still &= clearance > cfg.hand_clearance_m
        for start,end in _intervals(still,clock,cfg.minimum_rest_s):
            index=(start+end-1)//2;world=mesh@rotations[index].T+positions[index]
            lo=world.min(axis=0);hi=world.max(axis=0)
            center=(lo[:2]+hi[:2])/2
            disk_radius=float(np.linalg.norm(world[:,:2]-center,axis=1).max()+cfg.radial_margin_m)
            xy=world[:,:2];basis=np.linalg.eigh(np.cov(xy.T))[1][:,::-1]
            if np.linalg.det(basis)<0:basis[:,1]*=-1
            projected=xy@basis;lower=projected.min(axis=0);upper=projected.max(axis=0)
            box_center=((lower+upper)/2)@basis.T;half=(upper-lower)/2+cfg.radial_margin_m
            yaw=float(np.arctan2(basis[1,0],basis[0,0]))
            if cfg.footprint=='oriented_box':center=box_center
            top=float(lo[2]-cfg.surface_clearance_m)
            record=dict(object_id=oid,source_interval_s=[float(clock[start]),float(clock[end-1])],
                source_frame_indices=[int(picks[start]),int(picks[end-1])],
                minimum_hand_bounding_clearance_m=float(clearance[start:end].min()),
                representative_source_time_s=float(clock[index]),
                center_xy_m=center.tolist(),top_z_m=top,radius_m=disk_radius,
                footprint=cfg.footprint,half_extent_xy_m=half.tolist(),yaw_rad=yaw,
                status='candidate',existing_support_object=None)
            if top-cfg.floor_z_m < cfg.minimum_height_m:
                record['status']='floor_already_sufficient'
            else:
                bottom=world[world[:,2] <= lo[2]+cfg.contact_band_m]
                for other_index, other_mesh in enumerate(meshes):
                    if other_index == object_index:continue
                    transform=pose[index,other_index]
                    other=other_mesh@transform[:3,:3].T+transform[:3,3]
                    lower=other.min(axis=0);upper=other.max(axis=0)
                    overlap=np.any(np.all((bottom[:,:2]>=lower[:2]-cfg.contact_band_m)
                                          &(bottom[:,:2]<=upper[:2]+cfg.contact_band_m),axis=1))
                    if overlap and abs(float(lo[2]-upper[2])) <= cfg.contact_band_m:
                        record.update(status='tracked_object_already_supports',existing_support_object=ids[other_index]);break
                if record['status']=='candidate':
                    # Reject a disk occupied by another full-source object's mesh.
                    # Checking a deterministic <=20Hz subset keeps preparation CPU-only.
                    occupied=False
                    for other_index, other_mesh in enumerate(meshes):
                        if other_index == object_index:continue
                        cloud=other_mesh[np.unique(np.linspace(0,len(other_mesh)-1,min(256,len(other_mesh))).round().astype(int))]
                        world_other=np.einsum('tij,pj->tpi',pose[:,other_index,:3,:3],cloud)+pose[:,other_index,None,:3,3]
                        if cfg.footprint=='oriented_box':
                            inside=np.all(np.abs((world_other[:,:,:2]-center)@basis)<half,axis=-1)
                        else:inside=np.linalg.norm(world_other[:,:,:2]-center,axis=-1)<disk_radius
                        inside &= (world_other[:,:,2] > cfg.floor_z_m+.002)&(world_other[:,:,2] < top-.002)
                        if inside.any():occupied=True;record['occupied_by_object']=ids[other_index];break
                    if occupied:record['status']='conflicts_with_tracked_geometry'
                if record['status']=='candidate':
                    duplicate=next((i for i,d in enumerate(supports)
                        if abs(d['top_z_m']-top)<.003
                        and np.linalg.norm(np.asarray(d['center_xy_m'])-center)<.02),None)
                    if duplicate is not None:
                        record.update(status='duplicate',support_index=duplicate)
                    else:
                        record.update(status='inferred',support_index=len(supports))
                        supports.append(dict(name=f'support_inferred_{len(supports):03d}',center_xy_m=center.tolist(),
                            top_z_m=top,radius_m=disk_radius,height_m=max(.01,top-cfg.floor_z_m),
                            footprint=cfg.footprint,half_extent_xy_m=half.tolist(),yaw_rad=yaw,
                            evidence_candidate_index=len(candidates),static=True,estimated=True))
            candidates.append(record)
    return dict(version='reference-derived-environment-supports-v1' if cfg.footprint=='cylinder' else 'reference-derived-environment-supports-v2',settings=asdict(cfg),supports=supports,candidates=candidates,
        measured_geometry=False,object_poses_changed=False,object_actuation=False,
        interpretation='Fixed estimated environment fixtures inferred from untouched full-source rest intervals. '
            'Source poses and goals unchanged; no moving support, weld, gravity compensation or external object force. '
            'Final physical model and full reference require collision and independent execution validation.')
