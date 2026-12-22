"""Measure object-to-object geometry at the cited source nodes.

Metric hand landmarks are outside this pair probe. DexAgent checks first-contact
fingertips in a time window with a different material surface and tolerance.
"""
import numpy as np
import trimesh
from .interaction_geometry import sampled_surface
from .collision_audit import _source_regions, _source_topology
from .dexagent.scene_assert_geometry import signed_distance
from agent_retarget.retarget.physics_scene import source_surface_query

# Extra penetration relative to the demonstrated scene follows DexAgent check_penetration.
# The other value is the visible-contact margin in collision_visual_alignment_check.
PENETRATION_M = .003
MISSING_CONTACT_M = .005


def windows(operation, uid):
    pairs = {}
    for rel in (operation.card.get('scene_setup') or {}).get('relations',()):
        if (uid not in (rel['subject'],rel['reference']) or rel['subject'] == rel['reference']
                or rel['requirement'].get('authority') not in ('observed','inferred')
                or rel['kind'] not in ('support','insertion','containment','opening','attachment','clearance','alignment')):
            continue
        other = rel['reference'] if rel['subject']==uid else rel['subject']
        frames = set(rel['requirement']['frames'])
        if not frames:
            continue
        pairs.setdefault(other,set()).update(frames)
    return pairs


def interface_measurement(source, operation, uid, model, data, group, geom_ids, binding):
    from .source import source_times
    peers = windows(operation, uid)
    source_ids = list(map(str,source.motion['object_ids']))
    clock = source_times(source.motion)
    poses = source.motion['object_transforms']
    idx = source_ids.index(uid)
    basis = binding.get('body_from_source_m')
    frame = np.eye(4) if basis is None else np.asarray(basis)
    body = group['root']
    R = data.xmat[body].reshape(3,3)
    geoms = [g for g,owner in geom_ids.items() if owner == uid]
    # Map the frozen scene's collider subtree back to each queried source pose.
    # A relative motion inside this group needs its own mechanism test.
    for g in geoms:
        parent=int(model.geom_bodyid[g])
        while parent!=body:
            if parent==0 or model.body_jntnum[parent]:
                return dict(status='requires_moving_interface_test',count=0,issues=[])
            parent=int(model.body_parentid[parent])
    if not any(peer in source.meshes and peer != uid for peer in peers):
        return dict(status='no_observed_interface_points',count=0,issues=[])
    mesh = trimesh.load(source.meshes[uid],force='mesh',process=False,skip_materials=True)
    mesh,_ = _source_topology(mesh)
    lower,upper = mesh.bounds
    items=[]
    def local(points, f, peer):
        time=float(operation.clock[f])
        i=int(np.searchsorted(clock,time))
        i=min(i,len(clock)-1)
        if i and abs(clock[i-1]-time)<abs(clock[i]-time):
            i-=1
        # The source card and the dense GT use different clocks. Never clamp an
        # out-of-range frame into a fake observation at a recording endpoint.
        if time < clock[0]-1e-8 or time > clock[-1]+1e-8:
            return
        pts=points(i)
        obj=poses[i,idx]
        local_pts=(pts-obj[:3,3])@obj[:3,:3]
        mask=np.isfinite(local_pts).all(axis=1)&(local_pts>=lower-.01).all(1)&(local_pts<=upper+.01).all(1)
        if mask.any():
            items.append((int(f),i,peer,local_pts[mask]))
    for peer,frames in peers.items():
        if peer not in source.meshes or peer==uid:
            continue
        sample=sampled_surface(trimesh.load(source.meshes[peer],force='mesh',process=False,skip_materials=True),192)
        j=source_ids.index(peer)
        def positions(i):
            pose=poses[i,j]
            return sample@pose[:3,:3].T+pose[:3,3]
        for f in sorted(frames):
            local(positions,f,peer)
    if not items:
        return dict(status='no_observed_interface_points',count=0,issues=[])
    points=np.vstack([item[3] for item in items])
    query=source_surface_query(mesh)
    distance=np.concatenate([query(points[start:start+256]) for start in range(0,len(points),256)])
    actual=np.full(len(points),np.inf)
    probe=(points@frame[:3,:3].T+frame[:3,3])@R.T+data.xpos[body]
    for start in range(0,len(points),128):
        sl=slice(start,start+128)
        for g in geoms:
            np.minimum(actual[sl],signed_distance(model,data,g,probe[sl]),out=actual[sl])
    # Only classify original material on points with a possible counterexample.
    # A retained penetration in the source is kept at its measured depth.
    possible=actual < -PENETRATION_M
    intrusion=np.zeros(len(points),dtype=bool)
    if possible.any():
        void,solid=_source_regions(mesh,points[possible],distance[possible],0.)
        intrusion[possible] = (void & (-actual[possible]>PENETRATION_M)) | (solid & (-actual[possible]-distance[possible]>PENETRATION_M))
    missing=(distance<=.001) & (actual-distance>MISSING_CONTACT_M)
    relevant=(distance<=MISSING_CONTACT_M) | intrusion
    issues=[];witnesses=[]
    for mask, name in ((intrusion,'material_interference'),(missing,'missing_contact_surface')):
        if not mask.any():
            continue
        values=np.where(mask,(-actual if name=='material_interference' else actual-distance),-np.inf)
        k=int(values.argmax()); bounds=np.cumsum([len(x[3]) for x in items])
        f,idx,other,_=items[int(np.searchsorted(bounds,k,side='right'))]
        witnesses.append(dict(kind=name,frame=f,source_motion_index=idx,counterpart=other,
                              point_source_object_m=points[k].tolist(),source_surface_distance_m=float(distance[k]),
                              compiled_signed_distance_m=float(actual[k])))
        if name == 'material_interference':
            issues.append(f"{name} at frame {f} against {other} on the source interaction path")
        # An isolated surface gap has no implied load or contact direction. The
        # current scene's support/fit test decides whether it affects the task.
    from .working_face import surface_role, measure_contact_face
    face = None
    if not issues and surface_role(operation,uid):
        frames = np.concatenate([np.full(len(item[3]),item[0],dtype=int) for item in items])
        def to_world(local):
            return (local @ frame[:3,:3].T + frame[:3,3]) @ R.T + data.xpos[body]
        face = measure_contact_face(mesh,points,distance,frames,to_world,model,data,geoms,MISSING_CONTACT_M)
        if face is not None and not face['ok']:
            issues.append(f"Working face differs at source frames {face['source_frames']} by {face['maximum_error_m']:.5f} m.")
    return dict(working_face=face,status=('counterexample' if issues else 'measured' if relevant.any() else 'no_near_contact'),
                count=len(points),near_surface_points=int(relevant.sum()),issues=issues,witnesses=witnesses,
                frames=sorted({x[0] for x in items}),counterparts=sorted({x[2] for x in items}))
