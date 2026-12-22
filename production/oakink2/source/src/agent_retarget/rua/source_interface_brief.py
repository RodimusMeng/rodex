"""Small, source-bound measurements for a USDCraft author; all distances in metres."""
import numpy as np
from scipy.spatial import cKDTree
import trimesh


def load_surface(path):
    return trimesh.load(str(path),force='mesh',process=False,skip_materials=True)


def section(mesh, point):
    """Intersect actual triangles at the named point. Bounds include every returned contour."""
    from trimesh.intersections import mesh_plane

    axis=int(np.argmax(mesh.extents))
    normal=np.eye(3)[axis]
    lines=mesh_plane(mesh,normal,point)
    row=dict(origin_local_m=point.tolist(),normal_local=normal.tolist(),segment_count=len(lines))
    if len(lines):
        ends=lines.reshape(-1,3)
        row['bounds_local_m']=[ends.min(axis=0).tolist(),ends.max(axis=0).tolist()]
    return row


def sampled_vertices(mesh):
    vertices=mesh.vertices
    return vertices[np.linspace(0,len(vertices)-1,min(1024,len(vertices)),dtype=int)]


def pair_measurement(subject,reference,relative):
    """Bounds on minimum surface separation, plus two points an author can inspect."""
    R,t=relative[:3,:3],relative[:3,3]
    left=sampled_vertices(subject)
    right=sampled_vertices(reference)
    distances,indices=cKDTree(right).query(left@R.T+t)
    i=int(np.argmin(distances))
    local_left,local_right=left[i],right[indices[i]]
    # A transformed local bounding box encloses the actual surface.
    a=trimesh.bounds.corners(subject.bounds)@R.T+t
    b=reference.bounds
    gaps=np.maximum(0,np.maximum(a.min(axis=0)-b[1],b[0]-a.max(axis=0)))
    return dict(minimum_surface_distance_lower_bound_m=float(np.linalg.norm(gaps)),
                sampled_vertex_distance_upper_bound_m=float(distances[i]),
                subject_sample_count=len(left),reference_sample_count=len(right),
                subject_section=section(subject,local_left),reference_section=section(reference,local_right))


def measured_interfaces(operation,source,subject,relationships,ids,clock,poses):
    refs={}
    for row in relationships:
        uid=row['reference'] if row['subject']==subject else row['subject']
        frames=(row.get('requirement') or {}).get('frames') or (row.get('evidence') or {}).get('frames') or []
        if uid in source.meshes and frames:
            refs.setdefault(uid,[]).append((row,frames))
    if not refs:
        return []
    mesh=load_surface(source.meshes[subject])
    output=[]
    for uid,rows in refs.items():
        # Prefer an explicit working interface over a co-occurring placement relation.
        row,frames=next((pair for pair in rows if pair[0].get('kind') in
            ('opening','clearance','containment','attachment')),rows[0])
        frame=int(frames[0]);stamp=float(operation.clock[frame])
        hi=min(int(np.searchsorted(clock,stamp)),len(clock)-1)
        k=min((max(0,hi-1),hi),key=lambda i:abs(clock[i]-stamp))
        T=np.linalg.solve(poses[k,ids.index(uid)],poses[k,ids.index(subject)])
        other=load_surface(source.meshes[uid])
        output.append(dict(subject=subject,reference=uid,relation_id=row['id'],source_frame=frame,
            source_time_s=stamp,pose_sample_time_s=float(clock[k]),T_reference_subject=T.tolist(),
            measurement=pair_measurement(mesh,other,T)))
    return output



def generation_references(requirements,meshes):
    """Describe a missing object's measured partners without inventing its pose or aperture."""
    from agent_retarget.common import verified_digest

    subject=requirements['entity']['id']
    refs={}
    for rel in requirements['scene_context']['relations']:
        uid=rel['reference'] if rel['subject']==subject else rel['subject']
        if uid not in meshes or uid==subject:
            continue
        if uid not in refs:
            path=meshes[uid]
            mesh=load_surface(path)
            refs[uid]=dict(entity_id=uid,mesh_sha256=verified_digest(path),
                           bounds_local_m=mesh.bounds.tolist(),evidence=[])
        refs[uid]['evidence'].append(dict(relation=rel['id'],kind=rel['kind'],
                                         frames=rel['requirement'].get('frames',[])))
    return list(refs.values())
