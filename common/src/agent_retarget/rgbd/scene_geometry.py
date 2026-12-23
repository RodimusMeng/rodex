"""Finite scene hypotheses fitted to RGB-D, with explicit occluded completion.

An inferred solid is not a measured solid. Agent-selected visible regions bind
metric faces; a bounded shape prior supplies only unseen depth. Every candidate
is checked against the complete measured depth stream before physical use.
No object trajectory, rollout, GT or physics parameters enter this estimator.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
from .rgbd_contract import intrinsics_at, geometry_sources
import itertools
import json

import numpy as np
from PIL import Image, ImageDraw

from .rgbd_contract import load_manifest, read_frame, relative_file
from .support_factors import fit_plane, region_depth_points
from .visual_evidence import digest, write


def ray_box_depth(rays, basis, lower, upper):
    """Camera-z entry depth; parallel rays outside a slab cannot intersect."""
    direction=np.asarray(rays)@np.asarray(basis)
    lower,upper=np.asarray(lower),np.asarray(upper)
    parallel=np.abs(direction)<1e-12
    with np.errstate(divide='ignore',invalid='ignore'):
        a=lower/direction;b=upper/direction
    near=np.minimum(a,b);far=np.maximum(a,b)
    near[parallel]=-np.inf;far[parallel]=np.inf
    outside=np.any(parallel&((lower>0)|(upper<0)),axis=1)
    entry=np.maximum(near.max(axis=1),0);leave=far.min(axis=1)
    return entry,(~outside)&(leave>=entry)&(entry>0)&np.isfinite(entry)


def horizontal_work_plane(path, scope):
    """Use a measured horizontal patch when the operation only needs its supporting face."""
    import numpy as np
    scene = validate_scene(path)
    if scope != 'horizontal_support_only' or scene.get('geometry_family') != 'measured_planar_patches' or len(scene['supports']) != 1:
        return False
    check = json.loads(check_path(path).read_bytes())
    component = scene['supports'][0]
    vertices = np.asarray(component['vertices_camera_m']) @ np.asarray(scene['T_world_camera_estimated'])[:3,:3].T
    return bool(scene.get('state') == 'proposed' and not scene.get('hidden_completion_used')
                and len(vertices) >= 3 and np.ptp(vertices[:,2]) <= check['depth_tolerance_m'])


def verify_plane_use(path):
    candidate = Path(path).resolve()
    proof = candidate.parent/'PLANAR_SUPPORT_USE.json'
    if not proof.is_file():
        return False
    row = json.loads(proof.read_bytes())
    session = Path(row['session'])
    if row['scene_sha256'] != digest(candidate) or digest(session) != row['session_sha256']:
        raise ValueError('Measured work-plane decision changed')
    answer = json.loads(session.read_bytes())
    return (answer['status']=='stage_complete' and answer['value']['scene_handle']==candidate.parent.name
            and horizontal_work_plane(candidate,answer['value'].get('support_scope')))


def validate_scene(path, *, require_consistent=True):
    """Verify the actual candidate/check binding before scene compilation."""
    path=Path(path).resolve();scene=json.loads(path.read_text())
    from .visual_support import SCHEMA as RGB_SCENE, validate as validate_rgb
    if scene.get('schema') not in ('dex-observation-scene-v3',RGB_SCENE) or scene.get('state') not in ('proposed','inconsistent'):
        raise ValueError('An attributed finite scene candidate is required')
    for key in ('object_trajectory_used','ground_truth_loaded','simulation_result_used'):
        if scene.get(key) is not False:raise ValueError('Scene depends on forbidden evidence: '+key)
    for source,signature in scene['input_sha256'].items():
        if digest(source)!=signature:raise ValueError('Scene input changed')
    evidence=json.loads(check_path(path).read_text())
    if 'appearance_revision' in evidence:
        from .scene_appearance import verify_revision
        return verify_revision(path,scene,evidence,require_consistent)
    if scene['schema']==RGB_SCENE:
        return validate_rgb(path,scene,require_consistent)
    check=evidence
    if (check['scene_sha256']!=digest(path)
            or check['source_frames']!=scene['source_frames'] or check['depth_tolerance_m']!=.008
            or len(check['all_frame_checks'])!=scene['source_frames']):
        raise ValueError('Scene does not have the original full-source depth check')
    consistent=(check['p95_positive_error_m']<=.008 and check['top_edge_p95_error_m']<=.008
                and check['conflict_fraction']<=check['allowed_outlier_fraction'])
    if bool(check['sensor_consistent'])!=consistent or (scene['state']=='proposed')!=consistent:
        raise ValueError('Inconsistent scene/check classification')
    if require_consistent and not consistent:
        raise ValueError('Scene conflicts with sensor evidence; diagnostic rollout cannot authorize publication')
    sources=[Path(p) for p in scene['input_sha256'] if Path(p).suffix=='.json'
             and json.loads(Path(p).read_text()).get('schema_version')=='dex-rgbd-input-v1']
    if len(sources)!=1:raise ValueError('One explicit calibrated source required')
    manifest=sources[0];m=load_manifest(manifest)
    if scene.get('camera_trajectory'):
        from .moving_camera import relative_camera_poses
        relative_camera_poses(scene['camera_trajectory'],scene['camera_source_manifest'],m['frames'])
    if len(check['source_leaf_hashes'])!=len(m['frames']):raise ValueError('Incomplete sensor evidence')
    for frame,leaf in zip(m['frames'],check['source_leaf_hashes']):
        if digest(relative_file(manifest.parent,frame['rgb']))!=leaf['rgb_sha256'] or digest(relative_file(manifest.parent,frame['depth']))!=leaf['depth_sha256']:
            raise ValueError('Sensor bytes changed after scene check')
    return scene


def check_path(path):
    """Identify the evidence for the scene's actual geometry authority."""
    from .visual_support import SCHEMA as RGB_SCENE, CHECK
    path=Path(path)
    schema=json.loads(path.read_text()).get('schema')
    return path.parent/(CHECK if schema==RGB_SCENE else 'DEPTH_CHECK.json')


def rebind_sensor_manifest(scene_path, previous, replacement, output):
    """Reuse independent scene geometry after an asset-only manifest change."""
    from .object_tracks import compatible_manifest

    scene_path, previous, replacement, output = map(
        lambda path: Path(path).resolve(), (scene_path, previous, replacement, output))
    scene = validate_scene(scene_path)
    bindings = scene['input_sha256']
    if bindings.get(str(previous)) != digest(previous) or not compatible_manifest(previous, replacement, ()):
        raise ValueError('A scene rebind requires exactly equivalent RGB, depth, camera and sensor clock')
    checked = check_path(scene_path)
    evidence = json.loads(checked.read_text())
    if revision := evidence.get('appearance_revision'):
        from .scene_appearance import revise

        parent = Path(revision['parent']['path'])
        if digest(parent) != revision['parent']['sha256']:
            raise ValueError('The original geometry for the appearance revision changed')
        rebound = rebind_sensor_manifest(parent, previous, replacement, output.with_name(output.name+'_geometry'))
        return revise(rebound, revision['request']['samples'], revision['request']['source'], output)
    bindings.pop(str(previous))
    bindings[str(replacement)] = digest(replacement)
    bindings[str(scene_path)] = digest(scene_path)
    output.mkdir(parents=True)
    rebound = output/'SCENE.json'
    write(rebound, scene)
    evidence['scene_sha256'] = digest(rebound)
    write(output/checked.name, evidence)
    validate_scene(rebound)
    return rebound


def check_summary(path):
    evidence_path=check_path(path)
    check=json.loads(evidence_path.read_text())
    if evidence_path.name=='DEPTH_CHECK.json':
        return dict(sensor_consistent=check['sensor_consistent'], geometry_consistent=check['sensor_consistent'],
                    conflicting_rays=check['conflicting_rays'], checked_rays=check['checked_rays'],
                    p95_depth_error_m=check['p95_positive_error_m'])
    scene=validate_scene(path,require_consistent=False)
    authority = scene.get('geometry_input_sources', {}).get('support', 'calibrated_rgb_tracks')
    return dict(geometry_consistent=scene['state']=='proposed',geometry_authority=authority,rgb_check=check)


def fit_cuboid(manifest, gravity, regions, top_edges, hidden_depth_ratio, output):
    """Fit a static vertical face plus its top edge; label rear depth as prior."""
    manifest,gravity,output=map(lambda p:Path(p).resolve(),(manifest,gravity,output))
    from .gravity_evidence import load as load_gravity,structural_angle_limit
    m=load_manifest(manifest);g=load_gravity(gravity,manifest)
    if not .1<=hidden_depth_ratio<=4:raise ValueError('Completion ratio outside declared shape-prior family')
    output.mkdir(parents=True,exist_ok=False)
    w,h=m['camera']['width'],m['camera']['height']
    yy,xx=np.mgrid[:h:4,:w:4];uv=np.stack([xx.ravel(),yy.ravel(),np.ones(xx.size)],axis=1)
    points=[];source_indices=[]
    for region in regions:
        measured=region_depth_points(manifest,m,region)
        if len(measured)<60:raise ValueError('Too few measured depth points in the visible face')
        points.append(measured);source_indices.append(region['frame_index'])
    if not points or not top_edges:raise ValueError('Visible face and top-boundary evidence required')
    xyz=np.concatenate(points);fit=fit_plane(xyz);up=np.asarray(g['direction_camera'],dtype=float)
    up/=np.linalg.norm(up);normal=fit['normal'];inliers=fit['points']
    vertical_error=float(np.rad2deg(np.arcsin(np.clip(abs(normal@up),0,1))))
    angle_limit=structural_angle_limit(g)
    if vertical_error>angle_limit:raise ValueError('Selected face is not vertical under independent visual gravity')
    inward=-(normal-up*(normal@up));inward/=np.linalg.norm(inward)
    horizontal=np.cross(inward,up);horizontal/=np.linalg.norm(horizontal)
    basis=np.stack([horizontal,inward,up],axis=1)
    face=float(np.median(inliers@inward));local=inliers@basis
    edges=[]
    for edge in top_edges:
        if type(edge['frame_index']) is not int or not 0<=edge['frame_index']<len(m['frames']):raise ValueError('Invalid edge frame')
        K=intrinsics_at(m,edge['frame_index'])
        pixels=np.asarray(edge['endpoints'],dtype=float)
        if pixels.shape!=(2,2) or not np.isfinite(pixels).all() or np.any((pixels<0)|(pixels>1)):
            raise ValueError('Invalid visible top boundary')
        pixels=np.linspace(pixels[0]*[w,h],pixels[1]*[w,h],16)
        ray=np.linalg.solve(K,np.c_[pixels,np.ones(16)].T).T;denom=ray@inward
        if np.any(abs(denom)<1e-8):raise ValueError('Boundary rays parallel to fitted face')
        intersect=ray*(face/denom)[:,None]
        if np.any(intersect[:,2]<=0):raise ValueError('Boundary behind camera')
        edges.append(intersect);source_indices.append(edge['frame_index'])
    boundary=np.concatenate(edges);top=float(np.median(boundary@up))
    left,right=float(local[:,0].min()),float(local[:,0].max())
    # Visible edge endpoints can complete lateral extent outside an interior
    # plane-fitting polygon; their metric positions are anchored to that plane.
    left=min(left,float((boundary@horizontal).min()));right=max(right,float((boundary@horizontal).max()))
    bottom=float(local[:,2].min());depth=(right-left)*hidden_depth_ratio
    lower=np.array([left,face,bottom]);upper=np.array([right,face+depth,top])
    if np.any(upper-lower<=.001):raise ValueError('Degenerate scene solid')
    vertices=np.asarray(list(itertools.product(*zip(lower,upper))))@basis.T
    top_polygon=np.array([[left,face,top],[right,face,top],[right,face+depth,top],[left,face+depth,top]])@basis.T
    rows=[];positive=[];leaves=[]
    for i,frame in enumerate(m['frames']):
        K=intrinsics_at(m,i);rays=np.linalg.solve(K,uv.T).T
        entry,hits=ray_box_depth(rays,basis,lower,upper)
        _,measured=read_frame(manifest,m,i);measured=measured[::4,::4].ravel()
        valid=hits&np.isfinite(measured)&(measured>0)
        delta=measured[valid]-entry[valid];conflict=delta>.008
        rows.append(dict(frame_index=i,source_time_s=frame['source_time_s'],rays=int(valid.sum()),
            free_space_conflicts=int(conflict.sum()),p95_positive_error_m=float(np.quantile(np.maximum(delta,0),.95)) if len(delta) else None))
        positive.extend(np.maximum(delta,0).tolist())
        leaves.append(dict(rgb_sha256=digest(relative_file(manifest.parent,frame['rgb'])),depth_sha256=digest(relative_file(manifest.parent,frame['depth']))))
    if not positive:raise ValueError('Solid has no measured depth comparisons')
    total=sum(row['rays'] for row in rows);conflicts=sum(row['free_space_conflicts'] for row in rows)
    p95=float(np.quantile(positive,.95));allowance=1-fit['inlier_fraction']
    edge_error=float(np.quantile(abs(boundary@up-top),.95))
    sensor_consistent=bool(p95<=.008 and conflicts/total<=allowance and edge_error<=.008)
    world=np.eye(4);world[:3,:3]=basis.T;world[:3,3]=-basis.T@np.mean(top_polygon,axis=0)
    scene=dict(schema='dex-observation-scene-v3',state='proposed' if sensor_consistent else 'inconsistent',
        supports=[dict(component_id='support_0',vertices_camera_m=top_polygon.tolist(),solid_vertices_camera_m=vertices.tolist(),
            normal_camera=up.tolist(),scene_role='static_support_hypothesis',load_bearing_top_established=False,
            measured_geometry='Visible front face and top boundary',hidden_geometry='Rear extent from declared cuboid shape prior',
            hidden_depth_ratio=hidden_depth_ratio,hidden_depth_m=depth)],
        T_world_camera_estimated=world.tolist(),settings=dict(surface_thickness_m=.01),
        input_sha256={str(manifest):digest(manifest),str(gravity):digest(gravity)},
        source_frames=len(rows),source_duration_s=m['frames'][-1]['source_time_s'],
        object_trajectory_used=False,ground_truth_loaded=False,simulation_result_used=False,
        physical_admission=False,geometry_is_estimated=True,hidden_completion_used=True,
        geometry_input_sources=geometry_sources(m),
        world_gravity_authority=g.get('authority','Independent RGB GeoCalib; no real robot extrinsic calibration'))
    write(output/'SCENE.json',scene)
    check=dict(schema='dex-scene-depth-check-v3',scene_sha256=digest(output/'SCENE.json'),
        sensor_consistent=sensor_consistent,source_frames=len(rows),checked_rays=total,conflicting_rays=conflicts,
        conflict_fraction=conflicts/total,p95_positive_error_m=p95,depth_tolerance_m=.008,
        allowed_outlier_fraction=allowance,face_inlier_fraction=fit['inlier_fraction'],
        top_edge_p95_error_m=edge_error,vertical_error_deg=vertical_error,
        all_frame_checks=rows,source_leaf_hashes=leaves,physical_feasibility_established=False,
        geometry_input_sources=geometry_sources(m),
        interpretation='Consistency with the attributed depth input cannot establish unseen shape, GT accuracy or dynamic feasibility')
    write(output/'DEPTH_CHECK.json',check)
    atomic_npz(np.savez_compressed, output/'MEASURED_FACTORS.npz',face_points_camera_m=inliers,edge_points_camera_m=boundary)
    write(output/'REQUEST.json',dict(regions=regions,top_edges=top_edges,hidden_depth_ratio=hidden_depth_ratio))
    overlays=[]
    for i in sorted(set(source_indices)):
        K=intrinsics_at(m,i)
        rgb,_=read_frame(manifest,m,i);image=Image.fromarray(rgb);draw=ImageDraw.Draw(image)
        projected=vertices@K.T;pixels=projected[:,:2]/projected[:,2,None]
        for a in range(8):
            for b in range(a+1,8):
                if (a^b) in (1,2,4) and min(projected[a,2],projected[b,2])>0:
                    draw.line([tuple(pixels[a]),tuple(pixels[b])],fill=(255,180,20),width=2)
        draw.text((8,8),'Estimated cuboid: measured front + inferred depth; NOT verified physics',fill='white')
        file=output/f'overlay_{i:06d}.jpg';image.save(file,quality=94)
        overlays.append(dict(frame_index=i,path=file.name,sha256=digest(file)))
    write(output/'OVERLAYS.json',overlays)
    return dict(sensor_consistent=sensor_consistent,dimensions_m=(upper-lower).tolist(),
        fitted_face_inlier_fraction=fit['inlier_fraction'],top_edge_p95_error_m=edge_error,
        checked_frames=len(rows),conflict_fraction=conflicts/total,allowed_outlier_fraction=allowance,
        p95_positive_error_m=p95,depth_tolerance_m=.008,hidden_depth_is_prior=True,
        physical_reference_complete=False)
