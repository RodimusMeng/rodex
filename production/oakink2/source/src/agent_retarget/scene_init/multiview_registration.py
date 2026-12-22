"""Metric CAD registration from attributed multi-view instance masks.

Calibration and masks are inputs, not inferred colours, dataset IDs or task
outcomes. The original metric CAD is rigidly placed without scaling. Reuses the
projection/silhouette fitting idea of the existing visible-container tool while
removing its category, HSV, upright-orientation and source-centre filters.
"""
from dataclasses import asdict,dataclass
from pathlib import Path
import hashlib,json
import numpy as np
from PIL import Image,ImageDraw
from scipy.optimize import minimize
from scipy.spatial import ConvexHull,QhullError
from scipy.spatial.transform import Rotation

from agent_retarget.common import digest,dump


@dataclass(frozen=True)
class RegistrationSettings:
    render_max_side: int=256
    vertices: int=2000
    starts: int=24
    refine_starts: int=3
    max_iterations: int=60
    coarse_evaluations: int=180
    refinement_evaluations: int=1200
    minimum_mean_iou: float=.65
    minimum_view_iou: float=.4
    translation_radius_in_diameters: float=1.
    mask_roi: bool=False
    roi_padding_fraction: float=.25


def rigid(value,name):
    a=np.asarray(value,dtype=float)
    if (a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1],atol=1e-8)
            or not np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-6)
            or not np.isclose(np.linalg.det(a[:3,:3]),1.,atol=1e-6)):
        raise ValueError('Proper metric rigid transform required: '+name)
    return a


def project(points_world,intrinsics,camera_from_world):
    k=np.asarray(intrinsics,dtype=float);e=rigid(camera_from_world,'camera_from_world')
    if k.shape!=(3,3) or not np.isfinite(k).all() or k[0,0]<=0 or k[1,1]<=0:
        raise ValueError('Measured finite camera intrinsics required')
    camera=np.asarray(points_world)@e[:3,:3].T+e[:3,3]
    homogeneous=camera@k.T
    return homogeneous[:,:2]/homogeneous[:,2,None],camera[:,2]


def triangulate_centres(views):
    """Least-squares intersection of calibrated mask-centre rays."""
    rows=[];rhs=[];centres=[]
    for view in views:
        mask=np.asarray(view['mask'],dtype=bool);yx=np.argwhere(mask)
        if not len(yx):raise ValueError('Empty instance mask')
        uv=yx.mean(0)[::-1];k=np.asarray(view['intrinsics']);e=rigid(view['camera_from_world'],'camera_from_world')
        centre=-e[:3,:3].T@e[:3,3];ray=e[:3,:3].T@np.linalg.solve(k,np.r_[uv,1.]);ray/=np.linalg.norm(ray)
        p=np.eye(3)-np.outer(ray,ray);rows.append(p);rhs.append(p@centre);centres.append(centre)
    a=np.concatenate(rows);b=np.concatenate(rhs)
    if len(views)<2 or np.linalg.matrix_rank(a,tol=1e-7)<3 or np.max(np.ptp(centres,axis=0))<1e-5:
        raise ValueError('At least two nondegenerate calibrated views are required')
    centre=np.linalg.lstsq(a,b,rcond=None)[0]
    return centre,dict(ray_residual_m=float(np.linalg.norm(a@centre-b)/np.sqrt(len(views))),
        source='Calibrated instance-mask centroid rays; initialization only, not a measured CAD origin')


def common_mask_spans(views):
    """Axis spans of the intersection of calibrated convex silhouette cones."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, QhullError

    constraints = []
    for view in views:
        y, x = np.nonzero(view['mask'])
        if len(x) < 3:
            raise ValueError('Insufficient mask pixels for a calibrated box seed')
        try:
            planes = ConvexHull(np.column_stack((x, y))).equations.copy()
        except QhullError as exc:
            raise ValueError('Degenerate mask footprint for a calibrated box seed') from exc
        # Expand each supporting line by the support of a half-pixel square.
        planes[:, 2] -= 0.5 * np.abs(planes[:, :2]).sum(axis=1)
        camera = np.asarray(view['camera_from_world'])[:3]
        constraints.extend(planes @ np.asarray(view['intrinsics']) @ camera)
        constraints.append(-camera[2])
    rows = np.asarray(constraints)
    spans = []
    for axis in np.eye(3):
        ends = [linprog(direction, A_ub=rows[:, :3], b_ub=-rows[:, 3],
                        bounds=(None, None), method='highs') for direction in (axis, -axis)]
        if not all(end.success for end in ends):
            raise ValueError('Calibrated mask cones lack a bounded common intersection')
        span = -sum(end.fun for end in ends)
        if not np.isfinite(span) or span <= 0:
            raise ValueError('Calibrated mask intersection has a degenerate world-axis span')
        spans.append(float(span))
    return spans


def silhouette(vertices,faces,pose,view,*,exact):
    points=np.asarray(vertices)@pose[:3,:3].T+pose[:3,3]
    uv,z=project(points,view['intrinsics'],view['camera_from_world'])
    target=view['mask'];canvas=Image.new('1',(target.shape[1],target.shape[0]),0);draw=ImageDraw.Draw(canvas)
    if np.any(z<=1e-6):return np.zeros_like(target)
    if exact:
        # A union of original projected triangles preserves non-convex outlines
        # and handle holes; convex projection is used only for cheap proposals.
        triangles = uv[np.asarray(faces, dtype=int)].reshape(-1, 6).tolist()
        for triangle in triangles:
            draw.polygon(triangle, fill=1)
    else:
        try:indices=ConvexHull(uv).vertices
        except QhullError:return np.zeros_like(target)
        draw.polygon([tuple(p) for p in uv[indices]],fill=1)
    return np.asarray(canvas,dtype=bool)


def _views(views,settings):
    result=[]
    for view in views:
        mask=np.asarray(view['mask'],dtype=bool)
        if mask.ndim!=2 or not mask.any():raise ValueError('One nonempty 2-D instance mask per view required')
        k=np.asarray(view['intrinsics'],dtype=float).copy()
        if settings.mask_roi:
            yx=np.argwhere(mask);y0,x0=yx.min(0);y1,x1=yx.max(0)+1
            pad=max(2,int(np.ceil(max(y1-y0,x1-x0)*settings.roi_padding_fraction)))
            x0=max(0,x0-pad);y0=max(0,y0-pad);x1=min(mask.shape[1],x1+pad);y1=min(mask.shape[0],y1+pad)
            mask=mask[y0:y1,x0:x1];k[0,2]-=x0;k[1,2]-=y0
        h,w=mask.shape;ratio=min(1.,settings.render_max_side/max(h,w))
        size=(max(1,int(round(w*ratio))),max(1,int(round(h*ratio))))
        mask=np.asarray(Image.fromarray(mask).resize(size,Image.Resampling.NEAREST),dtype=bool)
        k[0]*=size[0]/w;k[1]*=size[1]/h
        result.append(dict(view_id=view['view_id'],mask=mask,intrinsics=k,
            camera_from_world=rigid(view['camera_from_world'],'camera_from_world')))
    if len({v['view_id'] for v in result})!=len(result):raise ValueError('Duplicate camera view identity')
    return result


def _oriented_rotation(rotation,constraint):
    """Project only an explicitly observed directional half-space/cone.

    A silhouette alone cannot distinguish an open receptacle from its inverted
    pose. The caller must supply attributed CAD and observation directions;
    this never assumes a category, mesh axis convention or fixed upright pose.
    """
    if constraint is None:return rotation
    local=np.asarray(constraint['direction_local'],dtype=float)
    world=np.asarray(constraint['direction_world'],dtype=float)
    cosine=float(constraint['minimum_cosine'])
    if (local.shape!=(3,) or world.shape!=(3,) or not np.isfinite(np.r_[local,world,cosine]).all()
            or not np.isclose(np.linalg.norm(local),1,atol=1e-7)
            or not np.isclose(np.linalg.norm(world),1,atol=1e-7)
            or not -1<=cosine<=1 or not constraint.get('provenance')):
        raise ValueError('Attributed unit CAD/observed directions and finite cosine bound required')
    actual=rotation@local;dot=float(np.clip(actual@world,-1.,1.))
    if dot>=cosine:return rotation
    axis=np.cross(actual,world);length=float(np.linalg.norm(axis))
    if length<1e-12:
        basis=np.eye(3)[int(np.argmin(np.abs(actual)))];axis=np.cross(actual,basis);length=float(np.linalg.norm(axis))
    angle=float(np.arccos(dot)-np.arccos(cosine))
    return Rotation.from_rotvec(axis/length*angle).as_matrix()@rotation


def _shape_spec(spec):
    if spec is None:return None
    axes=np.asarray(spec['axes_local'],float);groups=spec['scale_groups'];low=np.asarray(spec['minimum_scales'],float);high=np.asarray(spec['maximum_scales'],float)
    if (axes.shape!=(3,3) or not np.isfinite(axes).all() or not np.allclose(axes.T@axes,np.eye(3),atol=1e-7)
            or sorted(i for group in groups for i in group)!=[0,1,2] or any(not group for group in groups)
            or low.shape!=(len(groups),) or high.shape!=low.shape or not np.isfinite(np.r_[low,high]).all()
            or np.any(low<=0) or np.any(low>1) or np.any(high<1) or np.any(high<=low) or not spec.get('provenance')):
        raise ValueError('Attributed independent template-shape axes/groups and positive bounds containing identity required')
    return axes,groups,low,high


def _refinement_surface(vertices, faces):
    """Simplify the search surface of dense meshes, never the scored or installed mesh."""
    target = 4000
    if len(faces) <= target:
        return vertices, faces
    try:
        import open3d as o3d
    except ImportError:
        return vertices, faces
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))
    mesh.remove_duplicated_vertices()
    proxy = mesh.simplify_quadric_decimation(target_number_of_triangles=target)
    v, f = np.asarray(proxy.vertices), np.asarray(proxy.triangles)
    if not len(f) or not np.isfinite(v).all() or len(f) >= len(faces):
        return vertices, faces
    return v.copy(), f.copy()


def register_mesh(mesh,views,settings=None,*,support_plane=None,orientation_constraint=None,template_shape=None):
    """Fit a rigid pose; no source trajectories or other-case poses are read."""
    settings=settings or RegistrationSettings();views=_views(views,settings)
    centre,initialization=triangulate_centres(views)
    vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.faces)
    if not np.isfinite(vertices).all() or not len(faces):raise ValueError('Finite original CAD surface required')
    diameter=float(np.linalg.norm(np.ptp(vertices,axis=0)))
    if diameter<=1e-6:raise ValueError('Degenerate metric CAD dimensions')
    local_centre=mesh.bounds.mean(axis=0)
    plane=None
    require_contact=False
    if support_plane is not None:
        normal=np.asarray(support_plane['normal_world'],dtype=float)
        if normal.shape!=(3,) or not np.isfinite(normal).all() or not np.isclose(np.linalg.norm(normal),1,atol=1e-7):
            raise ValueError('Unit world plane normal required')
        offset=float(support_plane['offset_world_m'])
        if not np.isfinite(offset) or not support_plane.get('provenance'):
            raise ValueError('Attributed finite collision-plane constraint required')
        plane=(normal,offset)
        require_contact=support_plane.get('contact_required',False)
        if type(require_contact) is not bool:
            raise ValueError('support_plane.contact_required must be a boolean')
    sample_indices=np.linspace(0,len(vertices)-1,min(len(vertices),settings.vertices),dtype=int)
    refinement_vertices, refinement_faces = _refinement_surface(vertices, faces)
    compact_refinement = len(refinement_faces) < len(faces)
    support_vertices = vertices
    if compact_refinement and plane is not None:
        try:
            support_vertices = vertices[ConvexHull(vertices).vertices]
        except QhullError:
            pass
    shape=_shape_spec(template_shape)
    radius=settings.translation_radius_in_diameters*diameter
    bounds=[(-radius,radius)]*3+[(-np.pi,np.pi)]*3
    if shape is not None:bounds += list(zip(np.log(shape[2]),np.log(shape[3])))
    rotations=Rotation.create_group('O').as_matrix()
    _oriented_rotation(np.eye(3),orientation_constraint)  # validate before optimization
    starts=[]
    def shaped_vertices(x, source_vertices=vertices):
        if shape is None:return source_vertices,np.eye(3)
        axes,groups,_,_=shape;scales=np.ones(3)
        for group,value in zip(groups,np.exp(x[6:])):scales[group]=value
        transform=axes@np.diag(scales)@axes.T
        return (source_vertices-local_centre)@transform.T+local_centre,transform
    def pose(x,rotation):
        r=_oriented_rotation(Rotation.from_rotvec(x[3:6]).as_matrix()@rotation,orientation_constraint)
        t=centre+x[:3]-r@local_centre
        if plane is not None:
            n,offset=plane;scaled,_=shaped_vertices(x,support_vertices);lowest=float(np.min((scaled@r.T+t)@n)-offset)
            # Constrained parameterization: every objective evaluation uses this
            # feasible pose. This is never an unscored post-fit translation.
            if lowest<0 or require_contact:t=t-lowest*n
        answer=np.eye(4);answer[:3,:3]=r;answer[:3,3]=t;return answer
    def measure(x,rotation,exact=False,details=False):
        t=pose(x,rotation)
        if details:
            render_vertices, render_faces = vertices, faces
        elif exact:
            render_vertices, render_faces = refinement_vertices, refinement_faces
        else:
            render_vertices, render_faces = vertices[sample_indices], faces
        scaled, _ = shaped_vertices(x, render_vertices)
        scores=[]
        for view in views:
            rendered_view=view;target=view['mask']
            if settings.mask_roi:
                # Keep the ROI's original detail, but count projected geometry
                # outside it in the union. Cropping must not hide oversize CAD.
                pts=scaled@t[:3,:3].T+t[:3,3]
                uv,depth=project(pts,view['intrinsics'],view['camera_from_world'])
                if np.any(depth<=1e-6):scores.append(0.);continue
                lo=np.minimum(np.floor(uv.min(0)).astype(int),[0,0]);hi=np.maximum(np.ceil(uv.max(0)).astype(int)+1,[target.shape[1],target.shape[0]])
                if np.any(hi-lo>4096):scores.append(0.);continue
                expanded=np.zeros((int(hi[1]-lo[1]),int(hi[0]-lo[0])),bool)
                expanded[-lo[1]:-lo[1]+target.shape[0],-lo[0]:-lo[0]+target.shape[1]]=target
                k=view['intrinsics'].copy();k[0,2]-=lo[0];k[1,2]-=lo[1]
                rendered_view=dict(view,mask=expanded,intrinsics=k);target=expanded
            pred=silhouette(scaled,render_faces,t,rendered_view,exact=exact)
            union=np.count_nonzero(pred|target);scores.append(np.count_nonzero(pred&target)/max(1,union))
        return scores if details else 1-float(np.mean(scores))
    optimizer=[]
    def optimize(initial,rotation,exact,budget):
        # Powell may stop halfway through a line search at maxfev. Its last
        # iterate need not be the best actually measured candidate.
        best=[float('inf'),None]
        def objective(x):
            value=measure(x,rotation,exact)
            if value<best[0]:best[:]=[value,np.asarray(x).copy()]
            return value
        fit=minimize(objective,initial,method='Powell',bounds=bounds,
            options={'maxiter':settings.max_iterations,'maxfev':budget,'xtol':1e-4,'ftol':1e-4})
        optimizer.append(dict(stage='triangle_refinement' if exact else 'convex_proposal',
            evaluations=int(fit.nfev),iterations=int(fit.nit),converged=bool(fit.success),
            message=str(fit.message),last_objective=float(fit.fun),best_measured_objective=best[0]))
        return best
    for rotation in rotations[:settings.starts]:
        score,x=optimize(np.zeros(len(bounds)),rotation,False,settings.coarse_evaluations)
        starts.append((score,x,rotation))
    results=[]
    # Final refinement and score use original triangle silhouettes, not the
    # coarse convex proxy. Original collision/visual geometry is never changed.
    for _,x,rotation in sorted(starts,key=lambda a:a[0])[:settings.refine_starts]:
        _,parameters=optimize(x,rotation,True,settings.refinement_evaluations)
        for proposal in (parameters, x) if compact_refinement else (parameters,):
            scores=measure(proposal,rotation,True,True)
            results.append((float(np.mean(scores)),min(scores),pose(proposal,rotation),scores,proposal))
    def admission_rank(row):
        mean, minimum = row[:2]
        qualifies = mean >= settings.minimum_mean_iou and minimum >= settings.minimum_view_iou
        return qualifies, mean, minimum

    mean,minimum,t,scores,parameters=max(results,key=admission_rank)
    accepted=bool(mean>=settings.minimum_mean_iou and minimum>=settings.minimum_view_iou)
    shape_record=(dict(specification=template_shape,group_scales=np.exp(parameters[6:]).tolist(),
        linear_transform_local=shaped_vertices(parameters)[1].tolist(),origin_local_m=local_centre.tolist(),
        template_bounds_m=mesh.bounds.tolist(),estimated_bounds_m=np.array([shaped_vertices(parameters)[0].min(0),shaped_vertices(parameters)[0].max(0)]).tolist(),
        interpretation='Unknown environment shape estimated from calibrated silhouettes; original template and all tracked source objects remain unchanged') if shape is not None else None)
    return dict(initial_transform_world=t.tolist(),geometry_scale=1.,registration_accepted=accepted,template_shape_estimate=shape_record,
        multi_view_silhouette_iou=[dict(view_id=v['view_id'],iou=float(s)) for v,s in zip(views,scores)],
        mean_silhouette_iou=float(mean),minimum_silhouette_iou=float(minimum),initialization=initialization,
        settings=asdict(settings),optimizer=optimizer,best_measured_candidate_preserved=True,fixed_orientation_used=False,other_case_pose_used=False,
        support_plane=support_plane,plane_contact_forced=require_contact,orientation_constraint=orientation_constraint,
        parameter_status='Estimated rigid registration from calibrated source RGB instance masks and unchanged metric CAD',
        scope='Visual registration only; collision affordance and dynamics are separate',coarse_proxy='Convex projected samples for proposals only',
        refinement_surface=dict(original_faces=len(faces), solver_faces=len(refinement_faces),
                                proxy_used=compact_refinement, affects_installed_mesh=False),
        final_score_surface='Original CAD triangle silhouette union')


def collision_input_topology(mesh):
    """Measure the exact-weld topology used by the solid collision provider."""
    import trimesh

    vertices, inverse = np.unique(mesh.vertices, axis=0, return_inverse=True)
    welded = trimesh.Trimesh(vertices, inverse[mesh.faces], process=False)
    incidence = np.bincount(welded.edges_unique_inverse)
    return dict(watertight=bool(welded.is_watertight),
                winding_consistent=bool(welded.is_winding_consistent),
                boundary_edges=int(np.count_nonzero(incidence == 1)),
                nonmanifold_edges=int(np.count_nonzero(incidence > 2)))


def register_from_manifest(manifest,mask_manifest,candidates,output,*,settings=None,support_plane=None,orientation_constraint=None,template_shape=None):
    """Host paths + attributed masks -> passive registration candidate records.

    Masks must identify a single object consistently in each calibrated image.
    Their generating provider/seed evidence is retained; a detector failure is
    not replaced by colour thresholds or an invented pose.
    """
    import time,trimesh
    started=time.monotonic();manifest,mask_manifest,output=map(lambda p:Path(p).resolve(),(manifest,mask_manifest,output))
    source=json.loads(manifest.read_text());masks=json.loads(mask_manifest.read_text())
    if masks.get('source_manifest_sha256')!=digest(manifest):raise ValueError('Masks belong to another observation package')
    for path,signature in source.get('input_sha256',{}).items():
        if digest(path)!=signature:raise ValueError('Original calibration/source input changed')
    views_by_id={v['view_id']:v for v in source['views']};views=[];bound={str(manifest):digest(manifest),str(mask_manifest):digest(mask_manifest)}
    for row in masks['views']:
        v=views_by_id[row['view_id']];image=Path(v['image']);mask=Path(row['mask'])
        if digest(image)!=v['image_sha256'] or digest(mask)!=row['mask_sha256'] or row['rgb_sha256']!=v['image_sha256']:
            raise ValueError('Mask or original RGB bytes changed')
        if not row.get('provenance'):raise ValueError('Instance masks require provider/seed provenance')
        pixels=np.asarray(Image.open(mask).convert('L'))>0
        if list(pixels.shape[::-1])!=v['image_size']:raise ValueError('Mask and calibrated source pixels differ')
        bound[str(image)]=digest(image);bound[str(mask)]=digest(mask)
        views.append(dict(v,mask=pixels))
    output.mkdir(parents=True,exist_ok=False);records=[]
    for index,candidate in enumerate(candidates):
        mesh=Path(candidate['mesh_path']).resolve()
        if candidate.get('units_to_m')!=1. or digest(mesh)!=candidate['mesh_sha256']:
            raise ValueError('Explicit original metric CAD with scale one required')
        bound[str(mesh)]=digest(mesh);source_mesh=trimesh.load(mesh,force='mesh',process=False)
        fit=register_mesh(source_mesh,views,settings,support_plane=support_plane,orientation_constraint=orientation_constraint,template_shape=template_shape)
        template=None;asset_id=candidate['asset_id']
        if template_shape is not None:
            spec=fit['template_shape_estimate'];centre=np.asarray(spec['origin_local_m']);transform=np.asarray(spec['linear_transform_local'])
            derived=source_mesh.copy();derived.vertices=(source_mesh.vertices-centre)@transform.T+centre
            asset=output/'derived_assets'/f'candidate_{index:03d}';asset.mkdir(parents=True);derived_path=asset/'model.obj';derived.export(derived_path)
            receipt=asset/'TEMPLATE_SHAPE.json';dump(receipt,dict(template_asset_id=asset_id,template_source_dataset=candidate.get('asset_source_dataset'),current_source_dataset=source.get('source_dataset'),current_source_id=source['source_id'],template_mesh=str(mesh),template_mesh_sha256=digest(mesh),derived_mesh=str(derived_path),derived_mesh_sha256=digest(derived_path),estimate=spec,metric_mesh_units_to_m=1.,original_template_modified=False,original_tracked_objects_modified=False))
            template=dict(path=str(receipt),sha256=digest(receipt),template_asset_id=asset_id);mesh=derived_path;asset_id+='__shape_estimate'
            bound[str(mesh)]=digest(mesh);bound[str(receipt)]=digest(receipt)
        record=dict(fit,object_id=masks['object_id'],asset_id=asset_id,mesh_path=str(mesh),mesh_sha256=digest(mesh),template_geometry=template,
            asset_provenance=dict(asset_source_dataset=candidate.get('asset_source_dataset'),asset_namespace=candidate.get('asset_namespace'),original_asset_id=candidate['asset_id'],original_mesh_sha256=candidate['mesh_sha256'],current_source_dataset=source.get('source_dataset'),current_source_id=source['source_id'],binding='Estimated passive-context template registration; never source GT',known_source_instance_identity=False,runtime_mesh_units_to_m=1.),
            evidence=dict(source_manifest=str(manifest),source_manifest_sha256=digest(manifest),mask_manifest=str(mask_manifest),mask_manifest_sha256=digest(mask_manifest)),
            physical_role='Passive scene context; no world weld, actuation, external assistance or fabricated target trajectory')
        if template is not None:record['parameter_status']='Estimated radial/axial environment shape and rigid pose from calibrated source RGB; CAD is only a geometry template, not known source identity/dimensions'
        physical_mesh = trimesh.load(mesh,force='mesh',process=False) if template is not None else source_mesh
        record['collision_input_topology'] = collision_input_topology(physical_mesh)
        records.append(record)
        dump(output/f'candidate_{index:03d}.json',record)
        print('registered',asset_id,'mean_iou',fit['mean_silhouette_iou'],flush=True)
    records.sort(key=lambda v:v['mean_silhouette_iou'],reverse=True)
    if any(digest(path)!=signature for path,signature in bound.items()):
        raise ValueError('Registration inputs changed during computation')
    dump(output/'REGISTRATION.json',dict(schema='dex-multiview-background-registration-v1',objects=records,
        input_sha256=bound,selected=next((i for i, row in enumerate(records) if row['registration_accepted']), None),
        program_sha256=digest(__file__),wall_s=time.monotonic()-started,
        ground_truth_trajectory_used=False,full_execution_verified=False))
    return records


def attach_collision_geometry(registration,output_cache,*,read_only_caches=()):
    """Reuse the existing generic surface provider, without writing old caches.

    This supplies actual geometry to prepare_scene(registered_background=...).
    It does not change CAD scale, source targets, physics or registration pose.
    """
    from agent_retarget.retarget import physics_scene
    source=Path(registration['mesh_path'])
    if registration.get('registration_accepted') is not True or digest(source)!=registration['mesh_sha256']:
        raise ValueError('An accepted visual registration bound to unchanged CAD is required')
    cfg=physics_scene.ScenePhysics();algorithm=digest(physics_scene.__file__)
    identity=dict(source_sha256=digest(source),profile=cfg.packet(),algorithm_sha256=algorithm)
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();chosen=None
    for root in read_only_caches:
        folder=Path(root)/key;path=folder/'COLLISION.json'
        if not path.is_file():continue
        value=json.loads(path.read_text())
        if any(value.get(k)!=v for k,v in identity.items()):raise ValueError('Collision cache identity changed')
        for name,signature in value['files_sha256'].items():
            if digest(folder/name)!=signature:raise ValueError('Cached collision bytes changed')
        chosen=(folder,value);break
    if chosen is None:chosen=physics_scene.collision_asset(source,output_cache,cfg)
    folder,value=chosen
    paths=[str((folder/f'{i}.obj').resolve()) for i in range(value['hulls'])]
    return dict(registration,collision_paths=paths,collision_provider=dict(
        method='Existing source surface patches',record=str(folder/'COLLISION.json'),
        record_sha256=digest(folder/'COLLISION.json'),hulls=value['hulls'],profile=value['profile'],
        maximum_sampled_surface_error_m=value['maximum_sampled_surface_error_m'],
        scope=value['error_check'],full_scene_or_dynamics_verified=False))
