"""Metric planar evidence from semantic image regions and calibrated cameras.

OpenCV supplies local feature matching and triangulation; the existing RGB-D
RANSAC/SVD estimator fits the resulting points. No source object trajectories,
colours, category IDs, estimated support heights or task scores are read.
"""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
from itertools import combinations
import json,time
import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial import ConvexHull
from agent_retarget.common import digest,dump
from agent_retarget.rgbd.support_factors import fit_plane
from .multiview_registration import rigid,project


def triangulate_pair(points_a,points_b,a,b,*,maximum_reprojection_px=2.,minimum_parallax_deg=1.):
    import cv2
    ea=rigid(a['camera_from_world'],'camera_from_world');eb=rigid(b['camera_from_world'],'camera_from_world')
    ka,kb=map(np.asarray,(a['intrinsics'],b['intrinsics']))
    pa,pb=map(lambda v:np.asarray(v,dtype=float),(points_a,points_b))
    h=cv2.triangulatePoints(ka@ea[:3],kb@eb[:3],pa.T,pb.T).T
    with np.errstate(divide='ignore',invalid='ignore'):xyz=h[:,:3]/h[:,3,None]
    ua,za=project(xyz,ka,ea);ub,zb=project(xyz,kb,eb)
    residual=np.maximum(np.linalg.norm(ua-pa,axis=1),np.linalg.norm(ub-pb,axis=1))
    ca=-ea[:3,:3].T@ea[:3,3];cb=-eb[:3,:3].T@eb[:3,3]
    ra=xyz-ca;rb=xyz-cb
    with np.errstate(divide='ignore',invalid='ignore'):cos=(ra*rb).sum(1)/(np.linalg.norm(ra,axis=1)*np.linalg.norm(rb,axis=1))
    parallax=np.rad2deg(np.arccos(np.clip(cos,-1,1)))
    valid=np.isfinite(xyz).all(1)&np.isfinite(residual)&(za>0)&(zb>0)&(residual<=maximum_reprojection_px)&(parallax>=minimum_parallax_deg)
    return xyz,valid,residual,parallax


def region_mask(size,regions):
    mask=Image.new('L',tuple(size),0);draw=ImageDraw.Draw(mask)
    for region in regions:
        polygon=np.asarray(region['polygon_normalized'],float)
        if polygon.ndim!=2 or polygon.shape[1]!=2 or len(polygon)<3 or not np.isfinite(polygon).all() or np.any((polygon<0)|(polygon>1)):
            raise ValueError('Finite normalized attributed polygons required')
        draw.polygon([tuple(p*np.asarray(size)) for p in polygon],fill=255)
    for region in regions:
        for hole in region.get('excluded_polygons_normalized',[]):draw.polygon([tuple(np.asarray(p)*size) for p in hole],fill=0)
    return np.asarray(mask)


def attributed_support_masks(manifest, image_handles, selected, output, *, object_id):
    """Rasterize owner-attributed visible polygons at their original calibrated resolution."""
    manifest=Path(manifest);output=Path(output)
    views=json.loads(manifest.read_text())['views']
    if not 2<=len(selected)<=4 or len(views)!=len(image_handles):
        raise ValueError('Use at least two distinct calibrated source images.')
    rows=[]
    for image,polygon in selected.items():
        v=views[image_handles.index(image)]
        path=Path(v['image'])
        if digest(path)!=v['image_sha256']:raise ValueError('Original calibrated image changed.')
        with Image.open(path) as rgb:size=rgb.size
        mask=region_mask(size,[dict(polygon_normalized=polygon)])
        if np.count_nonzero(mask)<3:raise ValueError('Attributed visible bearing polygon is empty.')
        target=output.parent/f'visible_support_{len(rows):02d}.png'
        Image.fromarray(mask).save(target)
        rows.append(dict(view_id=v['view_id'],mask=str(target),mask_sha256=digest(target),
            rgb_sha256=v['image_sha256'],provenance=dict(provider='owner_attributed_original_visible_surface_polygon',
                original_image_handle=image,polygon_normalized=polygon,estimated_only=True)))
    if len({r['view_id'] for r in rows})!=len(rows):raise ValueError('Duplicated calibrated support view.')
    dump(output,dict(source_manifest_sha256=digest(manifest),object_id=object_id,views=rows))
    return output


def _rectified_features(images,masks,views,feature,prior):
    """Plane-induced appearance rectification, not a depth measurement.

    Detected keypoints are mapped back to original source pixels before metric
    triangulation; the resulting 3-D points are never projected onto this prior.
    """
    import cv2
    if not prior.get('provenance'):raise ValueError('Appearance plane prior needs explicit provenance')
    world=rigid(prior['world_from_plane'],'world_from_plane');homographies={};bounds=[]
    for name,mask in masks.items():
        camera=rigid(views[name]['camera_from_world'],'camera_from_world')@world
        h=np.asarray(views[name]['intrinsics'])@camera[:3,[0,1,3]];homographies[name]=h
        ys,xs=np.nonzero(mask);pixels=np.c_[xs,ys].astype(np.float64)
        xy=cv2.perspectiveTransform(pixels[None],np.linalg.inv(h))[0]
        bounds.append(np.array([xy.min(0),xy.max(0)]))
    lo=np.min([b[0] for b in bounds],axis=0);hi=np.max([b[1] for b in bounds],axis=0)
    scale=min(1000.,2048./float(np.max(hi-lo)))
    canvas=np.array([[scale,0,-lo[0]*scale],[0,scale,-lo[1]*scale],[0,0,1.]])
    size=tuple(map(int,np.maximum(1,np.ceil((hi-lo)*scale).astype(int)+1)));result={}
    for name,image in images.items():
        warp=canvas@np.linalg.inv(homographies[name]);rect=cv2.warpPerspective(image,warp,size)
        mask=cv2.warpPerspective(masks[name],warp,size,flags=cv2.INTER_NEAREST)
        k,d=feature.detectAndCompute(cv2.cvtColor(rect,cv2.COLOR_BGR2GRAY),mask)
        p=np.asarray([v.pt for v in k],dtype=float).reshape(-1,2)
        original=cv2.perspectiveTransform(p[None],np.linalg.inv(warp))[0] if len(p) else p
        result[name]=(original,d)
    return result,dict(prior=prior,rectified_pixels_per_m=scale,canvas_size=size,
        scope='Appearance matching initialization only; original camera rays independently triangulate every accepted point. No 3-D point is placed on this plane.')


def reconstruct(manifest,regions,output,*,matching_plane_prior=None):
    import cv2
    start=time.monotonic();manifest,regions,output=map(lambda p:Path(p).resolve(),(manifest,regions,output))
    source=json.loads(manifest.read_text());labels=json.loads(regions.read_text())
    if labels['source_manifest_sha256']!=digest(manifest) or not labels.get('provenance'):raise ValueError('Attributed semantic regions must bind the calibrated source')
    views={r['view_id']:r for r in source['views']};output.mkdir(parents=True,exist_ok=False)
    cfg=dict(feature='OpenCV SIFT default descriptor',maximum_features=8000,ratio=.75,maximum_reprojection_px=2.,minimum_parallax_deg=1.,homography_ransac_px=3.,plane_threshold_m=.008,plane_trials=512)
    cv2.setRNGSeed(0);feature=cv2.SIFT_create(nfeatures=cfg['maximum_features']);matcher=cv2.BFMatcher(cv2.NORM_L2)
    frozen={str(manifest):digest(manifest),str(regions):digest(regions)};surfaces=[];all_arrays={}
    for surface in labels['surfaces']:
        features={};images={};masks={}
        for name,patch in surface['views'].items():
            v=views[name];path=Path(v['image'])
            if digest(path)!=v['image_sha256']:raise ValueError('Original source image changed')
            frozen[str(path)]=digest(path);im=cv2.imread(str(path));mask=region_mask(v['image_size'],patch)
            if matching_plane_prior is None:
                k,d=feature.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask);features[name]=(np.asarray([v.pt for v in k]),d)
            images[name]=im;masks[name]=mask
            cv2.imwrite(str(output/(surface['surface_id']+'_'+name+'_region.png')),cv2.addWeighted(im,.5,cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR),.5,0))
        rectification=None
        if matching_plane_prior is not None:features,rectification=_rectified_features(images,masks,views,feature,matching_plane_prior)
        points=[];pairs=[]
        for na,nb in combinations(features,2):
            ka,da=features[na];kb,db=features[nb]
            if da is None or db is None or len(da)<4 or len(db)<4:continue
            candidates=[m for m,n in matcher.knnMatch(da,db,k=2) if m.distance<cfg['ratio']*n.distance]
            reverse={(m.trainIdx,m.queryIdx) for m,n in matcher.knnMatch(db,da,k=2) if m.distance<cfg['ratio']*n.distance}
            matches=[m for m in candidates if (m.queryIdx,m.trainIdx) in reverse]
            if len(matches)<4:continue
            pa=np.array([ka[m.queryIdx] for m in matches]);pb=np.array([kb[m.trainIdx] for m in matches])
            _,planar=cv2.findHomography(pa,pb,cv2.RANSAC,cfg['homography_ransac_px'])
            if planar is None:continue
            planar=planar.ravel().astype(bool);xyz,valid,residual,parallax=triangulate_pair(pa,pb,views[na],views[nb],maximum_reprojection_px=cfg['maximum_reprojection_px'],minimum_parallax_deg=cfg['minimum_parallax_deg'])
            valid &= planar;points.append(xyz[valid]);prefix=surface['surface_id']+'__'+na+'__'+nb
            all_arrays[prefix+'_points_world_m']=xyz[valid];all_arrays[prefix+'_source_pixels_a']=pa[valid];all_arrays[prefix+'_source_pixels_b']=pb[valid]
            pairs.append(dict(views=[na,nb],mutual_ratio_matches=len(matches),homography_inliers=int(planar.sum()),metric_points=int(valid.sum()),p95_reprojection_px=float(np.quantile(residual[valid],.95)) if valid.any() else None,median_parallax_deg=float(np.median(parallax[valid])) if valid.any() else None))
        xyz=np.concatenate(points) if points else np.empty((0,3))
        if len(xyz)<6:
            surfaces.append(dict(surface_id=surface['surface_id'],status='insufficient_calibrated_points',pairs=pairs,point_count=len(xyz),appearance_rectification=rectification));continue
        fit=fit_plane(xyz,threshold=cfg['plane_threshold_m'],trials=cfg['plane_trials']);n=fit['normal'];d=fit['offset']
        if n@[0.,0.,1.]<0:n=-n;d=-d
        inliers=fit['points'];centre=inliers.mean(0);_,_,axes=np.linalg.svd(inliers-centre,full_matrices=False)
        uv=(inliers-centre)@axes[:2].T;polygon=uv[ConvexHull(uv).vertices]@axes[:2]+centre;polygon-=(polygon@n+d)[:,None]*n
        all_arrays[surface['surface_id']+'_points_world_m']=xyz;all_arrays[surface['surface_id']+'_inlier_mask']=fit['mask']
        pair_planes=[]
        for pair in pairs:
            prefix=surface['surface_id']+'__'+'__'.join(pair['views']);p=all_arrays[prefix+'_points_world_m']
            if len(p)<6:continue
            f=fit_plane(p,threshold=cfg['plane_threshold_m'],trials=cfg['plane_trials']);pn=f['normal'];pd=f['offset']
            if pn@[0.,0.,1.]<0:pn=-pn;pd=-pd
            pair_planes.append(dict(views=pair['views'],normal_world=pn.tolist(),offset_plane_equation_m=float(pd),p95_fit_error_m=f['p95_fit_error_m'],inlier_fraction=f['inlier_fraction']))
        surfaces.append(dict(surface_id=surface['surface_id'],role=surface['role'],status='estimated_metric_plane',normal_world=n.tolist(),offset_plane_equation_m=float(d),point_count=len(xyz),inlier_fraction=fit['inlier_fraction'],p95_fit_error_m=fit['p95_fit_error_m'],points_world_bbox_m=np.array([inliers.min(0),inliers.max(0)]).tolist(),finite_polygon_world_m=polygon.tolist(),pairs=pairs,pair_planes=pair_planes,appearance_rectification=rectification,
            scope='Calibrated RGB triangulation estimate from attributed visible regions, not measured depth or GT tabletop; finite convex inlier footprint, planar interpolation across occlusions uncertain'))
    if any(digest(p)!=s for p,s in frozen.items()):raise ValueError('Source geometry inputs changed')
    atomic_npz(np.savez_compressed, output/'POINTS.npz',**all_arrays)
    dump(output/'SURFACES.json',dict(schema='dex-calibrated-multiview-surfaces-v1',surfaces=surfaces,configuration=cfg,input_sha256=frozen,points_sha256=digest(output/'POINTS.npz'),program_sha256=digest(__file__),wall_s=time.monotonic()-start,ground_truth_trajectory_used=False,measured_depth_used=False,retarget_results_used=False,physical_model_modified=False))
    print(output/'SURFACES.json',flush=True)
    return surfaces


def reconstruct_quadrilateral(manifest,observations,output):
    """Calibrated boundary corners supplied by an attributed visual observer.

    Enumerate only the eight cyclic/reflected corner correspondences; resolve
    their ambiguity by all-view reprojection, not task outcomes or mesh poses.
    """
    from itertools import product
    start=time.monotonic();manifest,observations,output=map(lambda p:Path(p).resolve(),(manifest,observations,output))
    source=json.loads(manifest.read_text());record=json.loads(observations.read_text())
    if record['source_manifest_sha256']!=digest(manifest) or not record.get('provenance'):raise ValueError('Attributed observed corners must bind the source')
    views={v['view_id']:v for v in source['views']};output.mkdir(parents=True,exist_ok=False);results=[]
    frozen={str(manifest):digest(manifest),str(observations):digest(observations)}
    for row in record['surfaces']:
        names=list(row['views']);pixels=[];cameras=[]
        for name in names:
            v=views[name];p=np.asarray(row['views'][name],dtype=float)*np.asarray(v['image_size'])
            if p.shape!=(4,2) or not np.isfinite(p).all():raise ValueError('Four cyclically ordered source corners required')
            if digest(v['image'])!=v['image_sha256']:raise ValueError('Source pixels changed')
            frozen[v['image']]=digest(v['image']);pixels.append(p);cameras.append(np.asarray(v['intrinsics'])@rigid(v['camera_from_world'],'camera_from_world')[:3])
        if len(names)<2:raise ValueError('At least two calibrated views required')
        arrangements=[list(range(4))[i:]+list(range(4))[:i] for i in range(4)]
        arrangements += [list(reversed(v)) for v in arrangements]
        candidates=[]
        for choices in product(range(8),repeat=len(names)-1):
            orders=[[0,1,2,3]]+[arrangements[i] for i in choices];aligned=[p[o] for p,o in zip(pixels,orders)];xyz=[]
            for corner in range(4):
                design=[]
                for p,c in zip(aligned,cameras):
                    u,v=p[corner];design.extend([u*c[2]-c[0],v*c[2]-c[1]])
                _,_,v=np.linalg.svd(design,full_matrices=False);h=v[-1];xyz.append(h[:3]/h[3])
            xyz=np.asarray(xyz);residual=[];valid=True
            for name,p in zip(names,aligned):
                predicted,z=project(xyz,views[name]['intrinsics'],views[name]['camera_from_world']);valid &= bool(np.all(z>0));residual.append(np.linalg.norm(predicted-p,axis=1))
            if valid:candidates.append((float(np.mean(np.square(residual))),xyz,orders,np.asarray(residual)))
        if not candidates:raise ValueError('No positive-depth corner correspondence')
        error,xyz,orders,residual=min(candidates,key=lambda v:v[0]);fit=fit_plane(xyz);normal=fit['normal'];offset=fit['offset']
        if normal[2]<0:normal=-normal;offset=-offset
        plane=xyz-(xyz@normal+offset)[:,None]*normal
        results.append(dict(surface_id=row['surface_id'],role=row['role'],normal_world=normal.tolist(),offset_plane_equation_m=float(offset),corner_points_world_m=xyz.tolist(),finite_polygon_world_m=plane.tolist(),p95_fit_error_m=fit['p95_fit_error_m'],inlier_fraction=fit['inlier_fraction'],mean_reprojection_px=float(residual.mean()),maximum_reprojection_px=float(residual.max()),per_view_reprojection_px={n:r.tolist() for n,r in zip(names,residual)},source_corner_orders={n:o for n,o in zip(names,orders)},
            scope='Calibrated triangulation of visual-agent observed corners; not measured depth or a GT plane; finite planar interpolation of the observed boundary'))
    if any(digest(p)!=s for p,s in frozen.items()):raise ValueError('Source input changed')
    dump(output/'SURFACES.json',dict(schema='dex-calibrated-multiview-boundary-surfaces-v1',surfaces=results,input_sha256=frozen,program_sha256=digest(__file__),wall_s=time.monotonic()-start,ground_truth_trajectory_used=False,measured_depth_used=False,retarget_results_used=False,physical_model_modified=False))
    print(output/'SURFACES.json',flush=True);return results


def fit_observed_circle(manifest,observations,output):
    """Fit a metric visible rim from calibrated observed image ellipses.

    cv2.fitEllipse constructs each image measurement; SciPy fits one shared
    3-D circle. The oriented normal faces the cameras which observed the open
    interior, not a category-dependent upright axis. Pixel perturbations and
    leave-one-view-out fits expose normal sensitivity, not a GT certificate.
    """
    import cv2
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    start=time.monotonic();manifest,observations,output=map(lambda p:Path(p).resolve(),(manifest,observations,output))
    source=json.loads(manifest.read_text());record=json.loads(observations.read_text())
    if record['source_manifest_sha256']!=digest(manifest) or not record.get('provenance'):raise ValueError('Attributed original rim pixels required')
    views={v['view_id']:v for v in source['views']};names=list(record['views']);raw=[];frozen={str(manifest):digest(manifest),str(observations):digest(observations)}
    for name in names:
        v=views[name];p=np.asarray(record['views'][name],float)*v['image_size']
        if p.ndim!=2 or p.shape[1]!=2 or len(p)<5 or not np.isfinite(p).all():raise ValueError('Five or more visible ellipse pixels per camera required')
        if digest(v['image'])!=v['image_sha256']:raise ValueError('Original image changed')
        frozen[v['image']]=digest(v['image']);raw.append(p)
    if len(names)<3:raise ValueError('At least three calibrated views for independent visible-rim geometry')
    theta=np.linspace(0,2*np.pi,128,endpoint=False);unit=np.c_[np.cos(theta),np.sin(theta),np.zeros(len(theta))]
    def ellipses(points):return [cv2.fitEllipse(np.asarray(p,dtype=np.float32).reshape(-1,1,2)) for p in points]
    def solve(measurements,indices,initial=None):
        design=[]
        for i in indices:
            name=names[i];v=views[name];p=measurements[i][0];c=np.asarray(v['intrinsics'])@np.asarray(v['camera_from_world'])[:3]
            design.extend([p[0]*c[2]-c[0],p[1]*c[2]-c[1]])
        _,_,axes=np.linalg.svd(design,full_matrices=False);centre=axes[-1,:3]/axes[-1,3]
        radii=[]
        for i in indices:
            v=views[names[i]];depth=(np.asarray(v['camera_from_world'])@np.r_[centre,1.])[2];radii.append(max(measurements[i][1])/2*depth/np.asarray(v['intrinsics'])[0,0])
        x0=np.r_[centre,0.,0.,np.log(np.median(radii))] if initial is None else initial
        def residual(x):
            rot=Rotation.from_rotvec([x[3],x[4],0.]).as_matrix();points=unit*np.exp(x[5]);points=points@rot.T+x[:3];errors=[]
            for i in indices:
                view=views[names[i]];pixel,depth=project(points,view['intrinsics'],view['camera_from_world']);c,size,angle=measurements[i]
                a=np.deg2rad(angle);r=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
                q=(pixel-np.asarray(c))@r;errors.extend(np.sqrt(np.sum((q/(np.asarray(size)/2))**2,axis=1))-1.)
                if np.any(depth<=0):return np.full(len(indices)*len(theta),1e3)
            return np.asarray(errors)
        fit=least_squares(residual,x0,bounds=(np.r_[centre-1.,-np.pi,-np.pi,np.log(.001)],np.r_[centre+1.,np.pi,np.pi,np.log(1.)]),max_nfev=300)
        normal=Rotation.from_rotvec([fit.x[3],fit.x[4],0.]).as_matrix()[:,2]
        camera_mean=np.mean([-np.asarray(views[names[i]]['camera_from_world'])[:3,:3].T@np.asarray(views[names[i]]['camera_from_world'])[:3,3] for i in indices],axis=0)
        if normal@(camera_mean-fit.x[:3])<0:normal=-normal
        return fit,normal
    measurement=ellipses(raw);indices=list(range(len(names)));fit,normal=solve(measurement,indices)
    sensitivity=[];rng=np.random.default_rng(0);sigma=float(record['point_uncertainty_px'])
    for _ in range(32):
        _,n=solve(ellipses([p+rng.normal(0,sigma,p.shape) for p in raw]),indices,fit.x);sensitivity.append(float(np.rad2deg(np.arccos(np.clip(n@normal,-1,1)))))
    loo=[]
    for omitted in indices:
        _,n=solve(measurement,[i for i in indices if i!=omitted],fit.x);loo.append(dict(omitted_view=names[omitted],normal_world=n.tolist(),angle_to_all_views_deg=float(np.rad2deg(np.arccos(np.clip(n@normal,-1,1))))))
    cone=max(float(np.quantile(sensitivity,.95)),max(r['angle_to_all_views_deg'] for r in loo))
    output.mkdir(parents=True,exist_ok=False)
    dump(output/'CIRCLE.json',dict(schema='dex-calibrated-visible-rim-v1',centre_world_m=fit.x[:3].tolist(),radius_m=float(np.exp(fit.x[5])),normal_world=normal.tolist(),normal_sensitivity_angle_deg=cone,
        normal_sensitivity_scope='Max of pixel-perturbation 95th percentile and leave-one-view-out angle; does not include unknown calibration or noncircular-shape bias',
        observed_ellipses={name:dict(centre_px=list(e[0]),diameters_px=list(e[1]),angle_deg=e[2]) for name,e in zip(names,measurement)},
        normalized_curve_residual_rms=float(np.sqrt(np.mean(fit.fun**2))),normal_leave_one_view_out=loo,pixel_uncertainty_px=sigma,input_sha256=frozen,program_sha256=digest(__file__),wall_s=time.monotonic()-start,
        source='Calibrated multi-view RGB circle estimate from attributed visible rim pixels, not measured depth or GT',retarget_results_used=False,physical_model_modified=False))
    print(output/'CIRCLE.json',flush=True)
    return json.loads((output/'CIRCLE.json').read_text())


def estimate_common_support_plane(views,clouds,prior):
    """Estimate a finite plane from mask reprojection and support relations.

    It is an explicit estimated common-support hypothesis, not measured depth.
    Candidate bounds/weights are numerical proposal settings, not score gates.
    """
    import cv2
    from scipy.optimize import minimize
    w=np.asarray(prior);n0=w[:3,2];u0=w[:3,0];v0=w[:3,1];origin=w[:3,3];diameter=max(float(np.linalg.norm(np.ptp(x,axis=0))) for x in clouds);base_height=float(np.median([np.min(x@n0) for x in clouds]))
    def plane(x):
     n=n0+u0*x[0]+v0*x[1];n/=np.linalg.norm(n);h=float(n@origin+x[2]);u=u0-n*(n@u0);u/=np.linalg.norm(u);v=np.cross(n,u);o=origin+n*(h-n@origin);world=np.eye(4);world[:3,:3]=np.column_stack([u,v,n]);world[:3,3]=o
     return n,h,world
    def measure(x,details=False):
     n,h,world=plane(x);homographies=[q['k']@q['e'][:3]@world[:,[0,1,3]] for q in views];scores=[];coverage=[]
     for i,j in ((i,j) for i in range(len(views)) for j in range(len(views)) if i!=j):
      try:t=homographies[j]@np.linalg.inv(homographies[i])
      except np.linalg.LinAlgError:return 1e4
      src=views[i];dst=views[j];pred=cv2.warpPerspective(src['mask'],t,dst['size'],flags=cv2.INTER_LINEAR);visible=cv2.warpPerspective(np.ones_like(src['mask']),t,dst['size'],flags=cv2.INTER_LINEAR);target=dst['mask']*visible
      union=float(np.maximum(pred,target).sum());score=float(np.minimum(pred,target).sum()/max(union,1e-9));cover=float(target.sum()/max(dst['mask'].sum(),1));scores.append(score);coverage.append(cover)
     distances=[float(np.min(points@n)-h) for points in clouds]
     # Relations constrain the plane: source background objects stay unchanged.
     # This is an estimate under their declared common-support hypothesis, not a
     # measurement of true tabletop depth or hidden table construction.
     relation=float(np.mean(np.abs(distances))/diameter)
     penetration=float(np.mean(np.maximum(-np.asarray(distances),0))/diameter)
     score=1-np.mean(scores)+relation+4*penetration
     if min(coverage)<.1:score+=1
     if details:return dict(directed_view_pairs=[[a['name'],b['name']] for a in views for b in views if a is not b],normal_world=n.tolist(),offset_plane_equation_m=-h,world_from_plane=world.tolist(),symmetric_mask_iou=scores,common_visible_mask_coverage=coverage,support_minimum_signed_distances_m=distances,relation_mean_abs_residual_m=float(np.mean(np.abs(distances))),objective=float(score))
     return float(score)
    best=[float('inf'),None]
    def objective(x):
     value=measure(x)
     if value<best[0]:best[:]=[value,np.array(x).copy()]
     return value
    fit=minimize(objective,[0,0,0],method='Powell',bounds=[(-.5,.5),(-.5,.5),(-diameter,diameter)],options=dict(maxfev=1600,maxiter=60,xtol=1e-5,ftol=1e-5));result=measure(best[1],True);n,h,world=plane(best[1]);footprints=[]
    for view in views:
     mask=view['full_mask'];y,x=np.nonzero(mask);stride=max(1,len(x)//20000);pixels=np.c_[x[::stride],y[::stride],np.ones(len(x[::stride]))];raw=view['original'];k=np.asarray(raw['intrinsics']);e=np.asarray(raw['camera_from_world']);centre=-e[:3,:3].T@e[:3,3];rays=np.linalg.solve(k,pixels.T).T@e[:3,:3];denom=rays@n;t=(h-centre@n)/denom;valid=np.isfinite(t)&(t>0)&(np.abs(denom)>1e-8);points=centre+rays[valid]*t[valid,None];footprints.append(points)
    points=np.concatenate(footprints);uv=(points-world[:3,3])@world[:3,:2];polygon=uv[ConvexHull(uv).vertices]@world[:3,:2].T+world[:3,3]
    result.update(finite_polygon_world_m=polygon.tolist(),footprint_bounds_world_m=np.array([points.min(0),points.max(0)]).tolist(),evaluations=int(fit.nfev),converged=bool(fit.success),best_measured_preserved=True)
    return result


def reconstruct_support_surface(manifest,mask_manifest,support_registrations,gravity_world,gravity_provenance,profile,stationary_evidence,output):
    """Existing calibrated workbench -> one estimated static working surface.

    Original GT trajectories are neither loaded nor used. The registered props
    are explicitly estimated context. A finite planar interpolation across
    observed occlusions is declared; no hidden table/legs/depth are measured.
    """
    import cv2,trimesh
    from .multiview_registration import triangulate_centres
    started=time.monotonic();manifest,mask_manifest,output=map(lambda p:Path(p).resolve(),(manifest,mask_manifest,output))
    source=json.loads(manifest.read_text());labels=json.loads(mask_manifest.read_text());output.mkdir(parents=True,exist_ok=False)
    if labels['source_manifest_sha256']!=digest(manifest) or not stationary_evidence:raise ValueError('Bound original calibration/masks and attributed stationary evidence required')
    bound={str(manifest):digest(manifest),str(mask_manifest):digest(mask_manifest)};by={v['view_id']:v for v in source['views']};views=[];rays=[]
    for row in labels['views']:
        v=by[row['view_id']];path=Path(row['mask'])
        if digest(path)!=row['mask_sha256'] or digest(v['image'])!=row['rgb_sha256'] or row['rgb_sha256']!=v['image_sha256']:raise ValueError('Original source image or attributed mask changed')
        pixels=np.asarray(Image.open(path).convert('L'))>0
        if list(pixels.shape[::-1])!=v['image_size'] or not pixels.any():raise ValueError('Finite source-pixel-aligned masks required')
        rays.append(dict(v,mask=pixels));scale=min(1.,256/max(pixels.shape));size=np.maximum(1,np.rint(np.array(v['image_size'])*scale)).astype(int);k=np.asarray(v['intrinsics'],float).copy();k[0]*=size[0]/pixels.shape[1];k[1]*=size[1]/pixels.shape[0]
        views.append(dict(name=v['view_id'],k=k,e=rigid(v['camera_from_world'],'camera_from_world'),mask=cv2.resize(pixels.astype('float32'),tuple(size),interpolation=cv2.INTER_AREA),full_mask=pixels,original=v,size=tuple(size)))
        bound[str(path)]=row['mask_sha256'];bound[v['image']]=v['image_sha256']
    if len(views)<2 or len({v['name'] for v in views})!=len(views):raise ValueError('At least two distinct actual calibrated views required')
    clouds=[];support_ids=[]
    for path in map(Path,support_registrations):
        packet=json.loads(path.read_text())
        if packet['selected'] is None:raise ValueError('Only qualified estimated background registrations support this hypothesis')
        row=packet['objects'][packet['selected']]
        if row.get('asset_provenance',{}).get('known_source_instance_identity') is not False:raise ValueError('Support relations use explicit estimated context, never tracked GT poses')
        if digest(row['mesh_path'])!=row['mesh_sha256'] or row['geometry_scale']!=1.:raise ValueError('Support mesh/frame changed')
        mesh=trimesh.load(row['mesh_path'],force='mesh',process=False);pose=rigid(row['initial_transform_world'],'estimated_support_pose');clouds.append(mesh.vertices@pose[:3,:3].T+pose[:3,3]);support_ids.append(row['object_id']);bound[str(path.resolve())]=digest(path);bound[row['mesh_path']]=row['mesh_sha256']
    if not clouds:raise ValueError('An attributed observed support relation needs estimated supporting props')
    gravity=np.asarray(gravity_world,float)
    if gravity.shape!=(3,) or not np.isfinite(gravity).all() or np.linalg.norm(gravity)==0 or not gravity_provenance:raise ValueError('Declared finite gravity orientation prior required')
    normal=-gravity/np.linalg.norm(gravity);centre,_=triangulate_centres(rays);centre-=normal*(centre@normal-float(np.median([np.min(x@normal) for x in clouds])));x=np.asarray(rays[0]['camera_from_world'])[:3,:3].T[:,0];x-=normal*(x@normal);x/=np.linalg.norm(x);prior=np.eye(4);prior[:3,:3]=np.column_stack([x,np.cross(normal,x),normal]);prior[:3,3]=centre
    estimate=estimate_common_support_plane(views,clouds,prior);pose=np.asarray(estimate['world_from_plane']);polygon=np.asarray(estimate['finite_polygon_world_m']);uv=(polygon-pose[:3,3])@pose[:3,:2];n=len(uv)
    # Reuse the existing finite-support volume prior, extruded BELOW the
    # estimated top. This is not a measured physical tabletop thickness.
    from agent_retarget.rgbd.measured_scene import SUPPORT_VOLUME_THICKNESS_M
    thickness=SUPPORT_VOLUME_THICKNESS_M;vertices=np.r_[np.c_[uv,np.zeros(n)],np.c_[uv,np.full(n,-thickness)]];faces=[]
    for i in range(1,n-1):faces.extend([(0,i,i+1),(n,n+i+1,n+i)])
    for i in range(n):
        j=(i+1)%n;faces.extend([(i,n+i,n+j),(i,n+j,j)])
    mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    if not mesh.is_watertight or mesh.volume<=0 or not np.isfinite(vertices).all():raise ValueError('Finite positive watertight collision sheet required')
    mesh_path=output/'model.obj';mesh.export(mesh_path);gaps=np.asarray(estimate['support_minimum_signed_distances_m']);scores=np.asarray(estimate['symmetric_mask_iou'])
    # The source relation has an actual metric contact check using the existing
    # support profile. Mask overlap is reported in its own observation domain;
    # it is not a claim of sensor depth or absolute 3-D reconstruction accuracy.
    from .multiview_registration import RegistrationSettings
    observation_profile=RegistrationSettings()
    accepted=bool(np.isfinite(scores).all() and np.mean(scores)>=observation_profile.minimum_mean_iou and np.min(scores)>=observation_profile.minimum_view_iou and min(estimate['common_visible_mask_coverage'])>=.1 and np.isfinite(gaps).all() and np.min(gaps)>=-profile['support_gap_tolerance_m'] and np.max(gaps)<=profile['support_contact_band_m'])
    evidence=output/'SURFACE_ESTIMATE.json';dump(evidence,dict(schema='dex-observed-common-support-surface-v1',estimate=estimate,mesh_path=str(mesh_path),mesh_sha256=digest(mesh_path),input_sha256=bound,gravity_provenance=gravity_provenance,profile=profile,stationary_evidence=stationary_evidence,support_volume_thickness_m=thickness,thickness_prior_source='Existing rgbd.measured_scene.SUPPORT_VOLUME_THICKNESS_M; fixed model prior, extrusion below estimated top',observation_profile=dict(minimum_mean_mask_reprojection_iou=observation_profile.minimum_mean_iou,minimum_pair_mask_reprojection_iou=observation_profile.minimum_view_iou,minimum_common_visible_coverage=.1,scope='Existing observation agreement thresholds, not measured Depth precision or CAD equality'),thickness_is_measured=False,depth_measured=False,absolute_depth_certified=False,original_gt_or_trajectory_used=False,original_assets_modified=False,source_world_units='metres',source_frame_preserved=True,relation_contact_within_existing_profile=accepted,independent_scene_review_required=True,assumptions=['Attributed estimated props share the visible stationary working support','Finite planar interpolation of observed masks across occlusion; hidden construction and cloth folds unresolved','Mask reprojection and support residual are not sensor depth accuracy']))
    row=dict(object_id=labels['object_id'],asset_id='observed_surface_'+labels['object_id'],mesh_path=str(mesh_path),mesh_sha256=digest(mesh_path),initial_transform_world=pose.tolist(),geometry_scale=1.,registration_accepted=accepted,template_geometry=None,template_shape_estimate=None,
        mean_silhouette_iou=None,minimum_silhouette_iou=None,mean_mask_reprojection_iou=float(scores.mean()),minimum_mask_reprojection_iou=float(scores.min()),
        scene_geometry_role='observed_working_surface',environment_stationary=True,surface_evidence=dict(path=str(evidence),sha256=digest(evidence)),
        asset_provenance=dict(asset_source_dataset='calibrated_source_observation',binding='Estimated finite common-support surface, not GT or measured Depth',known_source_instance_identity=False,runtime_mesh_units_to_m=1.),
        evidence=dict(source_manifest=str(manifest),source_manifest_sha256=digest(manifest),mask_manifest=str(mask_manifest),mask_manifest_sha256=digest(mask_manifest),surface_estimate=str(evidence),surface_estimate_sha256=digest(evidence)),
        parameter_status='Estimated finite stationary working surface from calibrated mask reprojection and attributed non-GT support relations; hidden table construction unknown',physical_role='Static observed environment support; no tracked-object constraint or actuation')
    dump(output/'REGISTRATION.json',dict(schema='dex-multiview-background-registration-v1',objects=[row],selected=0 if accepted else None,input_sha256={**bound,str(mesh_path):digest(mesh_path),str(evidence):digest(evidence)},program_sha256=digest(__file__),wall_s=time.monotonic()-started,ground_truth_trajectory_used=False,full_execution_verified=False))
    return row


def reconstruct_boundary_support(manifest, observations, output, *, stationary_evidence):
    """Use observed finite plane corners for a simple local support candidate.

    Reuse calibrated triangulation. The returned pose is an attributed estimate;
    source mesh trajectories cannot serve as the measuring points. The owner
    still tests the actual installed bearing and clearance.
    """
    import trimesh
    from scipy.spatial import ConvexHull
    from agent_retarget.rgbd.measured_scene import SUPPORT_VOLUME_THICKNESS_M
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    result,=reconstruct_quadrilateral(manifest,observations,output/'boundary')
    raw=json.loads((output/'boundary/SURFACES.json').read_text())
    polygon=np.asarray(result['finite_polygon_world_m'],float);center=polygon.mean(0)
    normal=np.asarray(result['normal_world'],float)
    x=polygon[1]-polygon[0];x-=normal*(normal@x);x/=np.linalg.norm(x)
    pose=np.eye(4);pose[:3,:3]=np.column_stack([x,np.cross(normal,x),normal]);pose[:3,3]=center
    uv=(polygon-center)@pose[:3,:2];hull=ConvexHull(uv)
    uv=uv[hull.vertices];n=len(uv)
    if n!=4 or not np.isfinite(uv).all() or hull.volume<=1e-8:
        raise ValueError('Choose a finite observed convex four-corner bearing patch.')
    thickness=SUPPORT_VOLUME_THICKNESS_M
    vertices=np.r_[np.c_[uv,np.zeros(n)],np.c_[uv,np.full(n,-thickness)]]
    faces=[]
    for i in range(1,n-1):faces.extend([(0,i,i+1),(n,n+i+1,n+i)])
    for i in range(n):
        j=(i+1)%n;faces.extend([(i,n+i,n+j),(i,n+j,j)])
    mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    if not mesh.is_watertight or not mesh.is_convex or mesh.volume<=0:
        raise ValueError('The measured polygon must produce a finite closed convex support.')
    path=output/'model.obj';mesh.export(path)
    estimate=dict(result,world_from_plane=pose.tolist())
    evidence=output/'SURFACE_ESTIMATE.json'
    inputs=raw['input_sha256'];source=Path(manifest).resolve()
    dump(evidence,dict(schema='dex-observed-boundary-support-v1',estimate=estimate,
         mesh_path=str(path),mesh_sha256=digest(path),input_sha256=inputs,
         stationary_evidence=stationary_evidence,boundary_record=dict(path=str(output/'boundary/SURFACES.json'),sha256=digest(output/'boundary/SURFACES.json')),
         support_volume_thickness_m=thickness,thickness_is_measured=False,depth_measured=False,
         source_frame_preserved=True,original_gt_or_trajectory_used=False,original_assets_modified=False,
         local_support=True,independent_scene_review_required=True))
    oid=result['surface_id']
    row=dict(object_id=oid,asset_id='observed_surface_'+oid,mesh_path=str(path),mesh_sha256=digest(path),
         initial_transform_world=pose.tolist(),geometry_scale=1.,registration_accepted=True,
         scene_geometry_role='observed_working_surface',environment_stationary=True,local_support=True,
         surface_evidence=dict(path=str(evidence),sha256=digest(evidence)),
         asset_provenance=dict(asset_source_dataset='calibrated_source_observation',known_source_instance_identity=False,runtime_mesh_units_to_m=1.),
         evidence=dict(source_manifest=str(source),source_manifest_sha256=digest(source),surface_estimate=str(evidence),surface_estimate_sha256=digest(evidence)),
         parameter_status='Owner-attributed calibrated local bearing estimate with reported reprojection and plane residual; physical bearing remains to be tested.',
         physical_role='Static local bearing patch; no tracked body control or trajectory constraint')
    dump(output/'REGISTRATION.json',dict(schema='dex-multiview-background-registration-v1',objects=[row],selected=0,
         input_sha256={**inputs,str(path):digest(path),str(evidence):digest(evidence)},program_sha256=digest(__file__),
         ground_truth_trajectory_used=False,full_execution_verified=False))
    return row


def attach_support_volume(record,output):
    """Install the exact closed convex support volume, never a surface shell."""
    import shutil,trimesh
    from .collision_audit import measure_geometry
    from agent_retarget.retarget.physics_scene import ScenePhysics
    source=Path(record['mesh_path']);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    evidence=Path(record['surface_evidence']['path'])
    if digest(source)!=record['mesh_sha256'] or digest(evidence)!=record['surface_evidence']['sha256'] or record.get('registration_accepted') is not True:
        raise ValueError('Bound qualified observed support volume required')
    mesh=trimesh.load(source,force='mesh',process=False)
    if not mesh.is_watertight or not mesh.is_convex or mesh.volume<=0:
        raise ValueError('The exact-volume provider only admits a closed positive convex working volume')
    part=output/'0.obj';shutil.copyfile(source,part)
    if digest(part)!=digest(source):raise ValueError('Exact convex support component changed')
    profile=ScenePhysics().packet();measurement=output/'measurement';measurement.mkdir()
    # Here zero is a proved same-byte convex-component identity, not a missing
    # legacy CoACD metric. Independent numerical measurements still run below.
    surface,void=measure_geometry(mesh,[mesh.copy()],measurement,profile=profile,cached_collision_error_m=0.,identity=dict(source_sha256=digest(source),collision_sha256={str(part):digest(part)}))
    material_path=measurement/'MATERIAL.json'
    material=json.loads(material_path.read_text()) if material_path.is_file() else {}
    if not surface['passed'] or not void['passed'] or material.get('passed') is not True or material.get('material_classification_reliable') is not True:
        raise ValueError('Exact support volume requires actual union-boundary, material and free-space measurements')
    receipt=output/'CONVEX_VOLUME.json';dump(receipt,dict(schema='dex-exact-convex-observed-support-volume-v1',source_sha256=digest(source),collision_sha256={str(part):digest(part)},convex_closed_positive_volume_verified=True,source_component_bytes_identical=True,solid_material_preserved=True,profile=profile,surface=dict(path=str(measurement/'SURFACE.json'),sha256=digest(measurement/'SURFACE.json')),free_space=dict(path=str(measurement/'FREE_SPACE.json'),sha256=digest(measurement/'FREE_SPACE.json')),material=dict(path=str(material_path),sha256=digest(material_path)),measurement_protocol=surface['measurement_protocol'],program_sha256=digest(__file__)))
    return dict(record,collision_paths=[str(part)],collision_provider=dict(method='Exact closed convex observed support volume',record=str(receipt),record_sha256=digest(receipt),hulls=1,profile=profile,maximum_sampled_surface_error_m=surface['maximum_source_to_collision_distance_m'],source_component_bytes_identical=True,solid_material_preserved=True,scope='Actual convex component equals the source support-volume prior; independently measured union boundary, material and free space',full_scene_or_dynamics_verified=False))


def reconstruct_anchored_support(manifest, mask_manifest, output, *, source, source_card,
                                 anchors, gravity_world, stationary_evidence):
    """Estimate a finite horizontal support from real visible masks and released
    rigid undersides. Its elevation is an attributed physical prior, never depth
    GT; the original scene owner decides whether the installed support works.
    """
    import cv2
    import trimesh
    from types import SimpleNamespace
    from scipy.spatial import ConvexHull
    from agent_retarget.scene_init.pipeline import transform_source, MeshPool
    from agent_retarget.rua.scene_source_clock import rgb_frame_to_motion
    from agent_retarget.rgbd.rgb_support_proxy import plane_points
    from agent_retarget.rgbd.measured_scene import SUPPORT_VOLUME_THICKNESS_M
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    manifest=Path(manifest);mask_manifest=Path(mask_manifest)
    src=json.loads(manifest.read_text());masks=json.loads(mask_manifest.read_text())
    if masks['source_manifest_sha256']!=digest(manifest):
        raise ValueError('Use attributed masks from the calibrated view bundle.')
    card=Path(source_card['path'])
    if digest(card)!=source_card['sha256']:
        raise ValueError('Source card changed.')
    # Shared source-clock mapping and exact released mesh scale.
    source.verify_inputs()
    times,poses=transform_source(source.motion)
    ids=list(map(str,source.motion['object_ids']))
    normal=-np.asarray(gravity_world,float)
    if normal.shape!=(3,) or not np.isfinite(normal).all() or np.linalg.norm(normal)<1e-6:
        raise ValueError('Choose the actual nonzero declared scene gravity.')
    normal/=np.linalg.norm(normal)
    meshes=MeshPool(source.meshes)
    refs={str(manifest):digest(manifest),str(mask_manifest):digest(mask_manifest),
          str(card):source_card['sha256'],str(source.motion_path):digest(source.motion_path)}
    observed=set(stationary_evidence['source_frames'])
    facts=[];bottoms=[];anchor_footprints=[]
    for anchor in anchors:
        oid=anchor['object_id'];frame=anchor['frame_index']
        if oid not in ids or frame not in observed:
            raise ValueError('Anchor a released rigid object at an actually observed stationary bearing frame.')
        t,k=rgb_frame_to_motion(card,[frame],times);i=ids.index(oid);p=poses[k[0],i]
        mesh=Path(source.meshes[oid]);refs[str(mesh)]=digest(mesh)
        world=meshes.get(oid)['verts']@p[:3,:3].T+p[:3,3]
        level=float(np.min(world@normal))
        bottoms.append(level)
        # A visible mask omits material hidden by the seated rigid part. The
        # witnessed underside bounds the required occluded footprint. Use the
        # lower material vertices, not the object's full swept envelope.
        contact=world[(world@normal)-level<=.002]
        anchor_footprints.append(contact)
        facts.append(dict(object_id=oid,frame_index=frame,source_time_s=float(t[0]),motion_row=int(k[0]),
                                       measured_pose_sample_time_s=float(times[k[0]]),underside_height_m=level,
                                       mesh_sha256=refs[str(mesh)]))
    if not bottoms:raise ValueError('Supply at least one source-observed bearing anchor.')
    height=float(np.median(bottoms))
    # Use the existing calibrated ray-plane utility on contours of the real
    # attributed masks. The planar convex footprint can bridge occlusions;
    # it is a local support estimate and does not assert hidden geometry.
    by={v['view_id']:v for v in src['views']};points=[];counts=[]
    for row in masks['views']:
        v=by[row['view_id']];path=Path(row['mask'])
        if digest(path)!=row['mask_sha256'] or row['rgb_sha256']!=v['image_sha256']:
            raise ValueError('Source mask or calibrated image identity changed.')
        img=Path(v['image'])
        if digest(img)!=v['image_sha256']:raise ValueError('Source image changed.')
        refs[str(path)]=row['mask_sha256'];refs[str(img)]=v['image_sha256']
        pixels=np.asarray(Image.open(path).convert('L'))>0
        if list(pixels.shape[::-1])!=v['image_size']:raise ValueError('Use the original aligned mask.')
        contours,_=cv2.findContours(pixels.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours:raise ValueError('No visible attributed planar surface.')
        contour=max(contours,key=cv2.contourArea).reshape(-1,2).astype(float)
        if len(contour)<3:raise ValueError('A finite visible surface polygon is required.')
        cam=np.linalg.inv(rigid(v['camera_from_world'],'camera_from_world'))
        mapping=SimpleNamespace(poses=np.asarray([cam]),K=np.asarray(v['intrinsics'],float))
        xyz=plane_points(mapping,0,contour,normal,height)
        points.extend(xyz.tolist());counts.append(dict(view_id=row['view_id'],contour_points=len(xyz)))
    if len(counts)<2:raise ValueError('Use at least two actual calibrated mask observations.')
    # Infer only the same locally observed convex bearing plane beneath
    # the named stationary objects; retain the visible footprint evidence.
    xyz=np.vstack([np.asarray(points,float),*anchor_footprints])
    xyz+=(height-xyz@normal)[:,None]*normal
    axes=np.linalg.svd(normal[None],full_matrices=True)[2][1:].T
    if np.linalg.det(np.column_stack([axes,normal]))<0:axes[:,1]*=-1
    center=xyz.mean(0);center+=(height-center@normal)*normal
    uv=(xyz-center)@axes;hull=ConvexHull(uv);uv=uv[hull.vertices]
    if hull.volume<=1e-8:raise ValueError('The source mask gives a degenerate finite support.')
    # The hull planes are horizontal; make one thin closed convex volume.
    n=len(uv);thickness=SUPPORT_VOLUME_THICKNESS_M
    vertices=np.r_[np.c_[uv,np.zeros(n)],np.c_[uv,np.full(n,-thickness)]]
    faces=[]
    for i in range(1,n-1):faces.extend([(0,i,i+1),(n,n+i+1,n+i)])
    for i in range(n):
        j=(i+1)%n;faces.extend([(i,n+i,n+j),(i,n+j,j)])
    mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    if not mesh.is_watertight or not mesh.is_convex or mesh.volume<=0:raise ValueError('Expected a closed convex support volume.')
    pose=np.eye(4);pose[:3,:3]=np.column_stack([axes,normal]);pose[:3,3]=center
    path=output/'model.obj';mesh.export(path)
    estimate=dict(world_from_plane=pose.tolist(),normal_world=normal.tolist(),
                  level_m=height,anchor_height_spread_m=float(np.ptp(bottoms)),
                  anchor_facts=facts,occluded_bearing_footprint_from_selected_undersides=True,finite_polygon_world_m=(center+uv@axes.T).tolist(),visible_contours=counts)
    evidence=output/'SURFACE_ESTIMATE.json'
    dump(evidence,dict(schema='dex-source-anchored-support-v1',estimate=estimate,mesh_path=str(path),mesh_sha256=digest(path),
         input_sha256=refs,stationary_evidence=stationary_evidence,support_volume_thickness_m=thickness,
         thickness_is_measured=False,depth_measured=False,absolute_depth_certified=False,source_frame_preserved=True,
         original_gt_or_trajectory_used=True,original_assets_modified=False,local_support=True,
         independent_scene_review_required=True))
    oid=masks['object_id']
    row=dict(object_id=oid,asset_id='observed_surface_'+oid,mesh_path=str(path),mesh_sha256=digest(path),
         initial_transform_world=pose.tolist(),geometry_scale=1.,registration_accepted=True,
         scene_geometry_role='observed_working_surface',environment_stationary=True,local_support=True,
         surface_evidence=dict(path=str(evidence),sha256=digest(evidence)),
         asset_provenance=dict(asset_source_dataset='calibrated_source_observation_and_released_rigid_bearing_prior',
                               known_source_instance_identity=False,runtime_mesh_units_to_m=1.),
         evidence=dict(source_manifest=str(manifest),source_manifest_sha256=digest(manifest),surface_estimate=str(evidence),surface_estimate_sha256=digest(evidence)),
         parameter_status='Source-anchored local bearing estimate; original track unchanged; not depth GT.',
         physical_role='Finite stationary working surface, no tracked body control.')
    dump(output/'REGISTRATION.json',dict(schema='dex-multiview-background-registration-v1',objects=[row],selected=0,
         input_sha256={**refs,str(path):digest(path),str(evidence):digest(evidence)},program_sha256=digest(__file__),
         ground_truth_trajectory_used=True,full_execution_verified=False))
    return row
