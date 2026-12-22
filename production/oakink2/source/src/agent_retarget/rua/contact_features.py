"""Measure named contact features in simultaneous ORIGINAL camera pixels.

Transfer from RAX bandu.align: relative features in the same images, calibrated
numerical estimation and explicit unobservability. No task-specific color or
geometry constants, predicted 3D target, hidden depth or GT are inputs.
"""
import numpy as np
from .hand_triangulation import triangulate_points
from .program import ToolFeedbackError


def measure(features,views):
    names=[f['feature_id'] for f in features]
    if not names or len(set(names))!=len(names):
        raise ToolFeedbackError('Use distinct feature IDs for the observed finger pad and object part, with consistent identities across cameras')
    by_camera={v['view_id']:v for v in views};results={}
    for feature in features:
        hits=[];used=set()
        for row in feature['observations']:
            camera=row['camera_id']
            if camera not in by_camera or camera in used:
                raise ToolFeedbackError('Use distinct actual camera IDs for each feature')
            used.add(camera)
            if row['visibility']!='visible':continue
            point=np.asarray(row['uv_original_pixels'],float);view=by_camera[camera]
            if point.shape!=(2,) or not np.isfinite(point).all() or not (0<=point[0]<view['image_size'][0] and 0<=point[1]<view['image_size'][1]):
                raise ToolFeedbackError('Name finite pixels in the original uncropped camera grid, not a collage or normalized ROI')
            hits.append((view,point))
        if len(hits)<2:
            results[feature['feature_id']]=dict(observable=False,reason='fewer_than_two_visible_views',point_calibration_source_m=None);continue
        try:
            k=np.asarray([v['intrinsics'] for v,p in hits]);ext=np.asarray([v['original_camera_from_calibration_source'] for v,p in hits]);uv=np.asarray([p for v,p in hits])[:,None,:]
            points,report=triangulate_points(uv,k,ext)
            inliers=np.asarray(report['joints'][0]['inlier_views'],int)
            centers=np.asarray([-ext[i,:3,:3].T@ext[i,:3,3] for i in inliers])
            baselines=np.linalg.norm(centers[:,None]-centers,axis=-1)
            point=points[0];projections=(k@ext[:,:3])[inliers]
            def project(x):
                q=projections@np.r_[x,1.];return (q[:,:2]/q[:,2:]).ravel()
            delta=1e-5;jac=np.stack([(project(point+np.eye(3)[i]*delta)-project(point-np.eye(3)[i]*delta))/(2*delta) for i in range(3)],axis=1)
            singular=np.linalg.svd(jac,compute_uv=False)
            if singular[-1]<=1e-12*singular[0]:raise ValueError('Inlier views have degenerate local depth sensitivity')
            results[feature['feature_id']]=dict(observable=True,point_calibration_source_m=point.tolist(),
                description=feature['description'],camera_ids=[v['view_id'] for v,p in hits],
                reprojection_error_px=report['joints'][0]['reprojection_error_px'],inlier_views=report['joints'][0]['inlier_views'],
                inlier_camera_ids=[hits[i][0]['view_id'] for i in inliers],
                max_camera_baseline_m=float(baselines.max()),projection_condition_number=float(singular[0]/singular[-1]),
                local_one_pixel_axis_std_m=np.sqrt(np.diag(np.linalg.pinv(jac.T@jac))).tolist(),
                uncertainty_scope='Local linear one-pixel sensitivity, not calibrated confidence or feature identity proof')
        except ValueError as exc:
            results[feature['feature_id']]=dict(observable=False,reason=str(exc),point_calibration_source_m=None)
    relative=[]
    for a in range(len(names)):
        for b in range(a+1,len(names)):
            x,y=results[names[a]],results[names[b]]
            if x['observable'] and y['observable']:
                diff=np.asarray(y['point_calibration_source_m'])-x['point_calibration_source_m']
                relative.append(dict(from_feature=names[a],to_feature=names[b],vector_calibration_source_m=diff.tolist(),distance_m=float(np.linalg.norm(diff)),
                    common_original_camera_ids=sorted(set(x['inlier_camera_ids'])&set(y['inlier_camera_ids']))))
    return dict(features=results,relative_features=relative,coordinates='Measured original calibration-source frame, metres',
        source='Agent-labelled original 2D pixels + measured K/E; no estimated object pose used in measurement',
        prediction_is_not_measurement=True,contact_accepted=False,physics_steps=0,
        next_action='Compare the same measured finger/part across event instants. Unobservable or mismatched features need another real view or reannotation, not propagation of the predicted object anchor.')
