"""Finite support hypotheses measured from calibrated RGB feature tracks."""
import json
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull, QhullError

from agent_retarget.common import digest, dump
from .observations import load
from .rgbd_contract import relative_file
from .support_factors import fit_plane

SCHEMA = 'dex-rgb-support-scene-v1'
CHECK = 'RGB_SUPPORT_CHECK.json'


def sparse_reprojection_statistics(poses, points, offsets, indices, pixels, intrinsics):
    """Measure only observations actually retained on the archived pinhole pixel grid."""
    poses, points, offsets, indices, pixels, intrinsics = map(
        np.asarray, (poses, points, offsets, indices, pixels, intrinsics))
    count = len(indices)
    if (poses.shape != (len(poses),4,4) or points.ndim != 2 or points.shape[1] != 3
            or offsets.shape != (len(poses)+1,) or offsets.dtype.kind not in 'iu'
            or offsets[0] != 0 or offsets[-1] != count or np.any(offsets[1:] < offsets[:-1])
            or indices.shape != (count,) or indices.dtype.kind not in 'iu'
            or np.any(indices < 0) or np.any(indices >= len(points)) or pixels.shape != (count,2)
            or intrinsics.shape != (3,3) or not np.isfinite(intrinsics).all()):
        raise ValueError('Sparse map observations must bind valid point indices and pixels to each camera')
    errors = []
    behind = 0
    for frame, transform in enumerate(np.linalg.inv(poses)):
        section = slice(offsets[frame],offsets[frame+1])
        camera = points[indices[section]] @ transform[:3,:3].T + transform[:3,3]
        uv = pixels[section]
        finite = np.isfinite(camera).all(axis=1) & np.isfinite(uv).all(axis=1)
        behind += int(np.count_nonzero(finite & (camera[:,2] <= 0)))
        visible = finite & (camera[:,2] > 0)
        projected = camera[visible] @ intrinsics.T
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            delta = projected[:,:2] / projected[:,2,None] - uv[visible]
            error = np.hypot(delta[:,0], delta[:,1])
        errors.append(error[np.isfinite(error)])
    residual = np.concatenate(errors) if errors else np.array([])
    return dict(observation_count=count, valid_count=int(residual.size), behind_camera_count=behind,
                invalid_count=int(count - residual.size - behind),
                mean_px=float(np.mean(residual)) if residual.size else None,
                median_px=float(np.median(residual)) if residual.size else None,
                p95_px=float(np.quantile(residual,.95)) if residual.size else None,
                maximum_px=float(np.max(residual)) if residual.size else None)


class RGBMap:
    def __init__(self, source, receipt):
        self.source, self.receipt = Path(source).resolve(), Path(receipt).resolve()
        self.record = json.loads(self.receipt.read_text())
        self.archive = self.receipt.parent/'MAP.npz'
        self.rectified = Path(self.record['rectified_manifest'])
        if (self.record['schema'] != 'dex-visual-sparse-map-v1'
                or self.record['source_manifest_sha256'] != digest(self.source)
                or self.record['map_sha256'] != digest(self.archive)
                or self.record['rectified_manifest_sha256'] != digest(self.rectified)
                or self.record['camera_annotation_loaded'] is not False):
            raise ValueError('RGB projection map has inconsistent source or observation authority')
        if self.record['depth_array_read'] is not False:
            from .monocular_geometry import assert_same_rgb

            binding = self.record.get('scale_evidence') or {}
            if (set(binding) != {'metric_manifest', 'metric_manifest_sha256', 'calculation', 'calculation_sha256'}
                    or self.record.get('depth_published') is not False
                    or digest(binding['metric_manifest']) != binding['metric_manifest_sha256']
                    or digest(binding['calculation']) != binding['calculation_sha256']):
                raise ValueError('Bind the independent scalar estimate for RGB-derived metric scale')
            scale = json.loads(Path(binding['calculation']).read_text())
            if (scale.get('source_manifest_sha256') != self.record['source_manifest_sha256']
                    or scale.get('metric_manifest_sha256') != binding['metric_manifest_sha256']
                    or scale.get('scale_m_per_unit') != self.record.get('scale_m_per_unit')
                    or scale.get('camera_annotation_loaded') is not False):
                raise ValueError('RGB projection map scale and its source do not agree')
            assert_same_rgb(self.source, binding['metric_manifest'])
        self.raw = load(self.source)
        self.view = json.loads(self.rectified.read_text())
        if self.view.get('schema_version')!='dex-visual-input-v1':
            raise ValueError('RGB map needs the rectified source stream')
        with np.load(self.archive, allow_pickle=False) as data:
            self.times, self.poses, self.points, self.offsets, self.indices, self.pixels = (
                data[name] for name in ('source_time_s','world_from_camera','points','offsets','indices','pixels'))
        if any(not np.array_equal(self.times,[x['source_time_s'] for x in stream['frames']])
               for stream in (self.raw,self.view)) or self.poses.shape != (len(self.times),4,4):
            raise ValueError('RGB projection map must cover the complete, exact source clock')
        for raw,rectified in zip(self.raw['frames'],self.view['frames']):
            if digest(relative_file(self.source.parent,raw['rgb']))!=rectified['original_rgb_sha256']:
                raise ValueError('Original source RGB changed after lens rectification')
        self.size = np.array([self.view['camera']['width'],self.view['camera']['height']])
        k = self.record['intrinsics']
        self.K = np.array([[k['fx'],0,k['cx']],[0,k['fy'],k['cy']],[0,0,1]])

    @cached_property
    def reprojection(self):
        return sparse_reprojection_statistics(
            self.poses, self.points, self.offsets, self.indices, self.pixels, self.K)

    def image(self, frame):
        path = relative_file(self.rectified.parent,self.view['frames'][frame]['rgb'])
        if digest(path) != self.record['rectified_rgb_hashes'][frame]:
            raise ValueError('Rectified RGB changed after feature extraction')
        return path

    def from_original_mask(self, frame, mask):
        """Map an attributed original mask onto the geometry of this RGB view."""
        return self._remap_source(frame,np.asarray(mask,dtype=np.uint8)).astype(bool)

    def from_original_depth(self, frame, depth):
        """Carry observed depth samples to the rectified rays without inventing new samples."""
        return self._remap_source(frame,np.asarray(depth,dtype=np.float32))

    def _remap_source(self, frame, array):
        import cv2

        if array.shape!=(self.raw['camera']['height'],self.raw['camera']['width']):
            raise ValueError('The image-aligned array is not on the original source grid')
        declared=self.record.get('pixel_transform_binding')
        if not declared:
            raw=relative_file(self.source.parent,self.raw['frames'][frame]['rgb'])
            if np.array_equal(self.size,array.shape[::-1]) and digest(raw)==digest(self.image(frame)):
                return array
            raise ValueError('This calibrated RGB view needs a bound pixel transform')
        x,y=self.source_pixel_map
        return cv2.remap(array,x,y,cv2.INTER_NEAREST)

    @cached_property
    def source_pixel_map(self):
        declared=self.record['pixel_transform_binding']
        if digest(declared['path'])!=declared['sha256']:
            raise ValueError('The original-to-calibrated pixel transform changed')
        with np.load(declared['path'],allow_pickle=False) as data:
            x=data['rectified_pixel_to_original_x']
            y=data['rectified_pixel_to_original_y']
            if (x.shape!=tuple(self.size[::-1]) or y.shape!=x.shape
                    or not np.allclose(data['rectified_camera_matrix'],self.K)):
                raise ValueError('The mask projection has a different calibrated grid')
            return x,y

    def camera_binding(self):
        return dict(path=str(self.archive), sha256=digest(self.archive),
                    receipt=str(self.receipt), receipt_sha256=digest(self.receipt))

    def mask(self, frame, polygon):
        if not 0 <= frame < len(self.times):
            raise ValueError('Region lies outside the source clock')
        vertices = np.asarray(polygon,dtype=float)
        if not np.isfinite(vertices).all() or np.any((vertices < 0) | (vertices > 1)):
            raise ValueError('Region must use normalized rectified RGB coordinates')
        mask = Image.new('1',tuple(self.size))
        ImageDraw.Draw(mask).polygon([tuple(p) for p in vertices*self.size],fill=1)
        return np.asarray(mask)

    def region(self, frame, polygon):
        mask = self.mask(frame, polygon)
        span = slice(*self.offsets[frame:frame+2])
        uv = np.clip(self.pixels[span].astype(int),0,self.size-1)
        return self.indices[span][mask[uv[:,1],uv[:,0]]]

    def project(self, frame, vertices):
        transform = np.linalg.inv(self.poses[frame])
        camera = vertices @ transform[:3,:3].T + transform[:3,3]
        uv = camera @ self.K.T
        return uv[:,:2]/np.maximum(uv[:,2:],1e-6), camera[:,2]>0

    def triangulate(self, observations):
        """Estimate one stationary landmark; measure it in a withheld view."""
        rows=sorted(observations,key=lambda row:row['frame_index'])
        frames=[row['frame_index'] for row in rows]
        if len(set(frames))<3 or len(frames)!=len(set(frames)):
            raise ValueError('Choose at least three distinct views of each static landmark')
        matrices=[]
        for row in (rows[0],rows[-1]):
            camera=self.K @ np.linalg.inv(self.poses[row['frame_index']])[:3]
            u,v=np.asarray(row['xy'])*self.size
            matrices.extend((u*camera[2]-camera[0],v*camera[2]-camera[1]))
        _, singular, vectors=np.linalg.svd(matrices)
        homogeneous=vectors[-1]
        if abs(homogeneous[3])<1e-8 or singular[-2]<1e-4:
            raise ValueError('The selected views do not constrain the landmark range')
        point=homogeneous[:3]/homogeneous[3]
        residual=[]
        for row in rows:
            predicted,visible=self.project(row['frame_index'],point[None])
            if not visible[0]:
                raise ValueError('Static landmark triangulates behind a selected camera')
            residual.append(float(np.linalg.norm(predicted[0]-np.asarray(row['xy'])*self.size)))
        directions=point-self.poses[np.asarray(frames),:3,3]
        rays=directions/np.linalg.norm(directions,axis=1,keepdims=True)
        angle=np.degrees(np.arccos(np.clip(rays[0]@rays[-1],-1,1)))
        if angle<1.5 or max(residual)>9.:
            raise ValueError(f'Landmark does not agree across RGB views (baseline {angle:.1f}°, max error {max(residual):.1f}px)')
        return point, max(residual[1:-1])


def _visible_outline(mapping, rows, normal, offset):
    """Measure an independently drawn silhouette on the already fitted plane."""
    from .rgb_support_proxy import plane_points

    frames = [row['frame_index'] for row in rows]
    if len(frames) < 2 or len(set(frames)) != len(frames):
        raise ValueError('Draw the same support boundary on two or more distinct source frames')
    outlines = []
    for row in rows:
        if not 0 <= row['frame_index'] < len(mapping.times):
            raise ValueError('Draw the support boundary on the original source clock')
        pixels = np.asarray(row['polygon'], dtype=float)
        if (pixels.ndim != 2 or pixels.shape[1] != 2 or len(pixels) < 3
                or not np.isfinite(pixels).all() or np.any((pixels < 0) | (pixels > 1))):
            raise ValueError('Draw the support boundary with finite normalized source pixels')
        outlines.append(plane_points(mapping, row['frame_index'], pixels*mapping.size, normal, -offset))
    axes = np.linalg.svd(normal[None], full_matrices=True)[2][1:]
    try:
        boundaries = [outline[ConvexHull(outline @ axes.T).vertices] for outline in outlines]
    except QhullError as exc:
        raise ValueError('Trace a visible two-dimensional support boundary before requesting a fit') from exc
    polygon = boundaries[0]

    checks = []
    for frame, boundary in zip(frames[1:], boundaries[1:]):
        forward = _distance_to_edges(boundary, polygon)
        reverse = _distance_to_edges(polygon, boundary)
        checks.append(dict(frame_index=frame, p75_m=float(max(
            np.quantile(forward, .75), np.quantile(reverse, .75)))))
    return polygon, checks


def _distance_to_edges(points, boundary):
    start = boundary[None, :, :]
    directions = np.roll(boundary, -1, axis=0)[None, :, :] - start
    delta = points[:, None, :] - start
    fraction = np.sum(delta*directions, axis=-1)/np.sum(directions**2, axis=-1)
    residuals = np.linalg.norm(delta - np.clip(fraction, 0, 1)[..., None]*directions, axis=-1)
    return residuals.min(axis=1)


def _visible_edge_outline(mapping, tracks, normal, offset):
    """Fit a convex footprint from visible material edges on an existing plane."""
    from .rgb_support_proxy import plane_points

    if len(tracks) < 3:
        raise ValueError('List the edges in boundary order around one convex support')
    axes = np.linalg.svd(np.asarray(normal)[None], full_matrices=True)[2][1:]
    lines, held = [], []
    for track in tracks:
        views = track['views']
        frames = [view['frame_index'] for view in views]
        if len(set(frames)) != len(views) or len(views) < 2 or any(
                not 0 <= frame < len(mapping.times) for frame in frames):
            raise ValueError('Trace each material edge in distinct source frames and reserve the last view')
        samples = []
        for frame, view in zip(frames, views):
            pixels = np.asarray(view['points'], dtype=float)
            if (pixels.ndim != 2 or pixels.shape[1] != 2 or len(pixels) < 2
                    or not np.isfinite(pixels).all() or np.any((pixels < 0) | (pixels > 1))):
                raise ValueError('Mark at least two observed normalized pixels on the same visible edge')
            pts = plane_points(mapping, frame, pixels*mapping.size, normal, -offset) @ axes.T
            if np.linalg.norm(pts[-1]-pts[0]) < 1e-4:
                raise ValueError('Use separated points along an observed material edge')
            samples.append(pts)
        training = np.concatenate(samples[:-1])
        centre = training.mean(axis=0)
        _, _, basis = np.linalg.svd(training-centre, full_matrices=False)
        across = basis[-1]
        lines.append((across, float(across@centre)))
        held.append((frames[-1], samples[-1], training))

    vertices = []
    for index in range(len(lines)):
        a, b = lines[index-1], lines[index]
        matrix = np.stack([a[0], b[0]])
        if abs(np.linalg.det(matrix)) < 1e-5:
            raise ValueError('Adjacent traced edges do not define a distinct footprint corner')
        vertices.append(np.linalg.solve(matrix, [a[1], b[1]]))
    polygon = np.asarray(vertices)
    try:
        hull = ConvexHull(polygon)
    except QhullError as exc:
        raise ValueError('Trace a nondegenerate two-dimensional support boundary') from exc
    x, y = polygon.T
    ordered_area = .5 * abs(np.dot(x, np.roll(y,-1))-np.dot(y, np.roll(x,-1)))
    if len(hull.vertices) != len(polygon) or not np.isclose(hull.volume, ordered_area):
        raise ValueError('Trace the actual convex support edges in cyclic order')

    checks = []
    for index, (frame, samples, training) in enumerate(held):
        start, stop = polygon[index], polygon[(index+1)%len(polygon)]
        direction = stop-start
        length = float(np.linalg.norm(direction))
        if length < 1e-4:
            raise ValueError('The observed edges collapse to an ambiguous support corner')
        delta = np.concatenate([training, samples])-start
        fraction = np.clip(delta @ direction / length**2, 0., 1.)
        residuals = np.linalg.norm(delta-fraction[:,None]*direction, axis=-1)
        checks.append(dict(frame_index=frame, edge_index=index,
            p75_m=float(max(np.quantile(residuals[:-len(samples)],.75),
                            np.quantile(residuals[-len(samples):],.75))),
            held_out_p75_m=float(np.quantile(residuals[-len(samples):],.75)), edge_length_m=length))
    return polygon@axes-offset*np.asarray(normal), checks


def _fit_outline_support(mapping, rows, up):
    """Fit a visible level footprint across views and reserve two entire views."""
    from scipy.optimize import minimize_scalar
    from .rgb_support_proxy import _world_rays, plane_points

    frames = [row['frame_index'] for row in rows]
    if len(frames) < 4 or len(set(frames)) != len(frames):
        raise ValueError('Use at least four distinct source views for a support measured from outlines')
    if any(not 0 <= frame < len(mapping.times) for frame in frames):
        raise ValueError('Choose outline views on the original source clock')
    pixels = []
    lower, upper = -np.inf, np.inf
    centers = mapping.poses[frames[:-2], :3, 3]
    if np.max(np.linalg.norm(centers - centers[0], axis=1)) < .04:
        raise ValueError('Outline fitting needs at least 4 cm of measured translation between training views')
    for row in rows:
        points = np.asarray(row['polygon'], dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 5
                or not np.isfinite(points).all() or np.any((points < 0) | (points > 1))):
            raise ValueError('Trace at least five visible boundary points on every outline view')
        points = points*mapping.size
        if len(np.unique(points.round(1), axis=0)) < 5:
            raise ValueError('Choose five distinct boundary points on every outline view')
        try:
            boundary = points[ConvexHull(points).vertices]
        except QhullError as exc:
            raise ValueError('Trace a two-dimensional support outline') from exc
        pixels.append(boundary)
        if len(pixels) > len(rows)-2:
            continue
        center, rays = _world_rays(mapping, row['frame_index'], boundary)
        levels = center@up + np.outer(rays@up, [.10, 3.])
        lower = max(lower, float(levels.min(axis=1).max()))
        upper = min(upper, float(levels.max(axis=1).min()))
    if upper-lower <= .05:
        raise ValueError('The outlines do not constrain a common in-front-of-camera level')

    def match(height, frame, boundary):
        world = plane_points(mapping, frames[0], pixels[0], up, height)
        projected, visible = mapping.project(frame, world)
        if not visible.all():
            return np.full(len(boundary)+len(projected), 1e3)
        return np.r_[_distance_to_edges(boundary, projected), _distance_to_edges(projected, boundary)]

    def error(height):
        residuals = np.concatenate([match(height, frame, boundary)
            for frame, boundary in zip(frames[1:-2], pixels[1:-2])])
        return float(np.mean(residuals**2))

    result = minimize_scalar(error, bounds=(lower, upper), method='bounded')
    height = float(result.x)
    if (not result.success or not lower+.02 < height < upper-.02
            or min(error(height-.02), error(height+.02)) < result.fun+.1):
        raise ValueError('Measured outline baseline cannot independently constrain the level')
    hull, checks = _visible_outline(mapping, rows, up, -height)
    train_residuals = []
    for frame, polygon in zip(frames[1:-2], pixels[1:-2]):
        other = plane_points(mapping, frame, polygon, up, height)
        train_residuals.extend(np.r_[_distance_to_edges(hull, other), _distance_to_edges(other, hull)])
    return hull, dict(independent_points=min(len(row['polygon']) for row in rows[-2:]),
        fit_points=len(train_residuals), fit_inlier_fraction=float(np.mean(np.asarray(train_residuals) <= .008)),
        holdout_p75_m=max(row['p75_m'] for row in checks[-2:]), outline_holdout=checks[-2:],
        fit_reprojection_rms_px=float(np.sqrt(result.fun)), feature_source='multiview_outline')


def _horizontal_support_plane(points, up):
    """Fit only height when the observed support is level in the gravity frame."""
    levels = points @ up
    ordered = np.sort(levels)
    tolerance = .008
    counts = (np.searchsorted(ordered, levels + tolerance, side='right')
              - np.searchsorted(ordered, levels - tolerance, side='left'))
    best = levels[counts == counts.max()]
    height = best[np.argmin(abs(best - np.median(levels)))]
    for _ in range(2):
        height = float(np.median(levels[abs(levels - height) <= tolerance]))
    inliers = abs(levels - height) <= tolerance
    sample = points[inliers]
    singular_values = np.linalg.svd(sample - sample.mean(axis=0), compute_uv=False)
    return dict(normal=up, offset=-height, points=sample,
                inlier_fraction=float(inliers.mean()), singular_values=singular_values)


def _continuous_support_points(mapping, rows):
    """Find more stationary surface tracks over bounded, witnessed RGB spans."""
    from functools import lru_cache
    import cv2
    from .fp_tracking_evidence import track_roundtrip

    @lru_cache(maxsize=32)
    def gray(frame):
        with Image.open(mapping.image(frame)) as image:
            return np.asarray(image.convert('L'))

    selected = sorted(rows, key=lambda row: row['frame_index'])
    frames = [row['frame_index'] for row in selected]
    if len(frames) != len(set(frames)) or any(not 4 <= b-a <= 45 for a,b in zip(frames, frames[1:])):
        raise ValueError('For continuous surface features, use distinct RGB support frames 4–45 frames apart')
    distinct = {}
    for left, right in zip(selected, selected[1:]):
        first, last = left['frame_index'], right['frame_index']
        first_mask = mapping.mask(first, left['polygon']).astype(np.uint8)
        pixels = cv2.goodFeaturesToTrack(gray(first), 90, .004, 5, mask=first_mask)
        if pixels is None:
            continue
        track = [pixels[:, 0]]
        for index in range(first+1, last+1):
            followed, keep = track_roundtrip(gray(index-1), gray(index), pixels)
            if followed is None or not keep.any():
                break
            pixels = followed[keep]
            track = [points[keep] for points in track]
            track.append(pixels[:, 0])
        if len(track) != last-first+1:
            continue
        last_mask = mapping.mask(last, right['polygon'])
        xy = track[-1].astype(int)
        valid = np.all((xy >= 0) & (xy < mapping.size), axis=1)
        positions = (0, (last-first)//3, (last-first)*2//3, last-first)
        for j in np.flatnonzero(valid):
            if not last_mask[xy[j, 1],xy[j, 0]]:
                continue
            observations = [dict(frame_index=first+i, xy=track[i][j]/mapping.size) for i in positions]
            try:
                point, error = mapping.triangulate(observations)
            except ValueError:
                continue
            if error <= 3.5:
                key = tuple(np.round(point/.008).astype(int))
                if key not in distinct or error < distinct[key][1]:
                    distinct[key] = point,error
    points = np.asarray([point for point,_ in distinct.values()])
    if len(points) < 20:
        raise ValueError(f'Too few continuous stationary RGB features ({len(points)}). '
                         'Choose a longer visible interval or use repeated material landmarks.')
    return points


def _measured_landmarks(mapping, anchors):
    measured, rejected = [], []
    for i, track in enumerate(anchors):
        try:
            measured.append(mapping.triangulate(track))
        except ValueError as exc:
            rejected.append(dict(landmark_index=i, problem=str(exc)))
    if len(measured) < 8:
        details = ', '.join(f'{item["landmark_index"]}: {item["problem"]}' for item in rejected)
        raise ValueError(f'Only {len(measured)} of {len(anchors)} landmarks pass the RGB check; '
                         f'need at least eight valid landmarks. Rejected: {details}')
    data = np.asarray([point for point,_ in measured])
    return data, max(error for _,error in measured), rejected


def fit(mapping, metric, gravity, patches, output):
    """Fit in one optical frame and check plane support on unseen feature IDs."""
    from .gravity_evidence import load as load_gravity
    gravity_value = load_gravity(gravity,metric)
    samples = gravity_value.get('per_frame',[])
    if samples:
        up = np.mean([mapping.poses[row['frame_index'],:3,:3] @ row['direction_camera']
                      for row in samples],axis=0)
        gravity_frame = 'independent samples rotated into the RGB map frame'
    else:
        up = np.asarray(gravity_value['direction_camera'],dtype=float)
        gravity_frame = 'source gravity direction'
    up /= np.linalg.norm(up)
    supports, checks, images = [], [], {}
    for index, patch in enumerate(patches):
        rows = patch['regions']
        frames = {row['frame_index'] for row in rows}
        if len(frames)<2:
            raise ValueError('Use visible regions from two or more rectified source frames per support')
        if patch.get('feature_source') == 'multiview_outline':
            if patch.get('normal_prior') != 'world_up' or patch.get('landmarks') or patch.get('edge_tracks'):
                raise ValueError('Use complete multiview outlines with an observed level surface and no landmark or edge-track mixture')
            hull, patch_check = _fit_outline_support(mapping, patch.get('outline', []), up)
            supports.append(dict(component_id=f'visual_support_{index}', vertices_camera_m=hull.tolist(),
                normal_camera=up.tolist(), scene_role='finite_rgb_support_hypothesis',
                load_bearing_top_established=False, evidence=patch['evidence']))
            checks.append(patch_check)
            for row in patch['outline']:
                images.setdefault(row['frame_index'], []).append(hull)
            continue
        anchors=patch.get('landmarks')
        if anchors:
            data, held_error, rejected_landmarks = _measured_landmarks(mapping, anchors)
            frames.update(row['frame_index'] for track in anchors for row in track)
        elif patch.get('feature_source') == 'continuous_rgb':
            data = _continuous_support_points(mapping, rows)
            held_error = None
        else:
            regions=[mapping.region(row['frame_index'],row['polygon']) for row in rows]
            ids=np.unique(np.concatenate(regions))
            if len(ids)<20:
                counts={row['frame_index']:len(points) for row,points in zip(rows,regions)}
                raise ValueError(f'Too few unique RGB feature tracks ({len(ids)}): region counts {counts}. For weak texture, use repeated static landmarks instead.')
            data=mapping.points[ids]; held_error=None
        indices=np.arange(len(data))
        sample,holdout=data[indices%4!=0],data[::4]
        horizontal = patch.get('normal_prior') == 'world_up'
        plane = _horizontal_support_plane(sample, up) if horizontal else fit_plane(sample)
        if len(plane['points'])<(4 if anchors else 8) or plane['singular_values'][1]<.01:
            raise ValueError('The selected RGB features do not constrain a finite planar surface')
        normal = plane['normal']
        distance = abs(holdout@normal+plane['offset'])
        basis = np.linalg.svd(plane['points']-plane['points'].mean(axis=0),full_matrices=False)[2][:2]
        points = plane['points']-(plane['points']@normal+plane['offset'])[:,None]*normal
        hull = points[ConvexHull(points@basis.T).vertices]
        outline_checks = None
        if edges := patch.get('edge_tracks'):
            if patch.get('outline'):
                raise ValueError('Choose whole outlines or visible edge tracks for this footprint')
            hull, outline_checks = _visible_edge_outline(mapping, edges, normal, plane['offset'])
            frames.update(view['frame_index'] for track in edges for view in track['views'])
        elif outlines := patch.get('outline'):
            hull, outline_checks = _visible_outline(mapping, outlines, normal, plane['offset'])
            frames.update(row['frame_index'] for row in outlines)
        supports.append(dict(component_id=f'visual_support_{index}',vertices_camera_m=hull.tolist(),normal_camera=normal.tolist(),
                             scene_role='finite_rgb_support_hypothesis',load_bearing_top_established=False,
                             evidence=patch['evidence']))
        checks.append(dict(independent_points=len(holdout),fit_points=len(sample),landmark_holdout_reprojection_px=held_error,
                           fit_inlier_fraction=plane['inlier_fraction'],holdout_p75_m=float(np.quantile(distance,.75))))
        if horizontal:
            checks[-1]['normal_prior'] = 'world_up'
        if anchors:
            checks[-1]['rejected_landmarks'] = rejected_landmarks
        if patch.get('feature_source') == 'continuous_rgb' and not anchors:
            checks[-1]['feature_source'] = 'continuous_rgb'
        if outline_checks is not None:
            checks[-1]['outline_holdout'] = outline_checks
        if edges:
            checks[-1]['outline_authority'] = 'visible material edges, each checked in a separate held-out source view'
        for frame in sorted(frames):
            images.setdefault(frame,[]).append(hull)
    x = np.eye(3)[int(np.argmin(abs(up)))]; x -= (x@up)*up; x /= np.linalg.norm(x)
    transform = np.eye(4)
    transform[:3,:3] = np.stack((x,np.cross(up,x),up))
    transform[:3,3] = -transform[:3,:3] @ np.mean(supports[0]['vertices_camera_m'],axis=0)
    consistent = passes(checks)
    output.mkdir(parents=True)
    scene = dict(schema=SCHEMA,state='proposed' if consistent else 'inconsistent',supports=supports,
                 T_world_camera_estimated=transform.tolist(),settings=dict(surface_thickness_m=.01),
                 input_sha256={str(Path(p).resolve()):digest(p) for p in (metric,gravity,mapping.source,mapping.receipt,mapping.archive)},
                 source_frames=len(mapping.times),source_duration_s=float(mapping.times[-1]),
                 camera_trajectory=mapping.camera_binding(), camera_source_manifest=str(mapping.source),
                 object_trajectory_used=False,ground_truth_loaded=False,simulation_result_used=False,
                 physical_admission=False,geometry_is_estimated=True,hidden_completion_used=False,
                 world_gravity_authority=gravity_value.get('authority'),world_gravity_frame=gravity_frame,
                 geometry_input_sources=dict(support=('calibrated_rgb_multiview_contours' if any(
                    row.get('feature_source') == 'multiview_outline' for row in checks) else 'calibrated_rgb_tracks'),
                    scale=mapping.record['scale_source'], depth_used_for_support_fit=False))
    dump(output/'SCENE.json',scene)
    check = dict(scene_sha256=digest(output/'SCENE.json'), visual_consistent=consistent,
                 source_frames=len(mapping.times), patch_checks=checks,
                 scale_quantiles=mapping.record['scale_quantiles'],mean_reprojection_error_px=mapping.reprojection['mean_px'],
                 retained_observation_reprojection=mapping.reprojection)
    dump(output/CHECK,check)
    overlays=[]
    for frame, hulls in images.items():
        with Image.open(mapping.image(frame)) as original:
            image=original.convert('RGB')
        draw=ImageDraw.Draw(image)
        for hull in hulls:
            uv, visible=mapping.project(frame,hull)
            if np.all(visible):
                draw.line([tuple(p) for p in np.r_[uv,uv[:1]]],fill=(255,183,0),width=3)
        path=output/f'overlay_{frame:06d}.jpg';image.save(path,quality=94)
        overlays.append(dict(frame_index=frame,path=path.name,sha256=digest(path)))
    dump(output/'OVERLAYS.json',overlays)
    return check


def passes(checks):
    return bool(checks and all(
        row['independent_points'] >= (2 if row.get('landmark_holdout_reprojection_px') is not None else 5)
        and row['fit_inlier_fraction']>=.65 and 0<=row['holdout_p75_m']<=.012
        and all(0 <= check['p75_m'] <= .012 for check in row.get('outline_holdout', ()))
        for row in checks))


def validate(path, scene, require_consistent):
    check=json.loads((path.parent/CHECK).read_text())
    if check['scene_sha256']!=digest(path) or check['source_frames']!=scene['source_frames']:
        raise ValueError('RGB support scene and check disagree')
    if binding:=check.get('rectangular_support_evidence'):
        from .rectangular_support import fit
        from .scene_geometry import validate_scene

        for leaf in binding.values():
            if scene['input_sha256'].get(leaf['path']) != leaf['sha256'] or digest(leaf['path']) != leaf['sha256']:
                raise ValueError('Rectangular support parent or observations changed')
        parent = validate_scene(binding['parent']['path'])
        recipe = json.loads(Path(binding['recipe']['path']).read_text())
        mapping = RGBMap(parent['camera_source_manifest'], parent['camera_trajectory']['receipt'])
        index = next(i for i,row in enumerate(parent['supports']) if row['component_id']==recipe['component_id'])
        parent['supports'][index], measurements = fit(mapping,parent['supports'][index],recipe)
        for row in parent['supports']:
            if appearance := recipe.get('appearance',{}).get(row['component_id']):
                for key in ('sample','texture'):
                    resource=appearance[key]
                    if digest(resource['path'])!=resource['sha256']:
                        raise ValueError('Work-surface appearance resource changed')
                row['appearance']=appearance
        if (measurements != check['rectangular_support_checks'] or parent['supports'] != scene['supports']
                or parent['settings'] != scene['settings']
                or mapping.camera_binding() != scene['camera_trajectory']
                or parent['T_world_camera_estimated'] != scene['T_world_camera_estimated']
                or recipe.get('tracked_asset_appearance',parent.get('tracked_asset_appearance',{}))
                    != scene['tracked_asset_appearance']):
            raise ValueError('Rectangular support geometry or appearance differs from the source recipe')
        consistent = measurements['visual_consistent']
    elif binding:=check.get('round_support_evidence'):
        from .rgb_support_proxy import effective_support_selection, fit_round_support
        from .scene_geometry import validate_scene

        for leaf in binding.values():
            if scene['input_sha256'].get(leaf['path']) != leaf['sha256'] or digest(leaf['path']) != leaf['sha256']:
                raise ValueError('Round support source or fit observations changed')
        parent = validate_scene(binding['parent']['path'])
        recipe = json.loads(Path(binding['recipe']['path']).read_text())
        mapping = RGBMap(parent['camera_source_manifest'], parent['camera_trajectory']['receipt'])
        if mapping.camera_binding() != scene['camera_trajectory'] or scene['camera_trajectory'] != parent['camera_trajectory']:
            raise ValueError('Round support switched source cameras')
        index = next(i for i, row in enumerate(parent['supports']) if row['component_id'] == recipe['component_id'])
        if 'parent_footprint_radius_estimate_m' in check['round_support_checks'] and 'fit_policy' not in recipe:
            # Retain a bounded-fit receipt issued before the explicit policy field.
            recipe['fit_policy'] = 'visible_contour'
        updated, measurements = fit_round_support(mapping, parent['supports'][index], recipe)
        parent['supports'][index] = updated
        parent['supports'] = effective_support_selection(parent['supports'], recipe['component_id'],
            recipe.get('effective_working_scope'), measurements)
        if (measurements != check['round_support_checks'] or parent['supports'] != scene['supports']
                or parent['settings'] != scene['settings']
                or parent['T_world_camera_estimated'] != scene['T_world_camera_estimated']):
            raise ValueError('Round support geometry differs from the independently checked source fit')
        consistent = measurements['visual_consistent']
    elif binding:=check.get('proxy_evidence'):
        from .rgb_support_proxy import check as check_proxy

        evidence=Path(binding['path']).resolve()
        if digest(evidence)!=binding['sha256'] or scene['input_sha256'].get(str(evidence))!=binding['sha256']:
            raise ValueError('Original RGB support observations changed')
        trajectory=scene['camera_trajectory']
        mapping=RGBMap(scene['camera_source_manifest'],trajectory['receipt'])
        if mapping.camera_binding()!=trajectory:
            raise ValueError('RGB support proxy and camera track disagree')
        observations=json.loads(evidence.read_text())
        frames={row['frame_index'] for track in observations['tabletop_holdout_tracks'] for row in track}
        frames.update(row['frame_index'] for row in observations['platter_holdout_views'])
        for frame in frames:
            mapping.image(frame)
        recomputed=check_proxy(mapping,scene['supports'],observations)
        if recomputed!=check['proxy_checks']:
            raise ValueError('RGB support proxy holdout differs from its sealed measurement')
        consistent=recomputed['visual_consistent']
    elif binding:=check.get('calibrated_stereo_evidence'):
        from .calibrated_support import solve

        evidence=Path(binding['path']).resolve()
        if digest(evidence)!=binding['sha256'] or scene['input_sha256'].get(str(evidence))!=binding['sha256']:
            raise ValueError('Calibrated stereo evidence changed')
        recipe=json.loads(evidence.read_text())
        supports, checks, world=solve(scene['camera_source_manifest'],recipe)
        if (scene['camera_trajectory']!=recipe['camera_trajectory'] or supports!=scene['supports']
                or world!=scene['T_world_camera_estimated'] or checks!=check['patch_checks']):
            raise ValueError('Calibrated stereo geometry differs from its sealed measurements')
        consistent=passes(checks)
    else:
        consistent=passes(check['patch_checks'])
    if check['visual_consistent']!=consistent or (scene['state']=='proposed')!=consistent:
        raise ValueError('RGB support check classification changed')
    if require_consistent and not consistent:
        raise ValueError('RGB feature holdout conflicts with this support hypothesis')
    return scene
