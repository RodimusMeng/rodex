"""Fit a rigid body's two observed circular end regions in a bounded source interval.

The caller supplies its actual camera projection, pose clock, measured local
geometry, and source-attributed pixel measurements. Axial roll remains inferred.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp


def _align_axis(first, second):
    cross = np.cross(first, second)
    norm = np.linalg.norm(cross)
    cosine = np.clip(first @ second, -1, 1)
    if norm < 1e-10:
        if cosine > 0:
            return np.eye(3)
        axis = np.cross(first, np.eye(3)[np.argmin(np.abs(first))])
        return Rotation.from_rotvec(np.pi * axis / np.linalg.norm(axis)).as_matrix()
    return Rotation.from_rotvec(cross * (np.arctan2(norm, cosine) / norm)).as_matrix()


def fit_signed_ends(poses, observations, material, project, cam_center, frames, first, last, *, source_times=None):
    """Fit a bounded window, retaining the immediately following pose.

    Interior windows retain the preceding pose. At the clip start, require an
    observation at frame zero itself, since there is no earlier physical state.

    material contains two ordered local cap centres (caps) and their measured radius.
    observations[frame][camera] contains two corresponding pixel centres (None for hidden),
    confidence weights, visible_face (index or None), diameter and diameter_face.
    project(frame,camera,world_points) returns pixel rows in the actual observation grid.
    cam_center(frame,camera) returns that camera's world origin, in the pose units.
    """
    poses = np.asarray(poses, dtype=float)
    frames = list(frames)
    if (poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all()
            or not 0 <= first <= last < len(poses) - 1 or not frames
            or frames != sorted(set(frames)) or not first <= frames[0] <= frames[-1] <= last):
        raise ValueError('Provide a finite pose stream, ordered source frames and a retained following anchor')
    if first == 0 and frames[0] != 0:
        raise ValueError('An opening repair requires measured material evidence at the first source frame')
    clock = np.arange(len(poses), dtype=float) if source_times is None else np.asarray(source_times)
    if clock.shape != (len(poses),) or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0):
        raise ValueError('Provide the exact, increasing source frame clock')
    ends = np.asarray(material['caps'], dtype=float)
    radius = float(material['radius'])
    if (ends.shape != (2, 3) or not np.isfinite(ends).all() or np.linalg.norm(ends[1]-ends[0]) < 1e-8
            or not np.isfinite(radius) or radius <= 0):
        raise ValueError('Measure distinct signed material sites and a positive physical radius')
    axis = ends[1] - ends[0]
    axis /= np.linalg.norm(axis)
    angles = np.arange(32) * (2 * np.pi / 32)
    middle = ends.mean(axis=0)
    seed_index = max(first - 1, 0)
    previous_rotation = poses[seed_index, :3, :3].copy()
    previous_origin = poses[seed_index, :3, 3]
    fitted = []
    for frame in frames:
        frame_obs = observations[frame]
        observed_sites = set()
        constrained_size = False
        for row in frame_obs.values():
            if len(row['centers']) != 2 or len(row['weights']) != 2:
                raise ValueError('Each camera uses the same two material site IDs')
            for i, (center, weight) in enumerate(zip(row['centers'], row['weights'])):
                if weight < 0 or not np.isfinite(weight):
                    raise ValueError('Use a finite nonnegative confidence for each site')
                if center is not None and weight > 0:
                    if np.shape(center) != (2,) or not np.isfinite(center).all():
                        raise ValueError('Invalid material landmark in the original pixel grid')
                    observed_sites.add(i)
            if (row['visible_face'] not in (None, 0, 1) or row['diameter_face'] not in (0, 1)
                    or not np.isfinite(row['diameter']) or row['diameter'] < 0):
                raise ValueError('Check observed face sign, rim identity and diameter units')
            constrained_size |= row['diameter'] > 0
        if len(observed_sites) < 2 or not constrained_size:
            raise ValueError(f'Frame {frame} lacks the distinct material span or a metric rim measurement')

        def residual(parameters, rotation_seed):
            rotation = Rotation.from_rotvec(parameters[3:]).as_matrix() @ rotation_seed
            centre_world = ends @ rotation.T + parameters[:3]
            # Sample the world-space rim independently of file coordinate axes.
            axis_world = rotation @ axis
            tangent = np.cross(axis_world, np.eye(3)[np.argmin(np.abs(axis_world))])
            tangent /= np.linalg.norm(tangent)
            circle = radius * (np.outer(np.cos(angles), tangent)
                               + np.outer(np.sin(angles), np.cross(axis_world, tangent)))
            rim_world = (centre_world[:, None, :] + circle).reshape(-1, 3)
            errors = []
            for camera, row in frame_obs.items():
                uv = project(frame, camera, centre_world)
                for pixel, target, weight in zip(uv, row['centers'], row['weights']):
                    if target is not None:
                        errors.extend((pixel - target) * weight)
                face = row['visible_face']
                if face is not None:
                    ray = cam_center(frame, camera) - centre_world[face]
                    ray /= max(np.linalg.norm(ray), 1e-12)
                    outward = rotation @ axis * (1 if face == 1 else -1)
                    errors.append(120 * min(0, outward @ ray))
                if row['diameter'] > 0:
                    shape = project(frame, camera, rim_world).reshape(2, 32, 2)[row['diameter_face']]
                    diameter = np.linalg.norm(shape[:, None] - shape[None, :], axis=2).max()
                    errors.append(0.75 * (diameter - row['diameter']))
            return np.r_[errors, 0.02 * parameters[3:]]

        candidates = []
        for rotation_seed in (poses[frame, :3, :3], previous_rotation):
            for origin_seed in (poses[frame, :3, 3], previous_origin):
                solution = least_squares(residual, np.r_[origin_seed, np.zeros(3)], args=(rotation_seed,),
                                         loss='soft_l1', f_scale=3, max_nfev=85)
                rotation = Rotation.from_rotvec(solution.x[3:]).as_matrix() @ rotation_seed
                candidates.append((solution.cost, solution.x[:3], rotation))
        _, origin, rotation = min(candidates, key=lambda candidate: candidate[0])
        midpoint = rotation @ middle + origin
        # Signed end centres determine the long axis; use transport for the
        # unobserved axial roll and preserve its effect on the local mesh origin.
        previous_rotation = _align_axis(previous_rotation @ axis, rotation @ axis) @ previous_rotation
        previous_origin = midpoint - previous_rotation @ middle
        fitted.append((midpoint, previous_rotation))

    final_pose = poses[last+1]
    anchor_frames = [*frames, last+1]
    centers = [*(row[0] for row in fitted), final_pose[:3,:3] @ middle + final_pose[:3,3]]
    terminal = _align_axis(previous_rotation @ axis, final_pose[:3,:3] @ axis) @ previous_rotation
    rotations = [*(row[1] for row in fitted), terminal]
    if first > 0:
        initial_pose = poses[first - 1]
        anchor_frames.insert(0, first - 1)
        centers.insert(0, initial_pose[:3, :3] @ middle + initial_pose[:3, 3])
        rotations.insert(0, initial_pose[:3, :3])
    times = clock[anchor_frames]
    twist = Rotation.from_matrix(terminal.T @ final_pose[:3,:3]).as_rotvec() @ axis
    weights = (times-times[0]) / (times[-1]-times[0])
    rotations = [rot @ Rotation.from_rotvec(axis * twist * w*w*(3-2*w)).as_matrix()
                 for rot,w in zip(rotations, weights)]
    t = clock[first:last+1]
    candidate = poses.copy()
    candidate[first:last+1,:3,:3] = Slerp(times, Rotation.from_matrix(rotations))(t).as_matrix()
    candidate[first:last+1,:3,3] = PchipInterpolator(times, centers, axis=0)(t) - candidate[first:last+1,:3,:3] @ middle
    return candidate

def fit_surface_supported_tail(poses, source_times, first, caps, observations, project,
                               clearance, support_constraints, *, translation_rate_mps,
                               angular_rate_radps, linear_acceleration_mps2,
                               angular_acceleration_radps2, collision_sigma_m):
    """Fit a returning body's clip tail with sparse cap evidence and a physical support.

    Preserve all poses before first. Per-frame camera observations contain two
    ordered centres and their pixel standard deviations (sigma_px). Hidden centres
    are None. clearance(pose) returns signed model-to-platform clearance in metres.
    Each supported frame may specify (expected clearance m, uncertainty m), based
    on the source event. Report those inputs and any still-hidden material sites.
    Unobserved roll about the long axis is parallel transported. The return is a
    coarse candidate to reproject and inspect, including frames left out of the fit.
    """
    poses = np.asarray(poses, dtype=float)
    clock = np.asarray(source_times, dtype=float)
    caps = np.asarray(caps, dtype=float)
    if (poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all()
            or clock.shape != (len(poses),) or not np.isfinite(clock).all()
            or np.any(np.diff(clock) <= 0) or not 0 < first < len(poses)
            or caps.shape != (2, 3) or not np.isfinite(caps).all()):
        raise ValueError('Check the finite source poses, clock, two ordered material points and tail boundary')
    limits = np.asarray([translation_rate_mps, angular_rate_radps, linear_acceleration_mps2,
                         angular_acceleration_radps2, collision_sigma_m])
    if not np.isfinite(limits).all() or np.any(limits <= 0):
        raise ValueError('Use positive rate, acceleration and geometry uncertainty scales for this event')
    axis = caps[1] - caps[0]
    if np.linalg.norm(axis) < 1e-8:
        raise ValueError('The two material features must be distinct in the compiled mesh')
    axis /= np.linalg.norm(axis)
    frame_ids = range(first, len(poses))
    anchors = []
    measurements = {}
    for frame in frame_ids:
        row = []
        for camera, view in observations.get(frame, {}).items():
            pixels, sigmas = view['centers'], view['sigma_px']
            if len(pixels) != 2 or np.shape(sigmas) != (2,) or not np.isfinite(sigmas).all() or min(sigmas) <= 0:
                raise ValueError(f'Frame {frame} needs two labelled sites and positive original-pixel uncertainties')
            if any(pixel is not None and (np.shape(pixel) != (2,) or not np.isfinite(pixel).all()) for pixel in pixels):
                raise ValueError(f'Invalid camera measurements at frame {frame}')
            row.append((camera, pixels, sigmas))
            if all(pixel is not None for pixel in pixels):
                anchors.append(frame)
        measurements[frame] = row
    if len(poses) - 1 not in anchors or not any(frame < len(poses)-1 for frame in anchors):
        raise ValueError('Obtain two identifiable material sites before occlusion and again at the last frame')
    if not support_constraints:
        raise ValueError('The supported-tail fit needs a source-grounded return to the physical surface')
    for frame, measurement in support_constraints.items():
        if (frame not in frame_ids or np.shape(measurement) != (2,) or not np.isfinite(measurement).all()
                or measurement[1] <= 0):
            raise ValueError('Bind each expected clearance and its uncertainty to a frame inside the repaired tail')
    middle = caps.mean(axis=0)
    base = poses[first-1, :3, :3]
    start = base @ middle + poses[first-1, :3, 3]
    world_axis = base @ axis
    world_tangent = np.cross(world_axis, np.eye(3)[np.argmin(np.abs(world_axis))])
    world_tangent /= np.linalg.norm(world_tangent)
    basis = np.array([world_tangent, np.cross(world_axis, world_tangent)]) @ base
    dt = np.diff(clock[first-1:])[:, None]

    def build(parameters):
        block = parameters.reshape(-1, 5)
        centers = np.vstack([start, block[:, :3]])
        angles = np.vstack([np.zeros(2), block[:, 3:]])
        rotations = base @ Rotation.from_rotvec(angles @ basis).as_matrix()
        chain = [base]
        for target in rotations[1:]:
            chain.append(_align_axis(chain[-1] @ axis, target @ axis) @ chain[-1])
        rotations = np.asarray(chain[1:])
        new = poses[first:].copy()
        new[:, :3, :3] = rotations
        new[:, :3, 3] = centers[1:] - rotations @ middle
        return new, centers, angles

    def residual(parameters):
        candidate, centers, angles = build(parameters)
        values = []
        for frame, pose in zip(frame_ids, candidate):
            points = caps @ pose[:3, :3].T + pose[:3, 3]
            for camera, pixels, sigmas in measurements[frame]:
                projected = project(frame, camera, points)
                for uv, target, sigma in zip(projected, pixels, sigmas):
                    if target is not None:
                        values.extend((uv - target) / sigma)
            distance = clearance(pose)
            values.append(min(distance, 0) / collision_sigma_m)
            if frame in support_constraints:
                target, sigma = support_constraints[frame]
                values.append((distance - target) / sigma)
        for trajectory, speed, accel in ((centers, translation_rate_mps, linear_acceleration_mps2),
                                          (angles, angular_rate_radps, angular_acceleration_radps2)):
            velocity = np.diff(trajectory, axis=0) / dt
            values.extend((velocity / speed).ravel())
            values.extend((np.diff(velocity, axis=0) / ((dt[:-1] + dt[1:]) / 2) / accel).ravel())
        return np.asarray(values)

    seed = np.tile(np.r_[start, 0, 0], len(frame_ids))
    fit = least_squares(residual, seed, loss='soft_l1', f_scale=2., max_nfev=110)
    candidate = poses.copy()
    candidate[first:] = build(fit.x)[0]
    return candidate

