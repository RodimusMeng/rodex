"""Geometric checks of original hand points against enabled finite work supports.

Exact Euclidean point SDF and exact linear-segment/open-interior tests for boxes
and cylinders. This measures source-point geometry, not target-hand contacts.
"""
import numpy as np


TOL = 1e-12


def signed_distance(local, size, kind):
    if kind == "box":
        separations = np.abs(local) - size
    elif kind == "cylinder":
        r = np.linalg.norm(local[..., :2], axis=-1) - size[0]
        z = np.abs(local[..., 2]) - size[1]
        separations = np.stack((r, z), axis=-1)
    else:
        raise ValueError(f"Unsupported finite work-support geometry {kind}")
    return np.linalg.norm(np.maximum(separations, 0.), axis=-1) + np.minimum(np.max(separations, axis=-1), 0.)


def _slabs(p, v, size):
    moving = np.abs(v) > TOL
    impossible = np.any(~moving & (np.abs(p) >= size), axis=-1)
    endpoints1 = np.divide(-size-p, v, where=moving, out=np.zeros_like(v))
    endpoints2 = np.divide(size-p, v, where=moving, out=np.zeros_like(v))
    entry = np.max(np.where(moving, np.minimum(endpoints1,endpoints2), -np.inf), axis=-1)
    exit = np.min(np.where(moving, np.maximum(endpoints1,endpoints2), np.inf), axis=-1)
    return np.where(impossible, np.inf, entry), exit


def swept_interval(first, second, size, kind):
    """Return clipping endpoints in [0,1] and interior-only intersection.

    Tangencies and runs lying on a face do not enter the solid.
    """
    direction = second-first
    if kind == "box":
        entry, exit = _slabs(first, direction, size)
    elif kind == "cylinder":
        entry, exit = _slabs(first[..., 2:], direction[..., 2:], size[1:2])
        p, v = first[..., :2], direction[..., :2]
        a = np.sum(v*v, axis=-1)
        b = 2*np.sum(p*v, axis=-1)
        c = np.sum(p*p, axis=-1) - size[0]**2
        motion = a > TOL*TOL
        d = b*b - 4*a*c
        invalid = (motion & (d <= 0)) | (~motion & (c >= 0))
        square_root = np.sqrt(np.maximum(d, 0))
        enter_radial = np.divide(-b-square_root, 2*a, where=motion,
                                 out=np.full_like(a, -np.inf))
        leave_radial = np.divide(-b+square_root, 2*a, where=motion,
                                 out=np.full_like(a, np.inf))
        entry = np.maximum(entry,enter_radial)
        exit = np.minimum(exit,leave_radial)
        entry = np.where(invalid, np.inf, entry)
    else:
        raise ValueError(f"Unsupported finite work-support geometry {kind}")
    entry, exit = np.maximum(0, entry), np.minimum(1, exit)
    return entry, exit, entry + TOL < exit


def measure(hands, times, sides, geometry, gross_penetration_m):
    """Retain gross point distance and thin-support traversal as distinct evidence."""
    size = np.asarray(geometry["size"], dtype=float)
    origin = np.asarray(geometry["position_world_m"], dtype=float)
    axes = np.asarray(geometry["axes_world"], dtype=float)
    kind = geometry["kind"]
    positive = size if kind == "box" else size[:2]
    if (size.shape != (3,) or origin.shape != (3,) or axes.shape != (3,3)
            or not all(np.isfinite(x).all() for x in (size,origin,axes))
            or not (positive > 0).all()
            or not np.allclose(axes.T@axes, np.eye(3), atol=1e-6, rtol=0)
            or np.linalg.det(axes) <= 0):
        raise ValueError("Invalid finite compiled work-support geometry")
    local = (hands-origin)@axes
    score = signed_distance(local,size,kind)
    first, second = local[:-1], local[1:]
    entry, exit, has_interior = swept_interval(first,second,size,kind)
    # Only geometric boundary transitions count here. Stationary points on the
    # same face and segments contained inside are visible in the point metrics.
    enters = has_interior & (score[:-1] >= -TOL)
    exits = has_interior & (score[1:] >= -TOL)
    through = enters & exits
    samples = []
    for flag, fractions, name in ((enters,entry,"entry"),(exits,exit,"exit")):
        found = np.argwhere(flag)
        picked = found[[0,-1]] if len(found)>1 else found
        for frame,side,joint in picked:
            alpha = float(fractions[frame,side,joint])
            a,b = hands[frame:frame+2,side,joint]
            endpoint = a+alpha*(b-a)
            samples.append(dict(kind=name, frames=[int(frame),int(frame+1)],
                                source_time_s=float(times[frame]+alpha*(times[frame+1]-times[frame])),
                                hand=sides[side],joint=int(joint),world_point_m=endpoint.tolist()))
    worst = np.unravel_index(np.argmin(score),score.shape)
    per_hand=[]
    for side,label in enumerate(sides):
        depth=score[:,side]
        per_hand.append(dict(
            hand=label, minimum_signed_distance_m=float(depth.min()),
            gross_inside_frames=int(np.count_nonzero(np.any(depth < -gross_penetration_m,axis=1))),
            any_inside_source_points=int(np.count_nonzero(depth < -TOL)),
            entry_segments=int(np.count_nonzero(enters[:,side])),
            exit_segments=int(np.count_nonzero(exits[:,side])),
            full_pass_through_segments=int(np.count_nonzero(through[:,side])),
        ))
    return dict(
        geometry=geometry, per_hand=per_hand,
        worst=dict(frame=int(worst[0]),hand=sides[worst[1]],joint=int(worst[2]),
                   signed_distance_m=float(score[worst]), point_world_m=hands[worst].tolist()),
        observed_transition_examples=samples,
        source_geometry_only=True, threshold_m=gross_penetration_m,
    )
