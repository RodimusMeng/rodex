"""Optional object geometry objectives, evaluated on speculative physical states.

Points have fixed correspondences in the original object frame. Distances are
in metres; sampled unsigned distances are not collision or force evidence.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GeometryObjective:
    surface_weight: float = 0.0
    distance_weight: float = 0.0
    worst_topk: int = 3
    penalty_scale_m: float = 0.058
    normalize_object_radius_m: float = 0.0

    def __post_init__(self):
        values = (self.surface_weight, self.distance_weight, self.penalty_scale_m, self.normalize_object_radius_m)
        if not np.isfinite(values).all() or min(values[:2]) < 0 or self.penalty_scale_m <= 0 or self.normalize_object_radius_m < 0:
            raise ValueError('Objective scales must be finite and nonnegative; radius must be positive')
        if type(self.worst_topk) is not int or self.worst_topk < 1:
            raise ValueError('worst_topk must be a positive integer')


def world_points(pose, local_points):
    """Broadcast (..., 7) xyz/wxyz poses over a fixed (P, 3) point set."""
    import torch
    xyz, q = pose[..., :3], pose[..., 3:]
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    vector = q[..., None, 1:]
    points = local_points.expand(*pose.shape[:-1], *local_points.shape)
    twice = 2 * torch.linalg.cross(vector.expand_as(points), points, dim=-1)
    rotated = points + q[..., None, :1] * twice + torch.linalg.cross(vector.expand_as(points), twice, dim=-1)
    return rotated + xyz[..., None, :]


def surface_error_m(actual, reference, points, topk=3):
    import torch
    error = torch.linalg.vector_norm(world_points(actual, points) - world_points(reference, points), dim=-1)
    return torch.topk(error, min(topk, len(points)), dim=-1).values.mean(dim=-1)


def distance_excess_m(tips_world, object_world_points, reference_distance):
    """Nearest sampled unsigned surface distance; inactive labels are NaN."""
    import torch
    distances = torch.cdist(tips_world, object_world_points).amin(dim=-1)
    active = torch.isfinite(reference_distance)
    excess = torch.where(active, (distances - torch.nan_to_num(reference_distance)).clamp_min(0), 0)
    return excess.sum(dim=-1) / active.sum(dim=-1).clamp_min(1)


def geometry_penalty(config, env, ref_slice):
    import torch
    import warp as wp
    objective = config.geometry_objective
    qpos = wp.to_torch(env.data_wp.qpos)
    total = torch.zeros(len(qpos), device=qpos.device, dtype=qpos.dtype)
    surface = total.clone(); distance = total.clone()
    if len(ref_slice)>5:
        from agent_retarget.scene_init.bindings import warp_component_poses
        poses=warp_component_poses(env,config.rigid_objects)
    tips = wp.to_torch(env.data_wp.site_xpos)[:, config.tip_site_ids] if objective.distance_weight else None
    for i, obj in enumerate(config.rigid_objects):
        points=config.object_surface_points[i]
        if len(ref_slice)>5:
            actual=poses[:,i];reference=ref_slice[5][...,i,:].expand_as(actual)
        else:
            address=obj['qpos_address'];actual=qpos[:,address:address+7];reference=ref_slice[0][...,address:address+7].expand_as(actual)
        priority = config.object_conditioning.get(obj['object_id'], 1.0)
        if objective.surface_weight:
            cost_points = points
            if objective.normalize_object_radius_m:
                # Flash scales local geometry before SE(3), leaving translation 1:1.
                cost_points = points * (objective.normalize_object_radius_m / points.norm(dim=-1).amax().clamp_min(1e-6))
            surface += priority * surface_error_m(actual, reference, cost_points, objective.worst_topk)
        if objective.distance_weight:
            expected = ref_slice[3][..., i].expand(len(qpos), -1)
            distance += priority * distance_excess_m(tips, world_points(actual, points), expected)
    count = max(1, len(config.rigid_objects))
    total = (objective.surface_weight * surface + objective.distance_weight * distance) / (count * objective.penalty_scale_m)
    return total, dict(surface_error_m=surface / count, distance_excess_m=distance / count)
