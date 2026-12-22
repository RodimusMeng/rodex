"""Measure two material points in the same registered source view as an actual replay."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from agent_retarget.common import digest
from agent_retarget.retarget.execution import restore_integration_state


def resolve_material_pair(model, points):
    if len(points) != 2:
        raise ValueError("Supply an ordered pair of material points for each measured direction.")
    references = []
    for point in points:
        kind = point["frame_kind"]
        if kind not in ("geom", "body"):
            raise ValueError("Name the actual body or geom frame of each material point.")
        index = getattr(model, kind)(point["frame_name"]).id
        local = np.asarray(point["local_xyz_m"], dtype=float)
        if local.shape != (3,) or not np.isfinite(local).all():
            raise ValueError("Supply three finite coordinates in the named local frame, in metres.")
        references.append((kind, index, local))
    return references


def surface_span(native_edge, native_axis, source_edge, source_axis):
    def width(edge, axis):
        vector = axis[1] - axis[0]
        if np.linalg.norm(vector) <= 1.:
            return None
        direction = vector / np.linalg.norm(vector)
        extent = edge[1] - edge[0]
        return float(abs(direction[0] * extent[1] - direction[1] * extent[0]))

    a, b = width(native_edge, native_axis), width(source_edge, source_axis)
    if a is None or b is None:
        return dict(status="projected_axis_unresolved")
    return dict(status="observed", native_transverse_span_px=a, source_transverse_span_px=b,
                transverse_span_error_px=a-b)


def visibility_checks(model, pair):
    checks = {}
    for index, point in enumerate(pair):
        spec = point.get("visibility_against")
        if spec is None:
            continue
        names = spec["geoms"]
        tolerance = float(spec["tolerance_m"])
        if (not isinstance(names, list) or not names or not all(isinstance(n, str) and n for n in names)
                or len(names) != len(set(names)) or not np.isfinite(tolerance) or tolerance < 0.):
            raise ValueError("Give distinct named occluding geometries and a nonnegative finite depth tolerance in metres.")
        checks[index] = ([model.geom(name).id for name in names], tolerance)
    return checks


def material_visibility(model, data, camera_center, target, geometries, tolerance):
    ray = target - camera_center
    distance = float(np.linalg.norm(ray))
    if distance <= 1.e-9:
        return dict(status="point_at_camera")
    ray = ray / distance
    hits = []
    unresolved = []
    for geom in geometries:
        kind = int(model.geom_type[geom])
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            hit = mujoco.mj_rayMesh(model,data,geom,camera_center,ray)
        elif kind == mujoco.mjtGeom.mjGEOM_HFIELD:
            hit = mujoco.mj_rayHfield(model,data,geom,camera_center,ray)
        elif kind in (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_SPHERE,
                      mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                      mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX):
            hit = mujoco.mju_rayGeom(data.geom_xpos[geom],data.geom_xmat[geom],
                                     model.geom_size[geom],camera_center,ray,kind)
        else:
            unresolved.append(model.geom(geom).name)
            continue
        if hit >= 0:
            hits.append((float(hit),model.geom(geom).name))
    first = min(hits,default=None)
    clearance = None if first is None else distance-first[0]
    if clearance is not None and clearance > tolerance:
        status = "occluded_by_declared_geometry"
    elif unresolved:
        status = "unresolved_geometry"
    elif first is None:
        status = "no_declared_surface_hit"
    elif abs(clearance) <= tolerance:
        status = "declared_surface_at_material_point"
    else:
        status = "declared_geometry_behind_material_point"
    return dict(status=status,target_range_m=distance,nearest_declared_geom=None if first is None else first[1],
                target_minus_nearest_range_m=clearance,tolerance_m=tolerance,unresolved_geoms=unresolved)


def measure(model_file, archive_file, projections_file, request):
    camera = json.loads(Path(projections_file).read_text())
    binding = camera["binding"]
    if digest(model_file) != binding["model_sha256"] or digest(archive_file) != binding["replay_sha256"]:
        raise ValueError("Retrieve the registered source view for this actual compiled model and replay.")
    model = mujoco.MjModel.from_binary_path(str(model_file))
    references = resolve_material_pair(model, request["material_pair"])
    requested_visibility = visibility_checks(model, request["material_pair"])
    if "reference_axis" in request:
        references.extend(resolve_material_pair(model, request["reference_axis"]))
    size = np.asarray(camera["source_size_px"], dtype=float)
    rows = []
    with np.load(archive_file, allow_pickle=False) as replay:
        data = restore_integration_state(model, replay["initial_integration_state"])
        initial = data.qpos.copy()
        clock = np.r_[0., replay["reference_source_time_s"]]
        for observed in request["frames"]:
            frame = observed["frame"]
            registered = camera["frames"][str(frame)]
            if registered["rectified_rgb_sha256"] != observed["rectified_rgb_sha256"]:
                raise ValueError(f"F{frame} was marked on a different source image.")
            step = registered["actual_control_index"]
            if not -1 <= step < len(replay["qpos"]) or abs(clock[step+1]-registered["archived_state_time_s"]) > 1e-7:
                raise ValueError(f"Replay and registered view disagree on the sampled state at F{frame}.")
            closest = int(np.argmin(abs(clock-registered["original_source_time_s"]))) - 1
            if step != closest:
                raise ValueError(f"F{frame} does not select the closest measured replay state.")
            data.qpos[:] = initial if step == -1 else replay["qpos"][step]
            mujoco.mj_fwdPosition(model, data)
            world = []
            for kind, index, local in references:
                origins, rotations = ((data.xpos,data.xmat) if kind == "body" else (data.geom_xpos,data.geom_xmat))
                world.append(origins[index] + rotations[index].reshape(3,3) @ local)
            projection = np.asarray(registered["source_pixels_from_world"])
            h = np.c_[world, np.ones(len(world))] @ projection.T
            row = dict(frame=frame, actual_control_index=step, source_time_s=registered["original_source_time_s"],
                       actual_state_time_s=float(clock[step+1]), source_rgb_sha256=observed["rectified_rgb_sha256"],
                       native_distance_m=float(np.linalg.norm(world[1]-world[0])))
            rows.append(row)
            if np.any(h[:2,2] <= 0):
                row["status"] = "material_point_behind_camera"
                continue
            uv = h[:2,:2] / h[:2,2,None]
            row["native_projected_pair_px"] = uv.tolist()
            if np.any((uv < 0) | (uv >= size)):
                row["status"] = "material_point_outside_view"
                continue
            if requested_visibility:
                camera_center = -np.linalg.solve(projection[:,:3], projection[:,3])
                checks = {index: material_visibility(model, data, camera_center, world[index], geoms, tolerance)
                          for index, (geoms, tolerance) in requested_visibility.items()}
                row["native_material_visibility"] = checks
                if len(checks) == 2:
                    statuses = {v["status"] for v in checks.values()}
                    if "occluded_by_declared_geometry" in statuses:
                        row["native_pair_visibility"] = "at_least_one_occluded"
                    elif statuses == {"declared_surface_at_material_point"}:
                        row["native_pair_visibility"] = "both_on_visible_declared_surfaces"
                    else:
                        row["native_pair_visibility"] = "not_confirmed"
            if observed["visibility"] in ("occluded", "ambiguous"):
                row["status"] = observed["visibility"]
                continue
            if observed["visibility"] != "visible":
                raise ValueError(f"F{frame} visibility must be visible, occluded or ambiguous.")
            seen = np.asarray(observed["rectified_pair_px"],dtype=float)
            if seen.shape != (2,2) or not np.isfinite(seen).all() or np.any((seen < 0) | (seen >= size)):
                raise ValueError(f"F{frame} expected two coordinates in the full rectified RGB, of size {size.tolist()}.")
            v = uv[1]-uv[0]
            u = seen[1]-seen[0]
            row.update(status="observed", source_vector_px=u.tolist(), native_vector_px=v.tolist(),
                       source_span_px=float(np.linalg.norm(u)), native_span_px=float(np.linalg.norm(v)),
                       relative_vector_error_px=float(np.linalg.norm(v-u)))
            if min(np.linalg.norm(u), np.linalg.norm(v)) > 1.:
                cross = u[0]*v[1]-u[1]*v[0]
                row["signed_direction_error_deg"] = float(np.degrees(np.arctan2(cross, u @ v)))
            if "reference_axis" in request:
                axis_visibility = observed["axis_visibility"]
                if axis_visibility in ("occluded", "ambiguous"):
                    row["surface_span"] = dict(status=axis_visibility)
                    continue
                if axis_visibility != "visible":
                    raise ValueError(f"F{frame} axis visibility must be visible, occluded or ambiguous.")
                if np.any(h[2:,2] <= 0):
                    row["surface_span"] = dict(status="material_axis_behind_camera")
                    continue
                axis = h[2:,:2] / h[2:,2,None]
                if np.any((axis < 0) | (axis >= size)):
                    row["surface_span"] = dict(status="material_axis_outside_view")
                    continue
                seen_axis = np.asarray(observed["rectified_axis_px"], dtype=float)
                if seen_axis.shape != (2,2) or not np.isfinite(seen_axis).all() or np.any((seen_axis < 0) | (seen_axis >= size)):
                    raise ValueError(f"F{frame} needs two source-axis coordinates in the full rectified RGB.")
                row["surface_span"] = surface_span(uv, axis, seen, seen_axis)
    return dict(binding=binding, projection_sha256=digest(projections_file), material_pair=request["material_pair"],
                reference_axis=request.get("reference_axis"),
                source_size_px=size.astype(int).tolist(), frames=rows,
                scope="Projected source agreement only. Verify visible surfaces in received RGB and bearing force in independent replay.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("projections", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = measure(args.model,args.archive,args.projections,json.loads(args.request.read_text()))
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False))

