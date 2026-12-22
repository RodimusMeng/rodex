"""Read-only, source-clock tools for geometric and physical event review."""
from pathlib import Path
import argparse
import json

import numpy as np

from agent_retarget.common import digest, dump


def read(file):
    return json.loads(Path(file).read_text())


def compare_display_replays(original, revised):
    """Check whether a scene appearance revision preserved the entire independent replay."""
    bound = []
    for revision in (original, revised):
        receipt = read(revision["execution_receipt"])
        if not receipt["full_source_coverage"] or not receipt["independently_replayed"]:
            raise ValueError("Complete and independently replay both versions before comparing them")
        for field, filename in (("archive", "execution.npz"), ("protocol", "protocol.json"),
                                ("model", "model.mjb"), ("contacts", "CONTACTS.json")):
            if digest(Path(revision[field])) != receipt["input_sha256"].get(filename):
                raise ValueError(f"Replay receipt does not match {field}. Bind the files from the same trial")
        bound.append(receipt)
    differences = []
    with np.load(original["archive"], allow_pickle=False) as before, np.load(
            revised["archive"], allow_pickle=False) as after:
        keys = sorted(set(before.files) | set(after.files))
        for key in keys:
            if key not in before or key not in after:
                differences.append(dict(field=key, reason="missing"))
                continue
            left, right = before[key], after[key]
            if left.shape != right.shape or left.dtype != right.dtype:
                differences.append(dict(field=key, reason="shape_or_dtype"))
            elif not np.array_equal(left, right):
                differences.append(dict(field=key, reason="values"))
    contact_match = bound[0]["input_sha256"]["CONTACTS.json"] == bound[1]["input_sha256"]["CONTACTS.json"]
    return dict(exact_motion_and_contacts=not differences and contact_match,
                examined_archive_fields=keys, differences=differences, contact_match=contact_match,
                source_model_sha256=bound[0]["input_sha256"]["model.mjb"],
                revised_model_sha256=bound[1]["input_sha256"]["model.mjb"],
                physical_valid=[v["physical_valid"] for v in bound],
                scope="Exact replay equivalence for these controls. Source visual acceptance remains separate.")


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all() or not np.any(vector):
        raise ValueError("Use a finite nonzero three-dimensional direction")
    return vector / np.linalg.norm(vector)


def directed_source_landmarks(model, archive, binding, projections, landmarks, observations):
    """Measure a signed part axis in the exact registered source image."""
    import mujoco as mj
    from agent_retarget.retarget.execution import restore_integration_state

    local = np.asarray(landmarks,dtype=float)
    if local.shape != (2,3) or not np.isfinite(local).all() or np.linalg.norm(local[1]-local[0]) < 1e-8:
        raise ValueError("Specify two distinct body-local material points in metres, in the observed order")
    if not observations:
        raise ValueError("Mark the two visible source landmarks on a registered frame")
    body = int(binding["body_id"])
    data = restore_integration_state(model,archive["initial_integration_state"])
    initial_qpos = data.qpos.copy()
    result = []
    for obs in observations:
        view = projections["frames"][str(obs["frame_index"])]
        if obs["comparison_sha256"] != view["image_sha256"]:
            raise ValueError("Source landmarks cite a different registered comparison")
        src = np.asarray(obs["source_xy_px"],dtype=float)
        uncertainty = float(obs["uncertainty_px"])
        size = np.asarray(projections["source_size_px"])
        if (src.shape != (2,2) or not np.isfinite(src).all() or np.any(src<0) or np.any(src>=size)
                or not np.isfinite(uncertainty) or uncertainty <= 0):
            raise ValueError("Use the full rectified source pixel grid and an explicit positive marking uncertainty")
        source_direction = src[1]-src[0]
        if np.linalg.norm(source_direction) <= 2*uncertainty:
            raise ValueError("The source marks do not resolve direction at the indicated uncertainty")
        i = view["actual_control_index"]
        if i < -1 or i >= len(archive["qpos"]) or (i >= 0 and not np.isclose(
                archive["reference_source_time_s"][i],view["archived_state_time_s"],rtol=0.,atol=1e-8)):
            raise ValueError("Registered frame and replay clock do not match")
        data.qpos[:] = initial_qpos if i == -1 else archive["qpos"][i]
        mj.mj_fwdPosition(model,data)
        xyz = local @ data.xmat[body].reshape(3,3).T+data.xpos[body]
        hom = np.c_[xyz,np.ones(2)] @ np.asarray(view["source_pixels_from_world"]).T
        if np.any(hom[:,2]<=0):
            raise ValueError("A native landmark is behind this estimated source camera")
        uv = hom[:,:2]/hom[:,2,None]
        d = uv[1]-uv[0]
        if np.linalg.norm(d) <= 1e-6:
            raise ValueError("The projected native landmarks coincide; inspect another source view or frame")
        angle = np.arctan2(source_direction[0]*d[1]-source_direction[1]*d[0],source_direction@d)
        result.append(dict(frame_index=obs["frame_index"], source_time_s=view["original_source_time_s"],
            actual_control_index=i, source_xy_px=src.tolist(), estimated_actual_xy_px=uv.tolist(),
            actual_minus_source_xy_px=(uv-src).tolist(), actual_minus_source_direction_deg=float(np.degrees(angle)),
            source_mark_extent_px=float(np.linalg.norm(source_direction)), actual_mark_extent_px=float(np.linalg.norm(d)),
            apparent_extent_ratio=float(np.linalg.norm(d)/np.linalg.norm(source_direction)),
            source_mark_uncertainty_px=uncertainty))
        if any(key in obs for key in ("visible_width", "end_beyond_sites", "hand_object_angle")):
            if obs.get("source_rgb_sha256") != view.get("rectified_rgb_sha256") or not obs.get("source_rgb_sha256"):
                raise ValueError("Bind the source silhouette or visible hand sites to this rectified RGB frame")
            axis = source_direction / np.linalg.norm(source_direction)
            projection = np.asarray(view["source_pixels_from_world"])

            def project_points(points):
                h = np.column_stack((points, np.ones(len(points)))) @ projection.T
                if not np.isfinite(h).all() or np.any(h[:, 2] <= 0):
                    raise ValueError("The material or hand site falls outside the calibrated camera's forward rays")
                return h[:, :2] / h[:, 2, None]

            if "hand_object_angle" in obs:
                from agent_retarget.retarget.hand_model import inventory
                witness = obs["hand_object_angle"]
                hand = inventory(model, witness["hand"])
                hand_marks = np.asarray(witness["source_xy_px"], dtype=float)
                palm_marks = np.asarray(witness["palm_local_points_m"], dtype=float)
                radius = float(witness["uncertainty_px"])
                if (hand_marks.shape != (2, 2) or not np.isfinite(hand_marks).all()
                        or np.any(hand_marks < 0) or np.any(hand_marks >= size)
                        or palm_marks.shape != (2, 3) or not np.isfinite(palm_marks).all()
                        or not np.isfinite(radius) or radius <= 0
                        or not str(witness.get("axis_definition", "")).strip()):
                    raise ValueError("Name the ordered hand landmarks and give registered pixels, uncertainty and palm-body points")
                palm = hand["palm_body"]
                palm_xyz = palm_marks @ data.xmat[palm].reshape(3, 3).T + data.xpos[palm]
                palm_uv = project_points(palm_xyz)
                v = hand_marks[1] - hand_marks[0]
                u = palm_uv[1] - palm_uv[0]
                if np.linalg.norm(v) <= 2 * radius or np.linalg.norm(u) < 1e-6:
                    raise ValueError("The hand axis is unresolved at this scale. Inspect an adjacent source frame.")
                def included(x, y):
                    return float(np.degrees(np.arccos(np.clip(x @ y / (np.linalg.norm(x)*np.linalg.norm(y)), -1., 1.))))
                src_angle = included(v, source_direction)
                actual_angle = included(u, d)
                error = np.degrees(np.arcsin(2*radius/np.linalg.norm(v))
                                   + np.arcsin(2*uncertainty/np.linalg.norm(source_direction)))
                result[-1]["hand_object_angle"] = dict(axis_definition=witness["axis_definition"],
                    hand=witness["hand"], native_palm_body=model.body(palm).name,
                    projected_source_deg=src_angle, projected_native_deg=actual_angle,
                    source_marking_interval_deg=[max(0.,src_angle-error),min(180.,src_angle+error)],
                    actual_minus_source_deg=actual_angle-src_angle, native_hand_xy_px=palm_uv.tolist(),
                    native_3d_deg=included(palm_xyz[1]-palm_xyz[0], xyz[1]-xyz[0]))

            if "visible_width" in obs:
                witness = obs["visible_width"]
                section = np.asarray(witness["body_points_m"], dtype=float)
                interval = np.asarray(witness["source_interval_px"], dtype=float)
                if (section.ndim != 2 or section.shape[1] != 3 or len(section) < 2
                        or not np.isfinite(section).all() or interval.shape != (2,)
                        or not np.isfinite(interval).all() or not 0 <= interval[0] <= interval[1]):
                    raise ValueError("Mark one material cross-section and its visible source width interval in pixels")
                section_uv = project_points(section @ data.xmat[body].reshape(3,3).T + data.xpos[body])
                width = float(np.ptp(section_uv @ np.array([-axis[1], axis[0]])))
                result[-1]["visible_width"] = dict(actual_px=width, source_interval_px=interval.tolist(),
                    signed_distance_from_interval_px=width - float(np.clip(width, *interval)))
            if "end_beyond_sites" in obs:
                marks = obs["end_beyond_sites"]
                if not isinstance(marks, dict) or not marks:
                    raise ValueError("Name each visible native hand site and its corresponding source pixel")
                site_ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, name) for name in marks]
                source_sites = np.asarray(list(marks.values()), dtype=float)
                if (min(site_ids) < 0 or source_sites.shape != (len(marks), 2)
                        or not np.isfinite(source_sites).all() or np.any(source_sites < 0) or np.any(source_sites >= size)):
                    raise ValueError("Use visible source pixels and site names from the selected native hand")
                actual_sites = project_points(data.site_xpos[site_ids])
                source_beyond = float(np.min((src[1] - source_sites) @ axis))
                actual_beyond = float(np.min((uv[1] - actual_sites) @ axis))
                result[-1]["end_beyond_sites"] = dict(site_names=list(marks), actual_px=actual_beyond,
                    source_px=source_beyond, signed_error_px=actual_beyond - source_beyond)
    return result


def motion_between_source_marks(samples):
    """Net image motion on the source clock. Unseen turns between two marks remain unresolved."""
    ordered = sorted(samples, key=lambda s: s["frame_index"])
    intervals = []
    for first, last in zip(ordered, ordered[1:]):
        dt = last["source_time_s"] - first["source_time_s"]
        step = last["frame_index"] - first["frame_index"]
        if dt <= 0 or step <= 0:
            raise ValueError("Timing needs distinct frames on the increasing source clock")
        row = dict(source_frames=[first["frame_index"], last["frame_index"]], duration_s=dt,
                   unmeasured_interior_frames=step-1)
        for role, field in (("source", "source_xy_px"), ("replay", "estimated_actual_xy_px")):
            start = np.array(first[field])
            end = np.array(last[field])
            u, v = start[1] - start[0], end[1] - end[0]
            cross = u[0]*v[1] - u[1]*v[0]
            turn = float(np.degrees(np.arctan2(cross, u @ v)))
            row[role] = dict(endpoint_mean_velocity_px_s=((end-start)/dt).tolist(),
                             directed_net_turn_deg=turn, mean_turn_deg_s=turn/dt)
        row["source_endpoint_velocity_uncertainty_px_s"] = (
            first["source_mark_uncertainty_px"] + last["source_mark_uncertainty_px"]) / dt
        intervals.append(row)
    return dict(intervals=intervals, basis="Rectified image plane at each source time. Endpoint velocity includes camera motion. "
                "The signed shortest turn describes the ordered material segment in projection. "
                "Inspect a stationary landmark or relative part, and open intermediate frames to resolve pauses, reversals or occlusion.")


def pose_comparison(model, anchors, archive, object_binding, body_axis, support_normal):
    """Compare frozen source axes against nearest archived control endpoints."""
    import mujoco as mj
    from agent_retarget.retarget.execution import restore_integration_state

    t0 = float(archive["source_clock_knots_s"][0])
    clock = np.r_[t0, archive["reference_source_time_s"]]
    initial = restore_integration_state(model, archive["initial_integration_state"])
    positions = np.vstack([initial.qpos, archive["qpos"]])
    body = int(object_binding["body_id"])
    state = mj.MjData(model)
    axis = unit(body_axis)
    normal = unit(support_normal)
    results = []
    for sample in anchors:
        time = float(sample["source_time_s"])
        if not clock[0] <= time <= clock[-1]:
            raise ValueError("An archived endpoint is unavailable at the requested source time")
        i = int(np.argmin(abs(clock - time)))
        state.qpos[:] = positions[i]
        mj.mj_fwdPosition(model, state)
        desired = unit(sample["source_axis_world"])
        actual = state.xmat[body].reshape(3, 3) @ axis
        angular = lambda a, b: float(np.degrees(np.arccos(np.clip(a @ b, -1., 1.))))
        results.append(dict(source_time_s=time, archived_source_time_s=float(clock[i]),
                            time_residual_s=float(clock[i] - time), source_axis_world=desired.tolist(),
                            actual_axis_world=actual.tolist(), actual_body_origin_world_m=state.xpos[body].tolist(),
                            axis_error_deg=angular(desired, actual),
                            source_angle_to_support_deg=angular(desired, normal),
                            actual_angle_to_support_deg=angular(actual, normal)))
    return results


def directed_turn_components(source, actual, palm, commanded_palm, baseline):
    """Angles between directed material vectors. Components are not additive Euler angles."""
    def angle(a, b):
        return float(np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1., 1.))))

    start_source, start_actual, start_palm, start_command = baseline
    carried = palm @ (start_palm.T @ start_actual)
    result = dict(source_turn_deg=angle(start_source, source),
                  actual_object_turn_deg=angle(start_actual, actual),
                  measured_wrist_carried_turn_deg=angle(start_actual, carried),
                  relative_turn_in_palm_deg=angle(carried, actual),
                  object_axis_to_source_deg=angle(source, actual),
                  measured_wrist_carried_axis_to_source_deg=angle(source, carried))
    if commanded_palm is not None:
        commanded = commanded_palm @ (start_command.T @ start_actual)
        result.update(commanded_wrist_carried_turn_deg=angle(start_actual, commanded),
                      commanded_wrist_carried_axis_to_source_deg=angle(source, commanded),
                      wrist_command_to_actual_carried_axis_deg=angle(commanded, carried))
    return result


def wrist_turn_attribution(model, archive, binding, request):
    """Compare source, issued wrist targets, measured palm, and relative object motion."""
    import mujoco as mj
    from agent_retarget.retarget.execution import restore_integration_state
    from agent_retarget.retarget.hand_model import inventory

    hand = inventory(model, request["hand"])
    unit_axis = unit(request["body_axis"])
    frame = request.get("measurement_frame", {"kind": "world"})
    kind = frame["kind"]
    if kind not in ("world", "body", "site"):
        raise ValueError("Choose world or a named native body/site for the measurement frame")
    frame_id = None if kind == "world" else getattr(model, kind)(frame["name"]).id
    anchors = request["anchors"]
    times = np.asarray([a["source_time_s"] for a in anchors], dtype=float)
    clock = np.r_[archive["source_clock_knots_s"][0], archive["reference_source_time_s"]]
    if (len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or times[0] < clock[0]-1e-8 or times[-1] > clock[-1]+1e-8):
        raise ValueError("Use two or more ordered source anchors within the replay clock")
    if any(not isinstance(a.get("evidence_ref"), str) or not a["evidence_ref"].strip()
           for a in anchors):
        raise ValueError("Cite the observed signed source feature at every anchor")
    initial = restore_integration_state(model, archive["initial_integration_state"])
    measured, commanded = mj.MjData(model), mj.MjData(model)
    channels = []
    for joint in hand["wrist_coordinates"]:
        drivers = joint["actuators"]
        if not joint["scalar"] or len(drivers) != 1:
            channels = []
            break
        a = drivers[0]["id"]
        gain = model.actuator_gainprm[a, 0]
        gear = model.actuator_gear[a, 0]
        if (model.actuator_trntype[a] != mj.mjtTrn.mjTRN_JOINT
                or model.actuator_gaintype[a] != mj.mjtGain.mjGAIN_FIXED
                or model.actuator_biastype[a] != mj.mjtBias.mjBIAS_AFFINE
                or model.actuator_dyntype[a] != mj.mjtDyn.mjDYN_NONE
                or gain <= 0 or abs(gear) < 1e-10
                or not np.isclose(model.actuator_biasprm[a, 1], -gain)
                or not np.isclose(model.actuator_biasprm[a, 0], 0.)):
            channels = []
            break
        channels.append((joint["qpos_adr"], a, gear))

    def palm_rotation(d):
        if hand["palm_site"] >= 0:
            return d.site_xmat[hand["palm_site"]].reshape(3, 3)
        return d.xmat[hand["palm_body"]].reshape(3, 3)

    rows, baseline = [], None
    for a in anchors:
        t = float(a["source_time_s"])
        k = int(np.argmin(np.abs(clock-t)))
        q = initial.qpos if k == 0 else archive["qpos"][k-1]
        control = initial.ctrl if k == 0 else archive["ctrl"][k-1]
        measured.qpos[:] = q
        mj.mj_kinematics(model, measured)
        rotation = (np.eye(3) if kind == "world" else
                    (measured.xmat if kind == "body" else measured.site_xmat)[frame_id].reshape(3, 3))
        axis = rotation.T @ measured.xmat[binding["body_id"]].reshape(3, 3) @ unit_axis
        palm = rotation.T @ palm_rotation(measured)
        target = None
        if channels:
            commanded.qpos[:] = q
            for address, actuator, gear in channels:
                commanded.qpos[address] = control[actuator] / gear
            mj.mj_kinematics(model, commanded)
            target = rotation.T @ palm_rotation(commanded)
        source_axis = unit(a["source_axis_in_frame"])
        if baseline is None:
            baseline = source_axis, axis, palm, target
        rows.append(dict(source_time_s=t, actual_source_time_s=float(clock[k]),
            source_time_residual_s=float(clock[k]-t), evidence_ref=a["evidence_ref"],
            source_axis_in_frame=source_axis.tolist(), object_axis_in_frame=axis.tolist(),
            object_axis_in_palm=(palm.T @ axis).tolist(),
            **directed_turn_components(source_axis, axis, palm, target, baseline)))
    return dict(object_id=binding["object_id"], hand=request["hand"], body_axis=unit_axis.tolist(),
                measurement_frame=frame, command_fk_available=bool(channels), samples=rows,
                scope="The commanded column uses calibrated scalar wrist position-servo setpoints where available. Relative palm/object rotation can be intended in-hand manipulation or slip. Interpret it with the source event, contact, and load.")


def clearance(model, qpos, clock, geometry_pairs, interval_s, maximum_distance_m):
    """Inspect the entire requested sampled path and retain the earliest collision."""
    import mujoco as mj

    clock = np.asarray(clock, dtype=float)
    selected = np.flatnonzero((interval_s[0] <= clock) & (clock <= interval_s[1]))
    if len(qpos) != len(clock) or not len(selected) or maximum_distance_m <= 0:
        raise ValueError("Use a covered interval, one state per timestamp, and positive search distance")
    pairs = [(model.geom(a).id, model.geom(b).id) for a, b in geometry_pairs]
    if any(a == b for a, b in pairs) or not pairs:
        raise ValueError("Supply at least one pair of distinct compiled geometries")
    data = mj.MjData(model)
    rows = [dict(geometries=list(names), first_negative=None, minimum=None) for names in geometry_pairs]
    for i in selected:
        data.qpos[:] = qpos[i]
        mj.mj_fwdPosition(model, data)
        for (a, b), row in zip(pairs, rows):
            witness = np.empty(6)
            distance = mj.mj_geomDistance(model, data, a, b, maximum_distance_m, witness)
            if distance >= maximum_distance_m:
                continue
            finding = dict(source_time_s=float(clock[i]), signed_gap_m=float(distance),
                           closest_points_world_m=witness.reshape(2, 3).tolist())
            if row["minimum"] is None or distance < row["minimum"]["signed_gap_m"]:
                row["minimum"] = finding
            if distance < 0 and row["first_negative"] is None:
                row["first_negative"] = finding
    return dict(sample_count=len(selected), pairs=rows,
                null_witness_means_outside_search_bound=True)


def patch_boundary(model, before, after, allowed_joint_names, edit_window_s):
    """Report earliest changed channel and check that preserved slices match."""
    clock = np.asarray(before["time_s"])
    if not np.array_equal(clock, after["time_s"]):
        raise ValueError("Reference clocks differ")
    edited_rows = (edit_window_s[0] <= clock) & (clock <= edit_window_s[1])
    joints = [model.joint(n).id for n in allowed_joint_names]
    if not joints or any(model.jnt_type[joint] < 2 for joint in joints):
        raise ValueError("Select named scalar robot joints before proposing an edit")
    slots = model.jnt_qposadr[joints]
    allowed = np.zeros((len(clock), model.nq), dtype=bool)
    allowed[np.ix_(edited_rows, slots)] = True
    changed = before["qpos"] != after["qpos"]
    outside = np.argwhere(changed & ~allowed)
    any_change = np.flatnonzero(changed.any(axis=1))
    unchanged_targets = all(np.array_equal(before[k], after[k]) for k in ("object_ids", "object_poses"))
    return dict(same_clock=True, outside_window_or_joint_changes=len(outside),
                first_outside_violation=(dict(source_time_s=float(clock[outside[0, 0]]),
                    qpos_address=int(outside[0, 1])) if len(outside) else None),
                first_changed_source_time_s=float(clock[any_change[0]]) if len(any_change) else None,
                last_changed_source_time_s=float(clock[any_change[-1]]) if len(any_change) else None,
                object_targets_unchanged=unchanged_targets,
                scope="Position reference only. Inspect command and initial-state hashes separately.")


def material_relative_twist(model, archive, request):
    """Measure relative motion at a shared spatial point on a named material surface."""
    import mujoco as mj
    from agent_retarget.retarget.execution import restore_integration_state

    moving, carried = (model.geom(name).id for name in request["geometry_pair"])
    bodies = [int(model.geom_bodyid[g]) for g in (moving, carried)]
    if bodies[0] == bodies[1]:
        raise ValueError("Choose surfaces belonging to two different rigid bodies.")
    anchor = np.asarray(request["point_on_second_geometry_m"], dtype=float)
    if anchor.shape != (3,) or not np.isfinite(anchor).all():
        raise ValueError("Specify a finite material point in the second geometry's local coordinates.")
    direction = unit(request["normal_on_second_geometry"])
    initial = restore_integration_state(model, archive["initial_integration_state"])
    clock = np.r_[0., archive["reference_source_time_s"]]
    times = np.asarray(request["sample_times_s"], dtype=float)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(clock) <= 0) or np.any(times < clock[0]) or np.any(times > clock[-1]+1.e-9)):
        raise ValueError("Sample on the retained original source clock, including frame zero when already held.")
    data = mj.MjData(model)
    result = []
    for requested in times:
        sample = int(np.argmin(np.abs(clock-requested)))
        index = sample-1
        if index < 0:
            data.qpos[:] = initial.qpos
            data.qvel[:] = initial.qvel
        else:
            data.qpos[:] = archive["qpos"][index]
            data.qvel[:] = archive["qvel"][index]
        mj.mj_fwdPosition(model, data)
        frame = data.geom_xmat[carried].reshape(3, 3)
        point = data.geom_xpos[carried] + frame @ anchor
        normal = frame @ direction
        linear, spin = [], []
        for body in bodies:
            jp = np.empty((3, model.nv))
            jr = np.empty_like(jp)
            mj.mj_jac(model, data, jp, jr, point, body)
            linear.append(jp @ data.qvel)
            spin.append(jr @ data.qvel)
        relative = linear[0]-linear[1]
        signed = float(relative @ normal)
        rot = spin[0]-spin[1]
        result.append(dict(requested_source_s=float(requested), actual_source_s=float(clock[sample]),
                           actual_control_index=index, point_world_m=point.tolist(), normal_world=normal.tolist(),
                           relative_velocity_world_m_s=relative.tolist(), signed_normal_m_s=signed,
                           tangential_m_s=float(np.linalg.norm(relative-signed*normal)),
                           relative_angular_velocity_world_rad_s=rot.tolist(),
                           relative_spin_rad_s=float(np.linalg.norm(rot))))
    return dict(geometry_pair=list(request["geometry_pair"]), samples=result,
                interpretation="The first surface's rigid velocity, compared with the second at the same spatial "
                               "location. Interpret with visible source slip, rolling or in-hand adjustment. A "
                               "distant first surface supplies a velocity field, not evidence of physical contact.")


def pair_penetration(model, archive, protocol, request):
    """Recover the first threshold crossing and deepest actual overlap by material pair and source clock."""
    import mujoco
    from agent_retarget.retarget.execution import audit_replay

    threshold = float(request["diagnostic_tolerance_m"])
    basis = request["basis"]
    if not isinstance(basis, str) or not basis.strip() or not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Supply a nonnegative diagnostic tolerance in metres and its observation or material basis.")
    clock = archive["source_clock_knots_s"]
    low, high = map(float, request.get("interval_s", [clock[0], clock[-1]]))
    if not clock[0] <= low < high <= clock[-1]:
        raise ValueError("Choose an interval covered by this actual source clock.")
    groups = request.get("geometry_groups")
    if groups is not None:
        if len(groups) != 2 or any(not values for values in groups):
            raise ValueError("Use two nonempty groups of exact native geometry names, or omit both for discovery.")
        left, right = ({model.geom(name).id for name in names} for names in groups)
        if left & right:
            raise ValueError("The requested geometry groups must be disjoint.")
    owners = {i:model.geom(i).name or f"unnamed_geom_{i}" for i in range(model.ngeom)}
    pairs = {}
    previous = None
    force = np.zeros(6)

    def observe(data):
        nonlocal previous
        t = float(np.interp(data.time, archive["execution_clock_knots_s"], clock))
        if not low <= t <= high:
            return
        for index, contact in enumerate(data.contact):
            a,b = int(contact.geom1),int(contact.geom2)
            if contact.dist >= 0 or contact.efc_address < 0:
                continue
            if groups is not None and not ((a in left and b in right) or (a in right and b in left)):
                continue
            key = tuple(sorted((a,b)))
            overlap = -float(contact.dist)
            row = pairs.setdefault(key, dict(geometries=[owners[g] for g in key], first_crossing=None, peak=None))
            first = row["first_crossing"] is None and overlap > threshold
            deepest = row["peak"] is None or overlap > row["peak"]["depth_m"]
            if first or deepest:
                mujoco.mj_contactForce(model, data, index, force)
                sample = dict(source_time_s=t, depth_m=overlap, normal_force_N=max(0.,float(force[0])),
                              position_world_m=contact.pos.tolist())
                if first:
                    row["first_crossing"] = dict(sample, previous_observed_source_time_s=previous)
                if deepest:
                    row["peak"] = sample
        previous = t

    bindings = protocol["object_bindings"] + protocol.get("passive_scene_bindings", [])
    verification = audit_replay(model, archive["initial_integration_state"], archive, bindings,
                                collect_contact_observations=False, observer=observe)
    if not verification["verified"] or previous is None:
        raise ValueError("The requested interval requires a reproducible and covered native replay.")
    return dict(interval_s=[low,high],diagnostic_tolerance_m=threshold,basis=basis,
                every_native_step_replayed=True,maximum_global_penetration_m=verification["maximum_penetration_m"],
                pairs=sorted(pairs.values(),key=lambda row:-row["peak"]["depth_m"]))


def transition_load(model, archive, protocol, checks):
    """Reproduce the exact archived controls and measure declared material load."""
    from agent_retarget.contact_observation import object_contact_wrenches
    from agent_retarget.retarget.execution import audit_replay

    bindings = protocol["object_bindings"] + protocol.get("passive_scene_bindings", [])
    objects = {row["object_id"]: row for row in bindings}
    exec_knots = np.asarray(archive["execution_clock_knots_s"])
    source_knots = np.asarray(archive["source_clock_knots_s"])
    jobs = []
    for check in checks:
        binding = objects[check["object_id"]]
        up = unit(check["up_world"])
        low, high = check["interval_s"]
        threshold = float(check["minimum_force_n"])
        if not source_knots[0] <= low < high <= source_knots[-1] or threshold <= 0:
            raise ValueError("Request a covered source interval and explicit positive force threshold")
        names = set(check["hand_geometry"]), set(check["support_geometry"])
        if not all(names) or names[0] & names[1]:
            raise ValueError("Declare distinct hand and support geometry groups")
        hand, support = ({model.geom(g).id for g in group} for group in names)
        if any(not model.geom(g).name for g in hand | support):
            raise ValueError("Use named compiled geometries")
        root = int(binding["body_id"])
        weld = model.body_weldid[root]
        if weld == 0:
            raise ValueError("Load auditing needs a movable compiled object")
        bodies = np.flatnonzero(model.body_weldid == weld)
        owned = set(np.flatnonzero(np.isin(model.geom_bodyid, bodies)))
        if (hand | support) & owned:
            raise ValueError("Support and hand probes must be external to the target rigid component")
        patches = {model.geom(name).id for name in check.get("grip_geometry", [])}
        if not patches <= owned:
            raise ValueError("Grip geometry must belong to the tracked component")
        jobs.append((check, bodies, up, low, high, threshold, hand, support, patches, []))

    def observe(data):
        elapsed = float(np.interp(data.time, exec_knots, source_knots))
        for _, bodies, up, low, high, _, hand, support, patches, rows in jobs:
            if not low-1e-9 <= elapsed <= high+1e-9:
                continue
            contacts = [contact for body in bodies
                        for contact in object_contact_wrenches(model, data, int(body))["contacts"]]
            force = np.zeros(7)
            for contact in contacts:
                geom = contact["other_geom_id"]
                side = 0 if geom in hand else 1 if geom in support else None
                if side is not None:
                    force[side] += contact["normal_force_n"]
                    force[2 + side] += np.dot(contact["wrench_world_com"][:3], up)
                else:
                    force[6] += np.dot(contact["wrench_world_com"][:3], up)
                if side == 0 and (not patches or contact["object_geom_id"] in patches):
                    force[4] += contact["normal_force_n"]
                    force[5] += np.dot(contact["wrench_world_com"][:3], up)
            rows.append([elapsed, *force.tolist()])

    verification = audit_replay(model, archive["initial_integration_state"], archive, bindings,
                                collect_contact_observations=False, observer=observe)
    if not verification["verified"]:
        raise ValueError("Archived replay disagrees with fresh deterministic integration")
    results = []
    for check, _, _, _, _, threshold, _, _, _, rows in jobs:
        array = np.asarray(rows)
        if not len(array):
            raise ValueError("The specified interval contains no measured native samples")
        time, hand_normal, support_normal, hand_up, support_up, grip_normal, grip_up, other_up = array.T
        gap_edges = np.diff(np.r_[False, grip_normal < threshold, False].astype(int))
        missing_grip = [dict(first_source_s=float(time[a]), last_source_s=float(time[b-1]), samples=int(b-a))
                        for a,b in zip(np.flatnonzero(gap_edges==1),np.flatnonzero(gap_edges==-1))]
        both_missing = (hand_normal < threshold) & (support_normal < threshold)
        support_insufficient = (hand_up + support_up) < threshold
        support_samples = np.flatnonzero(support_up >= threshold)
        results.append(dict(request=check,samples=len(array),
            first_support_load_s=float(time[support_samples[0]]) if len(support_samples) else None,
            missing_declared_contact_samples=int(both_missing.sum()),
            low_total_upward_force_samples=int(support_insufficient.sum()),
            first_missing_declared_contact_s=float(time[both_missing][0]) if both_missing.any() else None,
            grip_unloaded_spans=missing_grip, grip_loaded_samples=int(np.count_nonzero(grip_normal>=threshold)),
            last_sample_source_s=float(time[-1]), final_grip_normal_n=float(grip_normal[-1]),
            final_grip_up_n=float(grip_up[-1]), final_support_up_n=float(support_up[-1]),
            final_other_up_n=float(other_up[-1]),
            columns=["source_s","hand_normal_N","support_normal_N","hand_up_N","support_up_N",
                     "grip_normal_N","grip_up_N","other_up_N"],
            samples_at_every_native_step=rows))
        if "grip_geometry" not in check:
            results[-1]["columns"] = results[-1]["columns"][:5]
            results[-1]["samples_at_every_native_step"] = [row[:5] for row in rows]
    return dict(independent=verification, checks=results,
                scope="Signed forces along declared up and exact geometric contact. Visual task acceptance is separate.")


def observed_command_delta(times, source, begin, end, episode_end, proposal):
    """Preview holding a reached configuration or easing a noisy native command."""
    from scipy.interpolate import CubicHermiteSpline

    points = np.asarray(proposal["blend_waypoints"], dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
            or not np.isfinite(points).all() or np.any(np.diff(points[:, 0]) <= 0)
            or np.any((points[:, 1] < 0) | (points[:, 1] > 1))
            or points[0, 0] < begin - 1e-9 or points[-1, 0] > end + 1e-9
            or points[0, 1] != 0 or (points[-1, 0] < episode_end - 1e-9 and points[-1, 1] != 0)):
        raise ValueError("Choose increasing source times and blend fractions 0–1, returning to zero at an interior window boundary")
    mode = proposal["mode"]
    if mode == "retain_command":
        sample_time = float(proposal["witness_time_s"])
        if not np.isfinite(sample_time) or not times[0] <= sample_time <= points[0, 0]:
            raise ValueError("Select the previously executed source time at which the material support was established")
        target = np.interp(sample_time, times, source)
    elif mode == "ease_command":
        sigma = float(proposal["sigma_s"])
        if not np.isfinite(sigma) or not 0 < sigma <= end - begin:
            raise ValueError("Choose a positive smoothing duration within the observed event window")
        target = source.copy()
        active = np.flatnonzero((times >= points[0, 0]) & (times <= points[-1, 0]))
        for i in active:
            left, right = np.searchsorted(times, [times[i] - 4 * sigma, times[i] + 4 * sigma])
            window = slice(left, max(i + 1, right))
            weights = np.exp(-0.5 * ((times[window] - times[i]) / sigma) ** 2)
            target[i] = np.average(source[window], weights=weights)
    else:
        raise ValueError("Use retain_command or ease_command for a demonstrated support-to-turn transition")
    blend = CubicHermiteSpline(points[:, 0], points[:, 1], np.zeros(len(points)))
    weight = np.zeros(len(times))
    inside = (times >= points[0, 0]) & (times <= points[-1, 0])
    weight[inside] = np.clip(blend(times[inside]), 0., 1.)
    weight[np.isclose(times, points[0,0], rtol=0, atol=1e-12)] = points[0,1]
    weight[np.isclose(times, points[-1,0], rtol=0, atol=1e-12)] = points[-1,1]
    return (target - source) * weight


def preview_control_window(model, archive, request):
    """Measure a local actuator hypothesis from the real arriving state."""
    import mujoco as mj
    from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
    from agent_retarget.retarget.execution import restore_integration_state

    times = archive["reference_source_time_s"]
    begin, end = np.asarray(request["interval_s"], dtype=float)
    episode = archive["source_clock_knots_s"]
    if not episode[0] <= begin < end <= episode[-1]+1e-9:
        raise ValueError("Request a nonempty window of the archived source clock")
    samples = np.asarray(request["sample_times_s"], dtype=float)
    if samples.ndim != 1 or not len(samples) or not np.all((begin <= samples) & (samples <= end)):
        raise ValueError("Place each requested measurement inside the reviewed source window")
    indices = sorted({int(np.argmin(abs(times-s))) for s in samples})
    first = int(np.searchsorted(times,begin,side="left"))
    first = min(first,indices[0])
    last = indices[-1]
    original = archive["ctrl"][first:last+1]
    proposed = original.copy()
    seen = set()
    for change in request["controls"]:
        joint = model.actuator(change["actuator"]).id
        if joint in seen:
            raise ValueError("Combine the proposed changes to one actuator before previewing")
        seen.add(joint)
        if "mode" in change:
            delta = observed_command_delta(times, archive["ctrl"][:,joint], begin, end, episode[-1], change)
            proposed[:, joint] += delta[first:last+1]
            continue
        knots = np.asarray(change["delta_waypoints"], dtype=float)
        if (knots.ndim != 2 or knots.shape[1] != 2 or len(knots) < 2 or not np.isfinite(knots).all()
                or not np.all(np.diff(knots[:,0])>0) or knots[0,0] < begin-1e-9 or knots[-1,0] > end+1e-9
                or knots[0,1] != 0 or (knots[-1,0] < episode[-1]-1e-9 and knots[-1,1] != 0)):
            raise ValueError("Use ordered finite waypoints inside the reviewed window, continuous at interior boundaries")
        slopes = PchipInterpolator(knots[:,0],knots[:,1]).derivative()(knots[:,0])
        slopes[0] = 0
        if knots[-1,0] < episode[-1]-1e-9:
            slopes[-1] = 0
        blend = CubicHermiteSpline(knots[:,0],knots[:,1],slopes)
        t = times[first:last+1]
        active = (t>=knots[0,0])&(t<=knots[-1,0])
        proposed[active,joint] += blend(t[active])
    limited = model.actuator_ctrllimited.astype(bool)
    outside = (proposed[:,limited]<model.actuator_ctrlrange[limited,0]-1e-9) | (proposed[:,limited]>model.actuator_ctrlrange[limited,1]+1e-9)
    if outside.any():
        row,col = np.argwhere(outside)[0]
        name = model.actuator(np.flatnonzero(limited)[col]).name
        raise ValueError(f"{name} exceeds its native command range at {times[first+row]:.5f}s; revise the waypoints")
    bodies = {name:model.body(name).id for name in request.get("bodies",[])}
    pairs = [(a,b,model.geom(a).id,model.geom(b).id) for a,b in request.get("geometry_pairs",[])]
    if not bodies and not pairs:
        raise ValueError("Select the material bodies or geometry pairs that can falsify this change")
    data = restore_integration_state(model,archive["initial_integration_state"])
    for i in range(first):
        data.ctrl[:] = archive["ctrl"][i]
        mj.mj_step(model,data,nstep=int(archive["ticks"][i]))
    if first and (not np.allclose(data.qpos,archive["qpos"][first-1],rtol=0,atol=1e-9)
                  or not np.allclose(data.qvel,archive["qvel"][first-1],rtol=0,atol=1e-9)):
        raise ValueError("The arriving state disagrees with the archived physics; check the model, clock and inputs")
    actual = mj.MjData(model)

    with_forces = request.get("measure_contact_force", False)
    if with_forces and not pairs:
        raise ValueError("Choose explicit geometry pairs to compare actual normal loads")
    actual_state = None
    if with_forces:
        from agent_retarget.retarget.execution import integration_state
        actual_state = restore_integration_state(model, integration_state(model, data))

    measurement = mj.MjData(model)
    def measure(state, loads):
        d = measurement
        d.qpos[:] = state.qpos
        d.mocap_pos[:] = state.mocap_pos
        d.mocap_quat[:] = state.mocap_quat
        mj.mj_fwdPosition(model,d)
        return dict(bodies={n:dict(xyz_m=d.xpos[b].tolist(),quat_wxyz=d.xquat[b].tolist()) for n,b in bodies.items()},
            gaps=[dict(geometries=[a,b],signed_gap_m=float(mj.mj_geomDistance(model,d,i,j,2.,None)),
                       **({"normal_force_N":loads.get(tuple(sorted((i,j))),0.)} if loads is not None else {}))
                  for a,b,i,j in pairs])

    def pair_forces(d):
        loads = {}
        selected = {tuple(sorted((i,j))) for _,_,i,j in pairs}
        force = np.zeros(6)
        for c, contact in enumerate(d.contact):
            key = tuple(sorted((int(contact.geom1),int(contact.geom2))))
            if key in selected and contact.efc_address >= 0:
                mj.mj_contactForce(model,d,c,force)
                loads[key] = loads.get(key,0.) + float(force[0])
        return loads

    rows = []
    for offset,cmd in enumerate(proposed):
        i = first+offset
        data.ctrl[:] = cmd
        mj.mj_step(model,data,nstep=int(archive["ticks"][i]))
        if with_forces:
            actual_state.ctrl[:] = archive["ctrl"][i]
            mj.mj_step(model,actual_state,nstep=int(archive["ticks"][i]))
        if i in indices:
            if with_forces:
                if not np.allclose(actual_state.qpos,archive["qpos"][i],rtol=0,atol=1e-9):
                    raise ValueError("Reproduced baseline no longer agrees at the selected source time")
                true_baseline, measured = actual_state, pair_forces(actual_state)
            else:
                actual.qpos[:] = archive["qpos"][i]
                true_baseline, measured = actual, None
            rows.append(dict(control_index=i,source_time_s=float(times[i]),
                archived=measure(true_baseline,measured),preview=measure(data,pair_forces(data) if with_forces else None)))
    return dict(unchanged_prefix_controls=first,window_control_count=last-first+1,
        changed_actuators=[model.actuator(j).name for j in sorted(seen)],samples=rows,
        scope="Short-window actuator experiment from verified native state; subject to source observation and independent full replay.")


def loaded_pair_sensitivity(model, qpos, contacts, hand, actors, angle_step, slide_step):
    """Linearize the gap at actually loaded material faces, in each native joint's unit."""
    import mujoco as mj
    data = mj.MjData(model)
    data.qpos[:] = qpos
    report = []
    for actor in actors:
        selected = [c for c in contacts if c["actor"] == actor]
        if not selected:
            report.append(dict(actor=actor, status="no_loaded_material_at_this_sample"))
            continue
        loaded = max(selected, key=lambda c:c["normal_force_N"])
        hand_geom = model.geom(loaded["hand_geom"]).id
        target_geom = model.geom(loaded["target_geom"]).id
        joints = hand["wrist_coordinates"] if actor == "palm" else hand["actors"][actor]["joints"]
        coefficients = []
        for j in joints:
            if not j["scalar"] or not j["actuators"]:
                continue
            origin = qpos[j["qpos_adr"]]
            step = angle_step if j["position_unit"] == "rad" else slide_step
            low, high = origin-step, origin+step
            if j["limited"]:
                low = max(low,j["position_range"][0])
                high = min(high,j["position_range"][1])
            if high <= low:
                continue
            distances = []
            for point in (low,high):
                data.qpos[j["qpos_adr"]] = point
                mj.mj_fwdPosition(model,data)
                distances.append(float(mj.mj_geomDistance(model,data,hand_geom,target_geom,1.,None)))
            data.qpos[j["qpos_adr"]] = origin
            coefficients.append(dict(joint=j["name"],joint_unit=j["position_unit"],
                actuators=[d["name"] for d in j["actuators"]],sampled_joint_interval=[float(low),float(high)],
                signed_gap_derivative_m_per_unit=(distances[1]-distances[0])/(high-low)))
        report.append(dict(actor=actor,status="measured",hand_geom=loaded["hand_geom"],
                           anatomical_link=loaded["anatomical_link"],target_geom=loaded["target_geom"],
                           witnessed_normal_force_N=loaded["normal_force_N"],joint_sensitivities=coefficients))
    return report


def shaft_grasp(model, archive, protocol, request):
    """Locate load-bearing hand material on a selected rigid object's finite grip axis."""
    import mujoco as mj
    from agent_retarget.retarget.execution import audit_replay
    from agent_retarget.retarget.hand_model import inventory

    bindings = protocol["object_bindings"]+protocol.get("passive_scene_bindings",[])
    target = next(row for row in bindings if row["object_id"]==request["object_id"])
    body = int(target["body_id"])
    selection = {model.geom(name).id for name in request["grip_geometries"]}
    points = np.asarray(request["body_axis_points_m"],dtype=float)
    if (points.shape != (2,3) or not np.isfinite(points).all()
            or not selection or any(model.body_weldid[model.geom_bodyid[g]] != model.body_weldid[body] for g in selection)):
        raise ValueError("Select two measured body-local grip-axis endpoints and collision geometries belonging to that rigid body")
    length = np.linalg.norm(points[1]-points[0])
    if length<=1e-8:
        raise ValueError("Grip-axis endpoints must be distinct")
    axis = (points[1]-points[0])/length
    hand = inventory(model,request["side"])
    parts = {r["geometry_id"]:(actor,r["link"]) for actor,data in hand["actors"].items() for r in data["surfaces"]}
    parts.update({g:("palm","palm") for g in hand["palm_surfaces"]})
    opposing = request["opposing_actor_groups"]
    valid = set(hand["actors"])|{"palm"}
    if (len(opposing)!=2 or any(not group or not set(group)<=valid for group in opposing)
            or set(opposing[0]) & set(opposing[1])):
        raise ValueError("Select two distinct observed groups of hand actors for the opposition comparison")
    threshold=float(request["minimum_normal_force_N"])
    cosine=float(np.cos(np.deg2rad(request["minimum_normal_separation_deg"])))
    if not (np.isfinite(threshold) and threshold>0 and 0<request["minimum_normal_separation_deg"]<180):
        raise ValueError("Specify a positive loaded-contact threshold and normal separation in (0,180) degrees")
    lo,hi=request["interval_s"]; times=np.asarray(request["sample_times_s"],float)
    sk=archive["source_clock_knots_s"];ek=archive["execution_clock_knots_s"]
    if not sk[0]<=lo<hi<=sk[-1]+1e-9 or not len(times) or not np.all((lo<=times)&(times<=hi)):
        raise ValueError("Select source frames inside the declared grip interval")
    rows=[None]*len(times);closest=np.full(len(times),np.inf); spans=[]
    probe = request.get("probe_loaded_material")
    if probe is not None:
        probe_actors = probe["actors"]
        angle_step, slide_step = float(probe["angle_step_rad"]), float(probe["slide_step_m"])
        if (not probe_actors or set(probe_actors)-valid or len(probe_actors)!=len(set(probe_actors))
                or not np.isfinite([angle_step,slide_step]).all() or min(angle_step,slide_step)<=0):
            raise ValueError("Choose distinct mapped hand actors and positive finite angle and slide increments.")
        sample_qpos = [None]*len(times)
    total = 0
    opposed_ticks = 0
    previous_opposed = False
    def observe(data):
        nonlocal total,opposed_ticks,previous_opposed
        t=float(np.interp(data.time,ek,sk))
        if t<lo or t>hi:
            return
        total+=1
        material=[]
        for i,c in enumerate(data.contact):
            a,b=int(c.geom1),int(c.geom2)
            if a in selection and b in parts: g=b;sign=1
            elif b in selection and a in parts: g=a;sign=-1
            else: continue
            if c.efc_address<0:
                continue
            local=np.zeros(6);mj.mj_contactForce(model,data,i,local)
            if local[0]<threshold:
                continue
            native_rotation=data.xmat[body].reshape(3,3)
            pos=(c.pos-data.xpos[body])@native_rotation-points[0]
            normal=c.frame[:3]@native_rotation*sign
            material.append(dict(actor=parts[g][0],anatomical_link=parts[g][1],hand_geom=model.geom(g).name,
                target_geom=model.geom(a if sign==1 else b).name,station_m=float(pos@axis),
                shaft_fraction=float(pos@axis/length),radius_m=float(np.linalg.norm(pos-axis*(pos@axis))),
                normal_body=normal.tolist(),normal_force_N=float(local[0]),signed_gap_m=float(c.dist)))
        dots=[np.dot(a["normal_body"],b["normal_body"]) for a in material if a["actor"] in opposing[0]
               for b in material if b["actor"] in opposing[1]]
        opposed=bool(dots and min(dots)<=cosine)
        if opposed:
            opposed_ticks+=1
            if not previous_opposed:
                spans.append(dict(first_source_s=t,last_source_s=t,solver_samples=0))
            spans[-1]["last_source_s"]=t;spans[-1]["solver_samples"]+=1
        previous_opposed=opposed
        distances=np.abs(times-t);idx=np.flatnonzero(distances<closest)
        if len(idx):
            sample=dict(source_time_s=t,opposing_loaded_material=opposed,contacts=material,
                        greatest_normal_separation_deg=float(np.rad2deg(np.arccos(np.clip(min(dots),-1.,1.)))) if dots else None)
            for i in idx:
                rows[i]=sample;closest[i]=distances[i]
                if probe is not None:
                    sample_qpos[i] = data.qpos.copy()
    verified=audit_replay(model,archive["initial_integration_state"],archive,bindings,
                          observer=observe,collect_contact_observations=False)
    if not verified["verified"] or not total or any(row is None for row in rows):
        raise ValueError("The selected loaded-grip samples could not be independently replayed")
    if probe is not None:
        for row, qpos in zip(rows,sample_qpos):
            row["loaded_pair_sensitivity"] = loaded_pair_sensitivity(
                model,qpos,row["contacts"],hand,probe_actors,angle_step,slide_step)
    return dict(samples=rows,solver_samples=total,loaded_opposing_samples=opposed_ticks,
                loaded_opposing_fraction=opposed_ticks/total,opposed_intervals=spans,grip_axis_length_m=float(length),
                scope="Independent loaded contact at a rigid part. Axial station, opposed normals and duration help distinguish local enclosure from a coincident contact. Retain source and task-level review.")


def object_excursions(model, archive, protocol, request):
    """Measure motion from the witnessed initial state globally and in named source windows."""
    import mujoco as mj
    from agent_retarget.retarget.execution import restore_integration_state

    ids = request["object_ids"]
    bodies = {}
    for row in protocol["object_bindings"] + protocol.get("passive_scene_bindings", []):
        if row["object_id"] in ids:
            if row["object_id"] in bodies:
                raise ValueError("Each selected instance must have exactly one current native binding.")
            bodies[row["object_id"]] = int(row["body_id"])
    if not ids or len(set(ids)) != len(ids) or set(ids) != set(bodies):
        raise ValueError("Choose distinct tracked or passive native object IDs from this replay protocol.")
    threshold = float(request["displacement_threshold_m"])
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Supply a finite nonnegative excursion threshold in metres for this assignment.")
    frame = model.body(request["reference_body"]).id if request.get("reference_body") else 0
    native = restore_integration_state(model, archive["initial_integration_state"])
    body_ids = [bodies[name] for name in ids]

    def positions():
        mj.mj_fwdPosition(model, native)
        return (native.xpos[body_ids] - native.xpos[frame]) @ native.xmat[frame].reshape(3, 3)

    origin = positions()
    clock = np.r_[archive["source_clock_knots_s"][0], archive["reference_source_time_s"]]
    if not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0) or len(clock) != len(archive["qpos"]) + 1:
        raise ValueError("Use the witnessed starting state and each subsequent original-clock control endpoint.")
    samples = np.empty((len(clock), len(ids), 3))
    samples[0] = origin
    for i, q in enumerate(archive["qpos"], 1):
        native.qpos[:] = q
        samples[i] = positions()

    def summarize(indices, baseline=0):
        displacement = np.linalg.norm(samples[indices] - samples[baseline], axis=2)
        rows = []
        for col, name in enumerate(ids):
            values = displacement[:, col]
            maximum = int(np.argmax(values))
            peak = indices[maximum]
            above = np.flatnonzero(values > threshold)
            first = int(indices[above[0]]) if len(above) else None
            rows.append(dict(object_id=name, body_name=model.body(body_ids[col]).name,
                             maximum_m=float(values[maximum]), peak_source_s=float(clock[peak]),
                             first_above_threshold_source_s=float(clock[first]) if first is not None else None,
                             previous_observed_source_s=float(clock[first-1]) if first is not None and first>0 else None))
        return rows

    spans = {}
    for name, bounds in request.get("source_intervals_s", {}).items():
        lo, hi = bounds
        if not clock[0]-1e-9 <= lo < hi <= clock[-1]+1e-9:
            raise ValueError(f"Source interval {name} lies outside the archived action.")
        indices = np.flatnonzero((clock >= lo-1e-9) & (clock <= hi+1e-9))
        spans[name] = dict(source_interval_s=[lo, hi], sample_count=len(indices),
                           objects=summarize(indices) if len(indices) else [])
        if request.get("measure_from_window_entry", False):
            # Use a witnessed state on or before the phase boundary. Do not interpolate contact.
            entry = max(0, int(np.searchsorted(clock, lo + 1e-9, side="right"))-1)
            spans[name]["since_window_entry"] = dict(baseline_source_s=float(clock[entry]),
                objects=summarize(indices, entry) if len(indices) else [])
    return dict(reference_body=request.get("reference_body", "world"), threshold_m=threshold,
                source_clock_s=[float(clock[0]),float(clock[-1])],
                whole_action=dict(sample_count=len(clock), objects=summarize(np.arange(len(clock)))),
                source_intervals=spans)


def rolling_response(model, archive, protocol, request):
    """Measure whether current slip and spin could reverse a supported body."""
    import mujoco as mj
    from agent_retarget.retarget.execution import audit_replay

    bindings = protocol["object_bindings"]+protocol.get("passive_scene_bindings",[])
    binding = next(row for row in bindings if row["object_id"]==request["object_id"])
    body = int(binding["body_id"])
    mass = float(model.body_mass[body])
    if mass<=0 or np.any(model.body_inertia[body]<=0):
        raise ValueError("Use a moving rigid body with a positive mass and principal inertia")
    directions = unit(request["direction_world"])
    supports={model.geom(name).id for name in request["support_geometries"]}
    if not supports:
        raise ValueError("Identify the actual material support geometry")
    lo,hi=request["interval_s"]
    times=np.asarray(request["sample_times_s"],dtype=float)
    sk=archive["source_clock_knots_s"]; ek=archive["execution_clock_knots_s"]
    if not sk[0]<=lo<hi<=sk[-1]+1e-9 or not len(times) or not np.all((lo<=times)&(times<=hi)):
        raise ValueError("Sample signed velocities within a bounded original-clock interval")
    records=[None]*len(times); distances=np.full(len(times),np.inf); impulse={}
    episodes={}
    body_objects={int(row["body_id"]):row["object_id"] for row in bindings}
    partner_entities={}
    for geom,origin in enumerate(model.geom_bodyid):
        ancestor=int(origin)
        while ancestor and ancestor not in body_objects:
            ancestor=int(model.body_parentid[ancestor])
        if ancestor:
            partner_entities[geom]=body_objects[ancestor]
    jp=np.empty((3,model.nv));jr=np.empty_like(jp)

    def observe(data):
        t=float(np.interp(data.time,ek,sk))
        if t<lo or t>hi:return
        active=[]
        for i,c in enumerate(data.contact):
            a,b=int(c.geom1),int(c.geom2)
            if c.efc_address<0 or body not in (model.geom_bodyid[a], model.geom_bodyid[b]):continue
            sign=1 if model.geom_bodyid[b]==body else -1
            other=a if sign==1 else b
            local=np.zeros(6);mj.mj_contactForce(model,data,i,local)
            if local[0]<=1e-8:continue
            rot=c.frame.reshape(3,3).T
            force=sign*(rot@local[:3]);r=c.pos-data.xipos[body]
            torque=np.cross(r,force)+sign*(rot@local[3:])
            name=model.geom(other).name
            own=b if sign==1 else a
            key=(own,other)
            events=episodes.setdefault(key,[])
            if not events or data.time-events[-1]["last_execution_s"]>1.5*model.opt.timestep:
                events.append(dict(object_geom=model.geom(own).name,partner_geom=name,
                    partner_object_id=partner_entities.get(other),first_source_s=t,last_source_s=t,
                    last_execution_s=float(data.time),linear_world_Ns=np.zeros(3),
                    angular_about_com_world_Nms=np.zeros(3)))
            event=events[-1]
            event["last_execution_s"]=float(data.time)
            event["last_source_s"]=t
            event["linear_world_Ns"]+=force*model.opt.timestep
            event["angular_about_com_world_Nms"]+=torque*model.opt.timestep
            item=impulse.setdefault(name,[np.zeros(3),np.zeros(3),t,t])
            item[0]+=force*model.opt.timestep;item[1]+=torque*model.opt.timestep;item[3]=t
            active.append((other,c.pos.copy(),rot[:,0]*sign,float(local[0])))
        dt=np.abs(times-t); ix=np.flatnonzero(dt<distances)
        if not len(ix):return
        mj.mj_jacBodyCom(model,data,jp,jr,body)
        vel=jp@data.qvel;omega=jr@data.qvel
        rec=dict(source_time_s=t,center_world_m=data.xipos[body].tolist(),velocity_world_m_s=vel.tolist(),
                 omega_world_rad_s=omega.tolist(),signed_translation_m_s=float(vel@directions),
                 contacts=sorted({model.geom(row[0]).name for row in active}),free_rolling_estimate=None)
        known=[row for row in active if row[0] in supports]
        if len(known)==1 and len(active)==1 and model.body_weldid[model.geom_bodyid[known[0][0]]]==0:
            _,site,n,_=known[0];r=site-data.xipos[body]
            tangent=np.linalg.svd(n.reshape(1,3),full_matrices=True)[2][1:].T
            skew=np.array([[0.,-r[2],r[1]],[r[2],0.,-r[0]],[-r[1],r[0],0.]])
            axes=data.ximat[body].reshape(3,3)
            invI=axes@np.diag(1./model.body_inertia[body])@axes.T
            effective=np.eye(3)/mass-skew@invI@skew
            slip=vel+np.cross(omega,r)
            j=-tangent@np.linalg.solve(tangent.T@effective@tangent,tangent.T@slip)
            rec["free_rolling_estimate"]=dict(signed_surface_slip_m_s=float(slip@directions),
                    signed_after_tangent_impulse_m_s=float((vel+j/mass)@directions),
                    tangent_impulse_to_zero_slip_Ns=j.tolist(),support_normal_world=n.tolist())
        for k in ix:
            records[k]=rec
            distances[k]=dt[k]
    verified=audit_replay(model,archive["initial_integration_state"],archive,bindings,
                          collect_contact_observations=False,observer=observe)
    if not verified["verified"] or any(item is None for item in records):
        raise ValueError("The current archived replay and requested sample windows must be reproducible")
    contact_episodes=[]
    for event in sorted((event for values in episodes.values() for event in values),
                        key=lambda row:row["first_source_s"]):
        contact_episodes.append({key: value.tolist() if isinstance(value,np.ndarray) else value
                                 for key,value in event.items() if key!="last_execution_s"})
    return dict(samples=records,contact_episodes=contact_episodes,impulses_by_partner={k:dict(linear_world_Ns=v[0].tolist(),
        angular_about_com_world_Nms=v[1].tolist(),first_source_s=v[2],last_source_s=v[3]) for k,v in impulse.items()},
        scope="Impulse to cancel current slip at one stationary support, assuming fixed local normal and no other forces. This does not predict later contact, friction budget or the actual source cause.")


def compare_passive_start(model, initial, bindings, object_ids, support_names, duration_s):
    """Test whether observed stationary neighbors inherit motion from settling."""
    import mujoco as mj
    from scipy.spatial.transform import Rotation
    from agent_retarget.retarget.execution import restore_integration_state

    if not 0.05 <= duration_s <= 5.0 or not object_ids or not support_names:
        raise ValueError('Select passive neighbors, named support surfaces and a 0.05–5 s observation window')
    index = {row['object_id']: row for row in bindings}
    selected = [index[key] for key in dict.fromkeys(object_ids)]
    bodies = [int(row['body_id']) for row in selected]
    joints = [int(model.body_jntadr[body]) for body in bodies]
    if any(row['reference_scope'] != 'estimated_initial_environment_pose' or joint < 0
           or model.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE for row,joint in zip(selected,joints)):
        raise ValueError('Only bound untracked passive free bodies belong in this isolation test')
    qpos = model.jnt_qposadr[joints]
    dofs = model.jnt_dofadr[joints]
    supports = {model.geom(name).id for name in support_names}
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] not in bodies and geom not in supports:
            model.geom_contype[geom] = model.geom_conaffinity[geom] = 0
    sample_stride = max(1, round(.01 / model.opt.timestep))
    steps = round(duration_s / model.opt.timestep)
    trials = {}
    for label in ('archived_velocity', 'counterfactual_rest'):
        data = restore_integration_state(model, initial)
        if label == 'counterfactual_rest':
            for adr in dofs:
                data.qvel[adr:adr+6] = 0.
        start_pose = np.stack([data.qpos[adr:adr+7].copy() for adr in qpos])
        start_speed = [data.qvel[adr:adr+6].copy() for adr in dofs]
        samples = []
        for step in range(0, steps, sample_stride):
            mj.mj_step(model, data, nstep=min(sample_stride, steps-step))
            samples.append(np.stack([data.qpos[adr:adr+7].copy() for adr in qpos]))
        samples = np.asarray(samples)
        rows = []
        for i,row in enumerate(selected):
            trans = samples[:,i,:3] - start_pose[i,:3]
            rot = Rotation.from_quat(samples[:,i,3:], scalar_first=True) * Rotation.from_quat(
                start_pose[i,3:], scalar_first=True).inv()
            rows.append(dict(object_id=row['object_id'], initial_velocity=start_speed[i].tolist(),
                maximum_translation_m=float(np.linalg.norm(trans,axis=-1).max()),
                final_translation_m=trans[-1].tolist(),
                maximum_rotation_deg=float(np.max(np.rad2deg(rot.magnitude())))))
        trials[label] = rows
    return dict(trials=trials, duration_s=steps*model.opt.timestep,
                scope='Isolation test only. Retain placement and check the untouched full model and original source before issuing a new initialization.')


def compare_registered_hand_pose(model, archive, request, hashes, reference=None):
    """Compare a source-only 3D shape estimate to executed native anatomy in the same camera."""
    import mujoco as mj
    from scipy.linalg import rq
    from agent_retarget.retarget.execution import restore_integration_state
    from agent_retarget.retarget.hand_model import inventory
    from agent_retarget.retarget.source_hand_observations import (
        compare_finger_folding, matching_registered_hand_observations, spatial_hand_shape)

    projection_file = Path(request["registered_projections"])
    receipt = Path(request["execution_receipt"])
    if request.get("registered_hand_observations"):
        # The host mounts this verified evidence as an individual workbench handle.
        witness_path = Path(request["registered_hand_observations"])
        binding = read(witness_path)["binding"]
        camera = read(projection_file)["binding"]
        if (binding["original_manifest_sha256"] != read(request["task_card"])["source"]["manifest_sha256"]
                or camera["model_sha256"] != hashes["model.mjb"] or camera["replay_sha256"] != hashes["execution.npz"]
                or any(binding.get(key) != value for key, value in camera.items())):
            raise ValueError("Select the registered hand evidence for this card, camera, model and replay")
    else:
        witness_path = matching_registered_hand_observations(
            receipt.parent, Path(request["source_manifest"]), projection_file,
            model_sha=hashes["model.mjb"], execution_sha=hashes["execution.npz"])
    if witness_path is None:
        raise ValueError("Register hand observations for the current RGB, native model and replay")
    source = read(witness_path)
    cameras = read(projection_file)
    side = request["side"]
    hand = inventory(model, side)
    native = request["native_sites"]
    anatomical_order = ("base", "mcp", "ip", "tip")
    digit_order = ("mcp", "pip", "dip", "tip")
    sites = [model.site(native[digit][part]).id for digit in ("thumb", "index", "middle", "ring", "pinky")
             for part in (anatomical_order if digit == "thumb" else digit_order)]
    wrist = model.body(request["wrist_body"]).id

    def belongs_to_hand(body):
        while body and body != hand["palm_body"]:
            body = int(model.body_parentid[body])
        return body == hand["palm_body"]

    if len(set(sites)) != 20 or not all(belongs_to_hand(model.site_bodyid[s]) for s in sites):
        raise ValueError("Bind 20 distinct anatomical sites to the selected native hand")
    # A model can have several rigid wrist links before its palm.
    ancestry = {int(hand["palm_body"])}
    body = int(hand["palm_body"])
    while body:
        body = int(model.body_parentid[body])
        ancestry.add(body)
    if wrist == 0 or (wrist not in ancestry and not belongs_to_hand(wrist)):
        raise ValueError("Bind the selected hand's anatomical wrist body")
    data = restore_integration_state(model, archive["initial_integration_state"])
    initial = data.qpos.copy()
    if reference is not None:
        targets = reference["qpos"]
        target_clock = reference["time_s"]
        actual_clock = archive["reference_source_time_s"]
        if (targets.shape != (len(actual_clock)+1, model.nq) or target_clock.shape != (len(targets),)
                or not np.allclose(target_clock[1:], actual_clock, atol=1.e-8, rtol=0)):
            raise ValueError("Bind the FK reference whose control endpoints match this full replay clock")
        fk = mj.MjData(model)

    def projected_sites(state, projection):
        points = np.vstack([state.xpos[wrist], state.site_xpos[sites]])
        uvz = np.c_[points, np.ones(len(points))] @ projection.T
        return points, [(pixel[:2]/pixel[2]).tolist() if pixel[2] > 0 else None for pixel in uvz]

    rows = []
    for index in request["frames"]:
        c = cameras["frames"][str(index)]
        frame = source["frames"][str(index)]
        if (frame["rectified_rgb_sha256"] != c["rectified_rgb_sha256"]
                or frame["actual_control_index"] != c["actual_control_index"]
                or abs(frame["source_time_s"] - c["original_source_time_s"]) > 1.e-8):
            raise ValueError(f"Source landmarks and rendered frame differ at F{index}")
        observation = frame["sides"][side]
        estimate = observation.get("spatial_hand_estimate", {})
        row = dict(frame=index, source_time_s=frame["source_time_s"], source_rgb_sha256=c["rectified_rgb_sha256"],
                   estimated_source=estimate.get("status", observation["status"]), actual_control_index=c["actual_control_index"])
        rows.append(row)
        source_pixels = observation.get("rectified_uv")
        if source_pixels is None and estimate.get("status") != "registered_estimate" and not request.get("overlay_landmarks"):
            row["comparison"] = "unavailable"
            continue
        i = c["actual_control_index"]
        if (i < -1 or i >= len(archive["qpos"]) or
                (i >= 0 and abs(archive["reference_source_time_s"][i] - c["archived_state_time_s"]) > 1.e-8)):
            raise ValueError("The native physical sample and source camera clock differ")
        data.qpos[:] = initial if i == -1 else archive["qpos"][i]
        mj.mj_fwdPosition(model, data)
        projection = np.asarray(c["source_pixels_from_world"])
        native_points, native_pixels = projected_sites(data, projection)
        if request.get("overlay_landmarks"):
            row["native_landmarks"] = dict(zip(source["joint_order"], native_pixels, strict=True))
            row["comparison_sha256"] = c["image_sha256"]
        if source_pixels is not None:
            row["finger_folding_ratio"] = compare_finger_folding(
                source_pixels, native_pixels, estimate.get("shape"), spatial_hand_shape(native_points))
        if estimate.get("status") != "registered_estimate":
            row["comparison"] = "unavailable"
            continue
        intrinsics, rotation = rq(np.asarray(c["source_pixels_from_world"])[:, :3])
        signs = np.sign(np.diag(intrinsics))
        rotation = signs[:, None] * rotation
        if np.linalg.det(rotation) < .999:
            raise ValueError("Expected a right-handed calibrated rectified camera")
        measured = spatial_hand_shape(native_points @ rotation.T)
        if measured is None:
            raise ValueError("Selected native wrist and sites do not define a five-finger hand")
        target = estimate["shape"]
        axis_cosines = np.diag(np.array(measured["radial_forward_cross_columns"]).T
                               @ np.array(target["radial_forward_cross_columns"]))
        if reference is not None:
            fk.qpos[:] = targets[i+1]
            mj.mj_fwdPosition(model, fk)
            fk_points, fk_pixels = projected_sites(fk, projection)
            intended = spatial_hand_shape(fk_points @ rotation.T)
            if intended is None:
                raise ValueError("The FK reference does not resolve the bound native palm")
            fk_axes = np.asarray(intended["radial_forward_cross_columns"])
            def difference(axes):
                cosines = np.diag(fk_axes.T @ np.asarray(axes))
                return np.degrees(np.arccos(np.clip(cosines, -1., 1.))).tolist()
            row["reference_fk"] = dict(
                reference_source_time_s=float(target_clock[i+1]),
                source_to_fk_radial_forward_cross_deg=difference(target["radial_forward_cross_columns"]),
                fk_to_actual_radial_forward_cross_deg=difference(measured["radial_forward_cross_columns"]))
            if source_pixels is not None:
                fk_folding = compare_finger_folding(source_pixels, fk_pixels, target, intended)
                row["reference_fk"]["finger_folding_ratio"] = {
                    name: dict(projected=values["actual_projected"], spatial=values["actual_spatial"])
                    for name, values in fk_folding.items()}
        errors = {}
        for digit, three_joints in measured["finger_reach_in_palm"].items():
            difference = np.asarray(three_joints) - np.asarray(target["finger_reach_in_palm"][digit])
            errors[digit] = np.linalg.norm(difference, axis=1).tolist()
        row.update(comparison="estimated_to_actual", median_source_reprojection_px=estimate["median_reprojection_px"],
                   radial_forward_cross_error_deg=np.degrees(np.arccos(np.clip(axis_cosines, -1, 1))).tolist(),
                   joint_reach_error_in_digit_lengths=errors)
    return dict(source_observations_sha256=digest(witness_path), camera_projections_sha256=digest(projection_file),
                hand_family=hand["family"], side=side, frames=rows,
                scope="Finger folding is the base-to-tip chord divided by anatomical chain length, with 1 meaning straight in the stated image or space. Source fingers and signed palm normal are estimates. Inspect original surfaces and occlusion. Use actual contact and wrench measurements for support.")


from agent_retarget.rua.palm_relative_motion import grip_path_in_object


def grip_path_draft(model, model_path, request):
    """Read the same palm-path method on sealed executed draft states, with no replay."""
    receipt = Path(request["execution_receipt"])
    if digest(receipt) != request["execution_receipt_sha256"]:
        raise ValueError("Draft receipt changed or belongs to another candidate; use the current diagnostic route.")
    execution = read(receipt)
    protocol = Path(request["protocol"])
    archive = Path(request["archive"])
    inputs = execution["input_sha256"]
    for name, path in (("model.mjb", model_path), ("protocol.json", protocol), ("execution.npz", archive)):
        if inputs.get(name) != digest(path):
            raise ValueError(f"Draft evidence does not bind {name}.")
    config = read(protocol)
    if execution["independently_replayed"] or config["reference_sha256"] != request["reference_version"]:
        raise ValueError("Choose the signed diagnostic and control version from the same draft.")
    matches = [row for row in config["object_bindings"] + config.get("passive_scene_bindings", [])
               if row["object_id"] == request["object_id"]]
    if len(matches) != 1:
        raise ValueError("Choose an object in the draft's compiled bindings.")
    sides = request.get("sides")
    if sides is None:
        from agent_retarget.retarget.hand_model import inventory
        sides = []
        for side in ("left", "right"):
            try:
                inventory(model, side)
            except ValueError:
                continue
            sides.append(side)
    if not sides or any(side not in ("left", "right") for side in sides):
        raise ValueError("Choose one or both relevant modeled hands.")
    lo, hi = map(float, request["window_s"])
    with np.load(archive, allow_pickle=False) as raw:
        clock = raw["reference_source_time_s"]
        selected = np.flatnonzero((lo-1e-9 <= clock) & (clock <= hi+1e-9))
        if len(selected) < 2:
            raise ValueError("Choose a draft window containing at least two actual samples.")
        qpos = raw["qpos"][selected]
        times = clock[selected]
    anchor_indices = np.linspace(0, len(times)-1, min(9, len(times)), dtype=int)
    anchors = [{"source_time_s": float(times[index]),
                "evidence_ref": "actual draft execution at original source time"}
               for index in anchor_indices]
    results = {side: grip_path_in_object(model, qpos, times, matches[0],
                                       dict(request, side=side, anchors=anchors), draft_scope=True)
               for side in dict.fromkeys(sides)}
    return dict(model_sha256=inputs["model.mjb"], execution_sha256=inputs["execution.npz"],
                execution_receipt_sha256=request["execution_receipt_sha256"],
                reference_version=request["reference_version"], state_authority="executed_draft_control",
                result=results, simulated_steps=0)


def draft_windows(request):
    """Read optional diagnostic windows from one receipt-bound control draft."""
    from agent_retarget.retarget.draft_response import observe_windows

    receipt = Path(request["execution_receipt"])
    if digest(receipt) != request["execution_receipt_sha256"]:
        raise ValueError("The draft execution receipt changed.")
    execution = read(receipt)
    archive = Path(request["response"])
    protocol = Path(request["protocol"])
    inputs = execution["input_sha256"]
    for name, path in (("DRAFT_RESPONSE.npz", archive), ("protocol.json", protocol)):
        if inputs.get(name) != digest(path):
            raise ValueError(f"The selected draft does not bind {name}.")
    version = read(protocol)["reference_sha256"]
    if version != request["reference_version"] or execution["independently_replayed"]:
        raise ValueError("Choose the saved response for the requested control draft.")
    if not request["queries"]:
        raise ValueError("Provide the object and source interval for each observation.")
    card = read("/inputs/task_card.json")
    times = card["source"]["times_s"]
    intervals = {stage["id"]: (times[stage["start"]], times[stage["end"]])
                 for stage in card["card"]["phases"]}
    relevant = set(execution["draft_phase_motion"])
    if any(query["phase_id"] not in relevant for query in request["queries"]):
        raise ValueError("Choose a source phase covered in the saved draft.")
    windows = observe_windows(archive, intervals, request["queries"])
    return dict(response_sha256=inputs["DRAFT_RESPONSE.npz"],
                reference_version=version, simulated_steps=0, observations=windows)


def run(request):
    if request["operation"] == "draft_windows":
        return draft_windows(request)
    if request["operation"] == "display_replay":
        return compare_display_replays(request["original"], request["revised"])
    import mujoco as mj

    model_path = Path(request["model"])
    model = mj.MjModel.from_binary_path(str(model_path))
    operation = request["operation"]
    if operation == "grip_path_draft":
        result = grip_path_draft(model, model_path, request)
        if "queries" in request:
            # Both readers verify their own payload and the same control/receipt.
            report = draft_windows(request)
            if report["reference_version"] != result["reference_version"] or len(report["observations"]) != 1:
                raise ValueError("Choose one receiver measured on this same draft.")
            result.update(observations=report["observations"],response_sha256=report["response_sha256"])
            result["load_scope"] = "Measured contact groups. No per-receiver force or support conclusion."
            if "preserve_through_s" in request:
                result["requested_prefix_through_s"] = request["preserve_through_s"]
        return result
    if operation in ("registered_material_gap", "grip_path_actual", "load", "pose", "source_direction", "control_window", "rolling_response", "shaft_grasp", "wrist_turn", "pair_penetration", "material_relative_twist", "object_excursions", "registered_hand_pose"):
        archive_path = Path(request["archive"])
        protocol_path = Path(request["protocol"])
        config = read(protocol_path)
        execution = read(request["execution_receipt"])
        inputs = execution["input_sha256"]
        for name, path in (("model.mjb", model_path), ("execution.npz", archive_path), ("protocol.json", protocol_path)):
            if inputs.get(name) != digest(path):
                raise ValueError(f"Stale archived replay input: {name}")
        if not execution["independently_replayed"] or not execution["full_source_coverage"]:
            raise ValueError("Use a complete independently replayed actual archive")
        with np.load(archive_path, allow_pickle=False) as archive:
            if operation == "registered_material_gap":
                from agent_retarget.retarget.source_material_observations import registered_material_relations
                result = registered_material_relations(model, archive, config, request, inputs)
            elif operation == "grip_path_actual":
                from agent_retarget.retarget.execution import restore_integration_state
                bound = [r for r in config["object_bindings"] + config.get("passive_scene_bindings", [])
                         if r["object_id"] == request["object_id"]]
                if len(bound) != 1:
                    raise ValueError("Choose one object from this independent execution protocol")
                start = restore_integration_state(model, archive["initial_integration_state"])
                result = grip_path_in_object(model, np.vstack([start.qpos, archive["qpos"]]),
                    np.r_[archive["source_clock_knots_s"][0], archive["reference_source_time_s"]], bound[0], request)
                result["state_authority"] = "independently_replayed_states"
            elif operation == "registered_hand_pose":
                if request.get("reference"):
                    reference_path = Path(request["reference"])
                    if digest(reference_path) != config.get("reference_sha256"):
                        raise ValueError("The supplied FK reference differs from this replay's compiled protocol")
                    with np.load(reference_path, allow_pickle=False) as reference:
                        result = compare_registered_hand_pose(model, archive, request, inputs, reference)
                    result["reference_sha256"] = config["reference_sha256"]
                else:
                    result = compare_registered_hand_pose(model, archive, request, inputs)
            elif operation == "material_relative_twist":
                result = material_relative_twist(model, archive, request)
            elif operation == "object_excursions":
                result = object_excursions(model, archive, config, request)
            elif operation == "load":
                result = transition_load(model, archive, config, request["checks"])
            elif operation == "pair_penetration":
                result = pair_penetration(model, archive, config, request)
            elif operation == "control_window":
                result = preview_control_window(model, archive, request)
            elif operation == "rolling_response":
                result = rolling_response(model, archive, config, request)
            elif operation == "shaft_grasp":
                result = shaft_grasp(model, archive, config, request)
            elif operation == "wrist_turn":
                bindings = config["object_bindings"] + config.get("passive_scene_bindings", [])
                bound = [item for item in bindings if item["object_id"] == request["object_id"]]
                if len(bound) != 1:
                    raise ValueError("Choose one current native object and its signed material axis")
                result = wrist_turn_attribution(model, archive, bound[0], request)
            elif operation == "source_direction":
                projections = read(request["registered_projections"])
                if (projections["binding"]["model_sha256"] != inputs["model.mjb"]
                        or projections["binding"]["replay_sha256"] != inputs["execution.npz"]):
                    raise ValueError("Use the projection inventory from this exact model and independent replay")
                objects = config["object_bindings"] + config.get("passive_scene_bindings",[])
                binding = next(x for x in objects if x["object_id"] == request["object_id"])
                result = dict(samples=directed_source_landmarks(model,archive,binding,projections,
                    request["body_points_m"],request["source_marks"]))
                if request.get("report_timing"):
                    result["projected_timing"] = motion_between_source_marks(result["samples"])
                if "pace" in request:
                    from agent_retarget.retarget.source_material_timing import summarize_material_pace
                    timing = result.get("projected_timing") or motion_between_source_marks(result["samples"])
                    reference = request["pace"].get("reference_material")
                    reference_intervals = None
                    if reference is not None:
                        if ("object_id" in reference) == ("static_geometry" in reference):
                            raise ValueError("Name exactly one registered object or fixed geometry for the reference.")
                        if "static_geometry" in reference:
                            geom = model.geom(reference["static_geometry"]).id
                            body = int(model.geom_bodyid[geom])
                            if model.body_weldid[body] != 0 or model.body_mocapid[body] >= 0:
                                raise ValueError("The selected reference geometry does not belong to a fixed support. Use its tracked object binding.")
                            ref_binding = {"body_id": body}
                        else:
                            matches = [obj for obj in objects if obj["object_id"] == reference["object_id"]]
                            if len(matches) != 1:
                                raise ValueError("Bind the visible reference landmark to its named native instance.")
                            ref_binding = matches[0]
                        ref_samples = directed_source_landmarks(model, archive, ref_binding, projections,
                                                               reference["body_points_m"], reference["source_marks"])
                        reference_intervals = motion_between_source_marks(ref_samples)["intervals"]
                    result["pace"] = summarize_material_pace(timing["intervals"], request["pace"], reference_intervals)
            else:
                binding = next(x for x in config["object_bindings"] if x["object_id"] == request["object_id"])
                result = dict(samples=pose_comparison(model, request["anchors"], archive, binding,
                    request["body_axis"], request["support_normal"]))
        return dict(model_sha256=digest(model_path), execution_sha256=digest(archive_path), result=result)
    reference_path = Path(request["reference"])
    prepared = read(request["reference_protocol"])
    if prepared["physical_model_sha256"] != digest(model_path) or prepared["reference_sha256"] != digest(reference_path):
        raise ValueError("Reference and compiled scene do not match this preparation receipt")
    if operation == "passive_start":
        initial_path = Path(request["initialization"])
        if prepared["initialization_sha256"] != digest(initial_path):
            raise ValueError("Use the exact initialization bound to this preparation")
        with np.load(initial_path, allow_pickle=False) as archive:
            result = compare_passive_start(model, archive["episode_initial_state"], read(request["bindings"]),
                request["object_ids"], request["support_geometries"], float(request["duration_s"]))
        return dict(model_sha256=digest(model_path), initialization_sha256=digest(initial_path),
                    bindings_sha256=digest(request["bindings"]), result=result)
    with np.load(reference_path, allow_pickle=False) as reference:
        if operation == "grip_path_fk":
            local_bindings = Path(request["reference_protocol"]).parent / "BINDINGS.json"
            bindings_path = Path(request.get("bindings", local_bindings))
            if local_bindings.is_file() and digest(local_bindings) != digest(bindings_path):
                raise ValueError("Use the bindings of this prepared FK model")
            bound = [r for r in read(bindings_path) if r["object_id"] == request["object_id"]]
            if len(bound) != 1 or request["object_id"] not in reference["object_ids"].astype(str):
                raise ValueError("Select an object in this prepared reference and its adjacent BINDINGS.json")
            result = grip_path_in_object(model, reference["qpos"], reference["time_s"], bound[0], request)
            result.update(state_authority="prepared_reference_FK", bindings_sha256=digest(bindings_path))
        elif operation == "clearance":
            result = clearance(model, reference["qpos"], reference["time_s"], request["pairs"],
                               request["interval_s"], request["maximum_distance_m"])
        elif operation == "patch":
            candidate_path = Path(request["candidate"])
            changed = read(request["candidate_protocol"])
            if changed["physical_model_sha256"] != digest(model_path) or changed["reference_sha256"] != digest(candidate_path):
                raise ValueError("Candidate differs from its declared same-model reference")
            with np.load(candidate_path, allow_pickle=False) as candidate:
                result = patch_boundary(model, reference, candidate, request["allowed_joints"], request["edit_window_s"])
        else:
            raise ValueError("Choose load, pose, clearance, patch, or passive_start")
    return dict(model_sha256=digest(model_path), reference_sha256=digest(request["reference"]), result=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request")
    parser.add_argument("output")
    args = parser.parse_args()
    dump(args.output, dict(run(read(args.request)), script_sha256=digest(__file__)))
