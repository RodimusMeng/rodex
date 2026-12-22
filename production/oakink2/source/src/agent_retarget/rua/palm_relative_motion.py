"""Palm motion in a compiled object frame, from existing measured qpos only."""
import numpy as np

def unit(vector):
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all() or not np.any(vector):
        raise ValueError("Use a finite nonzero three-dimensional direction")
    return vector / np.linalg.norm(vector)


def grip_path_in_object(model, qposes, clock, binding, request, *, draft_scope=False):
    """Measure a native palm in one selected rigid object's frame."""
    import mujoco as mj
    from scipy.spatial.transform import Rotation
    from agent_retarget.retarget.hand_model import inventory

    from agent_retarget.retarget.source_material_observations import rigid_geometry_belongs_to_body

    body = model.body(binding["body_name"]).id
    geometry = request.get("material_geometry") if draft_scope else request["material_geometry"]
    if int(binding["body_id"]) != body or (geometry is not None and
            not rigid_geometry_belongs_to_body(model, body, model.geom(geometry).id)):
        raise ValueError("Select the material geometry and body from the same compiled object binding")
    axis_value = request.get("material_axis_body") if draft_scope else request["material_axis_body"]
    axis = unit(axis_value) if axis_value is not None else None
    profile = inventory(model, request["side"])
    palm_site = profile["palm_site"]
    palm_body = profile["palm_body"]
    anchors = request["anchors"]
    times = np.asarray([item["source_time_s"] for item in anchors], dtype=float)
    clock = np.asarray(clock, dtype=float)
    qposes = np.asarray(qposes)
    if (clock.ndim != 1 or len(clock) < 2 or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0)
            or qposes.shape != (len(clock), model.nq)):
        raise ValueError("Bind ordered native source timestamps to states of the same compiled model")
    if (len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or times[0] < clock[0]-1.e-8 or times[-1] > clock[-1]+1.e-8
            or any(not isinstance(row.get("evidence_ref"),str) or not row["evidence_ref"].strip() for row in anchors)):
        raise ValueError("Select two or more ordered RGB event anchors from this trajectory and identify the source evidence")
    data = mj.MjData(model)
    rows = []
    previous = None
    initial = None

    def difference(now, before):
        movement = now[0] - before[0]
        change = now[1] @ before[1].T
        overall = dict(displacement_m=float(np.linalg.norm(movement)),
                       total_rotation_deg=float(np.degrees(Rotation.from_matrix(change).magnitude())))
        if axis is None:
            return overall
        quat = Rotation.from_matrix(change).as_quat()
        norm = np.hypot(quat[3], quat[:3] @ axis)
        twist = ((np.degrees(2*np.arctan2(quat[:3] @ axis,quat[3])) + 180.) % 360. - 180.
                 if norm > 1.e-8 else None)
        along = float(movement @ axis)
        return dict(overall, signed_axial_translation_m=along,
                    transverse_translation_m=float(np.linalg.norm(movement-along*axis)),
                    signed_twist_about_material_axis_deg=twist,
                    material_axis_swing_deg=float(np.degrees(np.arccos(np.clip(axis @ change @ axis,-1.,1.)))))

    last_sample = -1
    for anchor, t in zip(anchors, times):
        sample = int(np.argmin(abs(clock-t)))
        if sample == last_sample:
            raise ValueError("Two anchors resolve to the same native sample; select their distinct source frames")
        last_sample = sample
        data.qpos[:] = qposes[sample]
        mj.mj_kinematics(model, data)
        palm_xyz = data.site_xpos[palm_site] if palm_site >= 0 else data.xpos[palm_body]
        palm_rot = (data.site_xmat[palm_site] if palm_site >= 0 else data.xmat[palm_body]).reshape(3,3)
        object_rot = data.xmat[body].reshape(3,3)
        current = (object_rot.T @ (palm_xyz-data.xpos[body]), object_rot.T @ palm_rot)
        if initial is None:
            initial = current
        rows.append(dict(source_time_s=float(t), sampled_source_time_s=float(clock[sample]),
                         evidence_ref=anchor["evidence_ref"], palm_center_in_object_m=current[0].tolist(),
                         palm_rotation_in_object=current[1].tolist(), change_from_first=difference(current,initial),
                         change_from_previous=difference(current,previous) if previous is not None else None))
        previous = current
    return dict(object_id=binding["object_id"], native_body=binding["body_name"],
                material_geometry=geometry, material_axis_body=axis.tolist() if axis is not None else None,
                hand_family=profile["family"], side=request["side"], samples=rows,
                interpretation="Compare changes against the source stage's sustained grasp, purposeful in-hand turn or regrasp. Use shaft_grasp on independent execution to identify the material that truly carried load.")
