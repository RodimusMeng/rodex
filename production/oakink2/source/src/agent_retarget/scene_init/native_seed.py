"""Fit missing scalar joint starts to the released metric component poses."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def seed_missing_joints(model, data, record, native_targets, declared):
    """Use native FK, hold root and explicit seeds fixed, and retain physical limits."""
    import mujoco

    if record.get('mechanism', {}).get('kind') != 'native_passive' or model.neq:
        return {}
    body_ids = [model.body(name).id for name in record['body_mapping'].values()]
    if len(body_ids) < 2:
        return {}
    target = np.stack([native_targets[uid] for uid in record['body_mapping']])
    position_tol = float(record.get('registration_position_tolerance_m', .01))
    rotation_tol = float(record.get('registration_rotation_tolerance_rad', .1))
    if min(position_tol, rotation_tol) <= 0:
        raise ValueError('Native mechanism registration requires positive tolerances')

    def residual():
        position = (data.xpos[body_ids] - target[:, :3, 3]) / position_tol
        relative = target[:, :3, :3].transpose(0, 2, 1) @ data.xmat[body_ids].reshape(-1, 3, 3)
        rotation = Rotation.from_matrix(relative).as_rotvec() / rotation_tol
        return np.concatenate((position, rotation), axis=1)

    def fits(errors):
        return (np.linalg.norm(errors[:, :3], axis=1).max() <= 1
                and np.linalg.norm(errors[:, 3:], axis=1).max() <= 1)

    mujoco.mj_kinematics(model, data)
    if fits(residual()):
        return {}
    joints = []
    for joint in range(model.njnt):
        name = model.joint(joint).name
        if not name or name in declared:
            continue
        if model.jnt_type[joint] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        lo, hi = model.jnt_range[joint] if model.jnt_limited[joint] else (-np.inf, np.inf)
        if lo < hi:
            joints.append((name, int(model.jnt_qposadr[joint]), float(lo), float(hi)))
    if not joints:
        return {}

    names, addresses, lo, hi = zip(*joints)
    addresses = np.asarray(addresses)
    original = data.qpos[addresses].copy()
    initial = np.clip(original, lo, hi)

    def evaluate(values):
        data.qpos[addresses] = values
        mujoco.mj_kinematics(model, data)
        return residual().ravel()

    fitted = least_squares(evaluate, initial, bounds=(lo, hi), diff_step=1e-5,
                           max_nfev=80, ftol=1e-9, xtol=1e-9, gtol=1e-9)
    errors = evaluate(fitted.x).reshape(-1, 6)
    if fits(errors):
        return dict(zip(names, map(float, fitted.x)))
    data.qpos[addresses] = original
    return {}
