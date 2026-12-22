"""Hand actuator channels and protection of passive motion and initialization."""


def _robot_channels(model):
    """Scalar joint actuators are the only writable kinematic channels."""
    import mujoco
    import numpy as np
    if np.any(model.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT):
        raise ValueError('Robot reference conditioning requires joint actuators')
    joints=np.asarray(model.actuator_trnid[:,0],dtype=int)
    if len(set(map(int,joints)))!=len(joints) or np.any(model.jnt_type[joints] < int(mujoco.mjtJoint.mjJNT_SLIDE)):
        raise ValueError('Robot reference conditioning requires unique scalar robot joints')
    return joints,np.asarray(model.jnt_qposadr[joints],dtype=int),np.asarray(model.jnt_dofadr[joints],dtype=int)


def robot_reference_array(model, values, *, velocity=False, actuator_order=False):
    """Read a full configuration or a compact robot reference in actuator order."""
    import numpy as np

    _, qpos, qvel = _robot_channels(model)
    addresses, width = (qvel, model.nv) if velocity else (qpos, model.nq)
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError('Robot reference must be a frame-by-coordinate array')
    if actuator_order and values.shape[1] == model.nu:
        return values
    if not actuator_order:
        if values.shape[1] == width:
            return values[:, addresses]
        if values.shape[1] == model.nu:
            return values
    raise ValueError('Robot reference does not match compiled coordinates or compact actuator order')


def _hand_channels_only(model, original, conditioned):
    import numpy as np
    if set(original)!=set(conditioned):raise ValueError('Conditioning changed reference fields')
    _,qadr,vadr=_robot_channels(model)
    qother=np.setdiff1d(np.arange(model.nq),qadr)
    vother=np.setdiff1d(np.arange(model.nv),vadr)
    for name in original:
        a,b=original[name],conditioned[name]
        if a.shape!=b.shape:raise ValueError('Conditioning changed reference shape')
        if name not in ('qpos','qvel') and not np.array_equal(a,b,equal_nan=a.dtype.kind in 'fc'):
            raise ValueError('Conditioning changed immutable reference field: '+name)
    if (not np.array_equal(original['qpos'][:,qother],conditioned['qpos'][:,qother])
            or not np.array_equal(original['qvel'][:,vother],conditioned['qvel'][:,vother])):
        raise ValueError('Robot conditioning changed passive object motion')
    if not np.isfinite(conditioned['qpos']).all() or not np.isfinite(conditioned['qvel']).all():
        raise ValueError('Robot conditioning produced nonfinite reference')
    return qadr,vadr


def _preserved(model, original, conditioned):
    import numpy as np
    qadr,vadr=_hand_channels_only(model, original, conditioned)
    if (not np.array_equal(original['qpos'][:2],conditioned['qpos'][:2])
            or not np.array_equal(original['qvel'][:2],conditioned['qvel'][:2])):
        raise ValueError('Robot conditioning changed initialization samples')
    return qadr,vadr
