"""Transport an owned, executed servo bank to a revised scalar robot path.

Retain measured velocity at zero deformation. Transform the measured external
hand wrench through the revised Jacobian; never command a passive object.
This computes a proposal, not a claim of force closure or execution success.
"""
import numpy as np


def transport(model, old_qpos, old_qvel, new_qpos, clock, commands,
              joint_ids, contact_rows, object_id, hand, unchanged_through_s):
    import mujoco as mj
    js = np.asarray(joint_ids, int)
    if len(set(js)) != len(js) or np.any(model.jnt_type[js] < 2):
        raise ValueError('Unique scalar robot joints required')
    qa, va = model.jnt_qposadr[js], model.jnt_dofadr[js]
    acts = []
    for j in js:
        aa = np.flatnonzero(model.actuator_trnid[:, 0] == j)
        if len(aa) != 1:
            raise ValueError('Exactly one actuator per selected robot joint')
        acts.append(int(aa[0]))
    acts = np.asarray(acts)
    untouched = np.ones(model.nq, bool); untouched[qa] = False
    if not np.array_equal(old_qpos[:, untouched], new_qpos[:, untouched]):
        raise ValueError('Passive and unselected qpos must remain identical')
    dv = np.zeros_like(old_qvel)
    dv[:, va] = np.gradient(new_qpos[:, qa] - old_qpos[:, qa], clock, axis=0)
    prefix = clock <= unchanged_through_s + 1e-9
    dv[prefix] = 0.
    new_v = old_qvel + dv
    old_a = np.gradient(old_qvel, clock, axis=0)
    new_a = old_a + np.gradient(dv, clock, axis=0)
    out = commands.copy()
    od, nd = mj.MjData(model), mj.MjData(model)
    ma = np.zeros((model.nv, model.nv)); mb = ma.copy()
    bias, gain = model.actuator_biasprm[acts, :3], model.actuator_gainprm[acts, 0]
    for i, t in enumerate(clock[1:]):
        if t <= unchanged_through_s + 1e-9:
            continue
        k = i + 1
        od.qpos[:], od.qvel[:] = old_qpos[k], old_qvel[k]
        nd.qpos[:], nd.qvel[:] = new_qpos[k], new_v[k]
        mj.mj_forward(model, od); mj.mj_forward(model, nd)
        mj.mj_fullM(model, ma, od.qM); mj.mj_fullM(model, mb, nd.qM)
        ta = od.qfrc_bias - od.qfrc_passive + ma @ old_a[k]
        tb = nd.qfrc_bias - nd.qfrc_passive + mb @ new_a[k]
        ea, eb = np.zeros(model.nv), np.zeros(model.nv)
        cr = contact_rows[i][object_id]; com = np.asarray(cr['COM_world_m'])
        for co in cr['contacts']:
            name = co['other_geom']
            if not name.startswith('collision_hand_' + hand + '_'):
                continue
            link = int(model.geom_bodyid[model.geom(name).id])
            point, wrench = np.asarray(co['position_world_m']), np.asarray(co['wrench_world_com'])
            force = -wrench[:3]
            couple = -(wrench[3:] - np.cross(point - com, wrench[:3]))
            for data, result in [(od, ea), (nd, eb)]:
                jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
                mj.mj_jac(model, data, jp, jr, point, link)
                result += jp.T @ force + jr.T @ couple
        out[i, acts] += (tb[va] - ta[va] - (eb[va] - ea[va])
                        - bias[:, 1] * (new_qpos[k, qa] - old_qpos[k, qa])
                        - bias[:, 2] * dv[k, va]) / gain
    raw = out.copy(); limited = model.actuator_ctrllimited.astype(bool)
    out[:, limited] = np.clip(out[:, limited], model.actuator_ctrlrange[limited, 0], model.actuator_ctrlrange[limited, 1])
    if not np.array_equal(out[prefix[1:]], commands[prefix[1:]]):
        raise ValueError('Executed success prefix changed')
    return new_v, out, raw
