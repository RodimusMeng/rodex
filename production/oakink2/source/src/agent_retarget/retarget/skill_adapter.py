"""Bind object-relative interaction programs to the current physical hand.

Programs propose frame constraints; this adapter performs robot-only numerical
IK and returns a search direction. It never installs solved qpos in execution.
Joint names/ranges and sites come from the bound model, not a remembered grasp.
"""
import numpy as np

from .robot_binding import hands


def context(model, data, bindings, active_hands, *, surface_geometry=False):
    import mujoco
    from scipy.spatial.transform import Rotation
    from .interaction_trajectory import joint_catalog
    robot = hands(model)
    if not active_hands or not set(active_hands) <= set(robot):
        raise ValueError('Skills need explicit model-bound active hands')
    # Separate MjData avoids changing live integration/solver-cache state.
    pose = mujoco.MjData(model)
    pose.qpos[:] = data.qpos
    mujoco.mj_kinematics(model, pose)
    mujoco.mj_comPos(model, pose)
    objects = {str(b['object_id']): int(b['body_id']) for b in bindings}
    catalog = joint_catalog(model)
    result = {}
    for side in active_hands:
        palm = robot[side]['palm_body']
        def belongs(body):
            while body and body != palm:
                body = int(model.body_parentid[body])
            return body == palm
        sites = [s for s in range(model.nsite) if belongs(int(model.site_bodyid[s]))]
        frames = []
        for site in sites:
            relative = {}
            for oid, body in objects.items():
                rotation = pose.xmat[body].reshape(3, 3)
                relative[oid] = dict(position_m=(rotation.T @ (pose.site_xpos[site]-pose.xpos[body])).tolist(),
                    quaternion_wxyz=Rotation.from_matrix(rotation.T @ pose.site_xmat[site].reshape(3, 3)).as_quat()[[3, 0, 1, 2]].tolist())
            frames.append(dict(name=model.site(site).name, kind='site',
                palm=site == robot[side]['site'], object_relative=relative))
        result[side] = dict(frames=frames, joint_limits=catalog[side],
            finger_joint_count=len(robot[side]['finger_joints']))
    from agent_retarget.contact_observation import contact_groups, object_contact_wrenches
    groups = contact_groups(model)
    contacts = {oid: object_contact_wrenches(model, data, body, geom_groups=groups)['contacts'] for oid, body in objects.items()}
    result = dict(hands=result, objects=list(objects), contacts=contacts,
        observation='Current physical control endpoint, not GT or speculative state',
        solver='Robot-only Mink/DAQP, unchanged joint and collision limits')
    if surface_geometry:
        from .reference_geometry import snapshot
        result['native_geometry'] = snapshot(model, data.qpos.copy(), active_hands, bindings)
    return result


def direction(model, data, bindings, active_hands, request, horizon, hold_s):
    from .pose_constraints import solve
    if not isinstance(request, dict) or set(request) != {'hand', 'targets', 'transition_s'}:
        raise ValueError('A skill must return hand, object-relative targets and transition_s')
    side = request['hand']
    if side not in active_hands:
        raise ValueError('Skill addresses a hand outside its declared authority')
    transition = request['transition_s']
    if isinstance(transition, bool) or not isinstance(transition, (int, float)) or not np.isfinite(transition) or transition <= 0:
        raise ValueError('Skill transition must be finite and positive')
    q, report = solve(model, data.qpos.copy(), side, bindings, request['targets'])
    # Numerical errors are actionable tool failures, never silent stock fallback.
    if not report['numerical_solver_completed']:
        raise ValueError('Skill IK did not complete: '+str(report['numerical_error']))
    robot = hands(model)[side]
    joints = robot['wrist_joints'] + robot['finger_joints']
    actuated = {int(j): a for a, j in enumerate(model.actuator_trnid[:, 0])}
    delta = np.zeros(model.nu)
    for joint in joints:
        delta[actuated[joint]] = q[model.jnt_qposadr[joint]] - data.qpos[model.jnt_qposadr[joint]]
    phase = np.minimum((np.arange(horizon)+1)*hold_s/transition, 1.)
    ramp = phase**3 * (10.-15.*phase+6.*phase**2)
    return ramp[:, None]*delta, report
