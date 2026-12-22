"""Bind floating wrists and dexterous fingers from actual model ancestry.

Supports the canonical bimanual robot and official single-hand SPIDER assets.
No joint axes, ranges, inertia, controls, or object state are rewritten.
"""
import numpy as np


def hands(model):
    import mujoco
    if np.any(model.actuator_trntype!=mujoco.mjtTrn.mjTRN_JOINT):
        raise ValueError('Joint-actuated floating hand model required')
    actuated={int(j):int(a) for a,j in enumerate(model.actuator_trnid[:,0])}
    if len(actuated)!=model.nu:raise ValueError('Expected one actuator per robot joint')
    result={}
    for side in ('left','right'):
        site=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,side+'_palm')
        if site<0:continue
        palm=int(model.site_bodyid[site]);body=palm;wrist=[]
        while body and len(wrist)<6:
            own=[j for j in range(model.njnt) if model.jnt_bodyid[j]==body and j in actuated]
            wrist[:0]=own;body=int(model.body_parentid[body])
        if len(wrist)!=6 or sum(model.jnt_type[j]==mujoco.mjtJoint.mjJNT_SLIDE for j in wrist)!=3:
            raise ValueError('Expected a native six-coordinate floating wrist for '+side)
        def below_palm(j):
            body=int(model.jnt_bodyid[j])
            while body and body!=palm:body=int(model.body_parentid[body])
            return body==palm
        fingers=[j for j in actuated if j not in wrist and below_palm(j)]
        if not fingers or any(model.jnt_type[j]!=mujoco.mjtJoint.mjJNT_HINGE for j in fingers):
            raise ValueError('Missing scalar dexterous finger joints for '+side)
        result[side]=dict(site=site,palm_body=palm,wrist_joints=wrist,finger_joints=fingers,
                          finger_actuators=[actuated[j] for j in fingers])
    if not result:raise ValueError('No supported floating hand palm sites')
    return result


def physical_hand_geometries(model, eligible):
    """Identify collision geometry by the mounted wrist tree, not vendor names."""
    import mujoco

    declared = any(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, side + '_palm') >= 0
                   for side in ('left', 'right'))
    if not declared:
        # Compatibility for archived models with collision names, but no functional sites.
        return {geom for geom in eligible
                if (model.geom(geom).name or '').startswith('collision_hand_')}

    children = {}
    for side, hand in hands(model).items():
        root = int(model.jnt_bodyid[hand['wrist_joints'][0]])
        children[root] = side
    for body in range(1, model.nbody):
        parent = int(model.body_parentid[body])
        if parent in children:
            children.setdefault(body, children[parent])
    return {geom for geom in eligible if int(model.geom_bodyid[geom]) in children}
