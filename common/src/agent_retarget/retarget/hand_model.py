"""Compiled five-finger inventory and material-point operations.

Vendor names are interpreted here, never numeric collision-suffix anatomy.
Shared callers use actor/link roles; all coordinates/indices come from this model.
"""
import hashlib,json
import numpy as np
ACTORS=('thumb','index','middle','ring','pinky')

def joint_record(model, joint):
    import mujoco as mj

    kind = mj.mjtJoint(int(model.jnt_type[joint]))
    scalar = kind in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE)
    actuators = []
    for a in range(model.nu):
        if (model.actuator_trntype[a] not in (mj.mjtTrn.mjTRN_JOINT, mj.mjtTrn.mjTRN_JOINTINPARENT)
                or int(model.actuator_trnid[a, 0]) != joint):
            continue
        actuators.append(dict(id=a, name=model.actuator(a).name, gear=model.actuator_gear[a].tolist(),
            gain=model.actuator_gainprm[a].tolist(), bias=model.actuator_biasprm[a].tolist(),
            ctrlrange=model.actuator_ctrlrange[a].tolist(), control_limited=bool(model.actuator_ctrllimited[a]),
            transmission_type=int(model.actuator_trntype[a]), gain_type=int(model.actuator_gaintype[a]),
            bias_type=int(model.actuator_biastype[a]), dynamics_type=int(model.actuator_dyntype[a]),
            forcerange=model.actuator_forcerange[a].tolist(), force_limited=bool(model.actuator_forcelimited[a])))
    bounds = model.jnt_range[joint].tolist()
    return dict(name=model.joint(joint).name, id=joint, qpos_adr=int(model.jnt_qposadr[joint]),
        dof_adr=int(model.jnt_dofadr[joint]), body=model.body(int(model.jnt_bodyid[joint])).name,
        axis_local=model.jnt_axis[joint].tolist(), kind=kind.name, scalar=scalar,
        position_unit='m' if kind == mj.mjtJoint.mjJNT_SLIDE else 'rad' if scalar else None,
        limited=bool(model.jnt_limited[joint]), position_range=bounds if scalar and model.jnt_limited[joint] else None,
        range_rad=bounds, joint_actuator_force_limited=bool(model.jnt_actfrclimited[joint]),
        joint_actuator_force_range=model.jnt_actfrcrange[joint].tolist(), actuators=actuators)


def inventory(model,side):
    import mujoco as mj
    from .kinematic import contact_capable_geometries
    if side not in ('left','right'):raise ValueError('Explicit hand side required')
    prefix='l' if side=='left' else 'r'
    wuji=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,prefix+'_wrist')>=0
    family='wuji_hand2_1' if wuji else 'sharpa'
    palm=prefix+'_wrist' if wuji else side+'_palm'
    site=mj.mj_name2id(model,mj.mjtObj.mjOBJ_SITE,side+'_palm')
    palm_body=mj.mj_name2id(model,mj.mjtObj.mjOBJ_BODY,palm)
    if palm_body<0 and site>=0:palm_body=int(model.site_bodyid[site])
    if palm_body<0:raise ValueError('Unknown hand layout: register a named model profile')
    actors={};allj=[]
    enabled=contact_capable_geometries(model)
    for actor in ACTORS:
        if wuji:
            stem=prefix+'_'+(actor+'_finger' if actor in ('index','middle','ring')else actor)
            body_map={stem+'_proximal':'proximal',stem+'_proximal_abd':'proximal_carrier',stem+'_middle':'intermediate',stem+'_distal':'distal'}
            jnames=([stem+'_cmc_flex',stem+'_cmc_abd',stem+'_mcp',stem+'_ip'] if actor=='thumb' else [stem+'_mcp_flex',stem+'_mcp_abd',stem+'_pip',stem+'_dip'])
            flex=jnames[0]
        else:
            body_map={side+'_'+actor+'_'+s:k for s,k in [('MC','metacarpal'),('PP','proximal'),('MP','intermediate'),('DP','distal')]}
            jnames=[model.joint(j).name for j in range(model.njnt)if(model.joint(j).name or '').startswith(side+'_'+actor+'_')]
            flex=side+'_'+actor+'_MCP_FE' if actor!='thumb'else None
        joints=[]
        for name in jnames:
            j=mj.mj_name2id(model,mj.mjtObj.mjOBJ_JOINT,name)
            if j<0:raise ValueError('Profile joint absent: '+name)
            joints.append(joint_record(model, j))
            allj.append(j)
        surfaces=[]
        for g in range(model.ngeom):
            body=model.body(int(model.geom_bodyid[g])).name or ''
            if body not in body_map or g not in enabled:continue
            surfaces.append(dict(geometry_id=g,geometry_name=model.geom(g).name,native_body=body,link=body_map[body],geometry_type=int(model.geom_type[g]),mesh_id=int(model.geom_dataid[g])if model.geom_type[g]==mj.mjtGeom.mjGEOM_MESH else None,size=model.geom_size[g].tolist(),friction=model.geom_friction[g].tolist()))
        if not surfaces:raise ValueError('No physical surfaces for '+actor+'; do not use visual mesh as contact')
        actors[actor]=dict(joints=joints,surfaces=surfaces,positive_flexion_probe=flex)
    wrist=[];body=palm_body
    while body:
        wrist[:0]=[j for j in range(model.njnt)if int(model.jnt_bodyid[j])==body and j not in allj]
        body=int(model.body_parentid[body])
    palm_surfaces=[g for g in sorted(enabled) if int(model.geom_bodyid[g])==palm_body]
    return dict(family=family,side=side,palm_body=palm_body,palm_site=site,palm_reference='native palm site'if site>=0 else 'vendor wrist body frame; no floating scene mount inferred',wrist_joints=wrist,wrist_coordinates=[joint_record(model,j) for j in wrist],wrist_mode='six_scalar_scene_mount'if len(wrist)==6 else'fixed_or_external_mount',actors=actors,palm_surfaces=palm_surfaces,anatomy_authority='Explicit vendor body/joint map verified against compiled model; no suffix order inference')

def verify_object_contact_paths(model, bindings, active_hands):
    """Confirm compiled hand geoms have permission to touch bound objects."""
    from .kinematic import collision_enabled_pairs

    object_roots = {model.body(row['body_name']).id for row in bindings
                    if row.get('reference_scope') != 'estimated_initial_environment_pose'}
    objects = []
    for geom, origin in enumerate(model.geom_bodyid):
        body = int(origin)
        while body and body not in object_roots:
            body = int(model.body_parentid[body])
        if body:
            objects.append(geom)
    if not objects:
        raise ValueError('Native contact preflight needs compiled task-object geometry bindings')
    report = {}
    for side in active_hands:
        try:
            hand = inventory(model, side)
        except ValueError as exc:
            raise ValueError(f'{side} native contact preflight: {exc}. Rebuild from the physical hand template.') from exc
        surfaces = list(hand['palm_surfaces'])
        for actor in hand['actors'].values():
            surfaces.extend(row['geometry_id'] for row in actor['surfaces'])
        pairs = collision_enabled_pairs(model,surfaces,objects)
        if not pairs:
            raise ValueError(f'{side} hand and all bound task objects have incompatible collision masks. '
                             'Rebuild the contact model before reviewing a grasp.')
        report[side] = dict(hand_family=hand['family'],physical_hand_geometries=len(surfaces),
                            permitted_hand_object_pairs=len(pairs))
    return report

def select_surface(model,side,actor,*,link=None,geometry_id=None,native_body=None):
    info=inventory(model,side)
    if actor=='palm':rows=[dict(geometry_id=g,geometry_name=model.geom(g).name,native_body=model.body(int(model.geom_bodyid[g])).name,link='palm')for g in info['palm_surfaces']]
    elif actor in ACTORS:rows=info['actors'][actor]['surfaces']
    else:raise ValueError('Unknown actor; use current inventory')
    rows=[r for r in rows if(link is None or r['link']==link)and(geometry_id is None or r['geometry_id']==int(geometry_id))and(native_body is None or r['native_body']==native_body)]
    if len(rows)!=1:raise ValueError('Surface selector must resolve exactly once; matching candidates: '+str(rows))
    return rows[0]

def material_jacobian(model,qpos,side,actor,link,geometry_id,point_geometry_m):
    import mujoco as mj
    row=select_surface(model,side,actor,link=link,geometry_id=geometry_id);g=row['geometry_id'];point=np.asarray(point_geometry_m,float)
    if point.shape!=(3,)or not np.isfinite(point).all():raise ValueError('Finite geometry-local material point required')
    d=mj.MjData(model);d.qpos[:]=qpos;mj.mj_forward(model,d);world=d.geom_xpos[g]+d.geom_xmat[g].reshape(3,3)@point;J=np.zeros((3,model.nv));A=J.copy();mj.mj_jac(model,d,J,A,world,int(model.geom_bodyid[g]))
    return dict(surface=row,point_world_m=world.tolist(),linear_jacobian_world=J.tolist(),angular_jacobian_world=A.tolist(),joint_columns=[dict(name=model.joint(j).name,dof_adr=int(model.jnt_dofadr[j]),linear=J[:,int(model.jnt_dofadr[j])].tolist())for j in range(model.njnt)if model.jnt_type[j]in(mj.mjtJoint.mjJNT_HINGE,mj.mjtJoint.mjJNT_SLIDE)],scope='Actual kinematic material differential, not realized contact force')
