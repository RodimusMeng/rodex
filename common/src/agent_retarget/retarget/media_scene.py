"""Display-only styling for archived physical states; no model is serialized."""

OAKINK_HEADLIGHT = dict(ambient=[.1, .1, .1], diffuse=[.4, .4, .4], specular=[.5, .5, .5])
OAKINK_ORIENTATION = (-45., -35.264389682754654)
OAKINK_CHECKER = 'left_groundplane'
OAKINK_VIEWPORT = (640, 480)
OAKINK_ORBIT_DISTANCE_M = .6 * 3**.5


def configure_oakink_scene_display(spec, object_centers):
    """Set the OakInk display defaults before compiling a new native scene."""
    import mujoco
    import numpy as np

    view = spec.visual.global_
    view.azimuth, view.elevation = OAKINK_ORIENTATION
    width, height = OAKINK_VIEWPORT
    view.offwidth, view.offheight = max(view.offwidth, width), max(view.offheight, height)
    _headlight(spec.visual)
    if not any(t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX for t in spec.textures):
        spec.add_texture(type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                         builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[1.] * 3, rgb2=[1.] * 3, width=512, height=3072)
    if OAKINK_CHECKER not in {m.name for m in spec.materials}:
        if OAKINK_CHECKER not in {t.name for t in spec.textures}:
            spec.add_texture(name=OAKINK_CHECKER, type=mujoco.mjtTexture.mjTEXTURE_2D,
                             builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mark=mujoco.mjtMark.mjMARK_EDGE,
                             rgb1=[.2, .3, .4], rgb2=[.1, .2, .3], markrgb=[.8] * 3, width=300, height=300)
        material = spec.add_material(name=OAKINK_CHECKER, texuniform=True, texrepeat=[5., 5.], reflectance=.2)
        textures = list(material.textures)
        textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = OAKINK_CHECKER
        material.textures = textures
    floor = spec.geom('floor')
    if floor.type == mujoco.mjtGeom.mjGEOM_PLANE and (floor.contype or floor.conaffinity):
        floor.material = OAKINK_CHECKER
        floor.rgba = [.5, .5, .5, 1.]
    center = np.median(np.asarray(object_centers, dtype=float).reshape(-1, 3), axis=0)
    return dict(profile='oakink_demo', headlight=OAKINK_HEADLIGHT, viewport=list(OAKINK_VIEWPORT),
                camera_azimuth_elevation_deg=list(OAKINK_ORIENTATION), checker=OAKINK_CHECKER,
                initial_lookat_world_m=center.tolist(), initial_camera_distance_m=OAKINK_ORBIT_DISTANCE_M,
                camera_framing='Fixed orbit on the active hand and object envelope, with 15% margin')


def _headlight(visual):
    visual.headlight.active = 1
    for name, values in OAKINK_HEADLIGHT.items():
        getattr(visual.headlight, name)[:] = values


def _display_floor(model, points):
    """Keep the checker below the action for scenes with a finite work surface."""
    import mujoco
    import numpy as np

    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
    material = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, OAKINK_CHECKER)
    if floor < 0 or material < 0 or model.geom_type[floor] != mujoco.mjtGeom.mjGEOM_PLANE:
        return None
    physical = bool(model.geom_contype[floor] or model.geom_conaffinity[floor])
    position = model.geom_pos[floor].copy()
    active_minimum = float(points[:, 2].min())
    fixture_minimum = fixture_name = None
    if not physical:
        if not np.allclose(model.geom_quat[floor][1:], 0., atol=1e-8):
            return None
        low = active_minimum
        for geom in range(model.ngeom):
            if (model.geom_bodyid[geom] != 0 or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH
                    or not model.geom(geom).name.startswith('support_observed_')
                    or not (model.geom_contype[geom] or model.geom_conaffinity[geom])):
                continue
            mesh_id = model.geom_dataid[geom]
            first = model.mesh_vertadr[mesh_id]
            vertices = model.mesh_vert[first:first + model.mesh_vertnum[mesh_id]]
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
            low = min(low, float((vertices @ rotation[6:] + model.geom_pos[geom, 2]).min()))
        # The support mesh ends at the seat. Visible structural members can extend
        # below it, including primitives and geoms on welded child bodies.
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        for geom, body in enumerate(model.geom_bodyid):
            if (model.body_weldid[body] != 0 or model.geom_group[geom] > 2
                    or model.geom_rgba[geom, 3] <= 0
                    or model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            z_axis = data.geom_xmat[geom].reshape(3, 3)[2]
            center, half_extents = model.geom_aabb[geom].reshape(2, 3)
            bottom = float(data.geom_xpos[geom, 2] + z_axis @ center - abs(z_axis) @ half_extents)
            if fixture_minimum is None or bottom < fixture_minimum:
                fixture_minimum, fixture_name = bottom, model.geom(geom).name
        display_z = min(position[2], low - .015)
        if fixture_minimum is not None:
            display_z = min(display_z, fixture_minimum - .0005)
        model.geom_pos[floor, 2] = display_z
        if model.geom_pos[floor, 2] != position[2]:
            # A compile-time same-frame shortcut would keep rendering at the
            # body origin even after changing this private display geom.
            model.geom_sameframe[floor] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
    model.geom_matid[floor] = material
    model.geom_rgba[floor] = [.5, .5, .5, 1.]
    return dict(geometry_id=floor, material=OAKINK_CHECKER, physical_ground=physical,
                model_position_m=position.tolist(), display_position_m=model.geom_pos[floor].tolist(),
                audited_geometry_minimum_z_m=active_minimum,
                lowest_visible_fixed_geometry=fixture_name, fixed_geometry_minimum_z_m=fixture_minimum,
                current_geometry_clearance_m=None if physical else active_minimum - float(model.geom_pos[floor, 2]))


def hide_inactive_hands(model, active_hands):
    """Hide only the nonparticipating hands in this private display model."""
    from .robot_binding import hands

    available = hands(model)
    active = set(active_hands)
    if not active or not active <= available.keys():
        raise ValueError('Choose participating hands from the compiled model')
    inactive = {info['palm_body'] for side, info in available.items() if side not in active}
    hidden = []
    for geom, origin in enumerate(model.geom_bodyid):
        body = int(origin)
        while body and body not in inactive:
            body = int(model.body_parentid[body])
        if body:
            model.geom_rgba[geom, 3] = 0
            hidden.append(geom)
    return hidden


def archived_display_envelope(model, archive, bindings, active_hands):
    """Bound visible active hands and tracked objects over every archived state.

    Kinematics only; parked hands remain in rendering but do not size the view.
    Compiled mesh bounding boxes conservatively include the complete shapes.
    """
    import mujoco
    import numpy as np
    from .robot_binding import hands
    robot=hands(model)
    if not active_hands or not set(active_hands)<=set(robot):
        raise ValueError('Camera fit requires explicit model-bound active hands')
    roots={robot[side]['palm_body'] for side in active_hands}
    roots.update(int(binding['body_id']) for binding in bindings)
    bodies=set()
    for body in range(model.nbody):
        current=body
        while current and current not in roots:current=int(model.body_parentid[current])
        if current in roots:bodies.add(body)
    geoms=np.asarray([g for g in range(model.ngeom)
        if int(model.geom_bodyid[g]) in bodies and model.geom_rgba[g,3]>0
        and model.geom_group[g]<=2],dtype=int)
    if not len(geoms):raise ValueError('No visible active geometry for camera fit')
    qpos=np.asarray(archive['qpos'])
    if qpos.ndim!=2 or qpos.shape[1]!=model.nq or not np.isfinite(qpos).all():
        raise ValueError('Complete finite archived positions required for camera fit')
    data=mujoco.MjData(model)
    from .execution import restore_integration_state
    initial=restore_integration_state(model,archive['initial_integration_state']).qpos.copy()
    local=[]
    for g in geoms:
        if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
            mesh=int(model.geom_dataid[g]);start=int(model.mesh_vertadr[mesh])
            vertices=model.mesh_vert[start:start+int(model.mesh_vertnum[mesh])]
            low,high=vertices.min(0),vertices.max(0)
        else:
            # Conservative fallback for primitives, independent of their axes.
            low=np.full(3,-model.geom_rbound[g]);high=-low
        local.append([[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])])
    local=np.asarray(local);world=[]
    for q in (initial,*qpos):
        data.qpos[:]=q;mujoco.mj_kinematics(model,data)
        world.append((np.einsum('gij,gkj->gki',data.geom_xmat[geoms].reshape(-1,3,3),local)
            +data.geom_xpos[geoms,None,:]).reshape(-1,3))
    corners=np.concatenate(world);lo=corners.min(0);hi=corners.max(0)
    return corners,dict(active_hands=list(active_hands),
        parked_hands_excluded_from_fit=sorted(set(robot)-set(active_hands)),
        visible_geom_ids=geoms.tolist(),archived_states=len(qpos),initial_state_included=True,
        minimum_world_m=lo.tolist(),maximum_world_m=hi.tolist(),
        geometry_hidden_by_fit=False,physics_steps=0)


def _working_surface_vertices(model):
    """Include visible finite work surfaces in the normal replay framing."""
    import mujoco
    import numpy as np

    data=mujoco.MjData(model)
    mujoco.mj_kinematics(model,data)
    parts=[]
    for g in range(model.ngeom):
        if (model.geom_bodyid[g]!=0 or model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH
                or not model.geom(g).name.startswith('support_observed_')
                or not (model.geom_contype[g] or model.geom_conaffinity[g])):
            continue
        mesh=model.geom_dataid[g]
        start=model.mesh_vertadr[mesh]
        vertices=model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
        parts.append(vertices@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g])
    return np.concatenate(parts) if parts else np.empty((0,3))


def replay_display_envelope(model, archive, reference_qpos, bindings, active_hands):
    """Fit actual motion, retaining the task workspace if an object escapes far away."""
    import numpy as np

    actual, actual_info = archived_display_envelope(model, archive, bindings, active_hands)
    reference, reference_info = archived_display_envelope(
        model, dict(archive, qpos=reference_qpos), bindings, active_hands)
    actual_span = np.ptp(actual, axis=0)
    reference_span = np.ptp(reference, axis=0)
    # A runaway body must visibly leave the image, not zoom the entire replay
    # out of view. Successful movement within the working area stays framed.
    excessive = actual_span > np.maximum(2., 4. * reference_span)
    supports=_working_surface_vertices(model)
    if not excessive.any():
        return np.concatenate((actual,supports)), dict(actual_info, authority='actual full replay with finite working supports')
    return np.concatenate((reference,supports)), dict(reference_info, authority='reference workspace after excessive replay excursion',
        actual_replay_minimum_world_m=actual_info['minimum_world_m'],
        actual_replay_maximum_world_m=actual_info['maximum_world_m'],
        excessive_extent_axes=np.flatnonzero(excessive).tolist(),
        offscreen_actual_geometry_possible=True, rendered_positions_are_actual_replay=True)


def source_camera_angles(source_camera_transform, default_azimuth):
    """Map a model-frame CV forward direction to MuJoCo's free camera."""
    import numpy as np

    transform = np.asarray(source_camera_transform, dtype=float)
    if transform.shape != (4,4) or not np.isfinite(transform).all():
        raise ValueError('Source camera must be a rigid CV camera transform in the native model frame')
    rotation = transform[:3,:3]
    if (not np.allclose(transform[3],[0,0,0,1])
            or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5)
            or not np.isclose(np.linalg.det(rotation),1,atol=1e-5)):
        raise ValueError('Source camera must be a rigid CV camera transform in the native model frame')
    forward = rotation[:,2]
    horizontal = float(np.linalg.norm(forward[:2]))
    azimuth = float(np.degrees(np.arctan2(forward[1],forward[0]))) if horizontal>1e-6 else default_azimuth
    return azimuth,float(np.degrees(np.arctan2(forward[2],horizontal)))


def representative_demo_camera(poses, times):
    """Select one observed viewing direction for the whole presentation."""
    import numpy as np

    poses = np.asarray(poses, dtype=float)
    times = np.asarray(times, dtype=float)
    if poses.shape != (len(times), 4, 4) or not len(times):
        raise ValueError("Demo camera trajectory must match the source clock")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Demo camera needs increasing finite source times")
    # Uniform time samples avoid overweighting bursts in variable-rate video.
    grid = np.linspace(times[0], times[-1], min(101, len(times)))
    hi = np.clip(np.searchsorted(times, grid), 0, len(times)-1)
    lo = np.maximum(0, hi-1)
    samples = np.where(grid-times[lo] < times[hi]-grid, lo, hi)
    directions = poses[samples, :3, 2]
    for idx in np.unique(samples):
        source_camera_angles(poses[idx], OAKINK_ORIENTATION[0])
    angles = np.arccos(np.clip(directions @ directions.T, -1, 1))
    # A tilted or overhead camera can roll while keeping its optical axis.
    # Compare complete rotations so the selected source view retains handedness
    # and image orientation even across head turns or an angle wraparound.
    rotations = poses[samples, :3, :3]
    traces = np.einsum("aij,bij->ab", rotations, rotations)
    rotation_angles = np.arccos(np.clip((traces-1)/2, -1, 1))
    costs = rotation_angles.mean(axis=1)
    tied = np.flatnonzero(np.isclose(costs, costs.min(), rtol=0, atol=1e-7))
    selected = tied[np.argmin(np.abs(grid[tied] - (times[0]+times[-1])/2))]
    index = int(samples[selected])
    return poses[index], dict(policy="fixed_representative_source_direction",
                              source_frame_index=index, source_time_s=float(times[index]),
                              mean_direction_difference_deg=float(np.degrees(angles[selected].mean())),
                              mean_rotation_difference_deg=float(np.degrees(costs[selected])))


def demo_camera_angles(pose, default_azimuth):
    """Gravity-up presentation, with source image-right resolving overhead yaw."""
    import numpy as np

    azimuth, elevation = source_camera_angles(pose, default_azimuth)
    if abs(elevation) >= 75:
        right = np.asarray(pose)[:2, 0]
        azimuth = float(np.degrees(np.arctan2(right[0], -right[1])))
    return azimuth, elevation


def readable_display(model, object_centers, *, envelope=None, envelope_policy=None,
                     source_camera_transform=None, display_floor_envelope=None, presentation_angles=None):
    """Match the delivered OakInk style on a private display model."""
    import mujoco
    import numpy as np
    points=np.asarray(object_centers,float).reshape(-1,3)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError('Finite full-reference object envelope required for display')
    camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:]=np.median(points,axis=0)
    camera.distance=OAKINK_ORBIT_DISTANCE_M
    camera.azimuth,camera.elevation=OAKINK_ORIENTATION
    if source_camera_transform is not None:
        camera.azimuth,camera.elevation=source_camera_angles(source_camera_transform,camera.azimuth)
    if presentation_angles is not None:
        angles = np.asarray(presentation_angles, dtype=float)
        if angles.shape != (2,) or not np.isfinite(angles).all():
            raise ValueError('Use two finite presentation camera angles in degrees')
        camera.azimuth, camera.elevation = angles
    if envelope is not None:
        points=np.asarray(envelope,float).reshape(-1,3)
        if not len(points) or not np.isfinite(points).all():
            raise ValueError('Finite full-execution active envelope required')
        camera.lookat[:]=(points.min(0)+points.max(0))/2
        az,el=np.deg2rad([camera.azimuth,camera.elevation])
        outward=-np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)])
        right=np.array([np.sin(az),-np.cos(az),0.])
        up=np.cross(outward,right)
        relative=points-camera.lookat
        depth=relative@outward
        tangent=np.tan(np.deg2rad(float(model.vis.global_.fovy))/2)
        # 640x480 viewport; 15% framing margin, no camera tracking or cropping.
        camera.distance=float(np.max(depth+1.15*np.maximum(
            np.abs(relative@up)/tangent,np.abs(relative@right)/(tangent*640/480))))
    _headlight(model.vis)
    model.light_active[:] = False
    floors=[]
    for index in range(model.ngeom):
        if (model.geom_type[index]==mujoco.mjtGeom.mjGEOM_PLANE
                and (model.geom_contype[index] or model.geom_conaffinity[index])):
            floors.append(dict(geom_id=index,name=model.geom(index).name,
                unchanged_position_m=model.geom_pos[index].tolist(),
                original_rgba=model.geom_rgba[index].tolist(),original_material=int(model.geom_matid[index])))
            model.geom_rgba[index]=[.5,.5,.5,1.]
    floor_points = points
    if display_floor_envelope is not None:
        floor_points = np.asarray(display_floor_envelope, dtype=float).reshape(-1, 3)
        if not len(floor_points) or not np.isfinite(floor_points).all():
            raise ValueError('Finite active geometry envelope required for the visual checker')
    checker = _display_floor(model, floor_points)
    fit_source = (envelope_policy or {}).get('authority', 'full active geometry envelope')
    return camera,dict(version='oakink_demo_v1',
        camera=dict(lookat=camera.lookat.tolist(),distance=camera.distance,
                    azimuth=camera.azimuth,elevation=camera.elevation),
        camera_policy=(f'Fixed full-video camera from {fit_source}, compiled visual geometry and a 15% margin' if envelope is not None else 'Exact old provided-reference camera: full-reference median, fixed world offset [.6,-.6,.6]; no execution-dependent motion'),
        camera_envelope=envelope_policy, source_camera_angle_used=source_camera_transform is not None,
        headlight=OAKINK_HEADLIGHT, oakink_checker=checker,
        background_rgb=None,physical_floor_display=floors,
        floor_style='Old toothbrush RGBA [.5,.5,.5,1]; original checker/material/texture/height retained',
        physics_model_serialized=False,physical_geometry_or_contacts_changed=False,
        source='Frozen OakInk2 10_place_tooth_brush_in_place_for_brushing/seed_0/attempt_01 actual video/model and original reference_media camera',
        display_spec_model_sha256='eb03a10b25fa4d6464d421a4d8a3d770832ef9bb226f3641054055229a9fcf8d',
        display_spec_original_video_sha256='f981e7efa51444efbe30f0d528f4fe8370194022750ff5cba463b97875b6b702')


def render_readable_frame(renderer, data, camera, background_rgb=(232,235,239)):
    """Replace only true background pixels, preserving every rendered geom."""
    import numpy as np
    renderer.update_scene(data,camera=camera)
    rgb=renderer.render().copy()
    if background_rgb is None:
        return rgb
    renderer.enable_segmentation_rendering()
    try:
        segmentation=renderer.render().copy()
    finally:
        renderer.disable_segmentation_rendering()
    rgb[segmentation[:,:,0]<0]=np.asarray(background_rgb,dtype=np.uint8)
    return rgb


def hide_noncolliding_planes(model):
    import mujoco
    hidden = []
    for index in range(model.ngeom):
        if (model.geom_type[index] == mujoco.mjtGeom.mjGEOM_PLANE
                and model.geom_contype[index] == 0
                and model.geom_conaffinity[index] == 0
                and model.geom_rgba[index, 3] > 0):
            hidden.append(dict(geom_id=index,
                name=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index),
                position_m=model.geom_pos[index].tolist(),
                original_rgba=model.geom_rgba[index].tolist(),
                reason='Noncolliding display plane; not measured physical environment'))
            model.geom_rgba[index, 3] = 0
    return hidden
