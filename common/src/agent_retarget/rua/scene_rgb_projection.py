"""Project a witnessed, calibrated RGB patch onto an existing native UV surface."""
from pathlib import Path

from agent_retarget.common import digest


def _triangle_grid(vertices, width, height):
    import numpy as np

    left, top = np.maximum(np.floor(vertices.min(axis=0)).astype(int), [0, 0])
    right, bottom = np.minimum(np.ceil(vertices.max(axis=0)).astype(int), [width-1, height-1])
    if left > right or top > bottom:
        return None
    basis = (vertices[1:] - vertices[0]).T
    if abs(np.linalg.det(basis)) < 1e-8:
        return None
    y, x = np.mgrid[top:bottom+1,left:right+1]
    pair = (np.stack([x, y], axis=-1) - vertices[0]) @ np.linalg.inv(basis).T
    weights = np.concatenate([1 - pair.sum(axis=-1, keepdims=True), pair], axis=-1)
    visible = np.min(weights, axis=-1) >= -1e-8
    return y[visible], x[visible], weights[visible]


def project_initial_rgb(scene, geom_name, source_view, polygon, output, *, base_atlas=None, compiled=None, original_body_pose=None, pose_receipt=None, preview_only=False):
    """Bake only verified pixels on the visible front of the F0 surface."""
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw
    from agent_retarget.retarget.execution import restore_integration_state
    from .scene_appearance import sample_rgb

    scene, output = Path(scene), Path(output)
    source_image = Path(source_view['image'])
    if digest(source_image) != source_view['image_sha256']:
        raise ValueError('Calibrated original image changed')
    sample = sample_rgb(source_image,polygon) if (polygon is not None and not preview_only) else None
    with Image.open(source_image) as image:
        rgb = np.array(image.convert('RGB'))
    height,width = rgb.shape[:2]
    if [width,height] != source_view['image_size']:
        raise ValueError('Calibrated source image size does not match its original RGB')
    m = compiled if compiled is not None else mujoco.MjModel.from_binary_path(str(scene/'model.mjb'))
    with np.load(scene/'INITIALIZATION.npz',allow_pickle=False) as state:
        d = restore_integration_state(m,state['episode_initial_state'])
    gid = m.geom(geom_name).id
    body=int(m.geom_bodyid[gid])
    if original_body_pose is not None:
        from scipy.spatial.transform import Rotation
        pose=np.asarray(original_body_pose,dtype=float)
        if pose.shape!=(4,4) or not np.isfinite(pose).all() or not pose_receipt:
            raise ValueError('A non-initial projection requires one hash-bound actual rigid body pose')
        joint_count=int(m.body_jntnum[body])
        index=int(m.body_jntadr[body])
        if joint_count!=1 or m.jnt_type[index]!=mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError('The selected geometry is not attached to a tracked rigid free body')
        address=int(m.jnt_qposadr[index])
        d.qpos[address:address+3]=pose[:3,3]
        d.qpos[address+3:address+7]=Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]]
        mujoco.mj_forward(m,d)
    sid = int(m.geom_dataid[gid])
    if m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH or sid < 0:
        raise ValueError('Source projection requires a compiled visual mesh')
    if not preview_only and not m.mesh_texcoordnum[sid]:
        raise ValueError('Source texture projection requires a compiled visual mesh with UV mapping')
    if m.geom_contype[gid] or m.geom_conaffinity[gid]:
        raise ValueError('Source projection never edits a collider')
    world_from_mesh = d.geom_xmat[gid].reshape(3,3)
    first,n = int(m.mesh_vertadr[sid]),int(m.mesh_vertnum[sid])
    world = m.mesh_vert[first:first+n] @ world_from_mesh.T + d.geom_xpos[gid]
    camera = np.array(source_view['camera_from_world'])
    intrinsics = np.array(source_view['intrinsics'])
    if (camera.shape!=(4,4) or intrinsics.shape!=(3,3) or not np.isfinite(camera).all()
            or not np.isfinite(intrinsics).all()):
        raise ValueError('Requires known original intrinsics and original camera-to-world mapping')
    points = world @ camera[:3,:3].T + camera[:3,3]
    z = points[:,2]
    if np.min(z) <= .01:
        raise ValueError('The entire bound visual must project in front of the supplied camera')
    homogeneous = points @ intrinsics.T
    px = homogeneous[:,:2]/homogeneous[:,2:]
    adr,n = int(m.mesh_faceadr[sid]), int(m.mesh_facenum[sid])
    faces = m.mesh_face[adr:adr+n]
    width_uv = height_uv = 512
    if not preview_only:
        uv_faces = m.mesh_facetexcoord[adr:adr+n]
        if np.any(uv_faces < 0) or np.max(uv_faces) >= m.mesh_texcoordnum[sid]:
            raise ValueError('The bound native visual has incomplete UV faces')
        adr,n = int(m.mesh_texcoordadr[sid]), int(m.mesh_texcoordnum[sid])
        uv = m.mesh_texcoord[adr:adr+n].copy()
        if np.min(uv) < -.01 or np.max(uv) > 1.01:
            raise ValueError('Tiled or out-of-range compiled UV surfaces cannot receive this projection')
        # Compiled MuJoCo texcoords are already in the atlas image convention.
        uv *= [width_uv-1,height_uv-1]
    region = Image.new('1',(width,height))
    if polygon is not None:
        coords=np.asarray(polygon,dtype=float)
        if (coords.ndim!=2 or coords.shape[1]!=2 or not 3<=len(coords)<=48
                or not np.isfinite(coords).all() or np.any((coords<0)|(coords>1))):
            raise ValueError('Use a normalized polygon of 3–48 finite original RGB points')
        ImageDraw.Draw(region).polygon([tuple(x) for x in coords*[width-1,height-1]],fill=1)
    region = np.asarray(region)
    if polygon is not None and not np.count_nonzero(region):
        raise ValueError('Selected original RGB polygon has zero visible pixels')
    z_buffer = np.full((height,width),np.inf,dtype=np.float32)
    for face in faces:
        grid = _triangle_grid(px[face],width,height)
        if grid is None:
            continue
        y,x,bary = grid
        depth = 1/(bary @ (1/z[face]))
        z_buffer[y,x] = np.minimum(z_buffer[y,x],depth)
    mask=np.isfinite(z_buffer)
    count=int(np.count_nonzero(mask))
    if preview_only:
        if not count:
            raise ValueError('The native visual does not project into the selected camera frame')
        yy,xx=np.nonzero(mask)
        bbox=[xx.min(),yy.min(),xx.max(),yy.max()]
        extent=np.asarray(bbox)/[width-1,height-1,width-1,height-1]
        import cv2
        edges=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8)).astype(bool)
        original=Image.fromarray(rgb)
        comparison=rgb.copy();comparison[edges]=[18,232,218]
        if polygon is not None:
            roi_edges=cv2.morphologyEx(region.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8)).astype(bool)
            comparison[roi_edges]=[251,165,32]
        canvas=Image.new('RGB',(2*width,height+24),'#121a24')
        canvas.paste(original,(0,24));canvas.paste(Image.fromarray(comparison),(width,24))
        draw=ImageDraw.Draw(canvas)
        draw.text((4,5),f"Original {source_view['view_id']} RGB",fill='white')
        draw.text((width+4,5),'Cyan: actual projected native outline'+(' / amber: selected RGB region' if polygon is not None else ''),fill='white')
        for u in range(1,10):
            x=width+int((width-1)*u/10)
            draw.text((x,height+8),f'{u/10:.1f}',fill='#f6dc75')
        for u in range(1,10):
            y=24+int((height-1)*u/10)
            draw.text((2*width-24,y),f'{u/10:.1f}',fill='#f6dc75')
        output.parent.mkdir(parents=True,exist_ok=True);canvas.save(output)
        return dict(source_view=source_view['view_id'],source_frame=source_view['source_frame_index'],
                    actual_normalized_bbox=extent.round(4).tolist(),projected_pixels=count,
                    image_dimensions_px=[width,height],source_pose=pose_receipt or 'actual_episode_initial_state',
                    selected_roi_pixels=int(np.count_nonzero(region)) if polygon is not None else None,
                    roi_on_projected_visual_fraction=float(np.count_nonzero(region&mask)/np.count_nonzero(region)) if polygon is not None else None,
                    projection_scope='Native selected visual only, same calibrated source camera and clock; no occluder/semantic identity guarantee',
                    source_image_sha256=digest(source_image),model_sha256=digest(scene/'model.mjb'),
                    comparison_image_sha256=digest(output))
    overlap = float(np.count_nonzero(region & mask)/np.count_nonzero(region))
    if overlap < .85:
        if not mask.any():
            raise ValueError('The native visual leaves the selected camera frame')
        yy,xx=np.nonzero(mask)
        extent=[float(xx.min()/(width-1)),float(yy.min()/(height-1)),
                float(xx.max()/(width-1)),float(yy.max()/(height-1))]
        raise ValueError(f'Only {overlap:.1%} of the original ROI projects onto the actual visual; '
                         f'its projected visible normalized box is {np.round(extent,4).tolist()}. '
                         'Trace the actually visible target interior in this camera. Keep occluders out.')
    base = np.asarray(sample['rgb_srgb_0_1'])*255
    if base_atlas is None:
        atlas = np.broadcast_to(np.rint(base).astype(np.uint8),(height_uv,width_uv,3)).copy()
    else:
        with Image.open(base_atlas) as image:
            atlas = np.array(image.convert('RGB'))
        if atlas.shape != (height_uv,width_uv,3):
            raise ValueError('Prior same-surface UV witness has incompatible sampling dimensions')
    supported = np.zeros((height_uv,width_uv),dtype=bool)
    for face,uv_face in zip(faces,uv_faces):
        grid = _triangle_grid(uv[uv_face],width_uv,height_uv)
        if grid is None:
            continue
        at_y,at_x,bary = grid
        z_p = bary @ z[face]
        source_xy = (bary @ (px[face]*z[face,None]))/z_p[:,None]
        x,y = np.rint(source_xy).astype(int).T
        ok = (x>=0)&(x<width)&(y>=0)&(y<height)
        if not np.any(ok):
            continue
        x,y = x[ok],y[ok]
        visible = region[y,x] & (abs(z_p[ok]-z_buffer[y,x])<=.0015)
        dy,dx=at_y[ok][visible],at_x[ok][visible]
        atlas[dy,dx] = rgb[y[visible],x[visible]]
        supported[dy,dx]=True
    coverage = int(np.count_nonzero(supported))
    if coverage < 64:
        raise ValueError('Original region has inadequate UV texel support')
    output.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(atlas).save(output)
    return dict(texture=str(output),base_sample=sample,projection_coverage_uv_texels=coverage,
                projection_overlap_source_roi=overlap,source_camera=source_view['view_id'],
                source_pose=pose_receipt or 'actual_episode_initial_state',input_sha256={
                    str(output):digest(output),str(scene/'INITIALIZATION.npz'):digest(scene/'INITIALIZATION.npz')})


def planar_visual_uv(scene, geom_name, output):
    """Give a thin OBJ visual a UV channel without altering its metric surface."""
    import mujoco
    import numpy as np
    import xml.etree.ElementTree as ET

    scene,output=Path(scene),Path(output)
    spec=mujoco.MjSpec.from_file(str(scene/'scene.xml'))
    geom=next(g for g in spec.geoms if g.name==geom_name)
    if geom.contype or geom.conaffinity or geom.type!=mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError('Planar UVs require an existing noncolliding OBJ mesh visual')
    mesh_name=geom.meshname
    mesh=next(m for m in spec.meshes if m.name==mesh_name)
    provider=ET.parse(scene/'scene.xml').find(f".//asset/mesh[@name='{mesh_name}']")
    original=(scene/provider.get('file')).resolve()
    if original.suffix.lower()!='.obj' or not original.is_file():
        raise ValueError('The existing planar visual has no real metric OBJ source')
    other_geoms=[g.name for g in spec.geoms if g.name!=geom_name and g.meshname==mesh_name]
    if other_geoms:
        raise ValueError('Planar UV recipe cannot edit a mesh asset shared with another visual or collider')
    lines=original.read_text().splitlines()
    vertices=np.array([[float(v) for v in line.split()[1:4]] for line in lines if line.split()[:1]==['v']])
    spans=np.ptp(vertices,axis=0)
    axis=sorted(range(3),key=spans.__getitem__)
    if len(vertices)<4 or spans[axis[0]]>.07*spans[axis[1]] or spans[axis[1]]<.01:
        raise ValueError('Only a thin near-planar visual with stable metric axes may receive derived UV')
    uv_axes=sorted(axis[1:])
    bounds=vertices[:,uv_axes]
    coordinates=(bounds-bounds.min(axis=0))/(np.ptp(bounds,axis=0))
    out=[]
    added=False
    for line in lines:
        fields=line.split()
        if fields[:1]==['vt']:
            raise ValueError('Preserve existing UV coordinates rather than overwriting them')
        if fields[:1]==['f']:
            if not added:
                out.extend(f'vt {u:.12f} {v:.12f}' for u,v in coordinates)
                added=True
            fields=fields[1:]
            triples=[]
            for token in fields:
                parts=token.split('/')
                idx=int(parts[0])
                if idx<1:
                    raise ValueError('Derived planar UV requires positive OBJ vertex indices')
                triples.append(f'{idx}/{idx}'+('/'+parts[2] if len(parts)==3 else ''))
            line='f '+' '.join(triples)
        out.append(line)
    if not added:
        raise ValueError('Planar source OBJ has no surface')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text('\n'.join(out)+'\n')
    mesh.file=str(output)
    proof={str(original):digest(original),str(output):digest(output)}
    return dict(recipe='integer-face-identical planar UV',mesh_name=mesh_name,mesh_path=str(output),
                input_sha256=proof),spec.compile()


def released_body_pose(source, object_id, source_view):
    """Bind a calibrated frame time to one actually released rigid object pose."""
    import numpy as np
    from agent_retarget.scene_init.multiview_registration import rigid
    if source_view.get('source_frame_index')==0:
        return None,None
    values=source.sample()
    if object_id not in values['object_ids']:
        raise ValueError('Only released rigid object tracks may use a noninitial pose for RGB projection')
    next_index=values['object_ids'].index(object_id)
    matches=np.flatnonzero(np.isclose(values['source_time_s'],source_view['source_time_s'],atol=1e-7,rtol=0))
    if len(matches)!=1:
        raise ValueError('Calibrated frame time must have exactly one released object pose')
    index=int(matches[0])
    from agent_retarget.scene_init.source import world_from_source
    world=world_from_source(source.motion)
    pose=world @ np.asarray(values['object_transforms'][index,next_index],dtype=float)
    rigid(pose,'Released body pose in scene world')
    return pose,dict(source_frame_id=source_view['source_frame_id'],source_time_s=source_view['source_time_s'],
        released_motion_array_index=index,object_id=object_id,motion_path=str(source.motion_path),
        motion_sha256=digest(source.motion_path),source_pose='released_object_pose_on_exact_camera_clock',
        simulation_world_from_source=world.tolist())


def inspect_source_roi(source, scene, object_id, geom_name, source_view, polygon, output):
    """Check an attributed original RGB ROI against actual geometry before sampling color.

    Deliberately no UV requirement or scene mutation. The member-only projected mask
    does not identify source occlusions; a role must still inspect the RGB itself.
    """
    from .scene_appearance import sample_rgb,bound_visuals
    member=bound_visuals(scene,{}).get(object_id)
    if not member or geom_name not in {v['geom'] for v in member['visuals']}:
        raise ValueError('Use an actually bound visual belonging to this stable scene member')
    pose,proof=released_body_pose(source,object_id,source_view)
    measurement=project_initial_rgb(scene,geom_name,source_view,polygon,output,
        original_body_pose=pose,pose_receipt=proof,preview_only=True)
    fraction=measurement['roi_on_projected_visual_fraction']
    eligible=fraction is not None and fraction>=.85
    return dict(measurement=measurement,qualified_for_color_sampling=eligible,
                color_sample=sample_rgb(source_view['image'],polygon) if eligible else None,
                note=('Check the original source interior and occluders independently before authoring color.'
                      if eligible else 'ROI and compiled geometry disagree: inspect source identity, view calibration, pose or shape before applying color. This is not automatic rejection of scene geometry.'))
