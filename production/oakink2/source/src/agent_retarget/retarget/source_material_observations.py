"""Compare two source-visible material regions with their current compiled silhouettes."""
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from agent_retarget.common import digest
from agent_retarget.rua.stationary_support import mesh_vertices


def mask_bounds(mask):
    rows, cols = np.nonzero(mask)
    if not len(cols):
        return None
    return dict(centroid_px=[float(cols.mean()),float(rows.mean())],
                width_px=int(cols.max()-cols.min()+1), height_px=int(rows.max()-rows.min()+1),
                area_px=int(len(cols)))


def mask_relation(first, second, scale=None):
    left,right = mask_bounds(first),mask_bounds(second)
    result = dict(first=left,second=right,nearest_visible_px=None,center_distance_px=None)
    if left is None or right is None:
        return result
    gap = float(distance_transform_edt(~first)[second].min())
    center = float(np.linalg.norm(np.asarray(left['centroid_px'])-right['centroid_px']))
    result.update(nearest_visible_px=gap,center_distance_px=center)
    if scale is not None:
        bounds = mask_bounds(scale)
        if bounds:
            diameter = np.sqrt(bounds['width_px']*bounds['height_px'])
            result.update(reference_span_px=float(diameter),nearest_over_reference_span=float(gap/diameter),
                          center_distance_over_reference_span=float(center/diameter))
    return result


def rigid_geometry_belongs_to_body(model, body, geom):
    """A shared world weld alone does not establish instance identity."""
    owner=int(model.geom_bodyid[geom])
    if owner==body:
        return True
    if body==0 or model.body_weldid[owner]!=model.body_weldid[body]:
        return False
    while owner and owner!=body:
        owner=int(model.body_parentid[owner])
    return owner==body


def compiled_footprint(model, data, material, bindings, projection, size):
    """Project selected triangles of the bound native mesh, including occluded triangles."""
    import mujoco as mj

    entity=material['object_id']
    if entity not in bindings:
        raise ValueError(f"Select an object bound to this replay: {entity}")
    body=bindings[entity]
    g=model.geom(material['geometry']).id
    if not rigid_geometry_belongs_to_body(model,body,g) or model.geom_type[g]!=mj.mjtGeom.mjGEOM_MESH:
        raise ValueError(f"Select a material mesh belonging to the bound native body for {entity}")
    mesh=model.geom_dataid[g]
    vertices=mesh_vertices(model,data,g)
    start=model.mesh_faceadr[mesh]
    faces=model.mesh_face[start:start+model.mesh_facenum[mesh]]
    if 'faces' in material:
        subset=np.asarray(material['faces'])
        if (subset.ndim!=1 or not len(subset) or subset.dtype.kind not in 'iu'
                or subset.min()<0 or subset.max()>=len(faces)):
            raise ValueError('Select valid triangle indices from this specific compiled mesh')
        faces=faces[subset]
    camera_pts=np.c_[vertices,np.ones(len(vertices))]@projection.T
    if np.any(camera_pts[np.unique(faces),2]<=0):
        raise ValueError('Material crosses the camera plane. Choose a visible frame or another supported view')
    pixels=camera_pts[:,:2]/camera_pts[:,2,None]
    canvas=Image.new('1',size)
    draw=ImageDraw.Draw(canvas)
    for face in faces:
        draw.polygon([tuple(pixels[j]) for j in face],fill=1)
    return np.asarray(canvas,dtype=bool)


def visible_source_mask(witness, size, rgb_sha):
    status=witness['visibility']
    if status not in ('visible','partial','unknown') or witness['source_rgb_sha256']!=rgb_sha:
        raise ValueError('Identify visibility and bind the source mask to the received RGB frame')
    if status=='unknown':
        return np.zeros((size[1],size[0]),dtype=bool)
    path=Path(witness['mask'])
    if digest(path)!=witness['mask_sha256']:
        raise ValueError('The received material mask has changed; bind the current mask')
    with Image.open(path) as image:
        if image.size!=size or image.mode not in ('L','1'):
            raise ValueError('The material mask must use the registered rectified RGB pixel grid')
        values=np.asarray(image)
    if not np.isin(values,(0,1,255)).all():
        raise ValueError('Use a binary reviewed material mask')
    mask=values!=0
    if not mask.any():
        raise ValueError('An empty visible mask needs a new observation or unknown visibility')
    return mask


def registered_material_relations(model, archive, protocol, request, replay_inputs):
    import mujoco as mj
    from agent_retarget.retarget.execution import restore_integration_state

    path=Path(request['projections'])
    if digest(path)!=request['projections_sha256']:
        raise ValueError('Read the current source-camera projection receipt')
    registered=json.loads(path.read_text())
    binding=registered['binding']
    if binding['model_sha256']!=replay_inputs['model.mjb'] or binding['replay_sha256']!=replay_inputs['execution.npz']:
        raise ValueError('This source camera belongs to a different compiled model or actual replay')
    size=tuple(registered['source_size_px'])
    objects={row['object_id']:int(row['body_id']) for row in protocol['object_bindings']+protocol.get('passive_scene_bindings',[])}
    materials=request['materials']
    if not 2<=len(materials)<=3 or len({x['name']for x in materials})!=len(materials):
        raise ValueError('Name a pair of material regions and, optionally, one visible scale reference')
    initial=restore_integration_state(model,archive['initial_integration_state'])
    data=mj.MjData(model);rows=[]
    for observation in request['frames']:
        frame=int(observation['frame'])
        event=registered['frames'][str(frame)]
        index=int(event['actual_control_index'])
        if index<-1 or index>=len(archive['qpos']):
            raise ValueError('Frame resolves outside the bound independent replay')
        clock=np.r_[archive['source_clock_knots_s'][0],archive['reference_source_time_s']]
        selected_clock=clock[index+1]
        other_clock=event['original_source_time_s']
        if (int(np.argmin(abs(clock-other_clock)))-1!=index
                or abs(event['archived_state_time_s']-selected_clock)>1.e-6):
            raise ValueError('Registered source frame must select the current archive sample on the original clock')
        data.qpos[:]=initial.qpos if index<0 else archive['qpos'][index]
        mj.mj_kinematics(model,data)
        source=[];native=[];visibility=[]
        for region in materials:
            witness=observation['source_masks'][region['name']]
            source.append(visible_source_mask(witness,size,event['rectified_rgb_sha256']))
            native.append(compiled_footprint(model,data,region,objects,np.asarray(event['source_pixels_from_world']),size))
            visibility.append(witness['visibility'])
        can_scale=len(materials)==3 and visibility[2]=='visible'
        rows.append(dict(frame=frame,original_source_time_s=other_clock,sampled_control_source_time_s=float(selected_clock),
            source_rgb_sha256=event['rectified_rgb_sha256'],visibility=visibility,
            source=mask_relation(*source[:2],source[2] if can_scale else None),
            compiled=mask_relation(*native[:2],native[2] if can_scale else None)))
    return dict(projections_sha256=request['projections_sha256'],materials=[x['name']for x in materials],frames=rows,
                interpretation='Source measurements describe visible reviewed pixels. Compiled footprints project the full selected triangles, including hidden portions. Recheck occlusion, support-camera scale and object orientation before interpreting a gap as motion or 3D contact.')
