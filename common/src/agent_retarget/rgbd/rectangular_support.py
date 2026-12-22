"""Refine an observed level support using the four attributed physical edges."""
from pathlib import Path
import json

import numpy as np

from .rgb_support_proxy import plane_points
from .visual_evidence import digest, write


def fit(mapping, support, recipe):
    from scipy.optimize import least_squares

    normal = np.asarray(support['normal_camera'], dtype=float)
    vertices = np.asarray(support['vertices_camera_m'], dtype=float)
    origin = vertices.mean(axis=0)
    basis = np.linalg.svd(normal[None], full_matrices=True)[2][1:]
    expected = {'left', 'right', 'near', 'far'}

    def points(mark):
        frame = mark['frame_index']
        if digest(mapping.image(frame)) != mark['image_sha256']:
            raise ValueError('Physical tabletop edge image changed')
        pixels = np.asarray(mark['pixels_xy'], dtype=float)
        if (pixels.ndim != 2 or pixels.shape[1] != 2 or len(pixels) < 2
                or not np.isfinite(pixels).all() or np.any(pixels < 0) or np.any(pixels >= mapping.size)):
            raise ValueError('Use actual calibrated RGB and at least two pixels on each physical edge')
        return (plane_points(mapping,frame,pixels,normal,float(origin@normal))-origin)@basis.T

    used = recipe['fit_edges']
    held_out = recipe['holdout_edges']
    frames = {mark['frame_index'] for mark in used}
    extra = {mark['frame_index'] for mark in held_out}
    if (expected != {mark['side'] for mark in used} or len(frames)<2 or len(extra)<2
            or frames & extra or not {mark['side'] for mark in held_out} <= expected):
        raise ValueError('Fit four distinct physical edges in multiple frames and reserve two separate views')
    measured = {side:np.concatenate([points(mark) for mark in used if mark['side']==side]) for side in expected}
    rightward = measured['right'].mean(axis=0)-measured['left'].mean(axis=0)
    angle = np.arctan2(rightward[1],rightward[0])
    axes_index = {'left':0,'right':0,'near':1,'far':1}
    order = ('left','right','near','far')

    def axes(theta):
        cosine,sine = np.cos(theta),np.sin(theta)
        return np.array([[cosine,sine],[-sine,cosine]])

    def offsets(theta):
        R = axes(theta)
        return [float(np.median(cloud@R[axes_index[side]]))
                for side,cloud in ((side,measured[side]) for side in order)]

    def errors(params):
        R=axes(params[0])
        return np.concatenate([measured[edge]@R[axes_index[edge]]-line
                               for edge,line in zip(order,params[1:],strict=True)])

    solution = least_squares(errors,[angle,*offsets(angle)],loss='soft_l1',f_scale=.005)
    theta,left,right,near,far = solution.x
    if not solution.success or abs(right-left)<.025 or abs(far-near)<.025:
        raise ValueError('The marked tabletop edges do not determine a complete rectangle')
    R=axes(theta)
    rectangle=np.array([[left,near],[right,near],[right,far],[left,far]])@R@basis+origin
    reference=[]
    for mark in held_out:
        side=mark['side']
        distance=abs(points(mark)@R[axes_index[side]]-solution.x[1+order.index(side)])
        reference.append(dict(frame_index=mark['frame_index'],side=side,
                              p75_m=float(np.quantile(distance,.75))))
    fit_error=float(np.quantile(abs(errors(solution.x)),.75))
    check=dict(fit_p75_m=fit_error,holdout=reference,width_m=float(abs(right-left)),
               length_m=float(abs(far-near)),physical_plane_unchanged=True,
               visual_consistent=bool(fit_error<=.012 and all(r['p75_m']<=.012 for r in reference)))
    row=dict(support,vertices_camera_m=rectangle.tolist(),
             shape_fit='calibrated_orthogonal_edges')
    row.pop('solid_vertices_camera_m',None)
    return row,check


def rebuild_scene(parent,recipe_path,output):
    from .scene_geometry import validate_scene
    from .visual_support import RGBMap, CHECK

    parent,recipe_path,output=(Path(path).resolve() for path in (parent,recipe_path,output))
    scene=validate_scene(parent)
    recipe=json.loads(recipe_path.read_text())
    mapping=RGBMap(scene['camera_source_manifest'],scene['camera_trajectory']['receipt'])
    index=next(i for i,row in enumerate(scene['supports']) if row['component_id']==recipe['component_id'])
    row,checks=fit(mapping,scene['supports'][index],recipe)
    scene['supports'][index]=row
    for row in scene['supports']:
        if appearance := recipe.get('appearance',{}).get(row['component_id']):
            if digest(appearance['sample']['path']) != appearance['sample']['sha256']:
                raise ValueError('Work-surface appearance source changed')
            if digest(appearance['texture']['path']) != appearance['texture']['sha256']:
                raise ValueError('Generated work-surface texture changed')
            row['appearance']=appearance
    proof={name:{'path':str(path),'sha256':digest(path)}
           for name,path in (('parent',parent),('recipe',recipe_path))}
    scene['input_sha256'].update({item['path']:item['sha256'] for item in proof.values()})
    scene['tracked_asset_appearance']=recipe.get('tracked_asset_appearance',scene.get('tracked_asset_appearance',{}))
    scene['state']='proposed' if checks['visual_consistent'] else 'inconsistent'
    output.mkdir()
    path=output/'SCENE.json'
    write(path,scene)
    write(output/CHECK,dict(scene_sha256=digest(path),source_frames=len(mapping.times),
        rectangular_support_evidence=proof,rectangular_support_checks=checks,
        visual_consistent=checks['visual_consistent']))
    return path
