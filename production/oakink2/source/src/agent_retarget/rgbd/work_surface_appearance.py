"""Opt-in render materials for source-witnessed finite work surfaces."""
from pathlib import Path

import numpy as np

from .visual_evidence import digest


def _color(value):
    color = np.asarray(value, dtype=float)
    if color.shape != (3,) or not np.isfinite(color).all() or np.any((color < 0) | (color > 1)):
        raise ValueError('Use finite source-attributed RGB channels in [0, 1]')
    return color


def surface_color(appearance, fallback):
    return [*_color(appearance['rgb']), 1.] if appearance else fallback


def texture_mesh(spec, folder, name, mesh, normal_world, appearance):
    """Texture a copy of the support shape through planar UVs, with no contacts."""
    import mujoco
    import trimesh
    from PIL import Image

    source = appearance['texture']
    path = Path(source['path'])
    if digest(path) != source['sha256']:
        raise ValueError('The bound work-surface texture changed')
    with Image.open(path) as image:
        if image.format != 'PNG' or max(image.size) > 1024 or min(image.size) < 8:
            raise ValueError('Use a bounded, compiled PNG work-surface texture')
    up = np.asarray(normal_world, dtype=float)
    direction = np.asarray(appearance.get('grain_direction_world', [1.,0.,0.]), dtype=float)
    if direction.shape != (3,) or not np.isfinite(direction).all():
        raise ValueError('Work-surface texture direction must be a finite vector')
    direction = direction - up * (direction @ up)
    length = np.linalg.norm(direction)
    if length < 1e-6:
        raise ValueError('Work-surface grain must have a direction along its top')
    direction /= length
    projected = np.asarray(mesh.vertices) @ np.stack((direction,np.cross(up,direction))).T
    width = np.ptp(projected,axis=0)
    if np.any(width < 1e-6):
        raise ValueError('Work-surface texture has no planar footprint')
    visual = mesh.copy()
    visual.visual = trimesh.visual.TextureVisuals(uv=(projected-projected.min(axis=0))/width)
    mesh_path = folder/f'{name}_textured.obj'
    visual.export(mesh_path)
    spec.add_mesh(name=name+'_textured', file=str(mesh_path.resolve()))
    texture_name = name+'_wood_rgb'
    spec.add_texture(name=texture_name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(path.resolve()))
    material = spec.add_material(name=name+'_surface_appearance', specular=.15, shininess=.10,
                                 reflectance=0.,rgba=[1.,1.,1.,1.])
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture_name
    return material.name, mesh_path


def apply_body_colors(spec, bindings, appearance):
    """Color tracked visual meshes from the registered entity IDs."""
    if not appearance:
        return
    bodies = {row['object_id']: row['body_name'] for row in bindings
              if row['reference_scope'] == 'released_motion_track'}
    if set(appearance) - set(bodies):
        raise ValueError('Tracked appearance must cite an actual tracked object')
    for identity, record in appearance.items():
        if not record.get('basis','').strip():
            raise ValueError('Describe the source evidence for the visual material')
        color = surface_color(record,None)
        body = spec.body(bodies[identity])
        if body is None:
            raise ValueError('Tracked appearance has no authored body')
        for geom in body.geoms:
            if (not geom.contype and not geom.conaffinity and geom.rgba[3]>0):
                geom.material = ''
                geom.rgba = color
