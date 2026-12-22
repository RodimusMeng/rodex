"""Keep simulator-compatible material maps from a compiled rigid asset."""
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from agent_retarget.rgbd.visual_evidence import digest


def rigid_appearance(urdf):
    """Select an explicit texture on a UV-mapped visual mesh of a single-link URDF."""
    path = Path(urdf).resolve()
    robot = ElementTree.parse(path).getroot()
    visuals = robot.findall('./link/visual')
    if robot.findall('joint') or len(robot.findall('link')) != 1 or len(visuals) != 1:
        return None
    visual = visuals[0]
    mesh = visual.find('./geometry/mesh')
    material = visual.find('material')
    if mesh is None or material is None:
        return None
    texture = material.find('texture')
    if texture is None:
        return None

    def file(element):
        target = (path.parent / element.get('filename', '')).resolve()
        return target if target.is_relative_to(path.parent) and target.is_file() else None

    mesh_path, image_path = file(mesh), file(texture)
    if (mesh_path is None or mesh_path.suffix.lower() != '.obj'
            or image_path is None or image_path.suffix.lower() != '.png'):
        return None
    # MuJoCo needs UVs on every textured face.
    with mesh_path.open() as stream:
        faces = [line.split()[1:] for line in stream if line.startswith('f ')]
    if not faces or any(len(index.split('/')) < 2 or not index.split('/')[1]
                        for face in faces for index in face):
        return None
    from PIL import Image
    with Image.open(image_path) as image:
        if image.format != 'PNG' or min(image.size) < 2 or max(image.size) > 4096:
            return None

    origin = visual.find('origin')
    def vector(element, name, default):
        return np.fromstring(element.get(name, default) if element is not None else default, sep=' ')
    scale = vector(mesh, 'scale', '1 1 1')
    pos = vector(origin, 'xyz', '0 0 0')
    rpy = vector(origin, 'rpy', '0 0 0')
    if (any(values.shape != (3,) or not np.isfinite(values).all() for values in (scale,pos,rpy))
            or np.min(scale) <= 0):
        return None
    return dict(urdf=dict(path=str(path), sha256=digest(path)),
                mesh=dict(path=str(mesh_path), sha256=digest(mesh_path)),
                texture=dict(path=str(image_path), sha256=digest(image_path)),
                scale=scale.tolist(), position=pos.tolist(), rpy=rpy.tolist())


def apply_rigid_appearance(spec, body, visual_name, appearance):
    """Change only the displayed mesh, leaving collision and inertia untouched."""
    import mujoco
    from scipy.spatial.transform import Rotation

    current = rigid_appearance(appearance['urdf']['path'])
    if current != appearance:
        raise ValueError('The authored visual or texture changed after asset registration')
    mesh_name, texture_name, material_name = (f'{visual_name}_{suffix}'
        for suffix in ('author_mesh','author_texture','author_material'))
    spec.add_mesh(name=mesh_name, file=appearance['mesh']['path'], scale=appearance['scale'])
    spec.add_texture(name=texture_name,type=mujoco.mjtTexture.mjTEXTURE_2D,file=appearance['texture']['path'])
    material = spec.add_material(name=material_name,rgba=[1.,1.,1.,1.],specular=.18,shininess=.15)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture_name
    geom = next(g for g in body.geoms if g.name == visual_name)
    geom.meshname = mesh_name
    geom.material = material_name
    geom.rgba = [1.,1.,1.,1.]
    geom.pos = appearance['position']
    geom.quat = Rotation.from_euler('xyz',appearance['rpy']).as_quat()[[3,0,1,2]]
