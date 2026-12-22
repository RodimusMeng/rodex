"""Author visual material revisions backed by the released asset or received RGB."""
from pathlib import Path
import json
import shlex

from agent_retarget.common import digest


def _scene_bindings(scene, model):
    """Read exact tracked + context bindings in either author or prepared reviewer scene."""
    rows = {}
    for name in ('BINDINGS.json', 'BACKGROUND_BINDINGS.json'):
        path = scene/name
        if not path.is_file():
            continue
        for binding in json.loads(path.read_text()):
            ident, body = binding['object_id'], binding['body_name']
            if ident in rows and rows[ident]['body_name'] != body:
                raise ValueError('Conflicting compiled visual binding '+ident)
            if 'body_id' in binding and int(binding['body_id']) != model.body(body).id:
                raise ValueError('Compiled visual body ID changed for '+ident)
            rows[ident] = binding
    roles = {}
    membership_path = scene/'SCENE_MEMBERSHIP.json'
    if membership_path.is_file():
        membership = json.loads(membership_path.read_text())
        if membership.get('model_sha256') and membership['model_sha256'] != digest(scene/'model.mjb'):
            raise ValueError('Scene membership belongs to a different installed model')
        for row in membership.get('context_objects', []):
            ident, body = row['object_id'], row['native_body']
            if ident in rows and rows[ident]['body_name'] != body:
                raise ValueError('Background membership and native binding disagree for '+ident)
            # Earlier prepared scenes may have only membership, not separate bindings.
            # The body must still actually exist in the installed MJB.
            model.body(body)
            rows.setdefault(ident, dict(object_id=ident, body_name=body))
            roles[ident] = row.get('scene_geometry_role')
    if len({b['body_name'] for b in rows.values()}) != len(rows):
        raise ValueError('Different scene members share an ambiguous material target body')
    return rows, roles


def _installed_material(model, gid):
    """Expose compiled RGBA/texture/UV facts, not just declared OBJ/MTL bytes."""
    import mujoco
    import numpy as np
    material = int(model.geom_matid[gid])
    rgba = model.geom_rgba[gid].tolist()
    if material < 0:
        return dict(geom_rgba=rgba, material=None, material_rgba=None, rgb_texture=None)
    texid = int(model.mat_texid[material,mujoco.mjtTextureRole.mjTEXROLE_RGB])
    texture = None
    if texid >= 0:
        w,h,c = (int(model.tex_width[texid]),int(model.tex_height[texid]),int(model.tex_nchannel[texid]))
        start=int(model.tex_adr[texid])
        pixels=np.asarray(model.tex_data[start:start+w*h*c]).reshape(h,w,c)
        ranges=np.ptp(pixels[:,:,:min(c,3)].astype(np.int16),axis=(0,1)).tolist()
        texture=dict(name=model.texture(texid).name, dimensions_px=[w,h], channel_count=c,
                     # Per-band variation exposes partial projection coverage; uniform material can be legitimate.
                     rgb_std_8bit_by_u_band=[np.std(b[:,:,:min(c,3)], axis=(0,1)).round(2).tolist()
                                            for b in np.array_split(pixels,min(w,5),axis=1)],
                     rgb_range_8bit=ranges, varying_visible_texture=min(w,h)>4 and max(ranges,default=0)>8)
    return dict(geom_rgba=rgba, material=model.material(material).name,
                material_rgba=model.mat_rgba[material].tolist(), rgb_texture=texture,
                emission=float(model.mat_emission[material]))


def bound_visuals(scene, source_meshes=None):
    """List actual noncolliding render geoms and distinct physical collision members.

    Works on the builder's full BINDINGS and the reviewer's split BINDINGS/BACKGROUND_BINDINGS.
    An official texture is not proof that it is installed. Conversely a collider is not a visual.
    """
    import mujoco
    scene = Path(scene)
    source_meshes = source_meshes or {}
    model = mujoco.MjModel.from_binary_path(str(scene/'model.mjb'))
    bindings,roles = _scene_bindings(scene,model)
    model_sha=digest(scene/'model.mjb')
    rows = {}
    for object_id,binding in bindings.items():
        name = binding['body_name']; body = model.body(name).id
        objects,colliders = [],[]
        for gid in range(model.ngeom):
            geom = model.geom(gid)
            if model.geom_bodyid[gid] != body or not geom.name:
                continue
            if model.geom_contype[gid] or model.geom_conaffinity[gid]:
                colliders.append(dict(geom=geom.name,geom_type=int(model.geom_type[gid]),
                                      contype=int(model.geom_contype[gid]),conaffinity=int(model.geom_conaffinity[gid])))
                continue
            if model.geom_group[gid] not in (0, 1, 2):
                continue
            mesh_id = int(model.geom_dataid[gid])
            uv = (int(model.mesh_texcoordnum[mesh_id]) if
                  model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH and mesh_id >= 0 else 0)
            details=_installed_material(model,gid)
            objects.append(dict(geom=geom.name, uv_count=uv, rgba=details['geom_rgba'],
                                geom_type=int(model.geom_type[gid]), **details))
        mesh = source_meshes.get(object_id)
        texture = released_texture(mesh) if mesh else None
        rows[object_id] = dict(body=name, visuals=objects, released_uv_texture=texture,
                               collision_geoms=colliders, scene_geometry_role=roles.get(object_id,binding.get('reference_scope')),
                               model_sha256=model_sha)
    return rows


def released_texture(mesh):
    """Accept the unambiguous base map from an immutable, single-material OBJ."""
    if mesh is None:
        return None
    mesh = Path(mesh).resolve()
    if mesh.suffix.lower() != '.obj':
        return None
    libraries, materials, missing_uv = set(), set(), False
    for line in mesh.read_text().splitlines():
        key, _, value = line.strip().partition(' ')
        if key == 'mtllib':
            libraries.add(value.strip())
        if key == 'usemtl':
            materials.add(value.strip())
        if key == 'f' and any(len(v.split('/')) < 2 or not v.split('/')[1] for v in value.split()):
            missing_uv = True
    if len(libraries) != 1 or len(materials) != 1 or missing_uv:
        return None
    mtl = (mesh.parent / next(iter(libraries))).resolve()
    if not mtl.is_relative_to(mesh.parent) or not mtl.is_file():
        return None
    active, matches = None, []
    for line in mtl.read_text().splitlines():
        parts = shlex.split(line, comments=True)
        if parts[:1] == ['newmtl'] and len(parts) == 2:
            active = parts[1]
        if active in materials and parts[:1] == ['map_Kd']:
            if len(parts) != 2:
                return None
            matches.append(parts[1])
    if len(matches) != 1:
        return None
    texture = (mtl.parent / matches[0]).resolve()
    if (not texture.is_relative_to(mesh.parent) or texture.suffix.lower() not in ('.png','.jpg','.jpeg')
            or not texture.is_file()):
        return None
    from PIL import Image
    with Image.open(texture) as picture:
        size = list(picture.size)
        if picture.mode not in ('RGB', 'RGBA'):
            return None
        ranges=picture.convert('RGB').getextrema()
    return dict(texture=str(texture), dimensions_px=size,
                varying_visible_texture=max(upper-lower for lower,upper in ranges)>8 and min(size)>4,
                source_material=next(iter(materials)),
                input_sha256={str(path):digest(path) for path in (mesh, mtl, texture)})


def sample_rgb(path, polygon):
    """Report a reproducible interior sample of a user/agent-selected region."""
    import numpy as np
    from PIL import Image, ImageDraw

    polygon = np.asarray(polygon, dtype=float)
    if (polygon.ndim != 2 or polygon.shape[1] != 2 or not 3 <= len(polygon) <= 48
            or not np.isfinite(polygon).all() or np.any((polygon < 0) | (polygon > 1))):
        raise ValueError('Use a normalized polygon of 3–48 original RGB points')
    with Image.open(path) as image:
        rgb = image.convert('RGB')
    xy = polygon * [rgb.width - 1, rgb.height - 1]
    mask = Image.new('1', rgb.size)
    ImageDraw.Draw(mask).polygon([tuple(row) for row in xy], fill=1)
    pixels = np.asarray(rgb)[np.asarray(mask)]
    if len(pixels) < max(48, rgb.width * rgb.height // 40000):
        raise ValueError('Use a clearly visible interior region with at least 48 source pixels')
    quantiles = np.percentile(pixels, [10, 50, 90], axis=0)
    if np.max(quantiles[2] - quantiles[0]) > 95:
        raise ValueError('The source region mixes strong colors or shadows; choose a cleaner interior patch')
    return dict(rgb_srgb_0_1=(quantiles[1] / 255).tolist(),
                pixel_count=len(pixels), percentile_10_50_90_rgb_8bit=quantiles.tolist(),
                normalized_polygon=polygon.tolist(), image_dimensions_px=list(rgb.size))


def apply(spec, original, orders):
    """Set appearance only on unchanged, previously bound visual geoms."""
    import hashlib
    import mujoco
    import numpy as np

    def revised_material(base, rgba, **lighting):
        # Give the target its own immutable style. Other members may still
        # reference the previous revision of the material or its texture.
        style = json.dumps([rgba, lighting, texture_key],sort_keys=True).encode()
        key = hashlib.sha256(style).hexdigest()[:24]
        label = f'{base}_{key}'
        existing = next((m for m in spec.materials if m.name == label), None)
        if existing is not None:
            if (not np.allclose(existing.rgba,rgba,rtol=0,atol=1e-7) or
                    any(not np.isclose(getattr(existing,k),v,rtol=0,atol=1e-7) for k,v in lighting.items())):
                raise ValueError('Compiled appearance material conflicts with its bound style')
            return existing
        return spec.add_material(name=label,rgba=rgba,**lighting)

    applied = []
    for order in orders:
        for path, sha in order['input_sha256'].items():
            if digest(path) != sha:
                raise ValueError('Scene appearance proof input changed: '+path)
        name = order['geom']
        gid = original.geom(name).id
        if (original.geom_contype[gid] or original.geom_conaffinity[gid]
                or original.body(int(original.geom_bodyid[gid])).name != order['body']):
            raise ValueError('Scene appearance target is not the originally bound noncolliding visual geom')
        geom = next(g for g in spec.geoms if g.name == name)
        if mapping:=order.get('derived_planar_uv'):
            if geom.meshname!=mapping['mesh_name']:
                raise ValueError('Planar UV belongs to a different installed mesh')
            next(m for m in spec.meshes if m.name==geom.meshname).file=mapping['mesh_path']
        if order['method'] in ('released_uv','source_rgb_projected'):
            mid = int(original.geom_dataid[gid])
            if (original.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH or mid < 0
                    or (not original.mesh_texcoordnum[mid] and not order.get('derived_planar_uv'))):
                raise ValueError('Existing visual mesh does not carry a usable released UV channel')
            texture_key=order['input_sha256'].get(str(order['texture']))
            if texture_key is None:
                raise ValueError('RGB texture must be bound to its supplied image bytes')
            texture_name = f'{name}_released_rgb_{texture_key[:24]}'
            material_name = f'{name}_released_surface'
            tex = next((t for t in spec.textures if t.name == texture_name), None)
            if tex is None:
                spec.add_texture(name=texture_name,type=mujoco.mjtTexture.mjTEXTURE_2D,file=order['texture'])
            elif tex.type != mujoco.mjtTexture.mjTEXTURE_2D:
                raise ValueError('Inherited source texture has the wrong native type')
            material = revised_material(material_name,[1.,1.,1.,1.],emission=.5,specular=.10,shininess=.14)
            material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture_name
            geom.material = material.name
            geom.rgba = [1.,1.,1.,1.]
        elif order['method'] == 'source_rgb_roi':
            material_name = f'{name}_observed_surface'
            rgba = [*order['sample']['rgb_srgb_0_1'],1.]
            texture_key=None
            material = revised_material(material_name,rgba,emission=.5,specular=.05,shininess=.12)
            geom.material = material.name
            geom.rgba = rgba
        else:
            raise ValueError('Unsupported appearance authoring method')
        if offset:=order.get('visual_floor_depth_offset'):
            import numpy as np
            delta=np.asarray(offset['offset_body_m'],dtype=float)
            if delta.shape!=(3,) or not 0<np.linalg.norm(delta)<=.00045:
                raise ValueError('Declared visual depth offset is outside measured display-only bounds')
            geom.pos=np.array(geom.pos)+delta
        applied.append(name)
    return applied


def verify_compiled(before, after, orders, has_geometry_revision=False):
    """Require visual-only changes for same-geometry orders, with exact identities."""
    import mujoco
    import numpy as np

    for order in orders:
        old = before.geom(order['geom']).id
        new = after.geom(order['geom']).id
        delta=np.asarray(order.get('visual_floor_depth_offset',{}).get('offset_body_m',[0,0,0]))
        if not np.allclose(after.geom_pos[new]-before.geom_pos[old],delta,atol=1e-8,rtol=0):
            raise ValueError('Appearance changed visual position beyond its measured display offset')
        for field in ('geom_type', 'geom_size', 'geom_quat', 'geom_contype', 'geom_conaffinity'):
            if not np.array_equal(getattr(before,field)[old],getattr(after,field)[new]):
                raise ValueError('Appearance unexpectedly changed visual geometry: '+order['geom'])
        material = int(after.geom_matid[new])
        if order.get('derived_planar_uv'):
            new_mesh=int(after.geom_dataid[new])
            if after.mesh_texcoordnum[new_mesh]<4:
                raise ValueError('Derived UV channel was not installed in the actual visual')
        if order['method'] in ('released_uv','source_rgb_projected'):
            if material < 0 or after.mat_texid[material,mujoco.mjtTextureRole.mjTEXROLE_RGB] < 0:
                raise ValueError('Released texture did not bind to the compiled model')
        else:
            if material < 0 or not np.allclose(after.mat_rgba[material,:3],order['sample']['rgb_srgb_0_1'],atol=1e-7):
                raise ValueError('Sampled appearance did not bind to the compiled model')
    if has_geometry_revision:
        return
    expected_positions=before.geom_pos.copy()
    for order in orders:
        if offset:=order.get('visual_floor_depth_offset'):
            expected_positions[before.geom(order['geom']).id]+=offset['offset_body_m']
    if not np.allclose(expected_positions,after.geom_pos,atol=1e-8,rtol=0):
        raise ValueError('Appearance-only construction changed an untouched pose or physical collider')
    for field in (
        'qpos0','jnt_type','jnt_range','jnt_pos','jnt_axis','dof_damping','dof_frictionloss',
        'body_parentid','body_pos','body_quat','body_mass','body_inertia','body_ipos','body_iquat',
        'actuator_gainprm','actuator_biasprm','actuator_ctrlrange','actuator_forcerange',
        'geom_bodyid','geom_type','geom_dataid','geom_size','geom_quat',
        'geom_contype','geom_conaffinity','geom_condim','geom_friction','geom_solref','geom_solimp',
        'geom_margin','geom_gap','mesh_vert','mesh_face','mesh_graph',
    ):
        if not np.allclose(getattr(before,field),getattr(after,field),atol=1e-12,rtol=1e-12):
            raise ValueError('Appearance-only construction changed physical state field: '+field)
