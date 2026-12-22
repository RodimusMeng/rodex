"""Import the promoted URDF's native links, collisions and supported render materials."""
from pathlib import Path
from xml.etree import ElementTree as ET
import json

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from agent_retarget.common import verified_digest, dump, atomic_text


def materialize(urdf, hashes, output, *, physics_scope=None):
    urdf, output = Path(urdf).resolve(), Path(output).resolve()
    if hashes.get(str(urdf)) != verified_digest(urdf):
        raise ValueError('Native asset must be the promoted URDF')
    output.mkdir(parents=True, exist_ok=True)
    from .native_authored_physics import declarations, apply, verify, explicit_xml, restrict
    physics=restrict(declarations(urdf,hashes),physics_scope)
    root = ET.parse(urdf).getroot()
    links = root.findall('link')
    children = {j.find('child').get('link') for j in root.findall('joint')}
    base, = {link.get('name') for link in links} - children
    used = {str(urdf):hashes[str(urdf)]}
    transferred = {}
    source_textures = {}
    for item in root.findall('.//mesh') + root.findall('.//texture[@filename]'):
        path = (urdf.parent/item.attrib['filename']).resolve(strict=True)
        if not path.is_relative_to(urdf.parent) or hashes.get(str(path)) != verified_digest(path):
            raise ValueError('Native asset dependency differs from published output: '+str(path))
        used[str(path)] = hashes[str(path)]
        if item.tag == 'mesh' and path.suffix.lower() not in ('.obj','.stl','.msh'):
            import trimesh
            # MuJoCo cannot decode GLB. Preserve the node transforms and UV map.
            sub=output/used[str(path)]
            target=sub/(used[str(path)]+'.obj')
            if not target.is_file():
                scene=trimesh.load_scene(path,process=False)
                mesh=scene.to_geometry()
                if not isinstance(mesh,trimesh.Trimesh):
                    raise ValueError('Unsupported authored mesh container: '+str(path))
                data=trimesh.exchange.obj.export_obj(mesh,include_texture=True,return_texture=True,digits=17)
                content,sidecars=data if isinstance(data,tuple) else (data,{})
                sub.mkdir(exist_ok=True)
                for name,blob in (sidecars or {}).items():
                    if Path(name).name != name:
                        raise ValueError('Unscoped material sidecar')
                    (sub/name).write_bytes(blob)
                atomic_text(target,content)
            transferred[str(target)]=verified_digest(target)
            if path.suffix.lower()=='.glb':
                # A GLB's image bytes are covered by the signed container. Never
                # promote an exporter's synthetic fallback color to a source map.
                import struct
                with path.open('rb') as stream:
                    header=stream.read(20)
                    size,kind=struct.unpack_from('<I4s',header,12)
                    if kind!=b'JSON':raise ValueError('Missing GLB JSON chunk')
                    gltf=json.loads(stream.read(size))
                if any('baseColorTexture' in m.get('pbrMetallicRoughness',{}) for m in gltf.get('materials',[])):
                    from agent_retarget.rua.scene_appearance import released_texture
                    texture=released_texture(target)
                    if not texture:
                        raise ValueError('Promoted textured GLB needs an unambiguous material-preserving visual export')
                    source_textures[str(target)]=texture['texture']
                    transferred.update(texture['input_sha256'])
            path=target
        elif item.tag=='mesh' and path.suffix.lower()=='.obj':
            from agent_retarget.rua.scene_appearance import released_texture
            texture=released_texture(path)
            if texture:
                if any(hashes.get(name)!=sha for name,sha in texture['input_sha256'].items()):
                    raise ValueError('Promoted visual references an unsealed material or texture')
                source_textures[str(path)]=texture['texture']
                transferred.update(texture['input_sha256'])
        item.set('filename', str(path))
    used.update(transferred)
    ext = root.find('mujoco')
    if ext is None:
        ext = ET.SubElement(root,'mujoco')
    compiler = ext.find('compiler')
    if compiler is None:
        compiler = ET.SubElement(ext,'compiler')
    compiler.attrib.update(discardvisual='false',fusestatic='false',strippath='false')
    palette = {m.get('name'):m for m in root.findall('material')}
    visual = {}
    collisions = []
    for i,link in enumerate(links):
        for role in ('visual','collision'):
            for j,member in enumerate(link.findall(role)):
                name = f'author_{i}_{role}_{j}'
                member.set('name',name)
                if role == 'collision':
                    collisions.append(name)
                else:
                    mat=member.find('material')
                    if mat is not None and not list(mat):
                        mat=palette.get(mat.get('name'))
                    shape=member.find('geometry/mesh')
                    base_texture=source_textures.get(shape.get('filename')) if shape is not None else None
                    if base_texture and (mat is None or mat.find('texture') is None):
                        from copy import deepcopy
                        mat=deepcopy(mat) if mat is not None else ET.Element('material')
                        ET.SubElement(mat,'texture',filename=base_texture)
                    visual[name]=mat
    if not collisions or not visual:
        raise ValueError('USDCraft must deliver both visual and physical geometry')
    spec = mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'))
    spec.compiler.fusestatic=False
    floating = {}
    for joint in root.findall('joint'):
        if joint.get('type') != 'floating':
            continue
        original = spec.joint(joint.get('name'))
        body = spec.body(joint.find('child').get('link'))
        if original is None or body is None:
            raise ValueError('Unbound floating joint in native URDF')
        # URDF allows a floating joint relative to a moving link. MuJoCo's free
        # joint is world-only. Three orthogonal slides plus a ball span SE(3).
        spec.delete(original)
        names=[]
        for axis,vector in zip('xyz',np.eye(3)):
            name=joint.get('name')+'_'+axis
            body.add_joint(name=name,type=mujoco.mjtJoint.mjJNT_SLIDE,axis=vector,limited=False)
            names.append(name)
        name=joint.get('name')+'_rotation'
        body.add_joint(name=name,type=mujoco.mjtJoint.mjJNT_BALL,limited=False)
        floating[joint.get('name')]=names+[name]

    material_names={}
    textures={}
    for name, mat in visual.items():
        geom = spec.geom(name)
        if geom is None:
            raise ValueError('Native import lost a visual: '+name)
        geom.contype=0
        geom.conaffinity=0
        geom.group=0
        if mat is None:
            continue
        style=ET.tostring(mat)
        if style not in material_names:
            new='author_material_'+str(len(material_names))
            rgba = mat.find('color')
            pbr = mat.find('usdcraft_pbr')
            properties={} if pbr is None else {k:float(pbr.attrib[k]) for k in ('metallic','roughness') if k in pbr.attrib}
            material=spec.add_material(name=new,rgba=[1,1,1,1] if rgba is None else list(map(float,rgba.attrib['rgba'].split())),**properties)
            tex=mat.find('texture')
            if tex is not None:
                path=tex.attrib['filename']
                if Path(path).suffix.lower() in ('.jpg','.jpeg'):
                    from PIL import Image
                    png=output/(verified_digest(path)+'.png')
                    with Image.open(path) as picture:
                        picture.convert('RGB').save(png)
                    path=str(png)
                    used[path]=verified_digest(png)
                if path not in textures:
                    textures[path]='author_texture_'+str(len(textures))
                    spec.add_texture(name=textures[path],type=mujoco.mjtTexture.mjTEXTURE_2D,file=path)
                material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB]=textures[path]
            material_names[style]=new
        geom.material=material_names[style]
        geom.rgba=[1,1,1,1]
    for name in collisions:
        geom=spec.geom(name)
        if geom is None:
            raise ValueError('Native import lost a collider: '+name)
        geom.contype=1
        geom.conaffinity=3
        geom.group=3
    if len(spec.actuators) or spec.body(base) is None:
        raise ValueError('Passive source tree with its original root required')
    collision_mesh_names={spec.geom(n).meshname for n in collisions}
    for geom_name in visual:
        name=spec.geom(geom_name).meshname
        if name and name not in collision_mesh_names:
            spec.mesh(name).inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    apply(spec,physics,collisions)
    model=spec.compile()
    verify(model,physics)
    expected={j.get('name') for j in root.findall('joint') if j.get('type')!='fixed'}
    actual_expected=(expected-set(floating)) | {name for names in floating.values() for name in names}
    if {model.joint(i).name for i in range(model.njnt)} != actual_expected:
        raise ValueError('Native import changed the authored joint tree')
    target=output/'native.xml'
    atomic_text(target,explicit_xml(spec.to_xml(),physics,model))
    replay=mujoco.MjModel.from_xml_path(str(target))
    verify(replay,physics)
    if (model.ngeom,model.njnt,model.ntex)!=(replay.ngeom,replay.njnt,replay.ntex):
        raise ValueError('Serialized native model changed')
    result=dict(path=str(target),sha256=verified_digest(target),root_link=base,links=[l.get('name') for l in links],
                joints=sorted(expected),floating_coordinates=floating,visuals=len(visual),colliders=len(collisions),textures=len(textures),input_sha256=used)
    if physics:
        result['authored_physics']=physics
        result['input_sha256'].update(physics['source_sha256'])
    dump(output/'NATIVE.json',result)
    return result


def attach_background(spec, row, index, pose, fixed):
    record=row['usdcraft_native']
    for path,sha in {**record['input_sha256'],record['path']:record['sha256']}.items():
        if verified_digest(path)!=sha:
            raise ValueError('Changed native USDCraft placement')
    child=mujoco.MjSpec.from_file(record['path'])
    body=child.body(record['root_link'])
    prefix=f'context_{index}_'
    body.pos=pose[:3,3]
    body.quat=Rotation.from_matrix(pose[:3,:3]).as_quat()[[3,0,1,2]]
    if not fixed:
        body.add_freejoint(name='context_free')
    spec.attach(child,prefix=prefix,frame=spec.worldbody.add_frame())
    binding=dict(object_id=row['object_id'],body_name=prefix+record['root_link'],
                 kind='fixed_environment' if fixed else 'free_component')
    if not fixed:
        binding['joint_name']=prefix+'context_free'
    return binding,dict(usdcraft_native=record,source_sha256=row['mesh_sha256'],
                        collision_sha256={record['path']:record['sha256']})
