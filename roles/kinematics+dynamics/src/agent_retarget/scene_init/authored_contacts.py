"""Verify USDCraft contacts against the native asset actually promoted by Prelude."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from agent_retarget.common import verified_digest


def _contact_ids(model, body):
    start = int(model.body_geomadr[body])
    return [gid for gid in range(start, start + int(model.body_geomnum[body]))
            if model.geom_contype[gid] or model.geom_conaffinity[gid]]


def _mesh_files(scene_xml):
    document = ET.parse(scene_xml)
    compiler = document.find('compiler')
    directory = scene_xml.parent
    if compiler is not None:
        directory /= compiler.get('meshdir') or compiler.get('assetdir', '')
    return {mesh.attrib.get('name') or Path(mesh.attrib['file']).stem:
            (directory / mesh.attrib['file']).resolve()
            for mesh in document.findall('./asset/mesh') if mesh.get('file')}


def verify_authored_contacts(record, model, installed_meshes, bindings):
    """Match named installed colliders, including primitives, to their producing asset."""
    native = record['evidence']['native']
    path = Path(record['model_path']).resolve(strict=True)
    if (Path(native['path']).resolve() != path or native['sha256'] != record['model_sha256']
            or verified_digest(path) != native['sha256']):
        raise ValueError('USDCraft native model identity changed')
    return verify_native_contacts(native, model, installed_meshes, record['body_mapping'], bindings)


class _LocalFrameMismatch(ValueError):
    pass


def _canonical_serialized_model(path):
    # Native context inheritance uses MjSpec.to_xml, which normalizes and
    # serializes numeric XML literals. Replay that exact public serialization
    # from the immutable authored XML, including its original asset directory.
    tree = ET.fromstring(mujoco.MjSpec.from_file(str(path)).to_xml())
    compiler = tree.find('compiler')
    if compiler is None:
        compiler = ET.SubElement(tree, 'compiler')
    for name in ('meshdir', 'texturedir'):
        if value := compiler.get(name):
            compiler.set(name, str((path.parent / value).resolve()))
    compiler.set('assetdir', str((path.parent / compiler.get('assetdir', '')).resolve()))
    return mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding='unicode'))


def verify_native_contacts(native, model, installed_meshes, body_mapping, bindings):
    path = Path(native['path']).resolve(strict=True)
    if verified_digest(path) != native['sha256']:
        raise ValueError('Published USDCraft native XML changed')
    dependencies = native['input_sha256']
    if not dependencies or any(verified_digest(file) != signature for file, signature in dependencies.items()):
        raise ValueError('USDCraft materialization dependency changed')
    authored = mujoco.MjModel.from_xml_path(str(path))
    files = _mesh_files(path)
    try:
        return _verify_compiled_contacts(native, authored, files, model, installed_meshes, body_mapping, bindings)
    except _LocalFrameMismatch as original:
        # Use the same complete strict comparator for one canonical author
        # recompile. Do not mix individual colliders from different compilations.
        # The source XML, assets, mesh digests and geometry tolerances are unchanged.
        try:
            canonical = _canonical_serialized_model(path)
            return _verify_compiled_contacts(native, canonical, files, model, installed_meshes, body_mapping, bindings)
        except (ValueError, KeyError, OSError) as canonical_error:
            raise ValueError(str(original)) from canonical_error


def _verify_compiled_contacts(native, authored, files, model, installed_meshes, body_mapping, bindings):
    dependencies = native["input_sha256"]
    prefixes = set()
    for row in bindings:
        name = body_mapping[row['object_id']]
        installed_name = row['body_name']
        if not name or not installed_name.endswith(name) or model.body(installed_name).id != row['body_id']:
            raise ValueError('USDCraft installed body binding changed')
        prefixes.add(installed_name[:-len(name)])
    if len(prefixes) != 1:
        raise ValueError('USDCraft component bindings need one installation prefix')
    prefix = prefixes.pop()
    checked = 0
    for src_body in range(1, authored.nbody):
        name = authored.body(src_body).name
        dst_body = model.body(prefix + name).id
        parent = int(authored.body_parentid[src_body])
        if parent and model.body_parentid[dst_body] != model.body(prefix + authored.body(parent).name).id:
            raise ValueError('USDCraft installed link has a different parent or local frame: ' + name)
        if parent and (not np.allclose(model.body_pos[dst_body], authored.body_pos[src_body], rtol=1e-6, atol=1e-8)
                or 1-abs(float(model.body_quat[dst_body] @ authored.body_quat[src_body])) > 1e-10):
            raise _LocalFrameMismatch('USDCraft installed link has a different parent or local frame: ' + name)
        expected = {prefix + authored.geom(gid).name: gid for gid in _contact_ids(authored, src_body)}
        actual = {model.geom(gid).name: gid for gid in _contact_ids(model, dst_body)}
        if expected.keys() != actual.keys():
            raise ValueError('USDCraft installed contact inventory changed on ' + name)
        for geom_name, src in expected.items():
            dst = actual[geom_name]
            # Native attachment sets task contact parameters separately. Geometry is
            # compared in the local body frame, independently of the registered pose.
            if model.geom_type[dst] != authored.geom_type[src]:
                raise ValueError('USDCraft installed contact shape or local frame changed: ' + geom_name)
            if (not np.allclose(model.geom_size[dst], authored.geom_size[src], rtol=1e-6, atol=1e-8)
                    or not np.allclose(model.geom_pos[dst], authored.geom_pos[src], rtol=1e-6, atol=1e-8)
                    or 1 - abs(float(model.geom_quat[dst] @ authored.geom_quat[src])) > 1e-10):
                raise _LocalFrameMismatch('USDCraft installed contact shape or local frame changed: ' + geom_name)
            if authored.geom_type[src] == mujoco.mjtGeom.mjGEOM_MESH:
                src_file = files[authored.mesh(authored.geom_dataid[src]).name]
                dst_file = installed_meshes[model.mesh(model.geom_dataid[dst]).name]
                src_mesh = int(authored.geom_dataid[src])
                dst_mesh = int(model.geom_dataid[dst])
                if not _same_compiled_mesh(authored, src_mesh, model, dst_mesh):
                    raise ValueError('USDCraft compiled contact mesh changed: ' + geom_name)
                signature = dependencies.get(str(src_file))
                if not signature or verified_digest(dst_file) != signature:
                    raise ValueError('USDCraft installed collision mesh differs from the materialization: ' + geom_name)
            checked += 1
    if not checked or checked != native['colliders']:
        raise ValueError('USDCraft installed collider count differs from the promoted asset')
    return checked


def _same_compiled_mesh(left, a, right, b):
    for data, adr, num in (('mesh_vert', 'mesh_vertadr', 'mesh_vertnum'),
                           ('mesh_face', 'mesh_faceadr', 'mesh_facenum')):
        count = int(getattr(left, num)[a])
        if count != int(getattr(right, num)[b]):
            return False
        start, other = int(getattr(left, adr)[a]), int(getattr(right, adr)[b])
        u, v = getattr(left, data)[start:start+count], getattr(right, data)[other:other+count]
        if not np.array_equal(u, v):
            return False
    return True
