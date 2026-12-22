"""Compose an authored rigid collision patch with a registered, retained visual asset."""
from copy import deepcopy
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from agent_retarget.common import atomic_text, dump, verified_digest


def _installed(record):
    references = {**record['input_sha256'],record['path']:record['sha256']}
    if any(verified_digest(path)!=sha for path,sha in references.items()):
        raise ValueError('Native visual or collision artifact changed')
    model = mujoco.MjModel.from_xml_path(record['path'])
    if model.nbody!=2 or model.njnt or model.nu or model.neq or record['root_link']!=model.body(1).name:
        raise ValueError('Use the local collision path only for a single rigid source link')
    return model,references


def _is_collision(item):
    return int(item.get('contype','1')) or int(item.get('conaffinity','1'))


def _replace_colliders(before, patch):
    parent, authored = (tree.find('worldbody/body') for tree in (before,patch))
    if parent is None or authored is None or parent.get('name') != authored.get('name'):
        raise ValueError('Authored collision uses a different registered body')
    return _install_colliders(before, parent, patch, authored, prefix='revised_collision_')


def _install_colliders(before, parent, patch, authored, *, prefix, retain_names=False):
    accepted = [i for i in parent.findall('geom') if not _is_collision(i)]
    replacements = [deepcopy(i) for i in authored.findall('geom') if _is_collision(i)]
    if not accepted or not replacements:
        raise ValueError('The registered visual and the changed physical surface are both required')
    for geom in parent.findall('geom'):
        if _is_collision(geom):
            parent.remove(geom)
    resources = before.find('asset')
    if resources is None:
        resources = ET.SubElement(before,'asset')
    incoming = {i.get('name'):i for i in patch.findall('asset/mesh')}
    taken = {i.get('name') for i in resources}
    renamed = {}
    for i,geom in enumerate(replacements):
        if geom.get('class') or geom.get('hfield'):
            raise ValueError('Use native collision primitives or mesh on the registered rigid root')
        geom.attrib.pop('material',None)
        name = geom.get('name') if retain_names else str(i)
        geom.set('name', prefix + name)
        if name := geom.get('mesh'):
            if name not in renamed:
                mesh = deepcopy(incoming[name])
                mesh_number = len(renamed)
                new_name = f'{prefix}mesh_{mesh_number}'
                while new_name in taken:
                    mesh_number += 1
                    new_name = f'{prefix}mesh_{mesh_number}'
                if mesh.get('class'):
                    raise ValueError('Authored collision mesh needs explicit parameters')
                taken.add(new_name)
                mesh.set('name',new_name)
                resources.append(mesh)
                renamed[name] = new_name
            geom.set('mesh',renamed[name])
        parent.append(geom)
    return len(accepted),len(replacements)


def _body_equal(old, current):
    return old.body(1).name==current.body(1).name and all(
        np.allclose(getattr(old,key)[1],getattr(current,key)[1],rtol=1e-8,atol=1e-10)
        for key in ('body_pos','body_quat','body_ipos','body_iquat','body_mass','body_inertia'))


def _visual_equal(old, current):
    visual = lambda model: [i for i in range(model.ngeom)
                            if not (model.geom_contype[i] or model.geom_conaffinity[i])]
    old_ids,new_ids=visual(old),visual(current)
    return ([old.geom(i).name for i in old_ids] == [current.geom(i).name for i in new_ids]
            and all(np.array_equal(getattr(old,key)[old_ids],getattr(current,key)[new_ids])
                    for key in ('geom_pos','geom_quat','geom_type','geom_size','geom_rgba','geom_matid')))



def _collision_equal(author, installed, installed_ids=None):
    def ids(model):
        return [i for i in range(model.ngeom)
                if model.geom_contype[i] or model.geom_conaffinity[i]]

    original = ids(author)
    revised = ids(installed) if installed_ids is None else installed_ids
    fields = ('geom_type', 'geom_pos', 'geom_quat', 'geom_size', 'geom_contype',
              'geom_conaffinity', 'geom_condim', 'geom_friction', 'geom_solref',
              'geom_solimp', 'geom_priority', 'geom_solmix', 'geom_margin', 'geom_gap')
    if len(original) != len(revised) or any(
            not np.array_equal(getattr(author, key)[original], getattr(installed, key)[revised])
            for key in fields):
        return False
    for old, new in zip(original, revised):
        if author.geom_type[old] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh_old, mesh_new = author.geom_dataid[old], installed.geom_dataid[new]
        for addr, count, values in (('mesh_vertadr', 'mesh_vertnum', 'mesh_vert'),
                                    ('mesh_faceadr', 'mesh_facenum', 'mesh_face')):
            def rows(model, index):
                start = getattr(model, addr)[index]
                return getattr(model, values)[start:start+getattr(model, count)[index]]

            if not np.array_equal(rows(author, mesh_old), rows(installed, mesh_new)):
                return False
    return True


def install_registered_context(tree, body, identity, before, after):
    old = before['registration']
    old_native = before.get('usdcraft_native')
    new_native = after.get('usdcraft_native')
    reuse = after.get('collision_only_reuse')
    if (not reuse or not old_native or not new_native or type(before.get('passive_removable')) is not bool
            or old['initial_transform_world'] != after['initial_transform_world']
            or before['source_sha256'] != after['mesh_sha256']
            or reuse['new_native'] != new_native['sha256']
            or new_native['input_sha256'].get(old_native['path']) != old_native['sha256']):
        raise ValueError(f'{identity}: use a collision-only revision of this installed registration.')
    old_model, _ = _installed(old_native)
    author, _ = _installed(new_native)
    if not _body_equal(old_model, author) or not _visual_equal(old_model, author):
        raise ValueError(f'{identity}: the authored revision changed the original visual or body frame.')
    parent, = [row for row in tree.iter('body') if row.get('name') == body]
    patch = ET.parse(new_native['path']).getroot()
    suffix = new_native['root_link']
    if not suffix or not body.endswith(suffix):
        raise ValueError(f'{identity}: the authored root differs from the installed registration.')
    prefix = body[:-len(suffix)]
    authored_root = patch.find('worldbody/body')
    names = [prefix+geom.attrib['name'] for geom in authored_root.findall('geom') if _is_collision(geom)]
    _install_colliders(tree, parent, patch, authored_root, prefix=prefix, retain_names=True)
    return author, names


def compose(registered, authored, output):
    """Retain the registered frame, inertia and visual inputs through a collision-only patch."""
    output = Path(output).resolve()
    original, old_refs = _installed(registered)
    patch_model, patch_refs = _installed(authored)
    if not _body_equal(original,patch_model):
        raise ValueError('The author changed the registered body frame or inertia. Refit or export a collision-only patch.')
    key=dict(parent=registered['sha256'],author=authored['sha256'])
    record=output/'NATIVE.json'
    if record.is_file():
        result=json.loads(record.read_bytes())
        if result['collision_patch']!=key:
            raise ValueError('Visual patch checkpoint belongs to a different request')
        _installed(result)
        return result
    tree,patch=(ET.parse(item['path']).getroot() for item in (registered,authored))
    visuals,colliders=_replace_colliders(tree,patch)
    output.mkdir(parents=True,exist_ok=True)
    target=output/'native.xml'
    xml=ET.tostring(tree,encoding='unicode')
    installed=mujoco.MjModel.from_xml_string(xml)
    if (not _body_equal(original,installed) or not _visual_equal(original,installed)
            or not _collision_equal(patch_model,installed) or installed.ngeom!=visuals+colliders):
        raise ValueError('The composed local asset does not retain the registered visual and mechanical state')
    atomic_text(target,xml)
    result=dict(registered,path=str(target),sha256=verified_digest(target),visuals=visuals,colliders=colliders,
                input_sha256=old_refs|patch_refs,collision_patch=key,
                collision_assembly_requires_functional_verification=True)
    dump(record,result)
    return result
