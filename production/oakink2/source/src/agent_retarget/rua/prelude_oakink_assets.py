"""Bind a released visual and its referenced files to one official object and archive."""
import hashlib
import io
import json
import shlex
from pathlib import Path, PurePosixPath

from agent_retarget.common import verified_digest


def source_members(inventory, oid):
    candidates = [item for item in inventory[oid]['members'] if oid in PurePosixPath(item['member']).parts
                  and PurePosixPath(item['member']).suffix.lower() in ('.obj', '.ply')]
    if not candidates:
        raise ValueError(f'No registered source geometry for {oid}')
    mesh = min(candidates, key=lambda i: (i['archive'] != 'object_repair.tar', i['member']))
    parent = PurePosixPath(mesh['member']).parent
    members = {str(path.relative_to(parent)): item for item in inventory[oid]['members']
               if item['archive'] == mesh['archive'] and (path := PurePosixPath(item['member'])).is_relative_to(parent)}
    return mesh, members


def _lines(data):
    for raw in data.decode('utf-8-sig').splitlines():
        line = raw.partition('#')[0].strip().split(None, 1)
        if len(line) == 2:
            yield line[0].lower(), line[1]


def official_mesh(ds, source, oid, output, inventory):
    if Path(oid).name != oid or oid in ('.', '..'):
        raise ValueError('Invalid object identity')
    member, members = source_members(inventory, oid)
    folder = Path(output)/oid
    folder.mkdir(parents=True, exist_ok=True)
    target = folder/(oid+'.obj')
    data = ds.get_asset(source, oid, member)
    deps = {}
    missing = []
    markers = sorted(set(members).intersection(('NO_TEXTURE', 'TRANSPARENT')))

    def read_dep(rel):
        ref = PurePosixPath(rel)
        if ref.is_absolute() or '..' in ref.parts or not ref.parts or '\\' in rel:
            raise ValueError('Unscoped material dependency: '+rel)
        if rel not in members:
            missing.append(rel)
            return None
        dest = folder/rel
        if not dest.resolve().is_relative_to(folder.resolve()) or dest == target:
            raise ValueError('Ambiguous material dependency: '+rel)
        if rel in deps:
            return dest.read_bytes()
        blob = ds.get_asset(source, oid, members[rel])
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(blob)
        deps[rel] = hashlib.sha256(blob).hexdigest()
        return blob

    if member['member'].lower().endswith('.obj'):
        target.write_bytes(data)
        for key, value in _lines(data):
            if key != 'mtllib':
                continue
            for lib in ([value] if value in members else shlex.split(value)):
                mtl = read_dep(lib)
                if mtl is None:
                    continue
                for field, name in _lines(mtl):
                    if field.startswith('map_') or field in ('bump','disp','decal','refl','norm'):
                        parent = PurePosixPath(lib).parent
                        full = str(parent/name)
                        if full not in members:
                            full = str(parent/shlex.split(name)[-1])
                        read_dep(full)
    else:
        import trimesh
        mesh = trimesh.load(io.BytesIO(data), file_type='ply', force='mesh', process=False)
        target.write_text(trimesh.exchange.obj.export_obj(mesh, include_texture=False, include_color=True, digits=17))
    return target, dict(member=member, original_sha256=hashlib.sha256(data).hexdigest(),
                        simulator_mesh_sha256=verified_digest(target), visual_dependencies=deps,
                        missing_dependencies=sorted(set(missing)), source_markers=markers)


def dependency_paths(meshes, assets):
    for oid, mesh in meshes.items():
        for name, expected in assets[oid].get('visual_dependencies', {}).items():
            path = (Path(mesh).parent/name).resolve(strict=True)
            if not path.is_relative_to(Path(mesh).resolve().parent) or verified_digest(path) != expected:
                raise ValueError(f'Released visual dependency changed for {oid}: {name}')
            yield path
