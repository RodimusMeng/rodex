"""Rebuild collision assets in one pass; retain compiled physical properties.

MjSpec.delete scans dependent elements. Repeated deletion of tens of thousands
of obsolete mesh patches is quadratic. Filtering their source declarations once
and compiling the compact specification avoids that dependency traversal.
"""
import json
import copy
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from .assets import sha


def production_collision_audit(record, mesh):
    """Consume a production decision, never promote an audited candidate.

    Historical candidate reports remain readable evidence. New model builds
    additionally require the host's surface and free-space measurements, bound
    to the exact source and hull files being installed.
    """
    mesh=Path(mesh);cache=Path(record['cache_folder']).resolve()
    ref=record.get('production_audit',{})
    audit_path=Path(ref['path']) if ref else cache/'RESULT.json'
    audit_hash=ref.get('sha256') if ref else record.get('result_sha256')
    if not audit_path.is_file() or sha(audit_path)!=audit_hash:
        raise ValueError('Collision production audit is missing or changed')
    audit=json.loads(audit_path.read_text())
    if (audit.get('environment_accepted') is not True
            or audit.get('source_sha256')!=sha(mesh)
            or record.get('environment_accepted') is not True):
        raise ValueError('Audited collision candidate has not been accepted for production')
    hulls={str(cache/f'{i}.obj'):sha(cache/f'{i}.obj') for i in range(record['hulls'])}
    evidence={}
    for kind in ('surface','free_space','material'):
        ref=audit.get(kind+'_evidence',{});path=Path(ref.get('path',''))
        if not path.is_file() or sha(path)!=ref.get('sha256'):
            raise ValueError('Missing or changed collision '+kind+' evidence')
        value=json.loads(path.read_text())
        if (value.get('passed') is not True or value.get('source_sha256')!=sha(mesh)
                or value.get('collision_sha256')!=hulls):
            raise ValueError('Collision '+kind+' evidence does not accept the installed geometry')
        evidence[kind]=dict(path=str(path.resolve()),sha256=sha(path))
    # A historical one-way `passed` flag is evidence, not the new contract.
    # Check the actual recorded numbers so a wrapper cannot promote a known
    # reverse-bound violation merely by retaining/setting environment_accepted.
    surface=json.loads(Path(evidence['surface']['path']).read_text())
    void=json.loads(Path(evidence['free_space']['path']).read_text())
    material=json.loads(Path(evidence['material']['path']).read_text())
    protocol='union_boundary_material_and_profile_void_v3'
    try:
        bound=float(audit['profile']['maximum_surface_error_m'])
        surface_values=[float(surface[k]) for k in (
            'maximum_source_to_collision_distance_m',
            'maximum_collision_to_source_distance_m')]
        complete=(audit.get('measurement_protocol')==protocol
            and surface.get('schema')=='dex-collision-surface-measurement-v3'
            and void.get('schema')=='dex-collision-free-space-measurement-v3'
            and material.get('schema')=='dex-collision-material-measurement-v3'
            and surface.get('measurement_protocol')==protocol
            and void.get('measurement_protocol')==protocol
            and material.get('measurement_protocol')==protocol
            and math.isfinite(bound) and bound>0
            and all(math.isfinite(v) and 0<=v<=bound for v in surface_values)
            and surface.get('geometry_error_bound_m')==bound
            and surface.get('source_sample_count',0)>0
            and surface.get('collision_sample_count',0)>0
            and surface.get('bidirectional_within_original_bound') is True
            and surface.get('source_triangle_coordinates_identical') is True
            and void.get('geometry_error_bound_m')==bound
            and void.get('source_void_clearance_m')==bound
            and void.get('probe_count',0)>0
            and 0<=void.get('trusted_source_void_count',-1)<=void['probe_count']
            and void.get('trusted_void_occupied_count')==0
            and void.get('trusted_void_inside_any_hull_count')==0
            and material.get('geometry_error_bound_m')==bound
            and material.get('source_material_clearance_m')==bound
            and material.get('material_classification_reliable') is True
            and material.get('source_watertight') is True
            and material.get('source_winding_consistent') is True
            and material.get('source_triangle_coordinates_identical') is True
            and material.get('probe_count')==void['probe_count']
            and 0<=material.get('trusted_source_material_count',-1)<=material['probe_count']
            and material.get('missing_trusted_material_count')==0
            and material.get('probe_source')==void.get('probe_source')
            and material.get('probe_source_sha256')==void.get('probe_source_sha256'))
        probe=Path(void['probe_source'])
        complete=complete and probe.is_file() and sha(probe)==void['probe_source_sha256']
    except (KeyError,TypeError,ValueError,OverflowError):
        complete=False
    if not complete:
        raise ValueError('Collision production requires measured bidirectional union boundary, profile-clear void and reliable material retention evidence')
    cell_complex = None
    certificate_ref = surface.get('cell_complex_certificate')
    if certificate_ref:
        certificate_path = Path(certificate_ref['path'])
        if not certificate_path.is_file() or sha(certificate_path) != certificate_ref['sha256']:
            raise ValueError('Installed-cell boundary certificate changed')
        certificate = json.loads(certificate_path.read_text())
        cell_complex = certificate.get('cell_complex')
        if (certificate.get('schema') != 'dex-installed-cell-boundary-certificate-v1'
                or certificate.get('source_sha256') != sha(mesh)
                or certificate.get('collision_sha256') != hulls
                or certificate.get('installed_components_exact_cell_nodes') is not True
                or certificate.get('all_cells_present_once') is not True
                or certificate.get('original_source_vertices_preserved') is not True
                or certificate.get('boundary_watertight') is not True
                or certificate.get('boundary_winding_consistent') is not True
                or certificate.get('actual_boundary_triangles_from_installed_components') is not True
                or certificate.get('cell_count') != record['hulls']
                or certificate.get('positive_volume_cell_count') != record['hulls']
                or certificate.get('bad_internal_orientation_pairs') != 0
                or cell_complex != audit.get('cell_complex')):
            raise ValueError('Installed-cell boundary certificate does not bind actual production geometry')
        for ref in (cell_complex, certificate.get('boundary_record', {})):
            path = Path(ref.get('path', ''))
            if not path.is_file() or sha(path) != ref.get('sha256'):
                raise ValueError('Installed-cell boundary inputs changed')
        evidence['cell_complex'] = dict(path=str(certificate_path), sha256=sha(certificate_path))
    elif audit.get('cell_complex'):
        raise ValueError('Cell complex needs its measured installed-cell boundary certificate')
    return dict(environment_accepted=True,result_path=str(audit_path.resolve()),
        result_sha256=sha(audit_path),source_sha256=sha(mesh),collision_sha256=hulls,
        measurement_protocol=protocol,geometry_error_bound_m=bound,measurements=evidence,
        cell_complex=cell_complex,
        acceptance_scope='Sampled metric collider approximation; functional and scene geometry require separate evidence')



def collision_provider_receipt(record, mesh):
    """Normalize existing measured providers without relabeling their geometry.

    Only the geometry identity changes. Profile fields are provenance, not
    instructions to update the model's friction, inertia or contact settings.
    """
    mesh = Path(mesh)
    if record.get('status') != 'audited_candidate' or record.get('source_sha256') != sha(mesh):
        raise ValueError('Mismatched collision provider source identity')
    admission = production_collision_audit(record, mesh)
    provider = record.get('provider', 'FlashDexRetarget CoACD')
    if record.get('schema') == 'dex-surface-asset-production-audit-v1':
        path = Path(record['cache_record'])
        if not path.is_file() or sha(path) != record['cache_record_sha256']:
            raise ValueError('Surface collision provider record changed')
        raw = json.loads(path.read_text())
        if (path.parent.resolve() != Path(record['cache_folder']).resolve()
                or raw.get('source_sha256') != record['source_sha256']
                or raw.get('hulls') != record['hulls']
                or raw.get('profile') != record['profile']
                or raw.get('algorithm_sha256') != record['algorithm_sha256']):
            raise ValueError('Surface collision provider identity changed')
        expected = {Path(path).name: signature for path, signature in
            admission['collision_sha256'].items()}
        if any(raw.get('files_sha256', {}).get(name) != signature for name, signature in expected.items()):
            raise ValueError('Surface collision cache differs from measured production geometry')
        parameters = record['profile']
        cache_identity = dict(path=str(path.resolve()), sha256=sha(path), algorithm_sha256=record['algorithm_sha256'])
    else:
        parameters = record.get('parameters', {})
        cache_identity = None
    surface = json.loads(Path(admission['measurements']['surface']['path']).read_text())
    void = json.loads(Path(admission['measurements']['free_space']['path']).read_text())
    return dict(provider=provider, result_sha256=admission['result_sha256'],
        aggregate_record_sha256=record.get('aggregate_record_sha256'),
        provider_record=cache_identity, source_sha256=record['source_sha256'],
        hulls=record['hulls'], parameters=parameters,
        coverage_diagnostic=record.get('source_coverage_distance_m', surface),
        void_filling_diagnostic=void.get('trusted_void_filled_over_1mm_count'),
        production_admission=admission, estimated_collision_geometry=True,
        functional_affordance_not_proven=True,
        collision_sha256=admission['collision_sha256'])


def _value(value):
    import numpy as np
    return ' '.join(format(float(x), '.17g') for x in np.asarray(value).reshape(-1))


def _prune_references(xml, removed):
    contact = xml.find('contact')
    if contact is not None:
        contact[:] = [c for c in contact if c.tag != 'pair' or not ({c.get('geom1'), c.get('geom2')} & removed)]
    used = {g.get('mesh') for g in xml.iter('geom') if g.get('mesh')}
    asset = xml.find('asset')
    if asset is None:
        raise ValueError('Asset declarations missing')
    asset[:] = [a for a in asset if a.tag != 'mesh' or a.get('name') in used]


def _native_frames(xml, old, bindings):
    """Resolve every distinct declared frame with native defaults, once.

    Parsing fifty thousand obsolete declarations is also quadratic in MjSpec.
    A representative per frame/default class suffices; mesh centering must not
    be inferred from compiled geom positions or raw XML transforms.
    """
    import mujoco
    reduced = copy.deepcopy(xml)
    bodies = {b.get('name'): b for b in reduced.iter('body')}
    active = {}
    for gid in range(old.ngeom):
        if old.geom_contype[gid] or old.geom_conaffinity[gid]:
            active.setdefault(int(old.geom_bodyid[gid]), set()).add(old.geom(gid).name)
    selections, removed = {}, set()
    frame_attributes = ('class', 'pos', 'quat', 'axisangle', 'xyaxes', 'zaxis', 'euler', 'fromto', 'type', 'size')
    for binding in bindings:
        body = bodies[binding['body_name']]
        names = active.get(binding['body_id'], set())
        geoms = [g for g in body if g.tag == 'geom' and g.get('name') in names]
        representatives = {}
        for geom in geoms:
            signature = tuple(geom.get(k) for k in frame_attributes)
            representatives.setdefault(signature, geom.get('name'))
        keep = set(representatives.values())
        removed.update(g.get('name') for g in geoms if g.get('name') not in keep)
        body[:] = [g for g in body if g.tag != 'geom' or g.get('name') not in names or g.get('name') in keep]
        selections[binding['body_id']] = (names, keep)
    _prune_references(reduced, removed)
    native = mujoco.MjSpec.from_string(ET.tostring(reduced, encoding='unicode'))
    native_bodies = {b.name: b for b in native.bodies if b.name}
    return native, native_bodies, selections


def compact_spec(source, old, bindings, reports, records, root, *, construction_output=None):
    import mujoco
    source, root = Path(source), Path(root)
    xml = ET.parse(source/'scene.xml').getroot()
    original, native_bodies, selections = _native_frames(xml, old, bindings)
    bodies = {b.get('name'): b for b in xml.iter('body')}
    asset = xml.find('asset')
    if asset is None:
        raise ValueError('Asset declarations missing')
    removed = set()
    mesh_names = {a.get('name') for a in asset if a.tag == 'mesh'}
    replacements, templates = {}, {}
    for binding in bindings:
        oid = binding['object_id']
        registration = reports.get(oid, {}).get('registration', {})
        record = records[registration.get('asset_id', oid)]
        mesh = Path(registration['mesh_path']) if registration else root/'data/oakink2/release_objects/object_repair/object_repair/align_ds'/oid/'model.obj'
        provider_receipt = collision_provider_receipt(record, mesh)
        native = native_bodies[binding['body_name']]
        names, keep = selections[binding['body_id']]
        geoms = [g for g in native.geoms if g.name in keep]
        if not geoms or len({(tuple(g.pos), tuple(g.quat)) for g in geoms}) != 1:
            raise ValueError('Missing or differing local component collision frames: '+oid)
        template = geoms[0];gid = old.geom(template.name).id
        templates[binding['body_id']] = gid
        attributes = dict(pos=_value(template.pos), quat=_value(template.quat))
        for field in ('contype','conaffinity','condim','priority','friction','solref','solimp','margin','gap'):
            attributes[field] = _value(getattr(old,'geom_'+field)[gid])
        # Integer XML attributes cannot contain decimal syntax.
        for field in ('contype','conaffinity','condim','priority'):
            attributes[field] = str(int(getattr(old,'geom_'+field)[gid]))
        removed.update(names)
        body = bodies[binding['body_name']]
        body[:] = [child for child in body if child.tag != 'geom' or child.get('name') not in names]
        hashes = {}
        cache_folder = Path(record['cache_folder']).resolve()
        for i in range(record['hulls']):
            path = cache_folder/f'{i}.obj'
            name = f'obj_peer_{binding["body_id"]}_{i}'
            mesh_name = name+'_mesh'
            serial = 0
            while mesh_name in mesh_names:
                serial += 1
                mesh_name = name+'_mesh_'+str(serial)
            mesh_names.add(mesh_name)
            ET.SubElement(asset,'mesh',name=mesh_name,file=str(path))
            ET.SubElement(body,'geom',name=name,mesh=mesh_name,type='mesh',mass='0',group='3',**attributes)
            hashes[str(path)] = sha(path)
        if hashes != provider_receipt['collision_sha256']:
            raise ValueError('Installed collision files changed after production admission')
        replacements[oid] = dict(provider_receipt, previous_collision_geoms=len(names))
    # Match native deletion semantics for dependent explicit contact pairs.
    _prune_references(xml, removed)
    compiler = xml.find('compiler')
    radians = compiler is not None and compiler.get('angle') == 'radian'
    for joint in xml.findall('.//worldbody//joint'):
        if joint.get('name') and joint.get('axis') is not None:
            jid = old.joint(joint.get('name')).id
            joint.set('axis', _value(old.jnt_axis[jid]))
        if joint.get('name') and joint.get('pos') is not None:
            jid = old.joint(joint.get('name')).id
            joint.set('pos', _value(old.jnt_pos[jid]))
        if joint.get('range') is None or not joint.get('name'):
            continue
        jid = old.joint(joint.get('name')).id
        values = old.jnt_range[jid]
        if not radians and old.jnt_type[jid] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_BALL):
            values = [math.degrees(value) for value in values]
        joint.set('range', _value(values))
    for constraint in xml.findall('./equality/*'):
        name = constraint.get('name')
        if not name:
            continue
        eid = mujoco.mj_name2id(old, mujoco.mjtObj.mjOBJ_EQUALITY, name)
        if eid < 0:
            raise ValueError('Missing original named constraint: ' + name)
        values = old.eq_data[eid]
        if constraint.tag in ('joint', 'tendon') and 'polycoef' in constraint.attrib:
            constraint.set('polycoef', _value(values[:5]))
        if constraint.tag == 'weld' and constraint.get('body1'):
            for field, indices in [('anchor', slice(0, 3)), ('relpose', slice(3, 10)), ('torquescale', slice(10, 11))]:
                if field in constraint.attrib:
                    constraint.set(field, _value(values[indices]))
    for actuator in xml.findall('./actuator/*'):
        if actuator.get('name') and actuator.get('ctrlrange') is not None:
            aid = old.actuator(actuator.get('name')).id
            actuator.set('ctrlrange', _value(old.actuator_ctrlrange[aid]))
    # Primitive poses in the binary are already expressed in body coordinates.
    # Mesh poses include the compiler's mesh-centering transform.
    world = xml.find('worldbody')
    for geom in world.iter('geom'):
        name = geom.get('name')
        if not name or geom.get('fromto') or geom.get('mesh'):
            continue
        gid = mujoco.mj_name2id(old, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid >= 0 and old.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            if 'size' in geom.attrib:
                width = len(geom.get('size').split())
                geom.set('size', _value(old.geom_size[gid, :width]))
            if 'pos' in geom.attrib:
                geom.set('pos', _value(old.geom_pos[gid]))
            if 'quat' in geom.attrib:
                geom.set('quat', _value(old.geom_quat[gid]))
    serialized = ET.tostring(xml,encoding='unicode')
    if construction_output is not None:
        Path(construction_output).write_text(serialized)
    compact = mujoco.MjSpec.from_string(serialized)
    for body in compact.bodies:
        if not body.name:continue
        bid = old.body(body.name).id
        if bid:
            # to_xml serializes new registration poses with limited decimal
            # precision. Reuse actual compiled native frames, never perturb GT
            # or weaken the downstream bitwise mechanics checks.
            body.pos=old.body_pos[bid].copy();body.quat=old.body_quat[bid].copy()
            body.mass=float(old.body_mass[bid]);body.ipos=old.body_ipos[bid].copy()
            body.inertia=old.body_inertia[bid].copy();body.iquat=old.body_iquat[bid].copy()
            body.explicitinertial=True
            body.fullinertia=[math.nan]*6
    return compact, compact.compile(), replacements, templates
