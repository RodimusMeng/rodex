"""Re-express a rigid native assembly inside the original tracked frame."""
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def registered_native_bytes(native, change):
    # Re-express the rigid owned assembly inside the tracked root. The tracked
    # body's frame, joint and GT remain exactly as registered by the compiler.
    tr=ET.parse(native);bs=tr.findall('./worldbody/body')
    if len(bs)!=1 or not np.allclose(change.T@change,np.eye(3)) or not np.isclose(np.linalg.det(change),1):raise ValueError('Require one root and a proper rotation')
    if bs[0].get('pos') or bs[0].get('quat'):raise ValueError('Root frame already transformed')
    def fmt(a):return ' '.join(format(float(v),'.17g') for v in a)
    for node in bs[0]:
        if node.tag not in ('geom','inertial','body','site'):raise ValueError('Requires explicit handling of root element '+node.tag)
        if any(k in node.attrib for k in ('fromto','euler','axisangle','zaxis','xyaxes','fullinertia')):raise ValueError('Noncanonical orientation')
        local=np.fromstring(node.get('pos','0 0 0'),sep=' ')
        quat=np.fromstring(node.get('quat','1 0 0 0'),sep=' ')
        rot=Rotation.from_quat(quat,scalar_first=True).as_matrix()
        node.set('pos',fmt(change@local))
        node.set('quat',fmt(Rotation.from_matrix(change@rot).as_quat(scalar_first=True)))
    return ET.tostring(tr.getroot(),encoding='utf-8',xml_declaration=True)


def bind_reconstruction_frame(native, result, source_mesh):
    """Compare both declared frames with the released visual before installing a rigid source group."""
    import json
    from pathlib import Path
    import mujoco
    import trimesh
    from agent_retarget.common import atomic_text, dump, verified_digest

    def read(path):
        return json.loads(path.read_bytes())

    path = Path(native['path'])
    record = Path(result['compile_record']).resolve(strict=True)
    release_file = record/'record.json'
    metadata = read(release_file)
    relative_manifest=metadata.get('artifacts',{}).get('input_manifest_json')
    if not relative_manifest or not metadata.get('hashes',{}).get('input_manifest_sha256'):
        return native
    manifest_file = (record/relative_manifest).resolve(strict=True)
    if not manifest_file.is_relative_to(record) or verified_digest(manifest_file)!=metadata['hashes']['input_manifest_sha256']:
        raise ValueError('USDCraft input manifest changed before scene installation')
    rows = {r['key']:r for r in read(manifest_file)['files']}
    if 'subject_isolation_manifest' not in rows:
        return native
    src_hash = verified_digest(source_mesh)
    if result['source_mesh_sha256']!=src_hash:
        raise ValueError('Source mesh changed after the reconstruction was issued')
    if rows.get('original_source',{}).get('sha256')!=src_hash:
        # Derived inputs have a separate frame chain; only exact original meshes qualify.
        return native
    row = rows['subject_isolation_manifest']
    frame_file = (manifest_file.parent.parent/row['path']).resolve(strict=True)
    if not frame_file.is_relative_to(record) or verified_digest(frame_file)!=row['sha256']:
        raise ValueError('Changed source-normalization evidence')
    frame = read(frame_file)['source_identity']['frame']
    transform = np.asarray(frame['source_to_normalized'],dtype=float)
    if (transform.shape!=(4,4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3],[0,0,0,1]) or not np.allclose(transform[:3,3],0)
            or not np.allclose(transform[:3,:3].T@transform[:3,:3],np.eye(3))
            or not np.isclose(np.linalg.det(transform[:3,:3]),1)
            or frame['meters_per_unit']!=1 or np.allclose(transform,np.eye(4))):
        return native
    # The input transform alone does not tell us which frame the author exported.
    # Validate the visible extent of the actual promoted file against both alternatives.
    original = trimesh.load_mesh(source_mesh,process=False)
    target = np.asarray(original.bounds)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    vertices = []
    for g in range(model.ngeom):
        mid = model.geom_dataid[g]
        if (model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH or model.geom_group[g]==3
                or model.geom_rgba[g,3]<=0 or model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        a=model.mesh_vertadr[mid]
        points=model.mesh_vert[a:a+model.mesh_vertnum[mid]]
        vertices.append(points@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g])
    if not vertices:
        return native
    points=np.concatenate(vertices)
    def error(pts):
        return float(np.max(np.abs(np.stack([pts.min(axis=0),pts.max(axis=0)])-target)))
    direct=error(points)
    mapped=error(points@transform[:3,:3])
    # Resolve only clear axis mistakes. Keep ambiguous fit as evidence for scene review.
    tolerance=max(.001,.025*float(np.max(target[1]-target[0])))
    correct=mapped<=tolerance and direct>max(4*tolerance,5*mapped)
    candidate=dict(source_asset_sha256=src_hash,normalized_frame_sha256=row['sha256'],
                   source_to_normalized=transform.tolist(),compiled_visual_bound_error_m=direct,
                   inverse_frame_bound_error_m=mapped,tolerance_m=tolerance,
                   applied_inverse=bool(correct),scope='Registration only; functional scene review follows')
    evidence=path.parent/'SOURCE_FRAME.json'
    if correct:
        # Always start from the original native serialization, preserving a verifiable import.
        revised=path.with_name('source_local_native.xml')
        atomic_text(revised,registered_native_bytes(path,transform[:3,:3].T).decode('utf-8'))
        registered=mujoco.MjModel.from_xml_path(str(revised))
        if (registered.ngeom,registered.nbody,registered.njnt,registered.ntex)!=(model.ngeom,model.nbody,model.njnt,model.ntex):
            raise ValueError('Source frame correction changed native scene membership')
        inputs={**native['input_sha256'],str(path):native['sha256']}
        native=dict(native,path=str(revised),sha256=verified_digest(revised),input_sha256=inputs)
    dump(evidence,candidate)
    native=dict(native,input_sha256={**native['input_sha256'],str(evidence):verified_digest(evidence),
                      str(manifest_file):verified_digest(manifest_file),str(frame_file):row['sha256'],
                      str(source_mesh):src_hash})
    dump(path.parent/'NATIVE.json',native)
    return native
