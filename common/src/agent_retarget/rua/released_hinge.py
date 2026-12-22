"""Reuse a registered pair of released meshes and fit its passive hinge to the current source."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from agent_retarget.common import dump, verified_digest
from agent_retarget.scene_init.mechanisms import category_asset
from .prelude_delivery import bind
from .scene_appearance import released_texture


def register(source, group, folder, config, card):
    parts=group['parts']
    if len(parts)!=2:
        return None
    parent=group.get('root_component_id') or parts[0]
    child,=set(parts)-{parent}
    members={'parent':verified_digest(source.meshes[parent]),'child':verified_digest(source.meshes[child])}
    catalogue=Path(__file__).with_name('released_hinge_assets.json')
    if members not in json.loads(catalogue.read_bytes()):
        return None
    ids=list(map(str,source.motion['object_ids']))
    poses=source.motion['object_transforms']
    relative=np.linalg.solve(poses[:,ids.index(parent)],poses[:,ids.index(child)])
    delta=relative@np.linalg.inv(relative[0])
    vectors=Rotation.from_matrix(delta[:,:3,:3]).as_rotvec()
    if len(vectors)<3 or np.max(np.linalg.norm(vectors,axis=1))<.02:
        return None
    axis=np.linalg.svd(vectors,full_matrices=False)[2][0]
    axis*=np.sign(axis[np.argmax(np.abs(axis))])
    angles=vectors@axis
    design=np.eye(3)-Rotation.from_rotvec(angles[:,None]*axis).as_matrix()
    translation=delta[:,:3,3]
    pivot,_,rank,_=np.linalg.lstsq(np.vstack((design.reshape(-1,3),axis)),np.r_[translation.ravel(),0.],rcond=None)
    if (rank!=3 or np.max(np.linalg.norm(vectors-angles[:,None]*axis,axis=1))>1e-4
            or np.max(np.linalg.norm(design@pivot-translation,axis=1))>1e-4):
        return None
    materials={oid:released_texture(source.meshes[oid]) for oid in parts}
    if not all(materials.values()):
        return None
    from .prelude_oakink_compile import physical_asset
    hulls={}
    for oid in parts:
        _,provider=physical_asset(source.meshes[oid],Path(config['cache']),config['read_only_caches'])
        hulls[oid]=list(map(Path,provider['collision_paths']))
    evidence=dict(source=source.original_source_id,card=card,registered_mesh_pair=members,
                  hulls={oid:[bind(p) for p in files] for oid,files in hulls.items()},materials=materials,
                  joint_range_basis='Observed source travel used as simulation range; unobserved mechanical stops are unknown.',
                  passive_parameters='Stock category hinge estimates. No object actuator.')
    record=category_asset(folder,group['asset_id'],parent,child,source.meshes,hulls,relative[0],kind='hinge',
                          axis=axis,pivot=pivot,joint_range=[float(angles.min()),float(angles.max())],evidence=evidence)
    xml=Path(record['model_path']);doc=ET.parse(xml);assets=doc.find('asset')
    for oid,label in record['body_mapping'].items():
        ET.SubElement(assets,'texture',name=label+'_source_texture',type='2d',file=materials[oid]['texture'])
        ET.SubElement(assets,'material',name=label+'_source_material',texture=label+'_source_texture')
        geom=doc.find(".//geom[@name='"+label+"_visual']")
        geom.set('material',label+'_source_material');geom.set('rgba','1 1 1 1')
    doc.write(xml,encoding='unicode');record['model_sha256']=verified_digest(xml)
    model=mujoco.MjModel.from_xml_path(str(xml));data=mujoco.MjData(model)
    if model.njnt!=2 or model.nu:raise ValueError('Expected one passive hinge and a free root')
    offset=model.jnt_qposadr[model.joint('hinge').id];body=model.body(record['body_mapping'][child]).id
    pos_error=rot_error=0.
    for target,angle in zip(relative,angles):
        data.qpos[offset]=angle;mujoco.mj_kinematics(model,data)
        pos_error=max(pos_error,float(np.linalg.norm(data.xpos[body]-target[:3,3])))
        rot_error=max(rot_error,float(Rotation.from_matrix(target[:3,:3].T@data.xmat[body].reshape(3,3)).magnitude()))
    if pos_error>1e-4 or rot_error>1e-4:raise ValueError('Authored passive hinge sweep differs from source')
    evidence['compiled_sweep']=dict(source_frames=len(relative),max_translation_m=pos_error,max_rotation_rad=rot_error,
                                    source_interval_s=[float(source.motion['source_time_s'][i]) for i in (0,-1)],actuators=model.nu)
    dump(xml.parent/'ASSET.json',record)
    return record
