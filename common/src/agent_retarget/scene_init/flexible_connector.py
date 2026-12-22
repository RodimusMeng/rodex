"""Reduced passive neck/linkage, with native ball joints and rigid end meshes.

Useful when the source provides only endpoint meshes/tracking for a flexible
connector. The missing connector is represented explicitly by two capsule
links and three ball joints. It is not a free disconnected endpoint or a
reference-driven spring. Length, ports and material priors are asset metadata.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .mechanisms import add_component,vec
from .assets import sha


def frame(z):
    z=np.asarray(z,dtype=float);z/=np.linalg.norm(z)
    seed=np.eye(3)[np.argmin(abs(z))];x=np.cross(seed,z);x/=np.linalg.norm(x)
    return np.column_stack([x,np.cross(z,x),z])


def link_frames(mechanism,relative):
    rel=np.asarray(relative);a=np.asarray(mechanism['parent_port_m']);b=rel[:3,:3]@np.asarray(mechanism['child_port_m'])+rel[:3,3]
    delta=b-a;distance=np.linalg.norm(delta);length=mechanism['length_m']
    if distance>length+1e-9:raise ValueError('Observed endpoint lies outside the reconstructed connector reach')
    if distance<1e-9:raise ValueError('Coincident connector endpoints have no unique inverse configuration')
    unit=delta/distance;hint=np.asarray(mechanism['bend_direction_parent']);normal=hint-unit*(hint@unit)
    if np.linalg.norm(normal)<1e-6:
        hint=np.eye(3)[np.argmin(abs(unit))];normal=hint-unit*(hint@unit)
    normal/=np.linalg.norm(normal)
    elbow=(a+b)/2+np.sqrt(max(0,(length/2)**2-(distance/2)**2))*normal
    return frame(elbow-a),frame(b-elbow)


def flexible_seed(mechanism,relative):
    one,two=link_frames(mechanism,relative);rot=np.asarray(relative)[:3,:3]
    rest=mechanism['rest_joint_frames'];changes=[np.asarray(rest[0]).T@one,np.asarray(rest[1]).T@one.T@two,np.asarray(rest[2]).T@two.T@rot]
    return {name:Rotation.from_matrix(r).as_quat()[[3,0,1,2]].tolist() for name,r in zip(mechanism['joint_names'],changes)}


def flexible_asset(folder,asset_id,parent_id,child_id,meshes,collisions,zero_relative,*,parent_port_m,child_port_m,length_m,evidence,radius_m=.0035,bend_direction_parent=(0.,-1.,0.)):
    """Movable base, original endpoint meshes, explicit unactuated connector."""
    import trimesh
    from .inertial import estimated_inertia
    zero=np.asarray(zero_relative);meta=dict(kind='flexible_connector',parent_component_id=parent_id,child_component_id=child_id,
        zero_relative_transform=zero.tolist(),parent_port_m=list(parent_port_m),child_port_m=list(child_port_m),
        length_m=float(length_m),radius_m=float(radius_m),bend_direction_parent=list(bend_direction_parent),joint_names=['neck_base','neck_middle','neck_head'])
    one,two=link_frames(meta,zero);rest=[one,one.T@two,two.T@zero[:3,:3]];meta['rest_joint_frames']=[r.tolist() for r in rest]
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);root=ET.Element('mujoco',model=asset_id);ET.SubElement(root,'compiler',angle='radian')
    assets=ET.SubElement(root,'asset');world=ET.SubElement(root,'worldbody')
    base,base_report=add_component(assets,world,'base',meshes[parent_id],collisions[parent_id]);ET.SubElement(base,'freejoint',name='root_free')
    head_mass,head_com,_,_=estimated_inertia(meshes[child_id],1000.)
    rod_mass=1100*np.pi*radius_m**2*length_m;half=length_m/2
    # A pose-holding neck must support the estimated distal gravity moment.
    # This is an explicit material prior, never inferred from robot outcomes.
    head_lever=float(np.linalg.norm(head_com-np.asarray(child_port_m)))
    friction=[float(9.81*(head_mass*(length_m+head_lever)+rod_mass*length_m/2)),
              float(9.81*(head_mass*(half+head_lever)+rod_mass*half/4)),float(head_mass*9.81*head_lever)]
    stiffness=float(1e5*np.pi*radius_m**4/(4*half))
    first=ET.SubElement(base,'body',name='neck_link_1',pos=vec(parent_port_m),quat=vec(Rotation.from_matrix(rest[0]).as_quat()[[3,0,1,2]]))
    second=ET.SubElement(first,'body',name='neck_link_2',pos=vec([0,0,half]),quat=vec(Rotation.from_matrix(rest[1]).as_quat()[[3,0,1,2]]))
    head_transform=np.eye(4);head_transform[:3,:3]=rest[2];head_transform[:3,3]=np.array([0,0,half])-rest[2]@np.asarray(child_port_m)
    head,head_report=add_component(assets,second,'part',meshes[child_id],collisions[child_id],head_transform)
    for i,body in enumerate([first,second,head]):
        ET.SubElement(body,'joint',name=meta['joint_names'][i],type='ball',pos=vec(child_port_m if i==2 else [0,0,0]),
            limited='false',damping='.012',frictionloss=str(friction[i]),armature='.00001',stiffness=str(stiffness))
        if i<2:
            ET.SubElement(body,'geom',name='connector_'+str(i),type='capsule',fromto=vec([0,0,0,0,0,half]),size=str(radius_m),
                density='1100',contype='1',conaffinity='3',condim='4',friction='.8 .002 0',rgba='.25 .25 .25 1')
    meta.update(gravity_hold_friction_nm=friction,bending_stiffness_nm_per_rad=stiffness,
        parameter_status='Estimated connector length/ports and pose-holding material; not measured force-displacement',
        source='Native joint chain approach; cable radius/density/damping/material scale informed by peer rope defaults',
        geometry_status='Original end meshes unchanged; missing neck explicitly reconstructed as two capsule links')
    path=folder/'asset.xml';ET.ElementTree(root).write(path,encoding='unicode')
    record=dict(kind='native_mechanism',component_ids=[parent_id,child_id],root_component_id=parent_id,model_path=str(path),model_sha256=sha(path),
        body_mapping={parent_id:'base',child_id:'part'},mechanism=meta,initial_joint_positions={},source_components={parent_id:base_report,child_id:head_report},
        evidence=evidence,candidate_only=True,actuated=False,functional_scope='Reduced pose-holding flexible connector with native contact; not a measured continuum-material model')
    (folder/'ASSET.json').write_text(__import__('json').dumps(record,indent=2));return record
