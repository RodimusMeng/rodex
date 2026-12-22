"""Reusable passive category assets, with measured/estimated parameters separated.

Native MJCF retains the source component frames and meshes. Permanent joints
are identified only from adequately excited, geometrically compatible tracks.
Threaded caps use a disclosed reduced mechanism, not a visual-name weld.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from .assets import sha
from .pipeline import write


def vec(x):return ' '.join(format(float(v),'.17g') for v in np.asarray(x).ravel())


def add_component(assets,parent,name,mesh,collisions,transform=None,density=1000.):
    from scipy.spatial.transform import Rotation
    from agent_retarget.retarget.physics_scene import source_inertia,ScenePhysics
    T=np.eye(4) if transform is None else np.asarray(transform)
    body=ET.SubElement(parent,'body',name=name,pos=vec(T[:3,3]),quat=vec(Rotation.from_matrix(T[:3,:3]).as_quat()[[3,0,1,2]]))
    from .inertial import estimated_inertia
    mass,com,I,estimate=estimated_inertia(mesh,density)
    ET.SubElement(body,'inertial',mass=str(mass),pos=vec(com),fullinertia=vec([I[0,0],I[1,1],I[2,2],I[0,1],I[0,2],I[1,2]]))
    ET.SubElement(assets,'mesh',name=name+'_visual',file=str(Path(mesh).resolve()))
    ET.SubElement(body,'geom',name=name+'_visual',type='mesh',mesh=name+'_visual',contype='0',conaffinity='0',mass='0',group='0',rgba='.7 .75 .8 1')
    for k,p in enumerate(collisions):
        n=f'{name}_collision_{k}';ET.SubElement(assets,'mesh',name=n,file=str(Path(p).resolve()))
        ET.SubElement(body,'geom',name=n,type='mesh',mesh=n,contype='1',conaffinity='3',mass='0',group='3',condim='4',friction='.8 .002 0',solref='.02 1')
    return body,dict(source_sha256=sha(mesh),inertia=estimate,mass_kg=mass)


def category_asset(folder,asset_id,parent_id,child_id,mesh_paths,collision_paths,zero_relative,*,kind,axis=None,pivot=None,
                   joint_range=None,spring=0.,pitch_m=.004,engagement_m=.004,evidence=None):
    """Build one reusable model. No object drive, world anchor or task trajectory."""
    folder=Path(folder)/asset_id;folder.mkdir(parents=True,exist_ok=True)
    root=ET.Element('mujoco',model=asset_id);ET.SubElement(root,'compiler',angle='radian')
    assets=ET.SubElement(root,'asset');world=ET.SubElement(root,'worldbody')
    base,base_report=add_component(assets,world,'base',mesh_paths[parent_id],collision_paths[parent_id])
    ET.SubElement(base,'freejoint',name='root_free')
    child,child_report=add_component(assets,base,'part',mesh_paths[child_id],collision_paths[child_id],zero_relative)
    T=np.asarray(zero_relative);meta=dict(kind=kind,zero_relative_transform=T.tolist(),parent_component_id=parent_id,child_component_id=child_id)
    if kind=='hinge':
        axis=np.asarray(axis)/np.linalg.norm(axis);pivot=np.asarray(pivot)
        args=dict(name='hinge',type='hinge',axis=vec(T[:3,:3].T@axis),pos=vec(T[:3,:3].T@(pivot-T[:3,3])),
            damping='.002',frictionloss='.0002',armature='0.000001',stiffness=str(spring),springref='0',limited='false')
        if joint_range is not None:args.update(limited='true',range=vec(joint_range))
        ET.SubElement(child,'joint',**args)
        # Native adjacent-body collision exclusion is retained for permanent
        # joints; distal and hand contacts remain enabled.
        meta.update(axis_parent=axis.tolist(),pivot_parent_m=pivot.tolist(),joint_range_rad=joint_range,
                    passive_spring_nm_per_rad=spring,kinematics_evidence=evidence)
    elif kind=='threaded_cap':
        # Six scalar relative coordinates allow a cap to detach without changing
        # model topology. Helical coupling is a native internal joint equality;
        # eq_active belongs to the complete per-episode integration state.
        import trimesh
        center=np.asarray(trimesh.load(mesh_paths[child_id],force='mesh').vertices).mean(0)
        for j,axis_local in zip(['x','y','z','yaw','tilt_y','tilt_x'],[[1,0,0],[0,1,0],[0,0,1],[0,0,1],[0,1,0],[1,0,0]]):
            ET.SubElement(child,'joint',name=j,type='slide' if j in ['x','y','z'] else 'hinge',axis=vec(axis_local),
                          pos=vec(center),limited='false',damping='0',frictionloss='0',armature='0')
        equality=ET.SubElement(root,'equality')
        for j in ['x','y','tilt_y','tilt_x']:
            ET.SubElement(equality,'joint',name='thread_'+j,joint1=j,polycoef='0 0 0 0 0',solref='.01 1')
        turns=[0,-1,1,-2,2,-3,3,-4,4]
        for k in turns:
            ET.SubElement(equality,'joint',name=f'thread_helix_{k}',joint1='z',joint2='yaw',polycoef=vec([-pitch_m*k,pitch_m/(2*np.pi),0,0,0]),solref='.01 1',active='true' if k==0 else 'false')
        meta.update(pitch_m=pitch_m,engagement_m=engagement_m,release_equalities=['thread_'+j for j in ['x','y','tilt_y','tilt_x']]+[f'thread_helix_{k}' for k in turns],thread_phase_turns=turns,
                    parameter_status='Estimated class parameters; not measured from scan',estimated_parameter_variants=[.5,1.,1.5],
                    model='Reduced passive helical connection, six relative DOFs after disengagement',
                    reengagement='At a seated physical phase, small transverse/tilt residuals, within +/-4 turns; inactive native branches preserve per-world phase in eq_active; no pose reset',
                    kinematics_evidence=evidence)
    else:raise ValueError('Unknown category mechanism')
    path=folder/'asset.xml';ET.ElementTree(root).write(path,encoding='unicode')
    record=dict(kind='native_mechanism',component_ids=[parent_id,child_id],model_path=str(path),model_sha256=sha(path),
        body_mapping={parent_id:'base',child_id:'part'},root_component_id=parent_id,evidence=evidence or 'Reviewed category model',
        mechanism=meta,source_components={parent_id:base_report,child_id:child_report},initial_joint_positions={})
    write(folder/'ASSET.json',record);return record


def tracked_floating_layout(model, root, names):
    """Recognize the host's exact unconstrained conversion of a URDF floating joint."""
    import mujoco

    if len(names)!=4:
        return None
    joints=np.asarray([model.joint(name).id for name in names])
    child=int(model.jnt_bodyid[joints[0]])
    body_joints=np.flatnonzero(model.jnt_bodyid==child)
    if (model.body_parentid[child]!=root or not np.array_equal(joints,body_joints)
            or not np.all(model.jnt_type[joints[:3]]==mujoco.mjtJoint.mjJNT_SLIDE)
            or model.jnt_type[joints[3]]!=mujoco.mjtJoint.mjJNT_BALL
            or np.any(model.jnt_limited[joints]) or np.any(model.jnt_pos[joints])):
        return None
    axes=model.jnt_axis[joints[:3]].T
    address=int(model.jnt_qposadr[joints[3]])
    if np.linalg.matrix_rank(axes)!=3 or not np.array_equal(model.qpos0[address:address+4],[1.,0.,0.,0.]):
        return None
    return child,model.jnt_qposadr[joints[:3]],address,axes


def floating_coordinates_from_relative(model, rest, root, layout, translation, orientation):
    from scipy.spatial.transform import Rotation

    child,addresses,_,axes=layout
    child_rotation=rest.xmat[child].reshape(3,3)
    root_rotation=rest.xmat[root].reshape(3,3)
    displacement=translation@root_rotation.T+rest.xpos[root]-rest.xpos[child]
    slides=model.qpos0[addresses]+np.linalg.solve(axes,(displacement@child_rotation).T).T
    ball=Rotation.from_matrix(child_rotation.T@root_rotation@orientation).as_quat()
    return slides,ball[..., [3,0,1,2]]


def seed_tracked_floating_members(record, poses):
    """Register free internal members using the source-frame poses at initialization."""
    from .source_frame_registration import native_body_targets

    poses=native_body_targets(record,poses)
    seeds=dict(record.get('initial_joint_positions',{}))
    declared=((record.get('evidence') or {}).get('native') or {}).get('floating_coordinates',{})
    root=record.get('root_component_id')
    if not declared or root not in poses or record.get('mechanism',{}).get('independent_placement') is True:
        return seeds

    import mujoco
    path=Path(record['model_path'])
    if sha(path)!=record['model_sha256']:
        raise ValueError('Native asset changed before floating-member initialization')
    model=mujoco.MjModel.from_xml_path(str(path))
    rest=mujoco.MjData(model)
    mujoco.mj_kinematics(model,rest)
    root_body=model.body(record['body_mapping'][root]).id
    tracks={model.body(name).id:uid for uid,name in record['body_mapping'].items() if uid in poses}
    for names in declared.values():
        if any(name in seeds for name in names):
            continue
        layout=tracked_floating_layout(model,root_body,names)
        if layout is None or layout[0] not in tracks:
            continue
        relative=np.linalg.solve(poses[root],poses[tracks[layout[0]]])
        slides,ball=floating_coordinates_from_relative(
            model,rest,root_body,layout,relative[:3,3],relative[:3,:3])
        seeds.update(zip(names[:3],map(float,slides)))
        seeds[names[3]]=ball.tolist()
    return seeds


def initial_joint_positions(record,poses):
    """Register a shared mechanism to the observed start, without changing scans."""
    from scipy.spatial.transform import Rotation
    mechanism=record['mechanism']
    if mechanism.get('kind')=='native_passive':
        return seed_tracked_floating_members(record,poses)
    from .source_frame_registration import native_body_targets

    poses=native_body_targets(record,poses)
    parent=mechanism['parent_component_id'];child=mechanism['child_component_id']
    rel=np.linalg.inv(poses[parent])@poses[child];T=np.asarray(mechanism['zero_relative_transform'])
    if mechanism['kind']=='flexible_connector':
        from .flexible_connector import flexible_seed
        return flexible_seed(mechanism,rel)
    if mechanism['kind']=='detachable_connection':
        from .detachable import carrier_seed
        return carrier_seed(mechanism,rel)
    if mechanism['kind']=='hinge':
        vector=Rotation.from_matrix(rel[:3,:3]@T[:3,:3].T).as_rotvec()
        return {mechanism.get('joint_name','hinge'):float(vector@np.asarray(mechanism['axis_parent']))}
    if mechanism['kind']=='slide':
        return {mechanism.get('joint_name','slide'):float((rel[:3,3]-T[:3,3])@np.asarray(mechanism['axis_parent']))}
    if mechanism['kind']!='threaded_cap':
        raise ValueError('Unsupported native mechanism initialization: '+mechanism['kind'])
    # Class model zero is a registered closed pose. Large departures require a
    # detached state; initialization never forces an already removed cap closed.
    delta=T[:3,:3].T@rel[:3,:3];yaw,tilt_y,tilt_x=Rotation.from_matrix(delta).as_euler('ZYX')
    # All rotations pivot at the cap mesh centre, hence the body origin also
    # moves. Solve translation using native FK, not an assumed free-joint slice.
    import mujoco
    model=mujoco.MjModel.from_xml_path(record['model_path']);data=mujoco.MjData(model)
    for j,value in [('yaw',yaw),('tilt_y',tilt_y),('tilt_x',tilt_x)]:data.qpos[model.jnt_qposadr[model.joint(j).id]]=value
    mujoco.mj_forward(model,data);difference=T[:3,:3].T@(rel[:3,3]-data.xpos[model.body('part').id])
    return dict(x=float(difference[0]),y=float(difference[1]),z=float(difference[2]),yaw=float(yaw),tilt_y=float(tilt_y),tilt_x=float(tilt_x))


class MechanismRuntime:
    """Deterministic physical disengagement; no reference clock, goal or LLM input.

    Call before every microstep in execution and replay. Released coordinates
    remain dynamic, including cap/body contact. State is entirely eq_active.
    """
    def __init__(self,model,records):
        self.model=model;self.records=[]
        from .detachable import DetachableRuntime
        self.detachable=DetachableRuntime(model,records)
        for r in records:
            m=r.get('mechanism',{})
            if m.get('kind')!='threaded_cap':continue
            p=r['prefix'];q={j:int(model.jnt_qposadr[model.joint(p+j).id]) for j in ['x','y','z','yaw','tilt_y','tilt_x']}
            eq=[model.equality(p+n).id for n in m['release_equalities']]
            self.records.append((m,q,eq))
    def installed_releases(self, data):
        """Describe only the release operators bound to this compiled model."""
        operators = [
            ('threaded_cap', equality_ids)
            for _, _, equality_ids in self.records
        ]
        operators.extend(('detachable_connection', [eid]) for _, _, _, eid in self.detachable.records)
        return dict(
            compiled_equality_count=int(self.model.neq),
            release_operators=[
                dict(kind=kind, equalities=[
                    dict(id=eid, name=self.model.equality(eid).name, active=bool(data.eq_active[eid]))
                    for eid in equality_ids
                ])
                for kind, equality_ids in operators
            ],
        )

    def __call__(self,data):
        self.detachable(data)
        for m,q,eq in self.records:
            values={k:float(data.qpos[a]) for k,a in q.items()};active=bool(data.eq_active[eq[0]])
            if active and values['z']>=m['engagement_m']:
                phases=[phase for phase,eid in zip(m['thread_phase_turns'],eq[4:]) if data.eq_active[eid]]
                lead=m['pitch_m']/(2*np.pi)
                if (len(phases)==1 and abs(values['z']-lead*(values['yaw']-2*np.pi*phases[0]))<.001 and
                        np.hypot(values['x'],values['y'])<.001 and np.hypot(values['tilt_y'],values['tilt_x'])<.05):
                    data.eq_active[eq]=False
            elif not active and (abs(values['z'])<.0005 and
                    np.hypot(values['x'],values['y'])<.0005 and np.hypot(values['tilt_y'],values['tilt_x'])<.03):
                turns=m['thread_phase_turns'];phase=int(np.argmin(np.abs(values['yaw']-2*np.pi*np.array(turns))))
                if abs(values['yaw']-2*np.pi*turns[phase])<.1:
                    data.eq_active[eq]=False;data.eq_active[eq[:4]]=True;data.eq_active[eq[4+phase]]=True
    def initialize(self,data):
        self.detachable.initialize(data)
        for m,q,eq in self.records:
            v={k:float(data.qpos[a]) for k,a in q.items()}
            turns=m['thread_phase_turns'];phase=int(np.argmin(np.abs(v['yaw']-2*np.pi*np.array(turns))))
            lead=m['pitch_m']/(2*np.pi)
            engaged=(v['z']<m['engagement_m'] and abs(v['z']-lead*(v['yaw']-2*np.pi*turns[phase]))<.001 and
                     np.hypot(v['x'],v['y'])<.001 and np.hypot(v['tilt_y'],v['tilt_x'])<.05)
            data.eq_active[eq]=False
            if engaged:data.eq_active[eq[:4]]=True;data.eq_active[eq[4+phase]]=True


def model_mechanisms(model):
    import mujoco,json
    index=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_TEXT,'dex_passive_mechanisms')
    if index<0:return []
    start=int(model.text_adr[index]);count=int(model.text_size[index])
    raw=model.text_data[start:start+count]
    if isinstance(raw,str):text=raw
    elif isinstance(raw,bytes):text=raw.decode()
    else:text=bytes(raw).decode()
    return json.loads(text.rstrip('\0'))


from functools import lru_cache
@lru_cache(maxsize=2)
def model_runtime(model):
    return MechanismRuntime(model,model_mechanisms(model))
