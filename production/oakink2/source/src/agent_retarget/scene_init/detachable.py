"""Passive, releasable connections using native MuJoCo bodies/equalities.

The carrier/free-part construction follows DexAgent's bottle and marker
constructors. Geometry, units and connection parameters are explicit inputs;
there are no dataset IDs, reference clocks or desired outcomes in this module.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .mechanisms import add_component, vec
from .assets import sha


def connection_coordinates(mechanism, relative):
    """Project a relative pose onto the connection, retaining residual evidence."""
    zero=np.asarray(mechanism['zero_relative_transform']);axis=np.asarray(mechanism['axis_parent'])
    pivot=np.asarray(mechanism['pivot_parent_m']);relative=np.asarray(relative)
    rv=Rotation.from_matrix(relative[:3,:3]@zero[:3,:3].T).as_rotvec()
    theta=float(rv@axis)
    turn=Rotation.from_rotvec(theta*axis).as_matrix()
    predicted=pivot+turn@(zero[:3,3]-pivot)
    lift=float((relative[:3,3]-predicted)@axis)
    transverse=float(np.linalg.norm(relative[:3,3]-predicted-lift*axis))
    swing=float(Rotation.from_matrix((turn@zero[:3,:3]).T@relative[:3,:3]).magnitude())
    if mechanism['connection']=='screw':
        lead=mechanism['pitch_m']/(2*np.pi)
        theta+=2*np.pi*round((lift/lead-theta)/(2*np.pi))
        helix_error=abs(lift-lead*theta)
    else:helix_error=0.
    return dict(theta=theta,lift=lift,transverse_m=transverse,swing_rad=swing,helix_error_m=helix_error)


def detachable_asset(folder,asset_id,parent_id,child_id,meshes,collisions,zero_relative,
                     *,connection,axis_parent,pivot_parent_m,release_travel_m,
                     pitch_m=None,hold_force_n=1.5,evidence=None):
    """Both tracked components remain free bodies; only an internal weld releases.

    Dry friction lives on the hidden carrier. It cannot tether the released
    part. Re-engagement only updates that latent carrier, never a tracked pose.
    Native contact geometry remains present while engaged and detached.
    """
    if connection not in ('screw','press_fit','guide'):raise ValueError('Unknown passive connection')
    if not np.isfinite(release_travel_m) or release_travel_m<=0:raise ValueError('Positive engagement travel required')
    if connection=='screw' and (pitch_m is None or not np.isfinite(pitch_m) or pitch_m==0):raise ValueError('Signed nonzero pitch required')
    axis=np.asarray(axis_parent,dtype=float);axis/=np.linalg.norm(axis)
    pivot=np.asarray(pivot_parent_m);zero=np.asarray(zero_relative)
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    root=ET.Element('mujoco',model=asset_id);ET.SubElement(root,'compiler',angle='radian')
    asset=ET.SubElement(root,'asset');world=ET.SubElement(root,'worldbody')
    base,base_report=add_component(asset,world,'base',meshes[parent_id],collisions[parent_id])
    ET.SubElement(base,'freejoint',name='root_free')
    # Frame coincides with the child frame at the registered seated pose.
    carrier=ET.SubElement(base,'body',name='carrier',pos=vec(zero[:3,3]),quat=vec(Rotation.from_matrix(zero[:3,:3]).as_quat()[[3,0,1,2]]))
    local_axis=zero[:3,:3].T@axis;local_pivot=zero[:3,:3].T@(pivot-zero[:3,3])
    if connection!='guide':
        ET.SubElement(carrier,'joint',name='turn',type='hinge',axis=vec(local_axis),pos=vec(local_pivot),limited='false',
                      frictionloss='.02' if connection=='screw' else '.0002',damping='.008' if connection=='screw' else '.002')
    travel_range=[-.002,float(release_travel_m)*1.15]
    ET.SubElement(carrier,'joint',name='travel',type='slide',axis=vec(local_axis),limited='true',range=vec(travel_range),
                  frictionloss=str(hold_force_n if connection=='press_fit' else .0002),
                  damping='.5' if connection=='press_fit' else '.002',armature='.05' if connection=='press_fit' else '0')
    # Disclosed class defaults from the peer carrier construction; not measured
    # masses and not tuned on retargeting outcomes.
    ET.SubElement(carrier,'inertial',pos=vec(local_pivot),mass='.02',diaginertia='.0001 .0001 .0001')
    part,part_report=add_component(asset,world,'part',meshes[child_id],collisions[child_id],zero)
    ET.SubElement(part,'freejoint',name='part_free')
    eq=ET.SubElement(root,'equality');internal=[]
    if connection=='screw':
        ET.SubElement(eq,'joint',name='helix',joint1='travel',joint2='turn',polycoef=vec([0,pitch_m/(2*np.pi),0,0,0]),solref='.004 1')
        internal.append('helix')
    ET.SubElement(eq,'weld',name='engaged',body1='carrier',body2='part',relpose='0 0 0 1 0 0 0',solref='.004 1')
    internal.append('engaged')
    meta=dict(kind='detachable_connection',connection=connection,zero_relative_transform=zero.tolist(),axis_parent=axis.tolist(),
              pivot_parent_m=pivot.tolist(),parent_component_id=parent_id,child_component_id=child_id,
              release_travel_m=float(release_travel_m),pitch_m=pitch_m,carrier_body='carrier',weld_equality='engaged',
              carrier_travel_range_m=travel_range,
              release_equalities=internal,free_joints={parent_id:'root_free',child_id:'part_free'},
              capture_position_tolerance_m=.0005,capture_rotation_tolerance_rad=.03,
              capture_helix_tolerance_m=.0005,parameter_status='Class estimates; no retargeting outcome tuning',
              retention_model='Peer carrier defaults; friction disconnected from the free child after release',
              state='qpos, qvel and native eq_active; no external latch state')
    path=folder/'asset.xml';ET.ElementTree(root).write(path,encoding='unicode')
    record=dict(kind='native_mechanism',component_ids=[parent_id,child_id],root_component_id=parent_id,
                model_path=str(path),model_sha256=sha(path),body_mapping={parent_id:'base',child_id:'part'},
                mechanism=meta,initial_joint_positions={},source_components={parent_id:base_report,child_id:part_report},
                evidence=evidence,actuated=False,candidate_only=True,
                functional_scope='Passive connection, release, re-engagement and original rigid component contacts; no material deformation')
    (folder/'ASSET.json').write_text(__import__('json').dumps(record,indent=2))
    return record


def carrier_seed(mechanism,relative):
    c=connection_coordinates(mechanism,relative)
    travel=float(np.clip(c['lift'],*mechanism['carrier_travel_range_m']))
    if mechanism['connection']=='guide':return dict(travel=travel)
    turn=travel/(mechanism['pitch_m']/(2*np.pi)) if mechanism['connection']=='screw' else c['theta']
    return dict(travel=travel,turn=turn)


def register_initial_connection(record,poses):
    """Register uncertain component frames once, within native asset tolerance.

    Pose tracks and independently estimated assets have millimetre frame
    mismatch. It must not turn an initially seated part into a free object.
    This calibrates the *internal attachment frame*, never source geometry,
    object poses, friction, release travel, or future reference frames.
    """
    import copy
    r=copy.deepcopy(record);m=r['mechanism']
    rel=np.linalg.inv(poses[m['parent_component_id']])@poses[m['child_component_id']]
    c=connection_coordinates(m,rel);pt=r.get('registration_position_tolerance_m',.01);rt=r.get('registration_rotation_tolerance_rad',.1)
    seated=(-pt<c['lift']<m['release_travel_m']-m['capture_position_tolerance_m'] and
            c['transverse_m']<pt and c['swing_rad']<rt and (m['connection']!='guide' or abs(c['theta'])<rt))
    report=dict(status='registered_internal_frame' if seated else 'left_detached_or_ambiguous',original_coordinates=c,
        position_tolerance_m=pt,rotation_tolerance_rad=rt,source='Observed initial component poses only',
        source_geometry_changed=False,tracked_pose_changed=False,physical_parameters_tuned=False,future_reference_read=False)
    if seated:
        seed=carrier_seed(m,rel)
        # Negative opening travel is a seated-frame bias, not an opened state.
        # Absorb it into the initial attachment calibration, preserving poses.
        seed['travel']=max(0.,seed['travel'])
        if m['connection']=='screw':seed['turn']=seed['travel']/(m['pitch_m']/(2*np.pi))
        theta=seed.get('turn',0.);zero=np.asarray(m['zero_relative_transform']);axis=np.asarray(m['axis_parent']);pivot=np.asarray(m['pivot_parent_m'])
        turn=Rotation.from_rotvec(theta*axis).as_matrix();carrier=np.eye(4);carrier[:3,:3]=turn@zero[:3,:3];carrier[:3,3]=pivot+turn@(zero[:3,3]-pivot)+seed['travel']*axis
        correction=np.linalg.inv(carrier)@rel
        m['original_zero_relative_transform']=m['zero_relative_transform'];m['zero_relative_transform']=(zero@correction).tolist()
        m['registered_weld_relative_pose']=np.r_[correction[:3,3],Rotation.from_matrix(correction[:3,:3]).as_quat()[[3,0,1,2]]].tolist()
        r['initial_joint_positions']=seed;report['internal_frame_correction']=correction.tolist()
    m['initial_frame_registration']=report
    return r


class DetachableRuntime:
    def __init__(self,model,records):
        self.model=model;self.records=[]
        for record in records:
            m=record.get('mechanism',{})
            if m.get('kind')!='detachable_connection':continue
            p=record['prefix'];free={oid:int(model.jnt_qposadr[model.joint(p+name).id]) for oid,name in m['free_joints'].items()}
            joints={name:(int(model.jnt_qposadr[model.joint(p+name).id]),int(model.jnt_dofadr[model.joint(p+name).id])) for name in (['travel'] if m['connection']=='guide' else ['turn','travel'])}
            self.records.append((m,free,joints,model.equality(p+m['weld_equality']).id))

    @staticmethod
    def relative(q,parent,child):
        a=q[parent:parent+7];b=q[child:child+7]
        ra=Rotation.from_quat(a[3:][[1,2,3,0]]).as_matrix();rb=Rotation.from_quat(b[3:][[1,2,3,0]]).as_matrix()
        result=np.eye(4);result[:3,:3]=ra.T@rb;result[:3,3]=ra.T@(b[:3]-a[:3]);return result

    def __call__(self,data):
        for m,free,joints,eid in self.records:
            if data.eq_active[eid]:
                travel=float(data.qpos[joints['travel'][0]])
                if travel<m['release_travel_m']:
                    continue
                if m['connection']!='screw':
                    data.eq_active[eid]=False
                    continue
                # A soft carrier helix can be forced apart without turning.
                # Both the latent carrier and the actual two tracked rigid
                # bodies must still satisfy the declared screw geometry.
                lead=m['pitch_m']/(2*np.pi)
                turn=float(data.qpos[joints['turn'][0]])
                tol=m['capture_helix_tolerance_m']
                if abs(travel-lead*turn)>=tol:
                    continue
                relative=self.relative(data.qpos,free[m['parent_component_id']],free[m['child_component_id']])
                c=connection_coordinates(m,relative)
                if (c['lift']>=m['release_travel_m'] and c['helix_error_m']<tol and
                        c['transverse_m']<m['capture_position_tolerance_m'] and
                        c['swing_rad']<m['capture_rotation_tolerance_rad']):
                    data.eq_active[eid]=False
                continue
            relative=self.relative(data.qpos,free[m['parent_component_id']],free[m['child_component_id']])
            c=connection_coordinates(m,relative)
            if not (-m['capture_position_tolerance_m']<=c['lift']<m['release_travel_m']-m['capture_position_tolerance_m'] and
                    c['transverse_m']<m['capture_position_tolerance_m'] and c['swing_rad']<m['capture_rotation_tolerance_rad'] and
                    c['helix_error_m']<m['capture_helix_tolerance_m']):continue
            if m['connection']=='guide' and abs(c['theta'])>=m['capture_rotation_tolerance_rad']:continue
            # Only the hidden carrier is placed onto the observed physical
            # contact manifold. Tracked qpos and every applied force are intact.
            data.qpos[joints['travel'][0]]=c['lift']
            if 'turn' in joints:data.qpos[joints['turn'][0]]=c['theta']
            for _,dof in joints.values():data.qvel[dof]=0.
            data.eq_active[eid]=True

    def initialize(self,data):
        # Initialization may start seated or already detached. Use the same
        # geometric capture rule, without forcing incompatible parts together.
        for _,_,_,eid in self.records:data.eq_active[eid]=False
        self(data)
