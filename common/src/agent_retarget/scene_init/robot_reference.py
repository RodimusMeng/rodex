"""The existing whole-source robot-only IK schedule on explicit source bundles."""
from agent_retarget.storage_pressure import atomic_npz
from pathlib import Path
import numpy as np
from .source import source_times,hand_targets
from .assets import sha
from .pipeline import write


def build_reference(robot_xml,motion,geometry,folder,*,from_robot_home=False,initial_only=False):
    import mujoco,mink
    from agent_retarget.retarget.kinematic import reference_quality
    folder=Path(folder);clock=source_times(motion);duration=float(clock[-1])
    times=np.arange(int(np.floor(duration/.01))+1,dtype=np.float64)*.01
    if duration-times[-1]>1e-10:times=np.r_[times,duration]
    else:times[-1]=duration
    if initial_only:
        times=times[:1]
    targets={}
    for side in ['left','right']:targets.update(hand_targets(motion,geometry,side,times))
    model=mujoco.MjModel.from_xml_path(str(robot_xml))
    q=model.qpos0.copy()
    if not from_robot_home:
        with np.load(folder/'INITIALIZATION.npz',allow_pickle=False) as z:q[:model.nu]=z['qpos'][0,:model.nu]
    configuration=mink.Configuration(model,q=q)
    posture=mink.PostureTask(model,cost=.01);posture.set_target(q)
    wrists=[mink.FrameTask(frame_name=n,frame_type='site',position_cost=.3,orientation_cost=3.,lm_damping=1.) for n in targets if n.endswith('_palm')]
    fingers=[mink.FrameTask(frame_name=n,frame_type='site',position_cost=10.,orientation_cost=0.,lm_damping=1.) for n in targets if n.endswith('_tip')]
    limits=[mink.ConfigurationLimit(model)];qpos=[]
    for i in range(len(times)):
        for task in wrists:
            v=targets[task.frame_name][i];task.set_target(mink.SE3(wxyz_xyz=np.r_[v[3:],v[:3]]))
        for task in fingers:task.set_target(mink.SE3(wxyz_xyz=np.r_[[1.,0.,0.,0.],targets[task.frame_name][i]]))
        for _ in range(50 if i==0 else 2):
            velocity=mink.solve_ik(configuration,[posture,*wrists,*fingers],.005,'daqp',damping=1e-5,limits=limits);configuration.integrate_inplace(velocity,.005)
        qpos.append(configuration.q.copy())
    if initial_only:
        return qpos[0]
    qpos=np.array(qpos);qvel=np.zeros((len(times),model.nv))
    for i in range(1,len(times)):mujoco.mj_differentiatePos(model,qvel[i],times[i]-times[i-1],qpos[i-1],qpos[i])
    qvel[0]=qvel[1]
    atomic_npz(np.savez_compressed, folder/'ROBOT_REFERENCE.npz',time_s=times,qpos=qpos,qvel=qvel,**targets)
    quality,_=reference_quality(model,qpos,times,targets)
    result=dict(status='generated',full_source_duration_s=duration,quality=quality,robot_model_sha256=sha(robot_xml),reference_sha256=sha(folder/'ROBOT_REFERENCE.npz'),
        source_first_timestamp_s=float(clock[0]),source_last_timestamp_s=float(clock[-1]),resampling='Linear point interpolation and rotation Slerp on exact source timestamps; 100 Hz plus original endpoint',
        warm_start='Robot home for first-frame source IK' if from_robot_home else 'Same-source initialization',
        first_frame_iterations=50,following_frame_iterations=2,collision_aware=False,collision_scope='None; robot-only candidate, not a whole-scene physical audit',
        original_finger_and_wrist_targets_preserved=True,whole_scene_audit_required=True,robot_control_executed=False,task_success_claim=False)
    write(folder/'ROBOT_REFERENCE.json',result);return result


def source_first_robot_reset(scene_model, robot_xml, scene_qpos, robot_qpos):
    """Bind only the robot's named position actuators to the first source IK sample."""
    import mujoco
    robot=mujoco.MjModel.from_xml_path(str(robot_xml))
    q=np.array(scene_qpos, dtype=float, copy=True)
    initial=np.asarray(robot_qpos, dtype=float)
    if q.shape!=(scene_model.nq,) or initial.shape!=(robot.nq,) or not np.isfinite(initial).all():
        raise ValueError('Robot reset requires one finite source-frame robot configuration')
    types=(mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE)
    def channels(model):
        result={}
        for actuator in range(model.nu):
            j=int(model.actuator_trnid[actuator,0])
            if model.actuator_trntype[actuator]!=mujoco.mjtTrn.mjTRN_JOINT or model.jnt_type[j] not in types:
                raise ValueError('Source robot reset needs named scalar joint actuators')
            name=model.joint(j).name
            if not name or name in result:
                raise ValueError('Robot actuator does not uniquely identify its joint')
            result[name]=(int(model.jnt_type[j]),int(model.jnt_qposadr[j]))
        return result
    source,destination=channels(robot),channels(scene_model)
    if source.keys()!=destination.keys():
        raise ValueError('Robot and physical scene must share the same actuated joint identities')
    for name,(kind,address) in destination.items():
        if source[name][0]!=kind:
            raise ValueError('Robot joint type changed for '+name)
        q[address]=initial[source[name][1]]
    return q
