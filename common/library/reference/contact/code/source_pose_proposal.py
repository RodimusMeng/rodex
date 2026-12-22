"""Construct an immutable estimated-object owner proposal for the existing
observe -> path/load checks -> coordinated native correction -> explicit replay.
Never silently edits a current state, a given initialization, or physical assets.
"""
from pathlib import Path
import json,shutil
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

def construct(state,setup,pose_directory,output):
 import mujoco
 from agent_retarget.common import dump,digest
 from agent_retarget.rgbd.estimated_sim_source import EstimatedSimSource
 from agent_retarget.retarget.execution import restore_integration_state,integration_state
 from agent_retarget.scene_init.source import hand_targets
 from agent_retarget.retarget.kinematic import reference_quality
 from agent_retarget.retarget.reference_geometry import full_clearance
 source=EstimatedSimSource(state['source']);record=dict(source.record)
 if record.get('estimated_only')is not True or record.get('given_initial_state')or record.get('given_original_initialization'):raise ValueError('Only explicit estimated-object owner may revise source pose; given states are immutable')
 evidence=Path(pose_directory);ev=json.loads((evidence/'RESULT.json').read_text());assert ev['case']==Path(setup['case_work']).name and ev['GT_used']is False and ev['neural_calls']==0
 proposal=dict(np.load(evidence/'PROPOSED_OBJECT_POSES.npz'));times=source.motion['source_time_s'];oid=setup['object_id'];axis=list(map(str,source.motion['object_ids'])).index(oid)
 assert np.array_equal(times,proposal['source_time_s']) and np.array_equal(source.motion['object_transforms'][:,axis],proposal['original_object_transforms'])
 poses=proposal['object_transforms'];assert poses.shape==(len(times),4,4) and np.isfinite(poses).all() and np.allclose(np.linalg.det(poses[:,:3,:3]),1,atol=1e-5)
 out=Path(output);out.mkdir(parents=True,exist_ok=False);parent=Path(state['prepared']);dest=out/'prepared';shutil.copytree(parent,dest)
 m=mujoco.MjModel.from_binary_path(str(parent/'model.mjb'));raw=dict(np.load(parent/'reference.npz'));old={k:v.copy()for k,v in raw.items()};clock=raw['time_s'];bindings=json.loads((parent/'BINDINGS.json').read_text());body=next(x['body_id']for x in bindings if x['object_id']==oid);j=int(m.body_jntadr[body]);assert m.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE;qa=int(m.jnt_qposadr[j]);da=int(m.jnt_dofadr[j])
 world=source.motion['world_from_source'];wp=world[None]@poses;rot=Slerp(times,Rotation.from_matrix(wp[:,:3,:3]))(clock);quat=rot.as_quat()[:,[3,0,1,2]];xyz=np.stack([np.interp(clock,times,wp[:,a,3])for a in range(3)],axis=1)
 raw['qpos'][:,qa:qa+7]=np.c_[xyz,quat];oa=list(map(str,raw['object_ids'])).index(oid);raw['object_poses'][:,oa]=raw['qpos'][:,qa:qa+7]
 vel=np.zeros(m.nv)
 for i in range(len(clock)-1):
  mujoco.mj_differentiatePos(m,vel,float(clock[i+1]-clock[i]),raw['qpos'][i],raw['qpos'][i+1]);raw['qvel'][i,da:da+6]=vel[da:da+6]
 raw['qvel'][-1,da:da+6]=raw['qvel'][-2,da:da+6]
 fixed=np.setdiff1d(np.arange(m.nq),np.arange(qa,qa+7));fixedv=np.setdiff1d(np.arange(m.nv),np.arange(da,da+6));assert np.array_equal(raw['qpos'][:,fixed],old['qpos'][:,fixed]) and np.array_equal(raw['qvel'][:,fixedv],old['qvel'][:,fixedv])
 initial=dict(np.load(parent/'INITIALIZATION.npz'));d=restore_integration_state(m,initial['episode_initial_state']);before_q=d.qpos.copy();before_v=d.qvel.copy();before_c=d.ctrl.copy();mujoco.mj_fwdPosition(m,d);old_initial_rotation=d.xmat[body].reshape(3,3).copy()
 # Spatial registration is not permission to overwrite independently observed
 # initial motion with noisy finite differences of a pose estimate.
 original_world=world[None]@proposal['original_object_transforms']
 residual0=wp[0]@np.linalg.inv(original_world[0]);residual1=wp[1]@np.linalg.inv(original_world[1]);dt=float(times[1]-times[0])
 residual_omega=Rotation.from_matrix(residual1[:3,:3]@residual0[:3,:3].T).as_rotvec()/dt
 residual_translation_rate=(residual1[:3,3]-residual0[:3,3])/dt
 initial_linear=residual0[:3,:3]@before_v[da:da+3]+np.cross(residual_omega,residual0[:3,:3]@original_world[0,:3,3])+residual_translation_rate
 initial_angular_world=residual_omega+residual0[:3,:3]@old_initial_rotation@before_v[da+3:da+6]
 d.qpos[qa:qa+7]=raw['qpos'][0,qa:qa+7];mujoco.mj_fwdPosition(m,d)
 d.qvel[da:da+3]=initial_linear;d.qvel[da+3:da+6]=d.xmat[body].reshape(3,3).T@initial_angular_world
 raw['qvel'][0,da:da+6]=d.qvel[da:da+6]
 d.qacc_warmstart[:]=0;mujoco.mj_forward(m,d)
 assert np.array_equal(d.qpos[fixed],before_q[fixed]) and np.array_equal(d.qvel[fixedv],before_v[fixedv]) and np.array_equal(d.ctrl,before_c)
 native=integration_state(m,d);initial['prior_object_pose_episode_initial_state']=initial['episode_initial_state'];initial['prior_object_pose_source_initial_state']=initial['source_initial_state'];initial['episode_initial_state']=native;initial['source_initial_state']=native;np.savez_compressed(dest/'INITIALIZATION.npz',**initial);np.savez_compressed(dest/'reference.npz',**raw)
 initmeta=json.loads((parent/'INITIALIZATION.json').read_text());initmeta.update(initialization_sha256=digest(dest/'INITIALIZATION.npz'),estimated_object_source_pose_revised=True,initial_velocity_source='attributed parent native initial motion transported through explicit spatial residual SE3 and its time derivative; no noisy pose finite-difference overwrite',given_initialization_touched=False,initial_robot_qpos_qvel_ctrl_exact=True);dump(dest/'INITIALIZATION.json',initmeta)
 proto=json.loads((dest/'protocol.json').read_text());proto['reference_sha256']=digest(dest/'reference.npz');dump(dest/'protocol.json',proto)
 src=out/'source_input';src.mkdir()
 for n in ['GEOMETRY.npz','CONTEXT.json']:shutil.copy2(source.bundle/n,src/n)
 motion={k:v.copy()for k,v in source.motion.items()};motion['object_transforms'][:,axis]=poses;np.savez_compressed(src/'MOTION.npz',**motion)
 for k in motion:
  if k!='object_transforms':assert np.array_equal(motion[k],source.motion[k])
 assert digest(src/'GEOMETRY.npz')==digest(source.geometry_path)
 shutil.copytree(source.scene,src/'scene',ignore=shutil.ignore_patterns('__pycache__'))
 for n in ['INITIALIZATION.npz','INITIALIZATION.json','model.mjb','BINDINGS.json']:shutil.copy2(dest/n,src/'scene'/n)
 for n in ['ROBOT_REFERENCE.npz','ROBOT_REFERENCE.json']:
  if (src/'scene'/n).exists():(src/'scene'/n).unlink()
 mp=Path(record['metric_manifest']);man=json.loads(mp.read_text());inputs={str(p):digest(p)for p in [evidence/'RESULT.json',evidence/'PROPOSED_OBJECT_POSES.npz',source.motion_path,source.geometry_path,mp,*[mp.parent/f['rgb']for f in man['frames']],parent/'model.mjb',parent/'INITIALIZATION.npz',parent/'reference.npz',Path(__file__)]}
 numerical=dict(owner='estimated_object_source_pose',source_evidence=str(evidence),input_sha256=inputs,original_human_geometry_and_motion_exact=True,model_assets_physics_and_calibration_exact=True,native_hand_target_and_actuation_exact=True,initialization_changed_explicitly=True,initial_velocity_parent_preserved_under_spatial_registration=True,source_time_and_full_coverage_exact=True,accepted=False,physics_executed=False,reason='Correct the identified object/support registration in the owner; native hand may now require coordinated remapping and must be observed before execution',GT_used=False)
 dump(out/'NUMERICAL.json',numerical);record.pop('native_target_proposal',None);record['estimated_object_pose_owner']=dict(path=str(out/'NUMERICAL.json'),sha256=digest(out/'NUMERICAL.json'));record['input_sha256']={**record['input_sha256'],**inputs,str(out/'NUMERICAL.json'):digest(out/'NUMERICAL.json'),str(src/'MOTION.npz'):digest(src/'MOTION.npz')};dump(src/'BUNDLE.json',record)
 oldbinding=json.loads((src/'scene/OBSERVED_SCENE_BINDING.json').read_text());oldbinding.update(source_bundle_sha256=digest(src/'BUNDLE.json'),model_sha256=digest(dest/'model.mjb'),observed_scene_sha256=digest(source.observed_scene),authority='explicit estimated-object source pose proposal');dump(src/'scene/OBSERVED_SCENE_BINDING.json',oldbinding)
 updated=EstimatedSimSource(src);hs={k:v for h in updated.active_hands for k,v in hand_targets(updated.motion,updated.geometry,h,clock).items()};quality,_=reference_quality(m,raw['qpos'],clock,hs,command_targets=raw.get('position_command_targets'));dump(out/'QUALITY.json',quality);clearance=full_clearance(m,raw['qpos'],clock,updated.active_hands,bindings);dump(out/'FULL_NATIVE_CLEARANCE.json',clearance)
 req=dict(proposal_only=True,control_helper_directory=setup['replay_helper_directory'],source_plan_path=str(Path(setup['replay_helper_directory']).parent/'SOURCE_RELATION_PLAN.json'),runtime=setup['runtime'],library=setup['library'],replay_helper_directory=setup['replay_helper_directory'],prepared=str(dest),source=str(src),reference_version=state['reference_version'],protocol=setup['protocol'],specification=dict(hand=setup['hand'],object_id=oid,anchor_time_s=setup['baseline_anchor_time_s'],events=setup['events']),source_owner_revision=True,input_sha256={str(p):digest(p)for p in [out/'NUMERICAL.json',src/'BUNDLE.json',src/'MOTION.npz',dest/'model.mjb',dest/'INITIALIZATION.npz',dest/'reference.npz']})
 dump(out/'REQUEST.json',req);receipt=dict(source_owner_revision=True,source_input=str(src),parent_reference=state['reference_version'],input_sha256={**req['input_sha256'],str(out/'REQUEST.json'):digest(out/'REQUEST.json')},current_adopted=False,physics_executed=False,quality_path=str(out/'QUALITY.json'),full_native_clearance_path=str(out/'FULL_NATIVE_CLEARANCE.json'),source_evidence=str(evidence),next='Observe original RGB-D with this complete new object trajectory and native hand; inspect full path and object-centric force/control feasibility; use coordinated native-hand proposal based on this source owner if needed, then explicit same-proposal dynamics')
 dump(out/'PROPOSAL.json',receipt);return receipt
