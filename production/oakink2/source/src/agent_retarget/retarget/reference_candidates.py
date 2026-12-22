"""Choose robot reference geometry before execution; keep scene and goals immutable."""
import json
from pathlib import Path
import numpy as np
from agent_retarget.common import digest


def choose(root, source, model, clock, nominal, canonical_poses, bindings, assets, seed):
    import mujoco
    from agent_retarget.scene_init.downstream import project_configuration
    from .grasp_reference import penetration_quality
    registry = Path(root) / 'configs/robot_reference_candidates.json'
    if not registry.exists():
        return nominal, dict(selected='nominal', candidate_registry_present=False)
    record = json.loads(registry.read_text()).get('sources', {}).get(source)
    if record is None:
        return nominal, dict(selected='nominal', candidate_available=False)
    path = Path(record['reference']);robot_xml = Path(record['robot_model'])
    if digest(path) != record['reference_sha256'] or digest(robot_xml) != record['robot_model_sha256']:
        raise ValueError('Changed registered robot reference candidate')
    robot_model = mujoco.MjModel.from_xml_path(str(robot_xml))
    names = [model.joint(int(j)).name for j in model.actuator_trnid[:,0]]
    candidate_names = [robot_model.joint(int(j)).name for j in robot_model.actuator_trnid[:,0]]
    if names != candidate_names or len(set(names)) != len(names):
        raise ValueError('Robot candidate actuator/joint identities differ')
    with np.load(path, allow_pickle=False) as z:
        if not np.isclose(z['time_s'][0],clock[0]) or z['time_s'][-1]<clock[-1]-1e-8:
            raise ValueError('Robot candidate does not cover declared source clock')
        robot = np.stack([np.interp(clock,z['time_s'],z['qpos'][:,robot_model.jnt_qposadr[j]]) for j in robot_model.actuator_trnid[:,0]],axis=1)
    # Only robot reference targets change. Actual saved initial state is not this
    # array; preserve the nominal first two reference frames as well.
    robot[:2] = nominal[:2]
    baseline_q = project_configuration(model,seed,nominal,canonical_poses,bindings,assets,actuator_order=True)
    candidate_q = project_configuration(model,seed,robot,canonical_poses,bindings,assets,actuator_order=True)
    baseline = penetration_quality(model, dict(qpos=baseline_q,time_s=clock))
    candidate = penetration_quality(model, dict(qpos=candidate_q,time_s=clock))
    def score(quality):
        return max(quality['maximum_hand_object_penetration_m'],quality['maximum_hand_support_penetration_m'])
    select = score(candidate) < score(baseline)-1e-6
    return (robot if select else nominal), dict(selected='support_aware' if select else 'nominal',
        nominal_quality=baseline,candidate_quality=candidate,reference_sha256=record['reference_sha256'],
        robot_model_sha256=record['robot_model_sha256'],registry_sha256=digest(registry),
        selection_before_task_execution=True,physics_unchanged=True,canonical_object_targets_unchanged=True,
        physical_initial_state_unchanged=True,criterion='Lower maximum actual-scene geometric penetration; not task outcome or literal human fingertip accuracy')
