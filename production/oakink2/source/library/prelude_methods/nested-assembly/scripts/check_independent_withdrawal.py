"""Read-only workbench check for a seated part that must come off its counterpart."""
from pathlib import Path
import argparse
import json

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from agent_retarget.common import digest, dump
from agent_retarget.retarget.execution import restore_integration_state
from agent_retarget.scene_init.downstream import project_configuration
from agent_retarget.scene_init.dexagent.joint_travel import apply_wrench, clear_forces


def contact_loads(model, data, moving, receiver, up):
    contacts = np.zeros(2)
    pairs = set()
    wrench = np.zeros(6)
    for i, contact in enumerate(data.contact):
        geoms = [int(contact.geom1), int(contact.geom2)]
        bodies = [int(model.geom_bodyid[g]) for g in geoms]
        if receiver not in bodies or contact.efc_address < 0:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        load = float((contact.frame.reshape(3, 3).T @ wrench[:3]) @ up)
        on_receiver = load if bodies[1] == receiver else -load
        if moving in bodies:
            contacts[0] += on_receiver
            pairs.add(tuple(model.geom(g).name for g in geoms))
        else:
            contacts[1] += on_receiver
    return contacts, sorted(pairs)


def inspect(request):
    required = dict(model='model.mjb', initialization='INITIALIZATION.npz',
                    source_track='CANONICAL_SOURCE.npz', bindings='BINDINGS.json', assets='ASSETS.json')
    scene = Path(request['scene'])
    paths = {label:scene/name for label,name in required.items()}
    paths.update({label:Path(request[label]) for label in paths if label in request})
    evidence = {label:dict(path=str(path),sha256=digest(path)) for label,path in paths.items()}
    model = mujoco.MjModel.from_binary_path(str(paths['model']))
    if model.nu:
        raise ValueError('Use the upstream scene without robot actuators')
    bindings = json.loads(paths['bindings'].read_bytes())
    assets = json.loads(paths['assets'].read_bytes())
    if isinstance(assets,list):
        assets = {row['asset_id']:row for row in assets}
    with np.load(paths['source_track'],allow_pickle=False) as gt:
        clock, ids, poses = gt['time_s'], list(gt['object_ids']), gt['object_transforms_world']
    ids_lookup = {row['object_id']:row for row in bindings}
    if len(ids_lookup)!=len(bindings) or not set(ids)<=ids_lookup.keys():
        raise ValueError('Use the compiled object bindings and their matching source track')
    ordered = [ids_lookup[key] for key in ids]
    part, support = request['moving_object'], request['receiver']
    moving, receiver = ids_lookup[part]['body_id'], ids_lookup[support]['body_id']
    if part==support:
        raise ValueError('Name the moving part and the distinct passive counterpart')
    up = -model.opt.gravity/np.linalg.norm(model.opt.gravity)
    axis = np.array(request['withdrawal_axis_world'],dtype=float)
    axis /= np.linalg.norm(axis)
    distance = float(request['withdrawal_m'])
    speed = float(request['speed_m_s'])
    stiffness = float(request['force_per_m'])
    damping = float(request['force_per_m_s'])
    ceiling = float(request['force_limit_N'])
    settle = float(request.get('settle_s',.18))
    if (not np.isfinite(axis).all() or not all(np.isfinite(x) and x>0
            for x in (distance,speed,stiffness,damping,ceiling,settle))):
        raise ValueError('Supply finite, physically bounded probe settings')
    times = [int(np.argmin(abs(clock-t))) for t in request['source_seated_times_s']]
    if not times or any(not clock[0]<=t<=clock[-1] for t in request['source_seated_times_s']):
        raise ValueError('Choose the documented seated times on the original source clock')
    transform = poses[times]
    quats = Rotation.from_matrix(transform[..., :3, :3].reshape(-1,3,3)).as_quat()[:, [3,0,1,2]]
    targets = np.concatenate((transform[..., :3,3],quats.reshape(*transform.shape[:2],4)),axis=-1)
    with np.load(paths['initialization'],allow_pickle=False) as archive:
        original = archive['episode_initial_state']
    seed = restore_integration_state(model, original)
    qpos = project_configuration(model,seed.qpos.copy(),np.zeros((len(times),0)),
                                 targets,ordered,assets,actuator_order=True)
    rows = []
    dt = model.opt.timestep
    moving_weight = model.body_mass[moving]*np.linalg.norm(model.opt.gravity)
    receiver_weight = model.body_mass[receiver]*np.linalg.norm(model.opt.gravity)
    for time_id,state in zip(times,qpos,strict=True):
        data = restore_integration_state(model, original)
        data.qpos[:] = state
        data.qvel[:] = 0
        mujoco.mj_forward(model,data)
        for _ in range(round(settle/dt)):
            mujoco.mj_step(model,data)
        mujoco.mj_forward(model,data)
        moving_at_start = data.xpos[moving].copy()
        receiver_at_start = data.xpos[receiver].copy()
        start_load, start_pairs = contact_loads(model,data,moving,receiver,up)
        verdict = dict(source_time_s=float(clock[time_id]), start_pairs=start_pairs,
                       initial_receiver_support_N=float(start_load[1]), trace=[])
        rows.append(verdict)
        if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number or not start_pairs:
            verdict['status']='seated_state_unconfirmed'
            continue
        measured=[]
        vel=np.zeros(6)
        for step in range(round((distance/speed+.30)/dt)):
            progress=min(distance,(step+1)*dt*speed)
            projection=float((data.xpos[moving]-moving_at_start)@axis)
            mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,moving,vel,0)
            weight_component=-model.body_mass[moving]*float(model.opt.gravity@axis)
            applied=float(np.clip(weight_component+stiffness*(progress-projection)-damping*
                                  (vel[3:]@axis-speed*(progress<distance)),0,ceiling))
            clear_forces(data)
            apply_wrench(data,moving,force=axis*applied)
            mujoco.mj_step(model,data)
            if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number or not np.isfinite(data.qpos).all():
                break
            loads,pairs=contact_loads(model,data,moving,receiver,up)
            receiver_delta=data.xpos[receiver]-receiver_at_start
            relative=(data.xpos[moving]-data.xpos[receiver])-(moving_at_start-receiver_at_start)
            measured.append(dict(sim_time_s=float((step+1)*dt),applied_N=applied,
                relative_travel_m=float(relative@axis),receiver_rise_m=float(receiver_delta@up),
                receiver_drift_m=float(np.linalg.norm(receiver_delta)),
                receiver_load_from_part_N=float(loads[0]),receiver_load_elsewhere_N=float(loads[1]),pairs=pairs))
        verdict['status']='measured' if len(measured)==round((distance/speed+.30)/dt) else 'solver_failed'
        if measured:
            peak=max(measured,key=lambda row:row['receiver_rise_m'])
            first_lost=next((row for row in measured if not row['pairs']),None)
            verdict.update(peak_receiver_rise=peak,final=measured[-1],first_detachment=first_lost,
                trace=measured[::max(1,round(.01/dt))])
    if any(digest(paths[key])!=record['sha256'] for key,record in evidence.items()):
        raise ValueError('The compiled fixture dependencies changed while measuring')
    return dict(inputs=evidence, moving_object=part,receiver=support, original_source=request['source_evidence'],
                applied_only_to=moving, added_geometry_count=0, actuator_count=model.nu,
                moving_weight_N=moving_weight,receiver_weight_N=receiver_weight,settings=request,experiments=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    dump(args.output,inspect(json.loads(args.request.read_bytes())))
