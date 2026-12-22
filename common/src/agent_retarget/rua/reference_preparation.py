"""Inspect the prepared hand and immutable initial scene."""
from pathlib import Path
import json
import numpy as np
from agent_retarget.rgbd.visual_evidence import digest


def bound(parent):
    parent=Path(parent)
    record=json.loads((parent/'protocol.json').read_text())
    for file,field in [('model.mjb','physical_model_sha256'),('reference.npz','reference_sha256'),
                       ('INITIALIZATION.npz','initialization_sha256')]:
        if digest(parent/file)!=record[field]:raise ValueError('Prepared candidate changed: '+file)
    return record


def initialization_contacts(parent):
    """Attribute position-only initial collisions to the exact compiled pair."""
    import mujoco
    from agent_retarget.retarget.execution import restore_integration_state

    parent=Path(parent)
    model=mujoco.MjModel.from_binary_path(str(parent/'model.mjb'))
    rows={}
    with np.load(parent/'INITIALIZATION.npz',allow_pickle=False) as archive:
        for key in ('source_initial_state','settled_state','episode_initial_state'):
            if key not in archive:
                continue
            data=restore_integration_state(model,archive[key])
            mujoco.mj_fwdPosition(model,data)
            pairs={}
            for contact in data.contact:
                distance=float(contact.dist)
                if distance>=0:
                    continue
                geoms=tuple(sorted((int(contact.geom1),int(contact.geom2))))
                if min(geoms)<0:
                    continue
                if geoms not in pairs or distance<pairs[geoms]['signed_distance_m']:
                    pairs[geoms]=dict(geoms=[model.geom(i).name or f'geom_{i}' for i in geoms],
                        bodies=[model.body(int(model.geom_bodyid[i])).name or 'world' for i in geoms],
                        signed_distance_m=distance,point_world_m=contact.pos.tolist())
            rows[key]=sorted(pairs.values(),key=lambda row:row['signed_distance_m'])[:12]
    return dict(saved_states=rows,physics_steps=0)


def describe(parent, active_hands, indices):
    import mujoco
    from scipy.spatial.transform import Rotation
    from agent_retarget.retarget.interaction_trajectory import joint_catalog
    from agent_retarget.retarget.kinematic import WristPoseSolver
    from agent_retarget.scene_init.bindings import target_poses
    from agent_retarget.retarget.reference_geometry import snapshot
    parent=Path(parent);record=bound(parent)
    model=mujoco.MjModel.from_binary_path(str(parent/'model.mjb'))
    with np.load(parent/'reference.npz',allow_pickle=False) as z:raw={k:z[k] for k in z.files}
    clock=raw['time_s']
    if not indices or len(set(indices))!=len(indices) or any(type(i) is not int or not 0<=i<len(clock) for i in indices):
        raise ValueError('Distinct prepared-reference frame indices required')
    catalog=joint_catalog(model);solver=WristPoseSolver(model)
    from agent_retarget.retarget.source_bundle import inspection_scene_context
    inspection_bindings,scene_context=inspection_scene_context(parent, reference=raw)
    bindings=inspection_bindings[:len(scene_context['tracked_reference_objects'])]
    anchors=target_poses(model,raw,bindings);ids=list(map(str,raw['object_ids']))
    rows=[]
    for i in indices:
        hands={}
        for side in active_hands:
            pos,rot=solver.pose(raw['qpos'][i],side);relative={}
            for oid,anchor in zip(ids,anchors[i]):
                ar=Rotation.from_quat(anchor[[4,5,6,3]])
                relative[oid]=dict(palm_position_object_m=ar.inv().apply(pos-anchor[:3]).tolist(),
                    palm_quaternion_object_wxyz=(ar.inv()*Rotation.from_matrix(rot)).as_quat()[[3,0,1,2]].tolist())
            hands[side]=dict(object_relative=relative,
                finger_joint_targets_rad={name:float(raw['qpos'][i,r['qpos_address']]) for name,r in catalog[side].items()})
        rows.append(dict(reference_frame_index=i,source_time_s=float(clock[i]),hands=hands,
            native_geometry=snapshot(model,raw['qpos'][i],active_hands,inspection_bindings)))
    stages=json.loads((parent/'stages.json').read_text())
    return dict(source_duration_s=float(clock[-1]),reference_frames=len(clock),samples=rows,
        scene_context=scene_context,
        finger_joint_catalog={s:catalog[s] for s in active_hands},
        interaction_intervals=[dict(stage_id=f'stage_{i:03d}',
            role_intervals_source_s=s['role_intervals_source_s'],
            object_ids=s['annotation']['obj_list'],semantics=(record.get('label_provenance',
                s.get('label_provenance','Original source annotations; provenance remains in the bound input receipt'))
                if record.get('input_condition')=='provided_human_reference' else 'estimated interaction hypothesis, not GT')) for i,s in enumerate(stages)],
        initialization=json.loads((parent/'INITIALIZATION.json').read_text()),
        initialization_contacts=initialization_contacts(parent) if 0 in indices else None,
        prepared_reference_executed=False,reference_solution_published=False)
