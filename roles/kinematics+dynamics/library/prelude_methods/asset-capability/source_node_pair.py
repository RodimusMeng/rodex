"""Object-pair distance at registered source poses for a Prelude semantic node.

The result reports named collisions and signed distances. Intended contacts and
acceptable outcomes are defined by the task and source evidence.
"""
import json

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from agent_retarget.scene_init.dexagent.scene import collidable_geoms, subtree
from agent_retarget.rua.native_initial_boundary import load_compiled_state
from agent_retarget.rua.prelude_delivery import bind


def read(path):
    return json.loads(path.read_bytes())


def measure_pair(folder, frames, frame_times, gt_times, gt_poses, object_indices, objects):
    if len(objects) != 2 or len(set(objects)) != 2 or len(frames) == 0:
        raise ValueError("Bind two different source objects and at least one original frame.")
    model = mj.MjModel.from_binary_path(str(folder/'model.mjb'))
    state = load_compiled_state(model, folder/'INITIALIZATION.npz', 'episode_initial_state')
    bindings = {row['object_id']:row for row in read(folder/'BINDINGS.json')}
    groups = {}
    for obj in objects:
        body = int(model.body(bindings[obj]['body_name']).id)
        j = int(model.body_jntadr[body])
        if j < 0 or model.jnt_type[j] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError('A source object requires its bound free body')
        geoms = collidable_geoms(model,subtree(model,body))
        if not geoms:
            raise ValueError('A source object has no enabled collision parts')
        groups[obj] = geoms,int(model.jnt_qposadr[j])
    rows = []
    first, second = objects
    for frame in frames:
        target = float(frame_times[frame])
        ii = int(np.argmin(abs(gt_times-target)))
        for obj, (_,adr) in groups.items():
            pose = gt_poses[ii,object_indices[obj]]
            state.qpos[adr:adr+3] = pose[:3,3]
            state.qpos[adr+3:adr+7] = Rotation.from_matrix(pose[:3,:3]).as_quat(scalar_first=True)
        mj.mj_kinematics(model,state)
        mj.mj_comPos(model,state)
        closest,i,j = min((float(mj.mj_geomDistance(model,state,i,j,1.,None)),i,j)
                          for i in groups[first][0] for j in groups[second][0])
        rows.append(dict(frame=int(frame),source_time_s=target,gt_time_s=float(gt_times[ii]),distance_mm=1000*closest,
                         geoms=[model.geom(i).name,model.geom(j).name]))
    return dict(model=bind(folder/'model.mjb'),initialization=bind(folder/'INITIALIZATION.npz'),
               count=len(rows),closest=min(rows,key=lambda row:row['distance_mm']),
               median_distance_mm=float(np.median([r['distance_mm'] for r in rows])),
               geom_counts={k:len(g) for k,(g,_) in groups.items()},rows=rows)
